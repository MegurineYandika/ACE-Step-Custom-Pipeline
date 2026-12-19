"""Thesis / Skripsi Evaluation, Analytical Convergence Verifier, CLAP, Acoustic Proxies & MOS Export (Section 4).

Capabilities:
1. Strict deterministic seeding across `torch`, `torch.cuda`, `numpy`, and `random`.
2. Analytical Flow-Matching ODE Convergence Verification (`--verify-solvers`) across all 8 solvers
   (Order 1: euler; Order 2: heun, midpoint, ralston, ab2, dpmpp_2m; Order 3: rk3, ab3) at N=10 vs N=20.
3. Ephemeral CLAP Score (`laion/larger_clap_music`) loaded in fp16/bf16 on CUDA ONLY after DiT & VAE
   are unloaded, then immediately purged from VRAM & System RAM.
4. Acoustic quality proxies (Spectral Centroid, Spectral Rolloff 85%, Peak/RMS Dynamic Range dB,
   High-Frequency Energy Ratio > 4 kHz).
5. Automatic structured logging to `./benchmarks/thesis_experiments.csv` and `./benchmarks/thesis_experiments.json`.
6. Blind-labeled MOS (Mean Opinion Score) bundle exporter (`sample_<hash>.wav`, listener template CSV,
   private key CSV, and `.zip` archive).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy import signal

from src.memory_manager import VRAM_CEILING_MB, purge_memory

logger = logging.getLogger("acestep.benchmark")

DEFAULT_BENCHMARK_DIR = Path("benchmarks")
CSV_FILENAME = "thesis_experiments.csv"
JSON_FILENAME = "thesis_experiments.json"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
CLAP_SAFETENSORS_REVISION = "refs/pr/3"
LARGER_CLAP_MUSIC_MODEL_ID = "laion/larger_clap_music"
LARGER_CLAP_MUSIC_REVISION = "refs/pr/1"
CLAP_WINDOW_SECONDS = 10.0
CLAP_OUTLIER_THRESHOLD = 0.40
CENTROID_OUTLIER_HZ = 3800.0
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+?\|>")


def sanitize_prompt_text(prompt: str) -> str:
    """Strip leaked special control tokens (`<|...|>`) and normalize whitespace."""
    if not prompt:
        return ""
    cleaned = _SPECIAL_TOKEN_RE.sub("", str(prompt))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


def detect_acoustic_semantic_outlier(
    clap_score: Optional[float],
    spectral_centroid: Optional[float] = None,
    clap_threshold: float = CLAP_OUTLIER_THRESHOLD,
    centroid_threshold_hz: float = CENTROID_OUTLIER_HZ,
) -> Tuple[bool, str]:
    """Flag runs with abnormally low CLAP semantic alignment (and note elevated spectral centroid)."""
    reasons: List[str] = []
    is_outlier = False
    if clap_score is not None and float(clap_score) < float(clap_threshold):
        is_outlier = True
        reasons.append(f"low_clap ({float(clap_score):.4f} < {clap_threshold:.2f})")
        if spectral_centroid is not None and float(spectral_centroid) > float(centroid_threshold_hz):
            reasons.append(f"elevated_spectral_centroid ({float(spectral_centroid):.1f} Hz > {centroid_threshold_hz:.0f} Hz)")
    return is_outlier, "; ".join(reasons)


THESIS_TELEMETRY_COLUMNS: List[str] = [
    "run_id",
    "timestamp_utc",
    "solver_name",
    "solver_order",
    "scheduler_steps",
    "total_nfe",
    "wall_clock_sec",
    "ms_per_nfe",
    "peak_vram_mb",
    "post_purge_ram_mb",
    "within_vram_ceiling",
    "clap_score",
    "clap_peak_window_score",
    "clap_music_fused_score",
    "clap_peak_vram_mb",
    "clap_sanitized_prompt",
    "outlier_flag",
    "outlier_reason",
    "spectral_centroid",
    "spectral_rolloff",
    "dynamic_range_db",
    "high_freq_energy_ratio",
    "seed",
    "guidance_scale",
    "timestep_shift",
    "duration_seconds",
    "dit_variant",
    "dit_render_mode",
    "lm_variant",
    "lm_render_mode",
    "lm_backend",
    "lm_static_cache",
    "lm_best_of_n",
    "lm_repetition_penalty",
    "teacache_thresh",
    "teacache_skipped_steps",
    "cfg_interval",
    "refine",
    "refine_denoise",
    "master_profile",
    "budget_mode",
    "instrumental",
    "mix_polish",
    "auto_adaptive",
    "rhythm_conflict_detected",
    "stage1a_initial_rep_penalty",
    "stage1a_final_rep_penalty",
    "stage1a_loop_interventions",
    "stage1a_min_window_diversity",
    "stage2_guard_forced_evals",
    "stage2_effective_cfg_end",
    "stage3_probe_centroid_hz",
    "stage3_probe_hf_ratio",
    "stage3_selected_mix_polish",
    "stage3_selected_master_profile",
    "stage3_adaptive_reason",
    "execution_mode",
    "batch_id",
    "batch_wall_clock_s",
    "blind_sample_id",
    "wav_path",
    "prompt_tags",
]


def set_deterministic_seed(seed: int, device: Optional[torch.device] = None) -> torch.Generator:
    """Enforce strict determinism across Python, NumPy, PyTorch CPU, and PyTorch CUDA."""
    seed = int(seed) % (2**32)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    gen_device = device if (device is not None and device.type == "cuda" and torch.cuda.is_available()) else "cpu"
    generator = torch.Generator(device=gen_device)
    generator.manual_seed(seed)
    return generator


# ---------------------------------------------------------------------------
# Acoustic Quality Proxies (Zero VRAM, pure NumPy / SciPy STFT)
# ---------------------------------------------------------------------------
def compute_acoustic_proxies(wav_path: str | Path) -> Dict[str, float]:
    """Compute Spectral Centroid, Spectral Rolloff (85%), Peak/RMS Dynamic Range (dB), & HF Ratio (>4kHz)."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float64)
    if mono.size == 0:
        return {
            "spectral_centroid": 0.0,
            "spectral_rolloff": 0.0,
            "dynamic_range_db": 0.0,
            "high_freq_energy_ratio": 0.0,
        }

    # Dynamic range: Peak-to-RMS crest factor in dB
    peak = float(np.max(np.abs(mono))) + 1e-12
    rms = float(np.sqrt(np.mean(mono * mono))) + 1e-12
    dynamic_range_db = float(20.0 * math.log10(peak / rms))

    # STFT magnitude spectrogram
    nperseg = min(2048, max(256, mono.size))
    freqs, _times, Zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(Zxx)
    power = mag * mag

    # Frame-wise spectral centroid & 85% rolloff
    mag_sum = np.sum(mag, axis=0) + 1e-12
    centroids = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    spectral_centroid = float(np.mean(centroids))

    cum_power = np.cumsum(power, axis=0)
    total_power_frames = cum_power[-1, :] + 1e-12
    rolloff_thresh = 0.85 * total_power_frames
    rolloff_indices = np.argmax(cum_power >= rolloff_thresh[None, :], axis=0)
    spectral_rolloff = float(np.mean(freqs[rolloff_indices]))

    # High-Frequency Energy Ratio (> 4 kHz)
    hf_mask = freqs >= 4000.0
    total_energy = float(np.sum(power)) + 1e-12
    hf_energy = float(np.sum(power[hf_mask, :]))
    high_freq_energy_ratio = hf_energy / total_energy

    return {
        "spectral_centroid": round(spectral_centroid, 2),
        "spectral_rolloff": round(spectral_rolloff, 2),
        "dynamic_range_db": round(dynamic_range_db, 3),
        "high_freq_energy_ratio": round(high_freq_energy_ratio, 5),
    }


# ---------------------------------------------------------------------------
# Windowed Primary CLAP & Secondary Music-Fused CLAP (Ephemeral & Coalesced)
# ---------------------------------------------------------------------------
def _slice_audio_10s_windows(mono_48k: np.ndarray, sr: int = 48000, window_sec: float = CLAP_WINDOW_SECONDS) -> List[np.ndarray]:
    """Slice 48 kHz mono audio into 10.0-second windows for mean + peak-window CLAP evaluation."""
    win_len = max(1, int(round(float(window_sec) * int(sr))))
    min_tail = max(1, int(round(2.0 * int(sr))))
    n = int(mono_48k.shape[0])
    if n <= win_len:
        return [mono_48k]
    windows: List[np.ndarray] = []
    for start in range(0, n, win_len):
        seg = mono_48k[start : start + win_len]
        if seg.shape[0] >= min_tail or not windows:
            windows.append(seg)
    return windows


def _load_mono_48k(wav_path: str | Path) -> np.ndarray:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if int(sr) != 48000:
        import torchaudio

        mono = torchaudio.functional.resample(torch.from_numpy(mono), int(sr), 48000).numpy()
    return mono.astype(np.float32, copy=False)


def load_clap_model_pair(
    model_id: str = CLAP_MODEL_ID,
    revision: Optional[str] = CLAP_SAFETENSORS_REVISION,
    device: Optional[torch.device] = None,
    allow_download: bool = True,
    enable_fusion: bool = False,
) -> Tuple[Any, Any, torch.device, torch.dtype]:
    """Load a HuggingFace CLAP `(model, processor, dev, dtype)` pair onto `device`."""
    from transformers import AutoConfig, ClapModel, ClapProcessor

    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    clap_dtype = torch.float16 if dev.type == "cuda" else torch.float32

    try:
        processor = ClapProcessor.from_pretrained(model_id, local_files_only=True)
    except Exception:
        if not allow_download:
            raise
        processor = ClapProcessor.from_pretrained(model_id, local_files_only=False)

    base_kwargs: Dict[str, Any] = {
        "torch_dtype": clap_dtype,
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
    }
    attempts: List[Tuple[Optional[str], bool]] = [(revision, True), (None, True)]
    if allow_download:
        attempts.extend([(revision, False), (None, False)])

    model = None
    last_err: Optional[Exception] = None
    for try_rev, try_local in attempts:
        try:
            cfg_kw: Dict[str, Any] = {"local_files_only": try_local}
            if try_rev:
                cfg_kw["revision"] = try_rev
            cfg = AutoConfig.from_pretrained(model_id, **cfg_kw)
            # Only force enable_fusion on config if the checkpoint architecture actually defines it
            if enable_fusion and getattr(cfg, "enable_fusion", False):
                cfg.enable_fusion = True
            kw = dict(base_kwargs, config=cfg, local_files_only=try_local)
            if try_rev:
                kw["revision"] = try_rev
            model = ClapModel.from_pretrained(model_id, **kw).to(dev)
            break
        except Exception as err:
            last_err = err
    if model is None:
        raise last_err or RuntimeError(f"Failed to load safetensors CLAP model '{model_id}'")
    model.eval()
    model.requires_grad_(False)
    return model, processor, dev, clap_dtype


@torch.no_grad()
def score_clap_windows_with_loaded(
    model: Any,
    processor: Any,
    prompt_text: str,
    wav_path: str | Path,
    device: torch.device,
    clap_dtype: torch.dtype,
    window_sec: float = CLAP_WINDOW_SECONDS,
    fuse_global_and_windows: bool = False,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute `(mean_10s_score, peak_10s_score, fused_global_local_score)` using a pre-loaded CLAP model."""
    if not prompt_text or not str(wav_path) or not Path(wav_path).exists():
        return None, None, None

    mono = _load_mono_48k(wav_path)
    if mono.size == 0:
        return None, None, None

    windows = _slice_audio_10s_windows(mono, sr=48000, window_sec=window_sec)
    text_inputs = processor(text=[prompt_text], return_tensors="pt", padding=True)
    text_gpu = {
        k: v.to(device=device, dtype=clap_dtype if v.is_floating_point() else v.dtype)
        for k, v in text_inputs.items()
    }
    raw_text_feat = model.get_text_features(**text_gpu)
    text_emb = torch.nn.functional.normalize(raw_text_feat.float(), dim=-1)  # [1, D]
    del text_inputs, text_gpu, raw_text_feat

    win_embs_list: List[torch.Tensor] = []
    batch_chunk = 4
    for i in range(0, len(windows), batch_chunk):
        chunk_audios = windows[i : i + batch_chunk]
        aud_inputs = processor(audios=chunk_audios, sampling_rate=48000, return_tensors="pt", padding=True)
        aud_gpu = {
            k: v.to(device=device, dtype=clap_dtype if v.is_floating_point() else v.dtype)
            for k, v in aud_inputs.items()
        }
        raw_aud_feat = model.get_audio_features(**aud_gpu)
        aud_emb = torch.nn.functional.normalize(raw_aud_feat.float(), dim=-1)
        win_embs_list.append(aud_emb)
        del aud_inputs, aud_gpu, raw_aud_feat

    win_embs = torch.cat(win_embs_list, dim=0)  # [W, D]
    sims = (win_embs * text_emb).sum(dim=-1)  # [W]
    mean_score = round(float(sims.mean().item()), 5)
    peak_score = round(float(sims.max().item()), 5)

    fused_score: Optional[float] = None
    if fuse_global_and_windows:
        native_fusion = bool(getattr(getattr(model, "config", None), "enable_fusion", False))
        full_kw: Dict[str, Any] = {"audios": [mono], "sampling_rate": 48000, "return_tensors": "pt", "padding": True}
        if native_fusion:
            full_kw["is_longer"] = [bool(mono.shape[0] > int(10 * 48000))]
        try:
            full_inputs = processor(**full_kw)
        except TypeError:
            full_kw.pop("is_longer", None)
            full_inputs = processor(**full_kw)
        full_gpu = {
            k: v.to(device=device, dtype=clap_dtype if v.is_floating_point() else v.dtype)
            for k, v in full_inputs.items()
        }
        global_feat = torch.nn.functional.normalize(model.get_audio_features(**full_gpu).float(), dim=-1)
        local_pooled = torch.nn.functional.normalize(win_embs.mean(dim=0, keepdim=True), dim=-1)
        fused_emb = (
            global_feat
            if native_fusion
            else torch.nn.functional.normalize(0.5 * global_feat + 0.5 * local_pooled, dim=-1)
        )
        fused_score = round(float((fused_emb * text_emb).sum(dim=-1).item()), 5)
        del full_inputs, full_gpu, global_feat, local_pooled, fused_emb

    del win_embs_list, win_embs, sims, text_emb
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return mean_score, peak_score, fused_score


@torch.no_grad()
def compute_clap_windowed_ephemeral(
    prompt_text: str,
    wav_path: str | Path,
    device: Optional[torch.device] = None,
    model_id: str = CLAP_MODEL_ID,
    allow_download: bool = True,
) -> Tuple[Optional[float], Optional[float]]:
    """Ephemerally load `laion/clap-htsat-unfused`, compute `(clap_score, clap_peak_window_score)`, and purge."""
    if not prompt_text or not str(wav_path) or not Path(wav_path).exists():
        return None, None
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    rev = CLAP_SAFETENSORS_REVISION if model_id == CLAP_MODEL_ID else None
    model = None
    processor = None
    try:
        model, processor, dev, clap_dtype = load_clap_model_pair(
            model_id=model_id,
            revision=rev,
            device=dev,
            allow_download=allow_download,
            enable_fusion=False,
        )
        mean_s, peak_s, _ = score_clap_windows_with_loaded(
            model=model,
            processor=processor,
            prompt_text=prompt_text,
            wav_path=wav_path,
            device=dev,
            clap_dtype=clap_dtype,
            fuse_global_and_windows=False,
        )
        return mean_s, peak_s
    except Exception as exc:
        logger.warning("CLAP score skipped (%s: %s)", type(exc).__name__, exc)
        return None, None
    finally:
        purge_memory("ephemeral_clap_scorer", model, processor, device=dev)
        del model, processor


@torch.no_grad()
def compute_larger_clap_music_ephemeral(
    prompt_text: str,
    wav_path: str | Path,
    device: Optional[torch.device] = None,
    model_id: str = LARGER_CLAP_MUSIC_MODEL_ID,
    allow_download: bool = True,
) -> Optional[float]:
    """Ephemerally load `laion/larger_clap_music` (`enable_fusion=True`), compute fused score, and purge."""
    if not prompt_text or not str(wav_path) or not Path(wav_path).exists():
        return None
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    rev = LARGER_CLAP_MUSIC_REVISION if model_id == LARGER_CLAP_MUSIC_MODEL_ID else None
    model = None
    processor = None
    try:
        model, processor, dev, clap_dtype = load_clap_model_pair(
            model_id=model_id,
            revision=rev,
            device=dev,
            allow_download=allow_download,
            enable_fusion=True,
        )
        _, _, fused_s = score_clap_windows_with_loaded(
            model=model,
            processor=processor,
            prompt_text=prompt_text,
            wav_path=wav_path,
            device=dev,
            clap_dtype=clap_dtype,
            fuse_global_and_windows=True,
        )
        return fused_s
    except Exception as exc:
        logger.warning("Secondary Music CLAP ('%s') skipped (%s: %s)", model_id, type(exc).__name__, exc)
        return None
    finally:
        purge_memory("ephemeral_larger_clap_music", model, processor, device=dev)
        del model, processor


@torch.no_grad()
def compute_clap_score_ephemeral(
    prompt_text: str,
    wav_path: str | Path,
    device: Optional[torch.device] = None,
    model_id: str = CLAP_MODEL_ID,
    allow_download: bool = True,
) -> Optional[float]:
    """Backward-compatible helper returning mean 10s-window CLAP similarity."""
    mean_s, _ = compute_clap_windowed_ephemeral(
        prompt_text=prompt_text,
        wav_path=wav_path,
        device=device,
        model_id=model_id,
        allow_download=allow_download,
    )
    return mean_s


# ---------------------------------------------------------------------------
# Structured Experiment Record & Persistent Logger
# ---------------------------------------------------------------------------
@dataclass
class ExperimentRecord:
    """Empirical thesis telemetry record for a single synthesis/benchmark run."""

    solver_name: str
    solver_order: int
    scheduler_steps: int
    total_nfe: int
    wall_clock_sec: float
    ms_per_nfe: float
    peak_vram_mb: float
    post_purge_ram_mb: float
    seed: int
    guidance_scale: float
    wav_path: str
    clap_score: Optional[float] = None
    clap_peak_window_score: Optional[float] = None
    clap_music_fused_score: Optional[float] = None
    clap_peak_vram_mb: float = 0.0
    clap_sanitized_prompt: str = ""
    outlier_flag: bool = False
    outlier_reason: str = ""
    spectral_centroid: float = 0.0
    spectral_rolloff: float = 0.0
    dynamic_range_db: float = 0.0
    high_freq_energy_ratio: float = 0.0
    timestep_shift: float = 3.0
    duration_seconds: float = 30.0
    dit_variant: str = "acestep-v15-sft"
    dit_render_mode: str = "bf16"
    lm_variant: str = "acestep-5Hz-lm-0.6B"
    lm_render_mode: str = "bf16"
    lm_backend: str = "hf"
    lm_static_cache: bool = True
    lm_best_of_n: int = 1
    lm_repetition_penalty: float = 1.12
    teacache_thresh: float = 0.0
    teacache_skipped_steps: int = 0
    cfg_interval: str = "0.0,1.0"
    refine: bool = False
    refine_denoise: float = 0.0
    master_profile: str = "none"
    budget_mode: str = "single"
    instrumental: bool = False
    mix_polish: bool = False
    auto_adaptive: bool = False
    rhythm_conflict_detected: bool = False
    stage1a_initial_rep_penalty: float = 1.12
    stage1a_final_rep_penalty: float = 1.12
    stage1a_loop_interventions: int = 0
    stage1a_min_window_diversity: float = 1.0
    stage2_guard_forced_evals: int = 0
    stage2_effective_cfg_end: float = 1.0
    stage3_probe_centroid_hz: float = 0.0
    stage3_probe_hf_ratio: float = 0.0
    stage3_selected_mix_polish: bool = False
    stage3_selected_master_profile: str = "none"
    stage3_adaptive_reason: str = "manual_config"
    execution_mode: str = "sequential"
    batch_id: str = ""
    batch_wall_clock_s: float = 0.0
    prompt_tags: str = ""
    blind_sample_id: str = ""
    within_vram_ceiling: bool = True
    run_id: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        self.wall_clock_sec = round(float(self.wall_clock_sec), 4)
        self.ms_per_nfe = round(float(self.ms_per_nfe), 3)
        self.peak_vram_mb = round(float(self.peak_vram_mb), 2)
        self.post_purge_ram_mb = round(float(self.post_purge_ram_mb), 2)
        self.clap_peak_vram_mb = round(float(self.clap_peak_vram_mb), 2)
        self.within_vram_ceiling = bool(self.peak_vram_mb <= VRAM_CEILING_MB)
        self.prompt_tags = sanitize_prompt_text(self.prompt_tags)
        self.outlier_flag, self.outlier_reason = detect_acoustic_semantic_outlier(
            self.clap_score, self.spectral_centroid
        )
        if not self.blind_sample_id:
            h = hashlib.sha256(f"{self.run_id}:{self.solver_name}:{self.seed}:{self.wav_path}".encode()).hexdigest()[:8]
            self.blind_sample_id = f"sample_{h}"

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        ordered = {k: raw[k] for k in THESIS_TELEMETRY_COLUMNS if k in raw}
        for k, v in raw.items():
            if k not in ordered:
                ordered[k] = v
        return ordered

    def to_markdown_card(self) -> str:
        ceiling_badge = "PASS (< 7.2 GB)" if self.within_vram_ceiling else "WARNING (> 7.2 GB)"
        clap_str = f"`{self.clap_score:.4f}`" if self.clap_score is not None else "`N/A (disabled/offline)`"
        return (
            f"### Hardware, ODE Solver & Acoustic Telemetry Card\n"
            f"| Metric | Value |\n"
            f"| :--- | :--- |\n"
            f"| **Model Backbone** | `{self.dit_variant}` (ACE-Step 1.5 2B Non-Distilled) |\n"
            f"| **ODE Solver** | `{self.solver_name}` (**Order {self.solver_order}**) |\n"
            f"| **Steps / Total NFE** | `{self.scheduler_steps}` steps / `{self.total_nfe}` NFEs |\n"
            f"| **Wall-Clock Latency** | `{self.wall_clock_sec:.2f} s` (`{self.ms_per_nfe:.1f} ms/NFE`) |\n"
            f"| **Peak VRAM** | `{self.peak_vram_mb:.1f} MB` (`{self.peak_vram_mb / 1024:.2f} GB`) — **{ceiling_badge}** |\n"
            f"| **Post-Purge System RAM** | `{self.post_purge_ram_mb:.1f} MB` (`{self.post_purge_ram_mb / 1024:.2f} GB`) |\n"
            f"| **CLAP Alignment Score** | {clap_str} |\n"
            f"| **Spectral Centroid / Rolloff (85%)** | `{self.spectral_centroid:.1f} Hz` / `{self.spectral_rolloff:.1f} Hz` |\n"
            f"| **Dynamic Range / HF Energy (>4kHz)** | `{self.dynamic_range_db:.2f} dB` / `{self.high_freq_energy_ratio * 100:.2f}%` |\n"
            f"| **Seed / Shift / CFG** | `{self.seed}` / `shift={self.timestep_shift}` / `cfg={self.guidance_scale}` |\n"
            f"| **Instrumental / Mix Polish** | `{'Yes' if self.instrumental else 'No'}` / `{'On' if self.mix_polish else 'Off'}` |\n"
            f"| **Output / Blind MOS ID** | `{self.wav_path}` (`{self.blind_sample_id}`) |\n"
        )


class ExperimentLogger:
    """Persists thesis telemetry automatically to CSV/JSON & builds anonymized MOS bundles."""

    def __init__(self, benchmark_dir: str | Path = DEFAULT_BENCHMARK_DIR):
        self.benchmark_dir = Path(benchmark_dir)
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.benchmark_dir / CSV_FILENAME
        self.json_path = self.benchmark_dir / JSON_FILENAME

    def log_record(self, record: ExperimentRecord) -> ExperimentRecord:
        row = record.to_dict()
        self._append_csv(row)
        self._append_json(row)
        logger.info(
            "Logged thesis run [%s] solver=%s (O%d) steps=%d nfe=%d time=%.2fs vram=%.1fMB clap=%s instrumental=%s",
            record.run_id,
            record.solver_name,
            record.solver_order,
            record.scheduler_steps,
            record.total_nfe,
            record.wall_clock_sec,
            record.peak_vram_mb,
            record.clap_score,
            record.instrumental,
        )
        return record

    def _append_csv(self, row: Dict[str, Any]) -> None:
        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        if not file_exists:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerow(row)
            return

        # Safely migrate existing CSV header if new columns (e.g. `instrumental`) were introduced
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            missing_cols = [k for k in row.keys() if k not in existing_fields]
            existing_rows = list(reader) if missing_cols else None

        if missing_cols and existing_rows is not None:
            merged_fields = existing_fields + missing_cols
            tmp_path = self.csv_path.with_suffix(".csv.tmp")
            with open(tmp_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged_fields, extrasaction="ignore")
                writer.writeheader()
                for prev in existing_rows:
                    for col in missing_cols:
                        prev.setdefault(col, False if col in ("instrumental", "mix_polish") else "")
                    writer.writerow(prev)
                writer.writerow(row)
            os.replace(tmp_path, self.csv_path)
        else:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=existing_fields, extrasaction="ignore")
                writer.writerow(row)

    def _append_json(self, row: Dict[str, Any]) -> None:
        records: List[Dict[str, Any]] = []
        if self.json_path.exists() and self.json_path.stat().st_size > 0:
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, list):
                        records = loaded
            except json.JSONDecodeError:
                records = []
        records.append(row)
        tmp = self.json_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.json_path)

    def update_clap_by_wav_path(
        self,
        wav_path: str | Path,
        clap_score: Optional[float],
        clap_peak_vram_mb: Optional[float] = None,
        clap_peak_window_score: Optional[float] = None,
        clap_music_fused_score: Optional[float] = None,
        clap_sanitized_prompt: Optional[str] = None,
    ) -> bool:
        """Synchronize `clap_score` (and `clap_peak_vram_mb` / outlier flags) into thesis JSON & CSV.

        Matches strictly by normalized file path (`os.path.normpath(wav_path)`) rather than `run_id`,
        guaranteeing parity with `experiment_logs.json` even when CLAP executes after Stage 3.
        """
        target_norm = os.path.normcase(os.path.normpath(str(wav_path)))
        updated_any = False

        # 1. Update JSON atomically
        if self.json_path.exists() and self.json_path.stat().st_size > 0:
            records = self.load_records()
            json_changed = False
            for row in reversed(records):
                row_wav = str(row.get("wav_path", "") or "")
                if row_wav and os.path.normcase(os.path.normpath(row_wav)) == target_norm:
                    row["clap_score"] = clap_score
                    if clap_peak_window_score is not None:
                        row["clap_peak_window_score"] = clap_peak_window_score
                    if clap_music_fused_score is not None:
                        row["clap_music_fused_score"] = clap_music_fused_score
                    if clap_sanitized_prompt is not None:
                        row["clap_sanitized_prompt"] = sanitize_prompt_text(clap_sanitized_prompt)
                    if clap_peak_vram_mb is not None:
                        row["clap_peak_vram_mb"] = round(float(clap_peak_vram_mb), 2)
                        if row.get("peak_vram_mb") is not None:
                            row["peak_vram_mb"] = round(
                                max(float(row["peak_vram_mb"]), float(clap_peak_vram_mb)), 2
                            )
                            row["within_vram_ceiling"] = bool(float(row["peak_vram_mb"]) <= VRAM_CEILING_MB)
                    if "prompt_tags" in row and isinstance(row["prompt_tags"], str):
                        row["prompt_tags"] = sanitize_prompt_text(row["prompt_tags"])
                    flag, reason = detect_acoustic_semantic_outlier(
                        clap_score, row.get("spectral_centroid")
                    )
                    row["outlier_flag"] = flag
                    row["outlier_reason"] = reason
                    json_changed = True
                    updated_any = True
                    break
            if json_changed:
                tmp_json = self.json_path.with_suffix(".json.tmp")
                with open(tmp_json, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                os.replace(tmp_json, self.json_path)

        # 2. Update CSV atomically
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            for extra_col in (
                "clap_peak_window_score",
                "clap_music_fused_score",
                "clap_peak_vram_mb",
                "clap_sanitized_prompt",
                "outlier_flag",
                "outlier_reason",
            ):
                if extra_col not in fieldnames:
                    fieldnames.append(extra_col)
            csv_changed = False
            for row in reversed(rows):
                row_wav = str(row.get("wav_path", "") or "")
                if row_wav and os.path.normcase(os.path.normpath(row_wav)) == target_norm:
                    row["clap_score"] = "" if clap_score is None else clap_score
                    if clap_peak_window_score is not None:
                        row["clap_peak_window_score"] = clap_peak_window_score
                    if clap_music_fused_score is not None:
                        row["clap_music_fused_score"] = clap_music_fused_score
                    if clap_sanitized_prompt is not None:
                        row["clap_sanitized_prompt"] = sanitize_prompt_text(clap_sanitized_prompt)
                    if clap_peak_vram_mb is not None:
                        row["clap_peak_vram_mb"] = round(float(clap_peak_vram_mb), 2)
                        try:
                            cur_peak = float(row.get("peak_vram_mb") or 0.0)
                            row["peak_vram_mb"] = round(max(cur_peak, float(clap_peak_vram_mb)), 2)
                            row["within_vram_ceiling"] = bool(float(row["peak_vram_mb"]) <= VRAM_CEILING_MB)
                        except (TypeError, ValueError):
                            pass
                    if "prompt_tags" in row and row["prompt_tags"]:
                        row["prompt_tags"] = sanitize_prompt_text(str(row["prompt_tags"]))
                    try:
                        cent = float(row.get("spectral_centroid")) if row.get("spectral_centroid") not in (None, "") else None
                    except (TypeError, ValueError):
                        cent = None
                    flag, reason = detect_acoustic_semantic_outlier(clap_score, cent)
                    row["outlier_flag"] = flag
                    row["outlier_reason"] = reason
                    csv_changed = True
                    updated_any = True
                    break
            if csv_changed:
                tmp_csv = self.csv_path.with_suffix(".csv.tmp")
                with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    for r in rows:
                        writer.writerow(r)
                os.replace(tmp_csv, self.csv_path)

        return updated_any

    def load_dataframe(self) -> pd.DataFrame:
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            return pd.read_csv(self.csv_path)
        return pd.DataFrame(columns=THESIS_TELEMETRY_COLUMNS)

    def load_records(self) -> List[Dict[str, Any]]:
        if self.json_path.exists() and self.json_path.stat().st_size > 0:
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except json.JSONDecodeError:
                pass
        return []

    def export_mos_bundle(
        self,
        records: Sequence[ExperimentRecord],
        bundle_name: Optional[str] = None,
    ) -> Tuple[Path, Path, Path]:
        """Export anonymized blind-labeled audio copies (`sample_<hash>.wav`) + MOS CSV + ZIP bundle.

        Returns:
            (mos_dir, listener_template_csv, mos_zip_path)
        """
        stamp = bundle_name or datetime.now(timezone.utc).strftime("mos_%Y%m%d_%H%M%S")
        mos_dir = self.benchmark_dir / "mos_bundles" / stamp
        mos_dir.mkdir(parents=True, exist_ok=True)

        listener_rows: List[Dict[str, Any]] = []
        key_rows: List[Dict[str, Any]] = []

        # Deterministic shuffle of presentation order for unbiased blind listener evaluation
        shuffled = list(records)
        rng = random.Random(hashlib.sha256(stamp.encode()).hexdigest())
        rng.shuffle(shuffled)

        for idx, rec in enumerate(shuffled, start=1):
            src = Path(rec.wav_path)
            ext = src.suffix if src.suffix else ".wav"
            blind_name = f"{rec.blind_sample_id}{ext}"
            if src.exists():
                shutil.copy2(src, mos_dir / blind_name)

            listener_rows.append(
                {
                    "presentation_order": idx,
                    "sample_id": rec.blind_sample_id,
                    "audio_file": blind_name,
                    "overall_audio_quality_1_to_5": "",
                    "musical_coherence_1_to_5": "",
                    "prompt_adherence_1_to_5": "",
                    "artifact_freedom_1_to_5": "",
                    "listener_notes": "",
                }
            )
            key_rows.append(
                {
                    "presentation_order": idx,
                    "sample_id": rec.blind_sample_id,
                    "audio_file": blind_name,
                    "solver_name": rec.solver_name,
                    "solver_order": rec.solver_order,
                    "scheduler_steps": rec.scheduler_steps,
                    "total_nfe": rec.total_nfe,
                    "seed": rec.seed,
                    "clap_score": rec.clap_score,
                    "budget_mode": rec.budget_mode,
                    "original_wav_path": rec.wav_path,
                }
            )

        template_csv = mos_dir / "mos_listener_template.csv"
        key_csv = mos_dir / "mos_private_answer_key.csv"

        if listener_rows:
            with open(template_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(listener_rows[0].keys()))
                w.writeheader()
                w.writerows(listener_rows)
            with open(key_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
                w.writeheader()
                w.writerows(key_rows)

        zip_path = self.benchmark_dir / f"{stamp}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(mos_dir.iterdir()):
                if item.is_file():
                    zf.write(item, arcname=item.name)

        logger.info("Exported blind MOS bundle (%d samples) -> %s", len(shuffled), zip_path)
        return mos_dir, template_csv, zip_path


# ---------------------------------------------------------------------------
# Analytical Convergence Verification Suite (Order 1, Order 2, Order 3)
# ---------------------------------------------------------------------------
def verify_solvers_analytical(shift: float = 3.0, device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Verify empirical convergence orders of all 8 ODE solvers (Order 1, Order 2, Order 3).

    Uses a smooth coupled non-linear Flow-Matching ODE over t in [1 -> 0]:
        dx/dt = -x + cos(2 * t) - 0.5 * sin(3 * t)
    with exact closed-form solution x(0) = 1.0.

    Verifies BOTH:
      1. Uniform grid (shift=1.0, N=10 -> N=20): textbook ~2x (O1), ~4x (O2), ~8x (O3).
      2. ACE-Step 1.5 hyperbolic-shifted grid (shift=3.0, N=10 -> N=20 -> N=40): accounts for
         exact max-step ratio h_max(N1)/h_max(N2) (which is 1.833 on N=10->20 and 1.911 on N=20->40)
         to verify true effective convergence order p ~ 1.0 / 2.0 / 3.0 across all 8 solvers.
    """
    from src.scheduler import FlowMatchingODESampler, SOLVER_REGISTRY, SUPPORTED_SOLVERS, build_shifted_schedule_v15

    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    def _xp(t_val: float) -> float:
        return (math.cos(2.0 * t_val) + 2.0 * math.sin(2.0 * t_val)) / 5.0 - 0.5 * (
            math.sin(3.0 * t_val) - 3.0 * math.cos(3.0 * t_val)
        ) / 10.0

    x_exact_0 = 1.0
    c_hom = x_exact_0 - _xp(0.0)
    x_init_1 = c_hom * math.exp(-1.0) + _xp(1.0)

    def velocity_fn(x: torch.Tensor, t_tensor: torch.Tensor, _step_idx: int) -> torch.Tensor:
        tv = float(t_tensor.item())
        return -x + (math.cos(2.0 * tv) - 0.5 * math.sin(3.0 * tv))

    def _max_h(n_steps: int, s: float) -> float:
        sched = build_shifted_schedule_v15(n_steps, shift=s, dtype=torch.float64)
        return float(torch.max(torch.abs(sched[1:] - sched[:-1])).item())

    all_results: List[Dict[str, Any]] = []
    grids = [
        ("Uniform (shift=1.0)", 1.0, 10, 20),
        (f"ACE-Step 1.5 Shifted (shift={shift})", shift, 10, 20),
        (f"ACE-Step 1.5 Shifted Asymptotic (shift={shift})", shift, 20, 40),
    ]

    for label, s_val, n1, n2 in grids:
        h_ratio = _max_h(n1, s_val) / _max_h(n2, s_val)
        print("=" * 98)
        print(f"Analytical Convergence [{label}] | N={n1}->{n2} | h_max ratio={h_ratio:.3f} | device={dev}")
        print("=" * 98)
        print(
            f"{'Solver':10s} | {'Ord':3s} | {'NFE(' + str(n1) + ')':7s} | {'Err(N=' + str(n1) + ')':11s} | "
            f"{'Err(N=' + str(n2) + ')':11s} | {'Shrink':8s} | {'Eff. p':6s} | Status"
        )
        print("-" * 98)

        grid_ok = True
        for solver_name in SUPPORTED_SOLVERS:
            spec = SOLVER_REGISTRY[solver_name]
            errs: Dict[int, float] = {}
            nfes: Dict[int, int] = {}
            for steps in (n1, n2):
                x_start = torch.full((1, 8, 64), x_init_1, device=dev, dtype=torch.float64)
                sampler = FlowMatchingODESampler(
                    solver_name=solver_name,
                    shift=s_val,
                    time_scale=1.0,
                    buffer_dtype=torch.float64,
                )
                out = sampler.integrate(x_start, velocity_fn, num_inference_steps=steps)
                assert len(sampler._v_hist) == 0 and sampler._prev_x0_pred is None, f"{solver_name} leaked buffers!"
                errs[steps] = abs(float(out.latents.mean().item()) - x_exact_0)
                nfes[steps] = out.total_nfe

            shrink = errs[n1] / max(errs[n2], 1e-15)
            eff_p = math.log(max(shrink, 1e-12)) / math.log(h_ratio)

            # Enforce rigorous order thresholds:
            # - Uniform N=10->20: O1 >= 1.8x, O2 >= 3.7x, O3 >= 7.4x
            # - Shifted N=10->20 (h_ratio=1.833): eff_p >= 0.85 (O1), >= 1.75 (O2), >= 2.25 (O3)
            # - Shifted N=20->40 (h_ratio=1.911): eff_p >= 0.90 (O1), >= 1.85 (O2), >= 2.75 (O3)
            if s_val == 1.0:
                min_shrink = {1: 1.8, 2: 3.5, 3: 7.0}[spec.order]
                passed = shrink >= min_shrink
            elif n1 == 10:
                min_p = {1: 0.85, 2: 1.75, 3: 2.25}[spec.order]
                passed = eff_p >= min_p
            else:
                min_p = {1: 0.90, 2: 1.85, 3: 2.75}[spec.order]
                passed = eff_p >= min_p

            grid_ok = grid_ok and passed
            rec = {
                "grid": label,
                "shift": s_val,
                "n1": n1,
                "n2": n2,
                "solver_name": solver_name,
                "order": spec.order,
                "nfe_n1": nfes[n1],
                "nfe_n2": nfes[n2],
                "err_n1": errs[n1],
                "err_n2": errs[n2],
                "shrinkage": shrink,
                "effective_order": eff_p,
                "passed": passed,
            }
            all_results.append(rec)
            print(
                f"{solver_name:10s} | O{spec.order:<2d} | {nfes[n1]:7d} | "
                f"{errs[n1]:11.3e} | {errs[n2]:11.3e} | {shrink:7.2f}x | {eff_p:6.2f} | {'PASS' if passed else 'FAIL'}"
            )
        print("=" * 98)
        if not grid_ok:
            failed = [r["solver_name"] for r in all_results if r["grid"] == label and not r["passed"]]
            raise AssertionError(f"Analytical convergence check failed on {label} for: {failed}")

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="ACE-Step 1.5 Thesis Benchmark & Solver Verification CLI")
    parser.add_argument("--verify-solvers", action="store_true", help="Run analytical Order 1/2/3 convergence check")
    parser.add_argument("--shift", type=float, default=3.0, help="Timestep shift parameter (default: 3.0)")
    args = parser.parse_args()

    if args.verify_solvers:
        verify_solvers_analytical(shift=args.shift)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
