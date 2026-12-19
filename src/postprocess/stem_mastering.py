"""Stage 3: Ephemeral 6-Stem Separation (`htdemucs_6s`) & Dual-Profile Studio Mastering.

Pipeline:
  1. Load Meta's `htdemucs_6s` onto CUDA in `eval()` / `torch.no_grad()` mode, resample
     48 kHz -> 44.1 kHz, separate into 6 stems (`vocals`, `drums`, `bass`, `guitar`,
     `piano`, `other`) via chunked `segment=7.8` overlap-add (`Peak VRAM < 3,500 MB`),
     and immediately purge CUDA VRAM (`< 20 MB` residual) BEFORE DSP mastering.
  2. Resample all 6 stems back to 48 kHz `torch.float32` on CPU and apply the chosen
     stem-aware mastering profile:
       - `rock_warmth`: Warm low-mid punch, controlled musical tube saturation on guitar,
                        cohesive drum/guitar glue, vocal presence, -0.8 dBFS soft ceiling.
       - `clean_air`:   Transparent high-end air shelf, mid-side stereo clarity on harmonic
                        stems, crisp vocal separation, generous -1.0 dBFS dynamic headroom.
       - `none`:        Pass-through sum without DSP coloration (for raw ablation baselines).
  3. Export final 48 kHz 24-bit mastered WAV plus optional individual stems + `.zip` archive
     when `--save-stems` is enabled.
"""

from __future__ import annotations

import logging
import math
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as TAF

from src.dsp_polish import (
    BUTTERWORTH_Q,
    _soft_clip_limiter,
    _soft_knee_stereo_compressor,
)
from src.memory_manager import StageVRAMRecord, reset_stage_peak_vram, strict_stage_purge

logger = logging.getLogger("acestep.postprocess.stem_mastering")

STEM_NAMES: Tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")
MASTER_PROFILES: Tuple[str, ...] = ("rock_warmth", "clean_air", "none")
DEMUCS_MODEL_NAME: str = "htdemucs_6s"
TARGET_SR: int = 48000


@dataclass
class StemMasteringResult:
    """Output of Stage 3 6-stem separation & dual-profile mastering."""

    mastered_wav_path: str
    master_profile: str
    used_htdemucs: bool
    stem_paths: Dict[str, str] = field(default_factory=dict)
    stems_zip_path: Optional[str] = None
    elapsed_sec: float = 0.0
    vram: Optional[StageVRAMRecord] = None


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _subtle_tube_saturation(wav: torch.Tensor, drive: float = 1.15, mix: float = 0.35) -> torch.Tensor:
    """Controlled musical soft-saturation for warm harmonic guitar/bus density."""
    if drive <= 1.0 or mix <= 0.0:
        return wav
    norm = math.tanh(drive)
    sat = torch.tanh(wav * drive) / max(norm, 1e-6)
    return (1.0 - mix) * wav + mix * sat


def _mid_side_width(wav: torch.Tensor, side_gain: float = 1.15) -> torch.Tensor:
    """Adjust stereo width via Mid/Side matrix without affecting mono-compatible center."""
    if wav.shape[0] != 2 or abs(side_gain - 1.0) < 1e-4:
        return wav
    mid = 0.5 * (wav[0] + wav[1])
    side = 0.5 * (wav[0] - wav[1]) * float(side_gain)
    return torch.stack([mid + side, mid - side], dim=0)


def _load_stereo_f32(audio_path: str | Path) -> Tuple[torch.Tensor, int]:
    path_str = str(audio_path)
    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())
        del data
    except Exception:
        wav, sr = torchaudio.load(path_str)
        wav = wav.float()
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2, :].contiguous()
    return wav.contiguous(), int(sr)


def _shape_stems_rock_warmth(stems: Dict[str, torch.Tensor], sr: int) -> torch.Tensor:
    """Stem-aware `rock_warmth` mastering chain (48 kHz stereo float32)."""
    shaped: Dict[str, torch.Tensor] = {}

    if "guitar" in stems:
        g = TAF.highpass_biquad(stems["guitar"], sr, cutoff_freq=55.0, Q=BUTTERWORTH_Q)
        g = TAF.equalizer_biquad(g, sr, center_freq=210.0, gain=2.0, Q=1.1)
        g = TAF.equalizer_biquad(g, sr, center_freq=2200.0, gain=1.2, Q=1.4)
        g = TAF.treble_biquad(g, sr, gain=-2.2, central_freq=6800.0, Q=0.7)
        g = TAF.lowpass_biquad(g, sr, cutoff_freq=12500.0, Q=BUTTERWORTH_Q)
        g = _subtle_tube_saturation(g, drive=1.15, mix=0.35)
        shaped["guitar"] = g

    if "drums" in stems:
        d = TAF.highpass_biquad(stems["drums"], sr, cutoff_freq=32.0, Q=BUTTERWORTH_Q)
        d = TAF.equalizer_biquad(d, sr, center_freq=95.0, gain=1.2, Q=1.0)
        d = TAF.treble_biquad(d, sr, gain=-1.2, central_freq=8500.0, Q=0.7)
        d = _soft_knee_stereo_compressor(d, sr, threshold_db=-4.0, ratio=2.0, attack_ms=10.0, release_ms=75.0)
        shaped["drums"] = d

    if "bass" in stems:
        b = TAF.highpass_biquad(stems["bass"], sr, cutoff_freq=32.0, Q=BUTTERWORTH_Q)
        b = TAF.equalizer_biquad(b, sr, center_freq=110.0, gain=1.0, Q=1.0)
        b = _subtle_tube_saturation(b, drive=1.08, mix=0.25)
        shaped["bass"] = b

    if "vocals" in stems:
        v = TAF.highpass_biquad(stems["vocals"], sr, cutoff_freq=80.0, Q=BUTTERWORTH_Q)
        v = TAF.equalizer_biquad(v, sr, center_freq=3200.0, gain=1.8, Q=1.2)
        v = TAF.equalizer_biquad(v, sr, center_freq=7500.0, gain=-1.2, Q=1.8)
        v = v * _db_to_lin(0.7)
        shaped["vocals"] = v

    for key in ("piano", "other"):
        if key in stems:
            x = TAF.highpass_biquad(stems[key], sr, cutoff_freq=60.0, Q=BUTTERWORTH_Q)
            x = TAF.treble_biquad(x, sr, gain=-1.0, central_freq=8000.0, Q=0.7)
            shaped[key] = x

    mix = sum(shaped.values())
    assert isinstance(mix, torch.Tensor)
    mix = TAF.highpass_biquad(mix, sr, cutoff_freq=30.0, Q=BUTTERWORTH_Q)
    mix = _soft_knee_stereo_compressor(mix, sr, threshold_db=-3.0, ratio=2.2, attack_ms=12.0, release_ms=90.0)
    mix = _soft_clip_limiter(mix, ceiling_db=-0.8)
    return mix.contiguous()


def _shape_stems_clean_air(stems: Dict[str, torch.Tensor], sr: int) -> torch.Tensor:
    """Stem-aware `clean_air` mastering chain (48 kHz stereo float32)."""
    shaped: Dict[str, torch.Tensor] = {}

    if "vocals" in stems:
        v = TAF.highpass_biquad(stems["vocals"], sr, cutoff_freq=80.0, Q=BUTTERWORTH_Q)
        v = TAF.equalizer_biquad(v, sr, center_freq=3800.0, gain=1.5, Q=1.2)
        v = TAF.treble_biquad(v, sr, gain=1.8, central_freq=10500.0, Q=0.7)
        v = v * _db_to_lin(0.5)
        shaped["vocals"] = v

    for key in ("guitar", "piano", "other"):
        if key in stems:
            x = TAF.highpass_biquad(stems[key], sr, cutoff_freq=50.0, Q=BUTTERWORTH_Q)
            x = TAF.treble_biquad(x, sr, gain=1.4, central_freq=11000.0, Q=0.7)
            x = _mid_side_width(x, side_gain=1.16)
            shaped[key] = x

    if "drums" in stems:
        d = TAF.highpass_biquad(stems["drums"], sr, cutoff_freq=30.0, Q=BUTTERWORTH_Q)
        d = TAF.treble_biquad(d, sr, gain=0.8, central_freq=12000.0, Q=0.7)
        shaped["drums"] = d

    if "bass" in stems:
        b = TAF.highpass_biquad(stems["bass"], sr, cutoff_freq=30.0, Q=BUTTERWORTH_Q)
        shaped["bass"] = b

    mix = sum(shaped.values())
    assert isinstance(mix, torch.Tensor)
    mix = TAF.highpass_biquad(mix, sr, cutoff_freq=28.0, Q=BUTTERWORTH_Q)
    mix = _soft_knee_stereo_compressor(mix, sr, threshold_db=-4.5, ratio=1.6, attack_ms=18.0, release_ms=120.0)
    mix = _soft_clip_limiter(mix, ceiling_db=-1.0)
    return mix.contiguous()


def _apply_bus_only_master(wav: torch.Tensor, sr: int, profile: str) -> torch.Tensor:
    """Fallback stereo-bus DSP mastering when `skip_stems=True`."""
    if profile == "rock_warmth":
        x = TAF.highpass_biquad(wav, sr, cutoff_freq=32.0, Q=BUTTERWORTH_Q)
        x = TAF.equalizer_biquad(x, sr, center_freq=210.0, gain=1.8, Q=1.1)
        x = TAF.equalizer_biquad(x, sr, center_freq=2200.0, gain=1.2, Q=1.4)
        x = TAF.treble_biquad(x, sr, gain=-2.0, central_freq=6800.0, Q=0.7)
        x = TAF.lowpass_biquad(x, sr, cutoff_freq=12500.0, Q=BUTTERWORTH_Q)
        x = _subtle_tube_saturation(x, drive=1.10, mix=0.25)
        x = _soft_knee_stereo_compressor(x, sr, threshold_db=-3.0, ratio=2.2, attack_ms=12.0, release_ms=90.0)
        return _soft_clip_limiter(x, ceiling_db=-0.8).contiguous()
    if profile == "clean_air":
        x = TAF.highpass_biquad(wav, sr, cutoff_freq=30.0, Q=BUTTERWORTH_Q)
        x = TAF.treble_biquad(x, sr, gain=1.8, central_freq=10500.0, Q=0.7)
        x = _mid_side_width(x, side_gain=1.12)
        x = _soft_knee_stereo_compressor(x, sr, threshold_db=-4.5, ratio=1.6, attack_ms=18.0, release_ms=120.0)
        return _soft_clip_limiter(x, ceiling_db=-1.0).contiguous()
    return torch.clamp(wav, -1.0, 1.0).contiguous()


@torch.no_grad()
def separate_and_master_stage3(
    input_wav_path: str | Path,
    output_dir: str | Path,
    master_profile: str = "rock_warmth",
    save_stems: bool = False,
    skip_stems: bool = False,
    device: Optional[torch.device] = None,
    target_sr: int = TARGET_SR,
    shifts: int = 1,
    overlap: float = 0.25,
    segment: float = 7.8,
) -> StemMasteringResult:
    """Execute Stage 3: `htdemucs_6s` separation -> VRAM purge -> Dual-Profile Studio Mastering."""
    profile = (master_profile or "rock_warmth").strip().lower()
    if profile not in MASTER_PROFILES:
        raise ValueError(f"Unsupported master profile '{master_profile}'. Valid: {MASTER_PROFILES}")

    src_path = Path(input_wav_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Stage 3 input WAV not found: {src_path}")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    t0 = time.perf_counter()
    reset_stage_peak_vram(dev)

    wav_native, native_sr = _load_stereo_f32(src_path)
    wav_48k = TAF.resample(wav_native, native_sr, target_sr) if native_sr != target_sr else wav_native
    orig_samples_48k = int(wav_48k.shape[-1])

    stem_tensors_48k: Dict[str, torch.Tensor] = {}
    used_demucs = False
    vram_rec: Optional[StageVRAMRecord] = None

    if not skip_stems:
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model = None
        sources_cpu: Optional[torch.Tensor] = None
        model_sources: Tuple[str, ...] = STEM_NAMES
        model_sr = 44100

        try:
            logger.info("Stage 3: Loading ephemeral '%s' onto %s (segment=%.1fs)...", DEMUCS_MODEL_NAME, dev, segment)
            model = get_model(DEMUCS_MODEL_NAME)
            model.eval()
            model.requires_grad_(False)
            model.to(dev)
            model_sr = int(getattr(model, "samplerate", 44100))
            model_sources = tuple(str(s) for s in getattr(model, "sources", STEM_NAMES))

            wav_model = TAF.resample(wav_48k, target_sr, model_sr) if target_sr != model_sr else wav_48k
            mix_batch = wav_model.unsqueeze(0).contiguous()
            del wav_model

            separated = apply_model(
                model,
                mix_batch,
                shifts=int(shifts),
                split=True,
                overlap=float(overlap),
                segment=float(segment),
                device=dev,
                progress=False,
            )
            sources_cpu = separated[0].detach().cpu().float().contiguous()
            del separated, mix_batch
            used_demucs = True
        finally:
            if model is not None:
                try:
                    model.to("cpu")
                except Exception:
                    pass
            vram_rec = strict_stage_purge("stage3_htdemucs_6s", model, device=dev)
            del model
            if vram_rec.post_purge_vram_mb > 20.0:
                vram_rec = strict_stage_purge("stage3_htdemucs_6s_verify", device=dev)

        assert sources_cpu is not None
        for idx, s_name in enumerate(model_sources):
            s_wav = sources_cpu[idx]
            if model_sr != target_sr:
                s_wav = TAF.resample(s_wav, model_sr, target_sr)
            if abs(s_wav.shape[-1] - orig_samples_48k) <= 64 and orig_samples_48k > 0:
                if s_wav.shape[-1] > orig_samples_48k:
                    s_wav = s_wav[:, :orig_samples_48k]
                elif s_wav.shape[-1] < orig_samples_48k:
                    s_wav = torch.nn.functional.pad(s_wav, (0, orig_samples_48k - s_wav.shape[-1]))
            stem_tensors_48k[s_name] = s_wav.contiguous()
        del sources_cpu
    else:
        vram_rec = strict_stage_purge("stage3_cpu_master_only", device=dev)

    # Apply stem-aware Dual-Profile Studio Mastering in CPU float32
    if used_demucs and stem_tensors_48k:
        if profile == "rock_warmth":
            mastered = _shape_stems_rock_warmth(stem_tensors_48k, sr=target_sr)
        elif profile == "clean_air":
            mastered = _shape_stems_clean_air(stem_tensors_48k, sr=target_sr)
        else:
            mastered = torch.clamp(sum(stem_tensors_48k.values()), -1.0, 1.0)  # type: ignore[arg-type]
    else:
        mastered = _apply_bus_only_master(wav_48k, sr=target_sr, profile=profile)

    del wav_native, wav_48k

    base_stem = src_path.stem.removesuffix("_raw")
    mastered_path = out_root / f"{base_stem}_master_{profile}.wav"
    sf.write(str(mastered_path), mastered.numpy().T, samplerate=target_sr, format="WAV", subtype="PCM_24")
    del mastered

    saved_stems: Dict[str, str] = {}
    zip_path_str: Optional[str] = None
    if save_stems and stem_tensors_48k:
        stems_dir = out_root / "stems" / base_stem
        stems_dir.mkdir(parents=True, exist_ok=True)
        for s_name in STEM_NAMES:
            if s_name in stem_tensors_48k:
                s_file = stems_dir / f"{s_name}.wav"
                sf.write(
                    str(s_file),
                    torch.clamp(stem_tensors_48k[s_name], -1.0, 1.0).numpy().T,
                    samplerate=target_sr,
                    format="WAV",
                    subtype="PCM_24",
                )
                saved_stems[s_name] = str(s_file)
        z_path = stems_dir / f"{base_stem}_6stems.zip"
        with zipfile.ZipFile(z_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for s_name in STEM_NAMES:
                if s_name in saved_stems:
                    p = Path(saved_stems[s_name])
                    zf.write(p, arcname=f"{base_stem}/{p.name}")
        zip_path_str = str(z_path)

    stem_tensors_48k.clear()
    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Stage 3 Complete [htdemucs=%s | profile=%s | save_stems=%s] in %.2fs -> %s | Peak VRAM: %.1f MB | Residual: %.1f MB",
        used_demucs,
        profile,
        save_stems,
        elapsed,
        mastered_path.name,
        vram_rec.peak_vram_mb if vram_rec else 0.0,
        vram_rec.post_purge_vram_mb if vram_rec else 0.0,
    )
    return StemMasteringResult(
        mastered_wav_path=str(mastered_path),
        master_profile=profile,
        used_htdemucs=used_demucs,
        stem_paths=saved_stems,
        stems_zip_path=zip_path_str,
        elapsed_sec=elapsed,
        vram=vram_rec,
    )


@torch.no_grad()
def separate_and_master_stage3_coalesced(
    batch_specs: list[Dict[str, object]],
    device: Optional[torch.device] = None,
    target_sr: int = TARGET_SR,
    shifts: int = 1,
    overlap: float = 0.25,
    segment: float = 7.8,
) -> Tuple[list[StemMasteringResult], bool, Optional[StageVRAMRecord]]:
    """Load `htdemucs_6s` AT MOST ONCE across an entire batch, separate all tracks, purge VRAM, and master.

    Each item in `batch_specs` expects:
      - `input_wav_path`: str | Path
      - `output_dir`: str | Path
      - `master_profile`: str ('rock_warmth' | 'clean_air' | 'none')
      - `save_stems`: bool
      - `skip_stems`: bool

    Returns:
      `(results_per_item, demucs_was_loaded, shared_vram_record)`
    """
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    reset_stage_peak_vram(dev)

    need_demucs_indices = [
        idx
        for idx, spec in enumerate(batch_specs)
        if (not bool(spec.get("skip_stems", False)))
        and (
            str(spec.get("master_profile", "none")).strip().lower() != "none"
            or bool(spec.get("save_stems", False))
        )
    ]

    per_item_stems: Dict[int, Dict[str, torch.Tensor]] = {}
    per_item_wav48k: Dict[int, torch.Tensor] = {}
    per_item_elapsed: Dict[int, float] = {}
    demucs_loaded = False
    vram_rec: Optional[StageVRAMRecord] = None

    for idx, spec in enumerate(batch_specs):
        t_item = time.perf_counter()
        src_path = Path(str(spec["input_wav_path"]))
        if not src_path.exists():
            raise FileNotFoundError(f"Stage 3 batch input WAV not found: {src_path}")
        wav_native, native_sr = _load_stereo_f32(src_path)
        wav_48k = TAF.resample(wav_native, native_sr, target_sr) if native_sr != target_sr else wav_native
        del wav_native
        per_item_wav48k[idx] = wav_48k
        per_item_elapsed[idx] = time.perf_counter() - t_item

    if need_demucs_indices:
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model = None
        try:
            logger.info(
                "Wave 4 Coalesced Stage 3C: Loading '%s' ONCE onto %s for %d track(s)...",
                DEMUCS_MODEL_NAME,
                dev,
                len(need_demucs_indices),
            )
            model = get_model(DEMUCS_MODEL_NAME)
            model.eval()
            model.requires_grad_(False)
            model.to(dev)
            demucs_loaded = True
            model_sr = int(getattr(model, "samplerate", 44100))
            model_sources = tuple(str(s) for s in getattr(model, "sources", STEM_NAMES))

            for idx in need_demucs_indices:
                t_sep = time.perf_counter()
                wav_48k = per_item_wav48k[idx]
                orig_samples_48k = int(wav_48k.shape[-1])
                wav_model = TAF.resample(wav_48k, target_sr, model_sr) if target_sr != model_sr else wav_48k
                mix_batch = wav_model.unsqueeze(0).contiguous()
                del wav_model

                separated = apply_model(
                    model,
                    mix_batch,
                    shifts=int(shifts),
                    split=True,
                    overlap=float(overlap),
                    segment=float(segment),
                    device=dev,
                    progress=False,
                )
                sources_cpu = separated[0].detach().cpu().float().contiguous()
                del separated, mix_batch
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                stems_48k: Dict[str, torch.Tensor] = {}
                for s_i, s_name in enumerate(model_sources):
                    s_wav = sources_cpu[s_i]
                    if model_sr != target_sr:
                        s_wav = TAF.resample(s_wav, model_sr, target_sr)
                    if abs(s_wav.shape[-1] - orig_samples_48k) <= 64 and orig_samples_48k > 0:
                        if s_wav.shape[-1] > orig_samples_48k:
                            s_wav = s_wav[:, :orig_samples_48k]
                        elif s_wav.shape[-1] < orig_samples_48k:
                            s_wav = torch.nn.functional.pad(s_wav, (0, orig_samples_48k - s_wav.shape[-1]))
                    stems_48k[s_name] = s_wav.contiguous()
                del sources_cpu
                per_item_stems[idx] = stems_48k
                per_item_elapsed[idx] += time.perf_counter() - t_sep
        finally:
            if model is not None:
                try:
                    model.to("cpu")
                except Exception:
                    pass
            vram_rec = strict_stage_purge("wave4_coalesced_htdemucs_6s", model, device=dev)
            del model
            if vram_rec.post_purge_vram_mb > 5.0:
                vram_rec = strict_stage_purge("wave4_coalesced_htdemucs_6s_verify", device=dev)
    else:
        vram_rec = strict_stage_purge("wave4_cpu_master_only", device=dev)

    results: list[StemMasteringResult] = []
    for idx, spec in enumerate(batch_specs):
        t_dsp = time.perf_counter()
        src_path = Path(str(spec["input_wav_path"]))
        out_root = Path(str(spec["output_dir"]))
        out_root.mkdir(parents=True, exist_ok=True)
        profile = str(spec.get("master_profile", "none")).strip().lower()
        if profile not in MASTER_PROFILES:
            profile = "none"
        save_stems = bool(spec.get("save_stems", False))
        wav_48k = per_item_wav48k.pop(idx)
        stems_48k = per_item_stems.pop(idx, {})
        used_demucs_item = bool(stems_48k)

        if profile == "none" and not save_stems:
            mastered_path = src_path
        else:
            if used_demucs_item:
                if profile == "rock_warmth":
                    mastered = _shape_stems_rock_warmth(stems_48k, sr=target_sr)
                elif profile == "clean_air":
                    mastered = _shape_stems_clean_air(stems_48k, sr=target_sr)
                else:
                    mastered = torch.clamp(sum(stems_48k.values()), -1.0, 1.0)  # type: ignore[arg-type]
            else:
                mastered = _apply_bus_only_master(wav_48k, sr=target_sr, profile=profile)

            base_stem = src_path.stem.removesuffix("_raw").removesuffix("_stage3a")
            mastered_path = out_root / f"{base_stem}_master_{profile}.wav"
            sf.write(str(mastered_path), mastered.numpy().T, samplerate=target_sr, format="WAV", subtype="PCM_24")
            del mastered

        saved_stems: Dict[str, str] = {}
        zip_path_str: Optional[str] = None
        if save_stems and stems_48k:
            base_stem = src_path.stem.removesuffix("_raw").removesuffix("_stage3a")
            stems_dir = out_root / "stems" / base_stem
            stems_dir.mkdir(parents=True, exist_ok=True)
            for s_name in STEM_NAMES:
                if s_name in stems_48k:
                    s_file = stems_dir / f"{s_name}.wav"
                    sf.write(
                        str(s_file),
                        torch.clamp(stems_48k[s_name], -1.0, 1.0).numpy().T,
                        samplerate=target_sr,
                        format="WAV",
                        subtype="PCM_24",
                    )
                    saved_stems[s_name] = str(s_file)
            z_path = stems_dir / f"{base_stem}_6stems.zip"
            with zipfile.ZipFile(z_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for s_name in STEM_NAMES:
                    if s_name in saved_stems:
                        p = Path(saved_stems[s_name])
                        zf.write(p, arcname=f"{base_stem}/{p.name}")
            zip_path_str = str(z_path)

        stems_48k.clear()
        del wav_48k
        item_elapsed = round(per_item_elapsed[idx] + (time.perf_counter() - t_dsp), 4)
        results.append(
            StemMasteringResult(
                mastered_wav_path=str(mastered_path),
                master_profile=profile,
                used_htdemucs=used_demucs_item,
                stem_paths=saved_stems,
                stems_zip_path=zip_path_str,
                elapsed_sec=item_elapsed,
                vram=vram_rec if used_demucs_item else None,
            )
        )

    return results, demucs_loaded, vram_rec
