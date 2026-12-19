"""Empirical Benchmarking, Stage-Wise RTF Profiler & Post-Purge CLAP Evaluator.

Captures publication-grade per-run telemetry into:
  - `benchmarks/experiment_logs.csv`  (atomic header-migrating CSV)
  - `benchmarks/experiment_logs.json` (structured JSON array)

Metrics tracked per run:
  1. Stage-by-stage Wall-Clock Time (s) & Real-Time Factor (`RTF = t_stage / T_audio`):
       - Stage 0  (CPU Phonetics)
       - Stage 1a (5Hz LM Autoregressive + Best-of-N Reranking)
       - Stage 1b (DiT Diffusion + Optional Selective Refinement)
       - Stage 2  (DCAE Locked FP32 Decoding)
       - Stage 3  (htdemucs_6s + Dual-Profile DSP Mastering)
       - Total End-to-End Time & RTF
  2. Per-stage `peak_vram_mb` (`torch.cuda.max_memory_allocated()`) and
     `post_purge_vram_mb` (< 20 MB residual check), plus 7,372 MB (7.2 GB) ceiling guard.
  3. Optional post-purge CLAP semantic alignment (`--eval-clap`), loaded ONLY after
     Stage 3 VRAM purge and immediately purged afterward.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.adaptive_controller import sanitize_clap_positive_prompt
from src.benchmark import (
    CLAP_MODEL_ID,
    CLAP_OUTLIER_THRESHOLD,
    CLAP_SAFETENSORS_REVISION,
    LARGER_CLAP_MUSIC_MODEL_ID,
    LARGER_CLAP_MUSIC_REVISION,
    compute_acoustic_proxies,
    compute_clap_score_ephemeral,
    compute_clap_windowed_ephemeral,
    compute_larger_clap_music_ephemeral,
    detect_acoustic_semantic_outlier,
    load_clap_model_pair,
    sanitize_prompt_text,
    score_clap_windows_with_loaded,
)
from src.memory_manager import (
    HARD_VRAM_CEILING_MB,
    StageVRAMRecord,
    reset_stage_peak_vram,
    strict_stage_purge,
)

logger = logging.getLogger("acestep.eval.metrics")

BENCHMARK_CSV_FILENAME: str = "experiment_logs.csv"
BENCHMARK_JSON_FILENAME: str = "experiment_logs.json"

EXPERIMENT_LOG_COLUMNS: List[str] = [
    "run_id",
    "timestamp_utc",
    "seed",
    "model_variant",
    "dit_dirname",
    "dit_precision",
    "lm_variant",
    "lm_precision",
    "lm_backend",
    "lm_static_cache",
    "lm_best_of_n",
    "lm_repetition_penalty",
    "solver_name",
    "solver_order",
    "steps",
    "total_nfe",
    "guidance_scale",
    "cfg_interval",
    "teacache_thresh",
    "teacache_skipped_steps",
    "timestep_shift",
    "refine",
    "refine_denoise",
    "master_profile",
    "used_htdemucs",
    "instrumental",
    "auto_hiragana_applied",
    "duration_seconds",
    # Stage-wise timing & Real-Time Factor (RTF = t_stage / T_audio)
    "stage0_time_sec",
    "stage1a_lm_time_sec",
    "stage1a_lm_rtf",
    "stage1b_dit_time_sec",
    "stage1b_dit_rtf",
    "stage2_dcae_time_sec",
    "stage2_dcae_rtf",
    "stage3_master_time_sec",
    "stage3_master_rtf",
    "total_time_sec",
    "total_rtf",
    # Per-stage VRAM Peak & Post-Purge Residual (MB)
    "stage1a_peak_vram_mb",
    "stage1a_post_purge_vram_mb",
    "stage1b_peak_vram_mb",
    "stage1b_post_purge_vram_mb",
    "stage2_peak_vram_mb",
    "stage2_post_purge_vram_mb",
    "stage3_peak_vram_mb",
    "stage3_post_purge_vram_mb",
    "global_peak_vram_mb",
    "within_7_2gb_ceiling",
    # Post-purge CLAP & acoustic proxies
    "clap_score",
    "clap_peak_window_score",
    "clap_music_fused_score",
    "clap_peak_vram_mb",
    "clap_post_purge_vram_mb",
    "clap_sanitized_prompt",
    "outlier_flag",
    "outlier_reason",
    "spectral_centroid",
    "spectral_rolloff",
    "dynamic_range_db",
    "high_freq_energy_ratio",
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
    "output_wav",
    "prompt",
]


@dataclass
class CLAPEvalResult:
    """Result of ephemeral post-purge CLAP semantic alignment scoring (10s mean + 10s peak window)."""

    clap_score: Optional[float]
    vram: StageVRAMRecord
    clap_peak_window_score: Optional[float] = None
    clap_music_fused_score: Optional[float] = None
    clap_sanitized_prompt: str = ""


@dataclass
class ExperimentTelemetryRecord:
    """Publication-grade empirical telemetry record for one CLI synthesis run."""

    seed: int
    model_variant: str
    dit_dirname: str
    dit_precision: str
    lm_variant: str
    lm_precision: str
    lm_best_of_n: int
    solver_name: str
    solver_order: int
    steps: int
    total_nfe: int
    guidance_scale: float
    timestep_shift: float
    refine: bool
    refine_denoise: float
    master_profile: str
    used_htdemucs: bool
    instrumental: bool
    auto_hiragana_applied: bool
    duration_seconds: float
    stage0_time_sec: float = 0.0
    stage1a_lm_time_sec: float = 0.0
    stage1a_lm_rtf: float = 0.0
    stage1b_dit_time_sec: float = 0.0
    stage1b_dit_rtf: float = 0.0
    stage2_dcae_time_sec: float = 0.0
    stage2_dcae_rtf: float = 0.0
    stage3_master_time_sec: float = 0.0
    stage3_master_rtf: float = 0.0
    total_time_sec: float = 0.0
    total_rtf: float = 0.0
    stage1a_peak_vram_mb: float = 0.0
    stage1a_post_purge_vram_mb: float = 0.0
    stage1b_peak_vram_mb: float = 0.0
    stage1b_post_purge_vram_mb: float = 0.0
    stage2_peak_vram_mb: float = 0.0
    stage2_post_purge_vram_mb: float = 0.0
    stage3_peak_vram_mb: float = 0.0
    stage3_post_purge_vram_mb: float = 0.0
    global_peak_vram_mb: float = 0.0
    within_7_2gb_ceiling: bool = True
    clap_score: Optional[float] = None
    clap_peak_window_score: Optional[float] = None
    clap_music_fused_score: Optional[float] = None
    clap_peak_vram_mb: float = 0.0
    clap_post_purge_vram_mb: float = 0.0
    clap_sanitized_prompt: str = ""
    outlier_flag: bool = False
    outlier_reason: str = ""
    spectral_centroid: float = 0.0
    spectral_rolloff: float = 0.0
    dynamic_range_db: float = 0.0
    high_freq_energy_ratio: float = 0.0
    lm_backend: str = "hf"
    lm_static_cache: bool = True
    lm_repetition_penalty: float = 1.12
    teacache_thresh: float = 0.0
    teacache_skipped_steps: int = 0
    cfg_interval: str = "0.0,1.0"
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
    output_wav: str = ""
    prompt: str = ""
    run_id: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        dur = max(0.001, float(self.duration_seconds))
        self.stage1a_lm_rtf = round(float(self.stage1a_lm_time_sec) / dur, 4)
        self.stage1b_dit_rtf = round(float(self.stage1b_dit_time_sec) / dur, 4)
        self.stage2_dcae_rtf = round(float(self.stage2_dcae_time_sec) / dur, 4)
        self.stage3_master_rtf = round(float(self.stage3_master_time_sec) / dur, 4)
        self.total_time_sec = round(
            float(self.stage0_time_sec)
            + float(self.stage1a_lm_time_sec)
            + float(self.stage1b_dit_time_sec)
            + float(self.stage2_dcae_time_sec)
            + float(self.stage3_master_time_sec),
            4,
        )
        self.total_rtf = round(self.total_time_sec / dur, 4)
        self.global_peak_vram_mb = round(
            max(
                float(self.stage1a_peak_vram_mb),
                float(self.stage1b_peak_vram_mb),
                float(self.stage2_peak_vram_mb),
                float(self.stage3_peak_vram_mb),
                float(self.clap_peak_vram_mb),
            ),
            2,
        )
        self.within_7_2gb_ceiling = bool(self.global_peak_vram_mb <= HARD_VRAM_CEILING_MB)
        self.prompt = sanitize_prompt_text(self.prompt)
        self.outlier_flag, self.outlier_reason = detect_acoustic_semantic_outlier(
            self.clap_score, self.spectral_centroid
        )

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        ordered = {k: raw[k] for k in EXPERIMENT_LOG_COLUMNS if k in raw}
        for k, v in raw.items():
            if k not in ordered:
                ordered[k] = v
        return ordered


def evaluate_clap_ephemeral(
    prompt: str,
    wav_path: str | Path,
    device: Optional[torch.device] = None,
    allow_download: bool = True,
    sanitized_prompt: Optional[str] = None,
) -> CLAPEvalResult:
    """Compute post-purge 10s-windowed CLAP (`clap_score` + `clap_peak_window_score`) and purge VRAM (< 5 MB)."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    clean_pos = (
        sanitize_prompt_text(sanitized_prompt)
        if sanitized_prompt
        else sanitize_clap_positive_prompt(sanitize_prompt_text(prompt))[0]
    )
    reset_stage_peak_vram(dev)
    mean_score, peak_score = compute_clap_windowed_ephemeral(
        prompt_text=clean_pos,
        wav_path=wav_path,
        device=dev,
        allow_download=allow_download,
    )
    vram_rec = strict_stage_purge("eval_clap_ephemeral", device=dev)
    return CLAPEvalResult(
        clap_score=mean_score,
        clap_peak_window_score=peak_score,
        clap_sanitized_prompt=clean_pos,
        vram=vram_rec,
    )


def evaluate_larger_clap_music(
    sanitized_prompt: str,
    wav_path: str | Path,
    device: Optional[torch.device] = None,
    allow_download: bool = True,
) -> Tuple[Optional[float], StageVRAMRecord]:
    """Ephemerally evaluate secondary `laion/larger_clap_music` (`enable_fusion=True`) and purge VRAM (< 5 MB)."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    clean_pos = sanitize_clap_positive_prompt(sanitize_prompt_text(sanitized_prompt))[0]
    reset_stage_peak_vram(dev)
    fused_score = compute_larger_clap_music_ephemeral(
        prompt_text=clean_pos,
        wav_path=wav_path,
        device=dev,
        allow_download=allow_download,
    )
    vram_rec = strict_stage_purge("eval_larger_clap_music", device=dev)
    return fused_score, vram_rec


def compute_audio_proxies(wav_path: str | Path) -> Dict[str, float]:
    """Compute CPU acoustic spectral/dynamic quality proxies for empirical reporting."""
    return compute_acoustic_proxies(wav_path)


class BenchmarkLogger:
    """Persists stage-wise RTF, VRAM, and CLAP telemetry to CSV and JSON safely."""

    def __init__(self, benchmark_dir: str | Path = Path("benchmarks")):
        self.benchmark_dir = Path(benchmark_dir)
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.benchmark_dir / BENCHMARK_CSV_FILENAME
        self.json_path = self.benchmark_dir / BENCHMARK_JSON_FILENAME

    def log(self, record: ExperimentTelemetryRecord) -> ExperimentTelemetryRecord:
        row = record.to_dict()
        self._append_csv(row)
        self._append_json(row)
        logger.info(
            "Benchmark Logged [%s] -> %s | Total RTF=%.3fx | Global Peak VRAM=%.1f MB (%s) | CLAP=%s",
            record.run_id,
            self.csv_path,
            record.total_rtf,
            record.global_peak_vram_mb,
            "PASS <= 7.2 GB" if record.within_7_2gb_ceiling else "EXCEEDED",
            record.clap_score,
        )
        return record

    def _append_csv(self, row: Dict[str, Any]) -> None:
        exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        if not exists:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerow(row)
            return

        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            missing = [k for k in row.keys() if k not in existing_fields]
            existing_rows = list(reader) if missing else None

        if missing and existing_rows is not None:
            merged = existing_fields + missing
            tmp = self.csv_path.with_suffix(".csv.tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged, extrasaction="ignore")
                writer.writeheader()
                for prev in existing_rows:
                    for col in missing:
                        prev.setdefault(col, "")
                    writer.writerow(prev)
                writer.writerow(row)
            os.replace(tmp, self.csv_path)
        else:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=existing_fields, extrasaction="ignore")
                writer.writerow(row)

    def _append_json(self, row: Dict[str, Any]) -> None:
        entries: List[Dict[str, Any]] = []
        if self.json_path.exists() and self.json_path.stat().st_size > 0:
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, list):
                        entries = loaded
            except json.JSONDecodeError:
                entries = []
        entries.append(row)
        tmp = self.json_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.json_path)


def format_telemetry_table(rec: ExperimentTelemetryRecord) -> str:
    """Format a clean publication-grade CLI summary of stage-wise RTF, VRAM, and CLAP."""
    ceiling_str = "PASS (<= 7,372 MB)" if rec.within_7_2gb_ceiling else "EXCEEDED (> 7,372 MB)"
    clap_str = f"{rec.clap_score:.4f}" if rec.clap_score is not None else "skipped"
    peak_clap_str = f" (peak10s={rec.clap_peak_window_score:.4f})" if rec.clap_peak_window_score is not None else ""
    music_clap_str = (
        f" | MusicCLAP(fused): {rec.clap_music_fused_score:.4f}"
        if rec.clap_music_fused_score is not None
        else ""
    )
    lines = [
        "=" * 84,
        f"ACE-STEP 1.5 CLI TELEMETRY | run_id={rec.run_id} | seed={rec.seed}",
        f"Config: DiT={rec.model_variant} ({rec.dit_dirname}, {rec.dit_precision}) | "
        f"LM={rec.lm_variant} ({rec.lm_precision}, backend={rec.lm_backend}, static_cache={rec.lm_static_cache}, best_of_n={rec.lm_best_of_n}, rep_penalty={rec.lm_repetition_penalty:.2f}) | "
        f"Solver={rec.solver_name} (O{rec.solver_order}, {rec.steps} steps, {rec.total_nfe} NFE)",
        f"Accel : teacache_thresh={rec.teacache_thresh:.2f} (skipped={rec.teacache_skipped_steps}) | "
        f"cfg_interval={rec.cfg_interval} | guidance={rec.guidance_scale:.2f}",
        *(
            [
                f"Adapt : auto_adaptive=True | rhythm_conflict={rec.rhythm_conflict_detected} | "
                f"S1A rep={rec.stage1a_initial_rep_penalty:.2f}->{rec.stage1a_final_rep_penalty:.2f} "
                f"(interventions={rec.stage1a_loop_interventions}, min_U100={rec.stage1a_min_window_diversity:.2f}) | "
                f"S2 forced={rec.stage2_guard_forced_evals}, cfg_end={rec.stage2_effective_cfg_end:.2f} | "
                f"S3 probe=({rec.stage3_probe_centroid_hz:.0f}Hz, HF={rec.stage3_probe_hf_ratio*100:.2f}%) -> "
                f"polish={rec.stage3_selected_mix_polish}, master={rec.stage3_selected_master_profile} [{rec.stage3_adaptive_reason}]"
            ]
            if rec.auto_adaptive
            else []
        ),
        f"Polish: refine={rec.refine} (denoise={rec.refine_denoise:.2f}) | "
        f"master={rec.master_profile} (htdemucs={rec.used_htdemucs}) | "
        f"duration={rec.duration_seconds:.1f}s | instrumental={rec.instrumental}",
        "-" * 84,
        f"{'Stage':<36} | {'Time (s)':>8} | {'RTF':>7} | {'Peak VRAM':>10} | {'Residual':>9}",
        "-" * 84,
        f"{'Stage 0  (CPU Phonetics)':<36} | {rec.stage0_time_sec:>8.3f} | {'0.000x':>7} | {'0.0 MB':>10} | {'0.0 MB':>9}",
        f"{'Stage 1a (5Hz LM + Reranking)':<36} | {rec.stage1a_lm_time_sec:>8.2f} | {rec.stage1a_lm_rtf:>6.3f}x | {rec.stage1a_peak_vram_mb:>7.1f} MB | {rec.stage1a_post_purge_vram_mb:>6.1f} MB",
        f"{'Stage 1b (DiT + Refinement)':<36} | {rec.stage1b_dit_time_sec:>8.2f} | {rec.stage1b_dit_rtf:>6.3f}x | {rec.stage1b_peak_vram_mb:>7.1f} MB | {rec.stage1b_post_purge_vram_mb:>6.1f} MB",
        f"{'Stage 2  (DCAE Locked FP32)':<36} | {rec.stage2_dcae_time_sec:>8.2f} | {rec.stage2_dcae_rtf:>6.3f}x | {rec.stage2_peak_vram_mb:>7.1f} MB | {rec.stage2_post_purge_vram_mb:>6.1f} MB",
        f"{'Stage 3  (htdemucs_6s + Mastering)':<36} | {rec.stage3_master_time_sec:>8.2f} | {rec.stage3_master_rtf:>6.3f}x | {rec.stage3_peak_vram_mb:>7.1f} MB | {rec.stage3_post_purge_vram_mb:>6.1f} MB",
        "-" * 84,
        f"{'TOTAL END-TO-END':<36} | {rec.total_time_sec:>8.2f} | {rec.total_rtf:>6.3f}x | {rec.global_peak_vram_mb:>7.1f} MB | {ceiling_str}",
        "-" * 84,
        f"CLAP Score: {clap_str}{peak_clap_str}{music_clap_str} | Centroid: {rec.spectral_centroid:.1f} Hz | "
        f"Rolloff(85%): {rec.spectral_rolloff:.1f} Hz | DR: {rec.dynamic_range_db:.2f} dB | "
        f"HF(>4kHz): {rec.high_freq_energy_ratio * 100.0:.2f}%",
        *(
            [f"OUTLIER FLAG: [MANUAL INSPECTION RECOMMENDED] {rec.outlier_reason}"]
            if rec.outlier_flag
            else []
        ),
        f"Output WAV: {rec.output_wav}",
        "=" * 84,
    ]
    return "\n".join(lines)
