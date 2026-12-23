"""Pure CLI Entrypoint for Consolidated 4-Stage ACE-Step 1.5 Synthesis & Empirical Benchmarking.

Executes directly on the unified `CustomACEStepPipeline` (`src/pipeline.py`) with strict
8 GB RTX 4060 hardware discipline (7.2 GB / 7,372 MB hard VRAM ceiling):
  - Stage 0  (0 MB VRAM):       CPU Japanese Auto-Hiragana + Tag Preservation (`src/jp_phonetics.py`)
  - Stage 1a (Purge < 20 MB):   5Hz LM Sharded BF16 / 4-bit NF4 + Best-of-N (`src/models/lm_planner.py`)
  - Stage 1b (Purge < 20 MB):   2B BF16 / 4B XL INT8/NF4/Offload DiT + Two-Stage Refinement (`src/pipeline.py`)
  - Stage 2  (Purge < 20 MB):   Locked FP32 AutoencoderOobleck Decoding (`src/models/acoustic.py`)
  - Stage 3  (Purge < 20 MB):   htdemucs_6s 6-Stem Separation + Dual-Profile Mastering (`src/postprocess/stem_mastering.py`)
  - Post-Run (Optional):        Ephemeral CLAP Alignment + Stage-wise RTF CSV/JSON Telemetry (`src/eval/metrics.py`)

Examples:
  # Single 30s generation with 4B XL INT8 + Refinement + rock_warmth mastering + CLAP telemetry:
  python cli.py --prompt "melodic j-rock anthem, distorted guitars, 145 bpm" \\
      --lyrics "[Verse]\\n夜空の星が輝く\\n[Chorus]\\n未来へ走り出そう！" \\
      --duration 30 --model-variant 4b-xl --lm-variant 1.7b --best-of-n 2 \\
      --refine --master-profile rock_warmth --save-stems --benchmark --eval-clap

  # Batch ablation benchmark comparing 2B vs 4B XL across solvers & mastering profiles:
  python cli.py --prompt "cinematic alternative rock, crisp guitars" --instrumental \\
      --duration 15 --ablation-variants 2b 4b-xl --ablation-solvers euler ab3 \\
      --ablation-profiles rock_warmth clean_air --benchmark --eval-clap
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence

# Configure thread pools before PyTorch initializes OpenMP/MKL
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

from src.benchmark import sanitize_prompt_text
from src.eval.metrics import (
    BenchmarkLogger,
    ExperimentTelemetryRecord,
    evaluate_clap_ephemeral,
    evaluate_larger_clap_music,
    format_telemetry_table,
)
from src.jp_phonetics import has_japanese_text
from src.models.lm_planner import resolve_lm_checkpoint_dir
from src.pipeline import (
    CustomACEStepPipeline,
    REMIX_MODE_SDEDIT,
    REMIX_MODE_STYLE_COVER,
    SynthesisRequest,
)
from src.postprocess.stem_mastering import MASTER_PROFILES
from src.scheduler import SUPPORTED_SOLVERS
from src.wavefront_batch import WavefrontBatchRunner, WavefrontJobItem

logger = logging.getLogger("acestep.cli")

CLI_DIT_ALIAS_MAP = {
    "2b": "acestep-v15-sft",
    "4b-xl": "acestep-v15-xl-sft",
    "acestep-v15-sft": "acestep-v15-sft",
    "acestep-v15-base": "acestep-v15-base",
    "acestep-v15-xl-sft": "acestep-v15-xl-sft",
    "acestep-v15-xl-base": "acestep-v15-xl-base",
}


@dataclass
class RunConfig:
    """Complete deterministic configuration for a single 4-stage synthesis run."""

    prompt: str
    lyrics: str = ""
    duration: float = 30.0
    seed: int = 42
    bpm: Optional[int] = None
    key_scale: Optional[str] = None
    time_signature: Optional[str] = None
    vocal_language: Optional[str] = None
    instrumental: bool = False
    auto_structure: bool = True
    auto_structure_mode: str = "instruct"
    auto_hiragana: bool = True
    # Stage 1a: 5Hz LM Planner
    lm_variant: str = "1.7b"
    lm_precision: str = "auto"
    lm_backend: str = "hf"
    lm_gguf_path: Optional[str] = None
    lm_static_cache: bool = True
    lm_temperature: float = 0.85
    lm_top_p: float = 0.90
    lm_cfg_scale: float = 2.0
    lm_rep_penalty: float = 1.12
    best_of_n: int = 1
    # Stage 1b: DiT Synthesizer
    model_variant: str = "4b-xl"
    dit_precision: str = "auto"
    solver: str = "heun"
    solver_eta: float = 0.10
    steps: int = 32
    guidance: float = 7.0
    shift: float = 3.0
    cfg_type: str = "apg"
    cfg_interval: str = "0.0,1.0"
    teacache_thresh: float = 0.0
    refine: bool = False
    refine_denoise: float = 0.20
    refine_steps: Optional[int] = None
    reference_audio: Optional[str] = None
    remix_mode: str = REMIX_MODE_STYLE_COVER
    remix_strength: float = 0.85
    # Stage 3: VAE Decoder, Optional PP-VAE, 6-Stem Separation & Dual-Profile Mastering
    vae_variant: str = "default"
    vae_path: Optional[str] = None
    pp_vae_variant: str = "none"
    pp_vae_mix: float = 1.0
    pp_vae_path: Optional[str] = None
    mix_polish: bool = False
    master_profile: str = "rock_warmth"
    save_stems: bool = False
    skip_stems: bool = False
    # Zero-VRAM 3-Checkpoint Closed-Loop Adaptive Controller
    auto_adaptive: bool = True
    # Telemetry & Paths
    benchmark: bool = False
    eval_clap: bool = False
    eval_dual_clap: bool = True
    keep_wavefront_cache: bool = True
    checkpoints_dir: Path = Path("checkpoints") / "ace-step-1.5"
    output_dir: Path = Path("outputs") / "cli"
    benchmark_dir: Path = Path("benchmarks")
    device_index: int = 0
    allow_download: bool = True


def _build_synthesis_request(cfg: RunConfig, compute_clap: bool = False) -> tuple[SynthesisRequest, bool]:
    """Translate a CLI `RunConfig` into a deterministic `SynthesisRequest`."""
    ckpt_root = Path(cfg.checkpoints_dir)
    dit_key = (cfg.model_variant or "4b-xl").strip().lower()
    dit_variant = CLI_DIT_ALIAS_MAP.get(dit_key, cfg.model_variant)

    use_lm = (cfg.lm_variant or "").strip().lower() not in ("none", "off", "disabled", "") and not cfg.reference_audio
    lm_dirname = "acestep-5Hz-lm-0.6B"
    if use_lm:
        _, lm_dirname = resolve_lm_checkpoint_dir(ckpt_root, cfg.lm_variant)

    req = SynthesisRequest(
        prompt_tags=cfg.prompt,
        lyrics=cfg.lyrics,
        duration_seconds=float(cfg.duration),
        solver_name=cfg.solver,
        solver_eta=float(cfg.solver_eta),
        num_inference_steps=int(cfg.steps),
        guidance_scale=float(cfg.guidance),
        timestep_shift=float(cfg.shift),
        seed=int(cfg.seed),
        dit_variant=dit_variant,
        dit_render_mode=cfg.dit_precision,
        lm_variant=lm_dirname,
        lm_render_mode=cfg.lm_precision,
        lm_backend=cfg.lm_backend,
        lm_gguf_path=cfg.lm_gguf_path,
        lm_static_cache=bool(cfg.lm_static_cache),
        lm_best_of_n=int(cfg.best_of_n),
        lm_temperature=float(cfg.lm_temperature),
        lm_top_p=float(cfg.lm_top_p),
        lm_cfg_scale=float(cfg.lm_cfg_scale),
        lm_repetition_penalty=float(cfg.lm_rep_penalty),
        cfg_type=cfg.cfg_type,
        cfg_interval=cfg.cfg_interval,
        teacache_thresh=float(cfg.teacache_thresh),
        use_lm_planner=use_lm,
        compute_clap=bool(compute_clap),
        eval_dual_clap=bool(cfg.eval_dual_clap),
        refine=bool(cfg.refine),
        refine_denoise=float(cfg.refine_denoise),
        refine_steps=int(cfg.refine_steps or 0),
        bpm=cfg.bpm,
        key_scale=cfg.key_scale,
        time_signature=cfg.time_signature,
        vocal_language=cfg.vocal_language,
        audio_format="wav",
        budget_mode="cli",
        reference_audio_path=cfg.reference_audio,
        remix_mode=cfg.remix_mode,
        remix_strength=float(cfg.remix_strength),
        instrumental=bool(cfg.instrumental),
        auto_structure=bool(cfg.auto_structure),
        auto_structure_mode=str(cfg.auto_structure_mode or "instruct"),
        auto_hiragana=bool(cfg.auto_hiragana),
        vae_variant=str(cfg.vae_variant or "default"),
        vae_custom_path=cfg.vae_path,
        pp_vae_enable=(str(cfg.pp_vae_variant or "none").lower() != "none" or bool(cfg.pp_vae_path)),
        pp_vae_variant=str(cfg.pp_vae_variant or "none"),
        pp_vae_mix=float(cfg.pp_vae_mix),
        pp_vae_dir=cfg.pp_vae_path,
        mix_polish=bool(cfg.mix_polish),
        master_profile=cfg.master_profile,
        separate_stems=bool(cfg.save_stems),
        skip_stems=bool(cfg.skip_stems),
        auto_adaptive=bool(cfg.auto_adaptive),
        allow_download=bool(cfg.allow_download),
        output_dir=str(cfg.output_dir),
    )
    return req, use_lm


def run_consolidated_pipeline(cfg: RunConfig) -> ExperimentTelemetryRecord:
    """Execute the consolidated ACE-Step 1.5 CLI pipeline directly through CustomACEStepPipeline."""
    ckpt_root = Path(cfg.checkpoints_dir)
    req, use_lm = _build_synthesis_request(cfg, compute_clap=False)

    pipe = CustomACEStepPipeline(
        checkpoints_root=ckpt_root,
        device_index=cfg.device_index,
        benchmark_dir=cfg.benchmark_dir,
    )
    res = pipe.generate(req)
    rec_base = res.record
    sm = res.stage_telemetry.get("stage_metrics", {})
    exec_cfg = res.stage_telemetry.get("execution_config", {})
    final_wav_path = res.audio_path

    # Optional Post-Purge Ephemeral Dual-CLAP Alignment Evaluation (10s Windowed + Music-Fused)
    clap_score: Optional[float] = None
    clap_peak_window_score: Optional[float] = None
    clap_music_fused_score: Optional[float] = None
    clap_sanitized_prompt: str = rec_base.clap_sanitized_prompt
    clap_peak_vram = 0.0
    clap_post_purge = 0.0
    if cfg.eval_clap:
        clap_res = evaluate_clap_ephemeral(
            prompt=sanitize_prompt_text(rec_base.prompt_tags or cfg.prompt),
            wav_path=final_wav_path,
            device=pipe.device,
            allow_download=bool(cfg.allow_download),
            sanitized_prompt=rec_base.clap_sanitized_prompt or None,
        )
        clap_score = clap_res.clap_score
        clap_peak_window_score = clap_res.clap_peak_window_score
        clap_sanitized_prompt = clap_res.clap_sanitized_prompt or clap_sanitized_prompt
        clap_peak_vram = clap_res.vram.peak_vram_mb
        clap_post_purge = clap_res.vram.post_purge_vram_mb

        if cfg.eval_dual_clap:
            clap_music_fused_score, music_vram = evaluate_larger_clap_music(
                sanitized_prompt=clap_sanitized_prompt or sanitize_prompt_text(rec_base.prompt_tags or cfg.prompt),
                wav_path=final_wav_path,
                device=pipe.device,
                allow_download=bool(cfg.allow_download),
            )
            clap_peak_vram = max(clap_peak_vram, music_vram.peak_vram_mb)
            clap_post_purge = max(clap_post_purge, music_vram.post_purge_vram_mb)

        # Immediately synchronize CLAP telemetry + outlier flags back into thesis_experiments.{json,csv}
        # matched strictly by normalized wav_path (never by run_id).
        pipe.benchmark_logger.update_clap_by_wav_path(
            wav_path=final_wav_path,
            clap_score=clap_score,
            clap_peak_vram_mb=clap_peak_vram,
            clap_peak_window_score=clap_peak_window_score,
            clap_music_fused_score=clap_music_fused_score,
            clap_sanitized_prompt=clap_sanitized_prompt,
        )

    jp_applied = bool(cfg.auto_hiragana) and (not cfg.instrumental) and has_japanese_text(cfg.lyrics)
    record = ExperimentTelemetryRecord(
        seed=rec_base.seed,
        model_variant=cfg.model_variant,
        dit_dirname=rec_base.dit_variant,
        dit_precision=str(exec_cfg.get("dit_render_mode", rec_base.dit_render_mode)),
        lm_variant=rec_base.lm_variant if use_lm else "disabled",
        lm_precision=str(exec_cfg.get("lm_render_mode", rec_base.lm_render_mode)) if use_lm else "skipped",
        lm_best_of_n=int(rec_base.lm_best_of_n) if use_lm else 0,
        solver_name=rec_base.solver_name,
        solver_order=rec_base.solver_order,
        steps=rec_base.scheduler_steps,
        total_nfe=rec_base.total_nfe,
        guidance_scale=rec_base.guidance_scale,
        timestep_shift=rec_base.timestep_shift,
        refine=bool(rec_base.refine),
        refine_denoise=float(rec_base.refine_denoise),
        master_profile=rec_base.master_profile,
        used_htdemucs=bool(sm.get("used_htdemucs", False)),
        instrumental=bool(rec_base.instrumental),
        auto_hiragana_applied=jp_applied,
        duration_seconds=rec_base.duration_seconds,
        stage0_time_sec=0.0,
        stage1a_lm_time_sec=float(sm.get("stage1_time_sec", 0.0)),
        stage1b_dit_time_sec=float(sm.get("stage2_dit_time_sec", 0.0)),
        stage2_dcae_time_sec=float(sm.get("stage3_dcae_time_sec", 0.0)),
        stage3_master_time_sec=float(sm.get("stage3_master_time_sec", 0.0)),
        stage1a_peak_vram_mb=float(sm.get("stage1_peak_vram_mb", 0.0)),
        stage1a_post_purge_vram_mb=float(sm.get("stage1_post_purge_vram_mb", 0.0)),
        stage1b_peak_vram_mb=float(sm.get("stage2_peak_vram_mb", 0.0)),
        stage1b_post_purge_vram_mb=float(sm.get("stage2_post_purge_vram_mb", 0.0)),
        stage2_peak_vram_mb=float(sm.get("stage3_dcae_peak_vram_mb", 0.0)),
        stage2_post_purge_vram_mb=float(sm.get("stage3_dcae_post_purge_vram_mb", 0.0)),
        stage3_peak_vram_mb=float(sm.get("stage3_master_peak_vram_mb", 0.0)),
        stage3_post_purge_vram_mb=float(sm.get("stage3_master_post_purge_vram_mb", 0.0)),
        clap_score=clap_score,
        clap_peak_window_score=clap_peak_window_score,
        clap_music_fused_score=clap_music_fused_score,
        clap_peak_vram_mb=clap_peak_vram,
        clap_post_purge_vram_mb=clap_post_purge,
        clap_sanitized_prompt=clap_sanitized_prompt,
        spectral_centroid=rec_base.spectral_centroid,
        spectral_rolloff=rec_base.spectral_rolloff,
        dynamic_range_db=rec_base.dynamic_range_db,
        high_freq_energy_ratio=rec_base.high_freq_energy_ratio,
        lm_backend=str(exec_cfg.get("lm_backend", rec_base.lm_backend)),
        lm_static_cache=bool(exec_cfg.get("lm_static_cache", rec_base.lm_static_cache)),
        lm_repetition_penalty=float(exec_cfg.get("lm_repetition_penalty", rec_base.lm_repetition_penalty)),
        teacache_thresh=float(exec_cfg.get("teacache_thresh", rec_base.teacache_thresh)),
        teacache_skipped_steps=int(exec_cfg.get("teacache_skipped_steps", rec_base.teacache_skipped_steps)),
        cfg_interval=str(exec_cfg.get("cfg_interval", rec_base.cfg_interval)),
        auto_adaptive=bool(rec_base.auto_adaptive),
        rhythm_conflict_detected=bool(rec_base.rhythm_conflict_detected),
        stage1a_initial_rep_penalty=float(rec_base.stage1a_initial_rep_penalty),
        stage1a_final_rep_penalty=float(rec_base.stage1a_final_rep_penalty),
        stage1a_loop_interventions=int(rec_base.stage1a_loop_interventions),
        stage1a_min_window_diversity=float(rec_base.stage1a_min_window_diversity),
        stage2_guard_forced_evals=int(rec_base.stage2_guard_forced_evals),
        stage2_effective_cfg_end=float(rec_base.stage2_effective_cfg_end),
        stage3_probe_centroid_hz=float(rec_base.stage3_probe_centroid_hz),
        stage3_probe_hf_ratio=float(rec_base.stage3_probe_hf_ratio),
        stage3_selected_mix_polish=bool(rec_base.stage3_selected_mix_polish),
        stage3_selected_master_profile=str(rec_base.stage3_selected_master_profile),
        stage3_adaptive_reason=str(rec_base.stage3_adaptive_reason),
        execution_mode="sequential",
        batch_id="",
        batch_wall_clock_s=float(rec_base.wall_clock_sec),
        output_wav=final_wav_path,
        prompt=rec_base.prompt_tags or cfg.prompt,
    )

    if cfg.benchmark:
        bench_logger = BenchmarkLogger(benchmark_dir=cfg.benchmark_dir)
        bench_logger.log(record)

    print(format_telemetry_table(record))
    return record


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="ACE-Step 1.5 Consolidated 4-Stage CLI Synthesizer & Empirical Benchmark Suite (<= 7.2 GB VRAM)",
    )
    # Prompt, lyrics & musical metadata
    parser.add_argument("--prompt", type=str, default="", help="Style/genre/instrument caption prompt.")
    parser.add_argument("--lyrics", type=str, default="", help="Inline structured lyrics (supports [Verse]/[Chorus]).")
    parser.add_argument("--lyrics-file", type=str, default=None, help="Path to a UTF-8 text file containing lyrics.")
    parser.add_argument("--duration", type=float, default=30.0, help="Target audio duration in seconds (default: 30).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--bpm", type=int, default=None, help="Optional tempo in BPM.")
    parser.add_argument("--key-scale", type=str, default=None, help="Optional musical key/scale (e.g. 'C minor').")
    parser.add_argument("--time-signature", type=str, default=None, help="Optional time signature (e.g. '4').")
    parser.add_argument("--vocal-language", type=str, default=None, help="Optional vocal language code (e.g. 'ja', 'en').")
    parser.add_argument("--instrumental", action="store_true", help="Enable canonical [Instrumental] mode + vocal suppression.")
    parser.add_argument(
        "--auto-structure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-adapt dynamic song structure tags ([Intro]->[Verse]->[Chorus]->[Outro]) in Instrumental Mode (default: True).",
    )
    parser.add_argument(
        "--auto-structure-mode",
        type=str,
        default="instruct",
        choices=["instruct", "lm_two_step", "template", "off"],
        help="Instrumental structure planner mode: 'instruct' (Stage 0 Qwen3-1.7B -> 0 MB purge), 'lm_two_step' (Stage 1a 5Hz-LM self-planning), 'template' (CPU), or 'off' (default: instruct).",
    )
    parser.add_argument("--no-auto-hiragana", action="store_true", help="Disable Stage 0 Japanese Auto-Hiragana conversion.")

    # Stage 1a: 5Hz LM Planner
    parser.add_argument(
        "--lm-variant",
        type=str,
        default="1.7b",
        choices=["0.6b", "1.7b", "4b", "none"],
        help="5Hz LM Planner checkpoint size or 'none' to skip Stage 1a (default: 1.7b).",
    )
    parser.add_argument(
        "--lm-precision",
        type=str,
        default="auto",
        choices=["auto", "fp8", "bf16", "4bit_nf4"],
        help="5Hz LM precision ('auto' uses sharded bf16 for 0.6b/1.7b and fp8 W8A16 for 4b on 8GB GPUs).",
    )
    parser.add_argument(
        "--lm-backend",
        type=str,
        default="hf",
        choices=["hf", "llama_cpp"],
        help="Stage 1a 5Hz LM inference backend: 'hf' (Transformers SDPA+StaticCache) or 'llama_cpp' (GGUF CUDA).",
    )
    parser.add_argument(
        "--lm-gguf-path",
        type=str,
        default=None,
        help="Path to Q8_0 GGUF checkpoint file when --lm-backend llama_cpp is selected.",
    )
    parser.add_argument(
        "--lm-static-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-allocate StaticCache for 5Hz LM decoding (use --no-lm-static-cache for DynamicCache; default: True).",
    )
    parser.add_argument("--lm-temperature", type=float, default=0.85, help="5Hz LM sampling temperature (default: 0.85).")
    parser.add_argument("--lm-top-p", type=float, default=0.90, help="5Hz LM nucleus top-p (default: 0.90).")
    parser.add_argument("--lm-cfg", type=float, default=2.0, help="5Hz LM CFG scale (default: 2.0).")
    parser.add_argument(
        "--lm-rep-penalty",
        type=float,
        default=1.12,
        help="5Hz LM autoregressive repetition penalty for 5Hz audio codes (default: 1.12).",
    )
    parser.add_argument(
        "--best-of-n",
        "--lm-best-of-n",
        dest="best_of_n",
        type=int,
        default=1,
        help="Best-of-N semantic candidate reranking in Stage 1a (default: 1).",
    )

    # Stage 1b: DiT Synthesizer
    parser.add_argument(
        "--model-variant",
        type=str,
        default="4b-xl",
        choices=["2b", "4b-xl"],
        help="DiT model variant: '4b-xl' (FP8 W8A16) or '2b' (BF16 baseline) (default: 4b-xl).",
    )
    parser.add_argument(
        "--dit-precision",
        type=str,
        default="auto",
        choices=["auto", "fp8", "int8", "bf16", "nf4", "bf16_block_offload"],
        help="DiT precision override ('auto' -> fp8 W8A16 for 4b-xl, bf16 for 2b).",
    )
    parser.add_argument("--solver", type=str, default="heun", choices=list(SUPPORTED_SOLVERS), help="ODE solver (default: heun).")
    parser.add_argument("--solver-eta", type=float, default=0.10, help="SDE noise scale eta for yandika_cross_orde_sde (default: 0.10).")
    parser.add_argument("--steps", type=int, default=32, help="Primary ODE solver step count (recommended Heun default: 32-40; default: 32).")
    parser.add_argument(
        "--guidance",
        "--guidance-scale",
        dest="guidance",
        type=float,
        default=7.0,
        help="Classifier-free / APG guidance scale (default: 7.0).",
    )
    parser.add_argument(
        "--shift",
        "--timestep-shift",
        dest="shift",
        type=float,
        default=3.0,
        help="Flow-matching timestep shift (default: 3.0).",
    )
    parser.add_argument("--cfg-type", type=str, default="apg", choices=["apg", "cfg"], help="Guidance formulation (default: apg).")
    parser.add_argument(
        "--cfg-interval",
        type=str,
        default="0.0,1.0",
        help="Normalized step progress window 'start,end' to apply CFG (e.g. '0.0,0.65'; default: '0.0,1.0').",
    )
    parser.add_argument(
        "--teacache-thresh",
        type=float,
        default=0.0,
        help="TeaCache cumulative relative L1 threshold for skipping intermediate DiT blocks (0.0 disables; e.g. 0.15).",
    )
    parser.add_argument(
        "--refine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable/disable Stage 1b Two-Stage Selective Refinement (--refine / --no-refine; default: False).",
    )
    parser.add_argument("--refine-denoise", type=float, default=0.20, help="Refinement noise level sigma (default: 0.20).")
    parser.add_argument("--refine-steps", type=int, default=None, help="Optional refinement step count (default: max(6, steps//3)).")
    parser.add_argument("--reference-audio", type=str, default=None, help="Optional reference audio path for Remix/Cover mode.")
    parser.add_argument(
        "--remix-mode",
        type=str,
        default=REMIX_MODE_STYLE_COVER,
        choices=[REMIX_MODE_STYLE_COVER, REMIX_MODE_SDEDIT],
        help="Remix sub-mode when --reference-audio is provided.",
    )
    parser.add_argument("--remix-strength", type=float, default=0.85, help="SDEdit mixing strength (default: 0.85).")

    # Stage 3: VAE Decoder, Optional PP-VAE, 6-Stem Separation & Mastering
    parser.add_argument(
        "--vae-variant",
        type=str,
        default="default",
        choices=["default", "scragvae", "scragvae_gguf"],
        help="Stage 3A VAE decoder: 'default' (official Oobleck), 'scragvae' (safetensors), or 'scragvae_gguf' (GGUF BF16).",
    )
    parser.add_argument(
        "--vae-path",
        type=str,
        default=None,
        help="Optional custom path to a Stage 3A VAE directory (.safetensors) or .gguf file.",
    )
    parser.add_argument(
        "--pp-vae-variant",
        type=str,
        default="none",
        choices=["none", "hotstep_pp_vae_f32", "hotstep_pp_vae_f16", "safetensors"],
        help="Optional Stage 3B HOT-Step-CPP-PP-VAE round-trip post-processor (default: none).",
    )
    parser.add_argument(
        "--pp-vae-mix",
        type=float,
        default=1.0,
        help="Dry/wet blend ratio for Stage 3B PP-VAE (0.0 = dry bypass, 1.0 = full wet; default: 1.0).",
    )
    parser.add_argument(
        "--pp-vae-path",
        type=str,
        default=None,
        help="Optional custom path to a Stage 3B PP-VAE .gguf file or .safetensors directory.",
    )
    parser.add_argument(
        "--mix-polish",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable/disable Stage 3b Studio Mix Polish DSP bus shaping (--mix-polish / --no-mix-polish; default: False).",
    )
    parser.add_argument(
        "--master-profile",
        type=str,
        default="rock_warmth",
        choices=list(MASTER_PROFILES),
        help="Dual-profile studio mastering chain (default: rock_warmth).",
    )
    parser.add_argument("--save-stems", action="store_true", help="Export all 6 individual 48 kHz WAV stems + ZIP archive.")
    parser.add_argument("--skip-stems", action="store_true", help="Skip htdemucs_6s and run stereo-bus mastering directly.")
    parser.add_argument(
        "--auto-adaptive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable 3-checkpoint Closed-Loop On-the-Go Adaptive Controller "
            "(default: True for single runs; False for multi-preset ablation sweeps unless explicitly passed)."
        ),
    )

    # Empirical Benchmarking & Paths
    parser.add_argument("--benchmark", action="store_true", help="Log stage-wise RTF/VRAM/CLAP into benchmarks/experiment_logs.{csv,json}.")
    parser.add_argument("--eval-clap", action="store_true", help="Run post-purge ephemeral CLAP semantic alignment scoring.")
    parser.add_argument(
        "--eval-dual-clap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Evaluate secondary music-domain CLAP (laion/larger_clap_music, enable_fusion=True) alongside primary "
            "10s-windowed laion/clap-htsat-unfused (default: True whenever --eval-clap is active)."
        ),
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default=os.environ.get("ACESTEP_CHECKPOINTS_DIR", str(Path("checkpoints") / "ace-step-1.5")),
        help="Root directory containing ACE-Step 1.5 checkpoints.",
    )
    parser.add_argument("--output-dir", type=str, default=str(Path("outputs") / "cli"), help="Directory for output WAVs & stems.")
    parser.add_argument("--benchmark-dir", type=str, default="benchmarks", help="Directory for experiment_logs.csv & .json.")
    parser.add_argument("--device-index", type=int, default=0, help="CUDA GPU index (default: 0).")
    parser.add_argument("--no-download", action="store_true", help="Disable automatic lazy checkpoint download from HuggingFace.")

    # Batch Ablation & Wavefront Coalesced Execution Flags
    parser.add_argument(
        "--batch-config",
        "--batch-presets",
        dest="batch_config",
        type=str,
        default=None,
        help="Optional JSON file listing batch run overrides (--batch-config / --batch-presets).",
    )
    parser.add_argument(
        "--wavefront-batch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Execute multi-run sweeps via Stage-Coalesced 4-Wave Batch Engine (1x model load per stage; "
            "default: True for --batch-config/--batch-presets, --resume-batch-id, or multi-run sweeps; "
            "use --no-wavefront-batch to force legacy sequential per-track execution)."
        ),
    )
    parser.add_argument(
        "--resume-batch-id",
        type=str,
        default=None,
        help="Resume an interrupted Wavefront batch from benchmarks/wavefront_cache/<batch_id>/.",
    )
    parser.add_argument(
        "--keep-wavefront-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve intermediate CPU .pt/.wav wavefront cache files after completion (default: True).",
    )
    parser.add_argument("--ablation-variants", nargs="+", choices=["2b", "4b-xl"], default=None, help="Sweep multiple DiT variants.")
    parser.add_argument("--ablation-solvers", nargs="+", choices=list(SUPPORTED_SOLVERS), default=None, help="Sweep multiple ODE solvers.")
    parser.add_argument("--ablation-profiles", nargs="+", choices=list(MASTER_PROFILES), default=None, help="Sweep mastering profiles.")
    parser.add_argument("--ablation-seeds", nargs="+", type=int, default=None, help="Sweep multiple deterministic seeds.")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _expand_run_configs(args: argparse.Namespace) -> List[RunConfig]:
    lyrics_text = args.lyrics
    if args.lyrics_file:
        lyrics_text = Path(args.lyrics_file).read_text(encoding="utf-8")

    is_ablation_grid = bool(
        args.batch_config
        or args.ablation_variants
        or args.ablation_solvers
        or args.ablation_profiles
        or args.ablation_seeds
    )
    resolved_auto_adaptive = (
        (not is_ablation_grid) if (args.auto_adaptive is None) else bool(args.auto_adaptive)
    )
    resolved_eval_dual_clap = (
        bool(args.eval_clap) if (args.eval_dual_clap is None) else bool(args.eval_dual_clap)
    )

    base = RunConfig(
        prompt=sanitize_prompt_text(args.prompt),
        lyrics=lyrics_text,
        duration=args.duration,
        seed=args.seed,
        bpm=args.bpm,
        key_scale=args.key_scale,
        time_signature=args.time_signature,
        vocal_language=args.vocal_language,
        instrumental=bool(args.instrumental),
        auto_structure=bool(args.auto_structure),
        auto_structure_mode=str(args.auto_structure_mode),
        auto_hiragana=not bool(args.no_auto_hiragana),
        lm_variant=args.lm_variant,
        lm_precision=args.lm_precision,
        lm_backend=args.lm_backend,
        lm_gguf_path=args.lm_gguf_path,
        lm_static_cache=bool(args.lm_static_cache),
        lm_temperature=args.lm_temperature,
        lm_top_p=args.lm_top_p,
        lm_cfg_scale=args.lm_cfg,
        lm_rep_penalty=float(args.lm_rep_penalty),
        best_of_n=args.best_of_n,
        model_variant=args.model_variant,
        dit_precision=args.dit_precision,
        solver=args.solver,
        solver_eta=float(args.solver_eta),
        steps=args.steps,
        guidance=args.guidance,
        shift=args.shift,
        cfg_type=args.cfg_type,
        cfg_interval=args.cfg_interval,
        teacache_thresh=float(args.teacache_thresh),
        refine=bool(args.refine),
        refine_denoise=args.refine_denoise,
        refine_steps=args.refine_steps,
        reference_audio=args.reference_audio,
        remix_mode=args.remix_mode,
        remix_strength=args.remix_strength,
        vae_variant=str(args.vae_variant),
        vae_path=args.vae_path,
        pp_vae_variant=str(args.pp_vae_variant),
        pp_vae_mix=float(args.pp_vae_mix),
        pp_vae_path=args.pp_vae_path,
        mix_polish=bool(args.mix_polish),
        master_profile=args.master_profile,
        save_stems=bool(args.save_stems),
        skip_stems=bool(args.skip_stems),
        auto_adaptive=resolved_auto_adaptive,
        benchmark=bool(args.benchmark),
        eval_clap=bool(args.eval_clap),
        eval_dual_clap=resolved_eval_dual_clap,
        keep_wavefront_cache=bool(args.keep_wavefront_cache),
        checkpoints_dir=Path(args.checkpoints_dir),
        output_dir=Path(args.output_dir),
        benchmark_dir=Path(args.benchmark_dir),
        device_index=args.device_index,
        allow_download=not bool(args.no_download),
    )

    if args.batch_config:
        raw_list = json.loads(Path(args.batch_config).read_text(encoding="utf-8"))
        if not isinstance(raw_list, list):
            raise ValueError("--batch-config must contain a JSON array of run override objects.")
        runs: List[RunConfig] = []
        valid_fields = set(RunConfig.__dataclass_fields__.keys())
        for entry in raw_list:
            overrides = {k: v for k, v in entry.items() if k in valid_fields}
            if "prompt" in overrides and overrides["prompt"] is not None:
                overrides["prompt"] = sanitize_prompt_text(str(overrides["prompt"]))
            for path_key in ("checkpoints_dir", "output_dir", "benchmark_dir"):
                if path_key in overrides and overrides[path_key] is not None:
                    overrides[path_key] = Path(overrides[path_key])
            runs.append(replace(base, **overrides))
        return runs

    variants = args.ablation_variants or [base.model_variant]
    solvers = args.ablation_solvers or [base.solver]
    profiles = args.ablation_profiles or [base.master_profile]
    seeds = args.ablation_seeds or [base.seed]

    return [
        replace(base, model_variant=v, solver=s, master_profile=p, seed=sd)
        for v, s, p, sd in itertools.product(variants, solvers, profiles, seeds)
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    runs = _expand_run_configs(args)
    for run_cfg in runs:
        if not run_cfg.prompt.strip():
            parser.error("--prompt is required (either via CLI flag or inside --batch-config/--batch-presets).")

    use_wavefront = (
        (len(runs) > 1 or bool(args.batch_config) or bool(args.resume_batch_id))
        if (args.wavefront_batch is None)
        else bool(args.wavefront_batch)
    )

    if use_wavefront:
        first_cfg = runs[0]
        pipe = CustomACEStepPipeline(
            checkpoints_root=Path(first_cfg.checkpoints_dir),
            device_index=first_cfg.device_index,
            benchmark_dir=first_cfg.benchmark_dir,
        )
        runner = WavefrontBatchRunner(
            pipeline=pipe,
            cache_root=Path(first_cfg.benchmark_dir) / "wavefront_cache",
            benchmark_logger=BenchmarkLogger(benchmark_dir=first_cfg.benchmark_dir),
        )
        wf_items = [
            WavefrontJobItem(
                req=_build_synthesis_request(rc, compute_clap=rc.eval_clap)[0],
                item_idx=i,
                label=f"item_{i:03d}_seed{rc.seed}",
            )
            for i, rc in enumerate(runs)
        ]
        eval_clap_any = any(bool(rc.eval_clap) for rc in runs)
        eval_dual_any = any(bool(rc.eval_clap and rc.eval_dual_clap) for rc in runs)
        log_bench_any = any(bool(rc.benchmark) for rc in runs)
        logger.info(
            "=== Launching Stage-Coalesced Wavefront Batch (%d run(s), eval_clap=%s, dual_clap=%s, resume_id=%s) ===",
            len(wf_items),
            eval_clap_any,
            eval_dual_any,
            args.resume_batch_id or "<new>",
        )
        wf_res = runner.run_batch(
            items=wf_items,
            batch_id=args.resume_batch_id,
            resume=True,
            eval_clap=eval_clap_any,
            eval_dual_clap=eval_dual_any,
            keep_cache=bool(first_cfg.keep_wavefront_cache),
            log_to_benchmarks=log_bench_any,
        )
        for rec in wf_res.telemetry_records:
            print(format_telemetry_table(rec))
        print(
            f"\n[Wavefront Batch Complete] batch_id={wf_res.batch_id} | items={len(wf_res.results)} | "
            f"model_loads={wf_res.total_model_loads} (saved ~{wf_res.estimated_loads_saved} loads, "
            f"purges={wf_res.total_vram_purges}) | "
            f"waves=({wf_res.wave1_wall_s:.2f}s, {wf_res.wave2_wall_s:.2f}s, "
            f"{wf_res.wave3_wall_s:.2f}s, {wf_res.wave4_wall_s:.2f}s) | "
            f"total_wall={wf_res.total_batch_wall_s:.2f}s"
        )
        return 0

    for idx, run_cfg in enumerate(runs, start=1):
        if len(runs) > 1:
            logger.info("=== Sequential Batch Ablation Run %d/%d ===", idx, len(runs))
        run_consolidated_pipeline(run_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
