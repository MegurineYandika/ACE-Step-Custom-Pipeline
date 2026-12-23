"""Custom Stage-Wise Offloaded ACE-Step 1.5 (2B Non-Distilled) Inference Pipeline.

Architecture & Confounding-Variable-Locked Lifecycle:
  Checkpoint Guard:
      STRICTLY enforces 2B non-distilled backbones (`acestep-v15-sft` or `acestep-v15-base`, ~4.7 GB bf16).
      Explicitly rejects `turbo` (distilled trajectories invalidate ODE order analysis) and `xl` (4B > 7.2 GB VRAM).
  Stage 1 (Executed ONCE per (prompt, lyrics, duration, seed) — Confounding-Variable Lock):
      [Optional 1a] Deterministic Qwen3 5Hz LM Planner (`acestep-5Hz-lm-0.6B`, bf16) -> PURGE
      [Stage 1b]    Dual CPU Tokenization + `Qwen3-Embedding-0.6B` (bf16) -> PURGE
      [Optional 1c] `AutoencoderOobleck` Encoder ONLY (Repaint mode) -> PURGE
      [Stage 1d]    `AceStepV15ConditioningBundle` (encoder + 5Hz->25Hz detokenizer) -> cache bf16 latents -> PURGE
  Stage 2 (DiT ODE Solver Sweep):
      Stream ONLY `AceStepV15DiTBackbone` (`decoder.*`, ~4.1 GB bf16) to CUDA with Enforced SDPA
      -> Run selected Order 1/2/3 Flow-Matching ODE Solver (`euler`, `heun`, `midpoint`, `ralston`,
         `ab2`, `dpmpp_2m`, `rk3`, `ab3`) -> Free solver bf16 buffers -> PURGE DiT Backbone
  Stage 3 (Acoustic Reconstruction):
      Stream ONLY `AutoencoderOobleck` Decoder (bf16, tiled CPU-offloaded) -> Save 48 kHz `.wav`/`.flac` -> PURGE
  Stage 4 (Post-Purge Evaluation):
      Acoustic quality proxies (CPU) + optional Ephemeral CLAP Score (`laion/larger_clap_music`, GPU -> PURGE)
      -> Persist to `benchmarks/thesis_experiments.csv` & `.json` + Blind MOS Bundle export.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download

from src.adaptive_controller import (
    OnTheGoDenoisingGuard,
    OnTheGoLoopDetector,
    probe_and_route_post_vae,
    resolve_initial_adaptive_plan,
    sanitize_clap_positive_prompt,
)
from src.attention import configure_global_sdpa_backends, verify_sdpa_backends
from src.benchmark import (
    CLAP_MODEL_ID,
    CLAP_SAFETENSORS_REVISION,
    ExperimentLogger,
    ExperimentRecord,
    LARGER_CLAP_MUSIC_MODEL_ID,
    LARGER_CLAP_MUSIC_REVISION,
    compute_acoustic_proxies,
    compute_clap_score_ephemeral,
    compute_clap_windowed_ephemeral,
    compute_larger_clap_music_ephemeral,
    load_clap_model_pair,
    score_clap_windows_with_loaded,
    set_deterministic_seed,
)
from src.memory_manager import (
    VRAM_CEILING_MB,
    bf16_autocast_context,
    configure_hardware_environment,
    enforce_vram_ceiling,
    get_memory_snapshot,
    purge_memory,
    reset_peak_vram_stats,
    stream_safetensors_to_dit_with_mode,
    stream_safetensors_to_module_bf16,
)
from src.dsp_polish import apply_studio_mix_polish
from src.models.acoustic import AcousticVAEV15
from src.postprocess.stem_mastering import (
    MASTER_PROFILES,
    separate_and_master_stage3,
    separate_and_master_stage3_coalesced,
)
from src.stemmer import StemSeparationResult, separate_audio_6stems
from src.models.dit_v15 import (
    AceStepV15Config,
    AceStepV15DiTBackbone,
    TeaCacheState,
    V15_DIT_KEY_PREFIXES,
)
from src.scheduler import (
    FlowMatchingODESampler,
    SUPPORTED_SOLVERS,
    build_shifted_schedule_v15,
    compute_steps_for_nfe_budget,
)
from src.tokenizer import (
    ACE15ConditioningEngine,
    ConditioningPlanCache,
    FiveHzLMPlanner,
    build_plan_cache_key,
    sanitize_prompt_text,
)

logger = logging.getLogger("acestep.pipeline")

# Strictly Non-Distilled MIT-licensed ACE-Step 1.5 Checkpoints (2B & 4B XL; `turbo` excluded)
ALLOWED_DIT_VARIANTS: Dict[str, str] = {
    "acestep-v15-sft": "ACE-Step/acestep-v15-sft",
    "acestep-v15-base": "ACE-Step/acestep-v15-base",
    "acestep-v15-xl-sft": "ACE-Step/acestep-v15-xl-sft",
    "acestep-v15-xl-base": "ACE-Step/acestep-v15-xl-base",
}
DEFAULT_DIT_VARIANT = "acestep-v15-sft"
MAIN_CORE_REPO = "ACE-Step/Ace-Step1.5"

# 5Hz LM Planner Variants (lazy-downloaded on first use)
ALLOWED_LM_VARIANTS: Dict[str, Tuple[str, Optional[List[str]]]] = {
    "acestep-5Hz-lm-0.6B": ("ACE-Step/acestep-5Hz-lm-0.6B", None),
    "acestep-5Hz-lm-1.7B": ("ACE-Step/Ace-Step1.5", ["acestep-5Hz-lm-1.7B/*"]),
    "acestep-5Hz-lm-4B": ("ACE-Step/acestep-5Hz-lm-4B", None),
}
DEFAULT_LM_VARIANT = "acestep-5Hz-lm-0.6B"
DEFAULT_LM_REPO = "ACE-Step/acestep-5Hz-lm-0.6B"

SUPPORTED_DIT_RENDER_MODES: Tuple[str, ...] = ("auto", "fp8", "int8", "bf16", "nf4", "bf16_block_offload")
SUPPORTED_LM_RENDER_MODES: Tuple[str, ...] = ("auto", "fp8", "bf16", "4bit_nf4")

ALLOWED_VAE_VARIANTS: Dict[str, Dict[str, str]] = {
    "default": {
        "label": "Default Oobleck VAE (Safetensors — Baseline)",
        "subdir": "vae",
        "repo": "ACE-Step/Ace-Step1.5",
        "pattern": "vae/*",
    },
    "scragvae": {
        "label": "ScragVAE (Safetensors — Enhanced HF & Transients)",
        "subdir": "vae_scrag",
        "repo": "scragnog/Ace-Step-1.5-ScragVAE",
        "pattern": "*.safetensors,config.json",
    },
    "scragvae_gguf": {
        "label": "ScragVAE (GGUF BF16 — Enhanced HF & Transients)",
        "subdir": "vae_scrag",
        "repo": "scragnog/Ace-Step-1.5-ScragVAE",
        "filename": "scragvae-BF16.gguf",
    },
}
DEFAULT_VAE_VARIANT = "default"

ALLOWED_PP_VAE_VARIANTS: Dict[str, str] = {
    "none": "Off (Bypass Stage 3B PP-VAE)",
    "hotstep_pp_vae_f32": "HOT-Step-PP-VAE (GGUF F32 — Highest Precision)",
    "hotstep_pp_vae_f16": "HOT-Step-PP-VAE (GGUF F16 — Faster / Compact)",
    "safetensors": "Custom Local PP-VAE (.safetensors + config.json)",
}
DEFAULT_PP_VAE_VARIANT = "none"

REMIX_MODE_STYLE_COVER = "Style Cover (Full Steps, No Stutter)"
REMIX_MODE_SDEDIT = "Timbral SDEdit (Envelope Lock)"
SUPPORTED_REMIX_MODES: Tuple[str, ...] = (REMIX_MODE_STYLE_COVER, REMIX_MODE_SDEDIT)


def is_xl_dit_variant(variant: str) -> bool:
    low = (variant or "").strip().lower()
    return "xl" in low or "4b" in low


def is_4b_lm_variant(variant: str) -> bool:
    low = (variant or "").strip().lower()
    return "4b" in low


def validate_dit_variant(variant: str) -> str:
    """Enforce non-distilled checkpoint policy (allows 2B & 4B XL; strictly rejects `turbo`)."""
    norm = (variant or DEFAULT_DIT_VARIANT).strip()
    lower = norm.lower()
    if "turbo" in lower:
        raise ValueError(
            f"Checkpoint '{variant}' is strictly excluded: distilled turbo trajectories invalidate "
            "multi-step Order 1/2/3 ODE convergence analysis. Use 2B ('acestep-v15-sft'/'base') or 4B XL ('acestep-v15-xl-sft'/'base')."
        )
    if norm not in ALLOWED_DIT_VARIANTS:
        raise ValueError(
            f"Unsupported DiT variant '{variant}'. Allowed non-distilled variants: {list(ALLOWED_DIT_VARIANTS.keys())}"
        )
    return norm


def validate_lm_variant(variant: str) -> str:
    norm = (variant or DEFAULT_LM_VARIANT).strip()
    if norm not in ALLOWED_LM_VARIANTS:
        raise ValueError(
            f"Unsupported 5Hz LM variant '{variant}'. Allowed variants: {list(ALLOWED_LM_VARIANTS.keys())}"
        )
    return norm


def resolve_dit_render_mode(
    dit_variant: str,
    requested_mode: str = "auto",
    total_vram_mb: float = 8192.0,
) -> str:
    """Resolve effective DiT render mode with 8 GB VRAM safety guard."""
    variant = validate_dit_variant(dit_variant)
    mode = (requested_mode or "auto").strip().lower()
    if mode not in SUPPORTED_DIT_RENDER_MODES:
        raise ValueError(
            f"Unsupported DiT render mode '{requested_mode}'. Valid: {SUPPORTED_DIT_RENDER_MODES}"
        )
    if mode == "auto":
        return "fp8" if is_xl_dit_variant(variant) else "bf16"
    if is_xl_dit_variant(variant) and mode == "bf16" and 0.0 < total_vram_mb < 10240.0:
        raise ValueError(
            f"4B XL DiT ('{variant}') requires ~8.0-8.8 GB VRAM in native 'bf16', which exceeds the "
            f"7.2 GB RTX 4060 safety ceiling (detected {total_vram_mb:.0f} MB VRAM). "
            "Choose 'auto' (FP8 W8A16, ~3.9 GB), 'fp8', 'int8', 'nf4' (~2.8 GB), or 'bf16_block_offload' (exact bf16 via 32 GB RAM)."
        )
    return mode


def resolve_lm_render_mode(
    lm_variant: str,
    requested_mode: str = "auto",
    total_vram_mb: float = 8192.0,
) -> str:
    """Resolve effective 5Hz LM render mode with 8 GB VRAM safety guard."""
    variant = validate_lm_variant(lm_variant)
    mode = (requested_mode or "auto").strip().lower()
    if mode not in SUPPORTED_LM_RENDER_MODES:
        raise ValueError(
            f"Unsupported LM render mode '{requested_mode}'. Valid: {SUPPORTED_LM_RENDER_MODES}"
        )
    if mode == "auto":
        return "fp8" if is_4b_lm_variant(variant) else "bf16"
    # Native 4B 'bf16' (~7.85 GB) is served via exact-BF16 layerwise CPU->GPU streaming
    # (`install_layerwise_cpu_streaming`, ~6.0 GB isolated resident budget) so it stays under the 7.2 GB ceiling.
    return mode


# ---------------------------------------------------------------------------
# ACE-Step 1.5 Guidance (APG / Standard CFG)
# ---------------------------------------------------------------------------
class MomentumBuffer:
    def __init__(self, momentum: float = -0.75):
        self.momentum = momentum
        self.running_average: Optional[torch.Tensor] = None

    def update(self, update_value: torch.Tensor) -> torch.Tensor:
        if self.running_average is None:
            self.running_average = update_value.detach()
        else:
            self.running_average = (update_value + self.momentum * self.running_average).detach()
        return self.running_average

    def reset(self) -> None:
        self.running_average = None


def _apg_project_v15(v0: torch.Tensor, v1: torch.Tensor, dims: Sequence[int] = (1,)) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = v0.dtype
    v0_d = v0.double()
    v1_d = F.normalize(v1.double(), dim=list(dims))
    v0_parallel = (v0_d * v1_d).sum(dim=list(dims), keepdim=True) * v1_d
    v0_orthogonal = v0_d - v0_parallel
    out_p, out_o = v0_parallel.to(dtype=dtype), v0_orthogonal.to(dtype=dtype)
    del v0_d, v1_d, v0_parallel, v0_orthogonal
    return out_p, out_o


def apg_forward_v15(
    pred_cond: torch.Tensor,
    pred_uncond: torch.Tensor,
    guidance_scale: float,
    momentum_buffer: Optional[MomentumBuffer] = None,
    eta: float = 0.0,
    norm_threshold: float = 2.5,
    dims: Sequence[int] = (1,),
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        diff = pred_cond - pred_uncond
        if momentum_buffer is not None:
            diff = momentum_buffer.update(diff)
        if norm_threshold > 0:
            ones = torch.ones_like(diff)
            diff_norm = diff.norm(p=2, dim=list(dims), keepdim=True)
            scale_factor = torch.minimum(ones, norm_threshold / diff_norm)
            diff = diff * scale_factor
            del ones, diff_norm, scale_factor
        diff_parallel, diff_orthogonal = _apg_project_v15(diff, pred_cond, dims=dims)
        out = pred_cond + (guidance_scale - 1.0) * (diff_orthogonal + eta * diff_parallel)
        return out.to(dtype=pred_cond.dtype)


def cfg_forward_v15(cond_output: torch.Tensor, uncond_output: torch.Tensor, guidance_scale: float) -> torch.Tensor:
    return (uncond_output + float(guidance_scale) * (cond_output - uncond_output)).to(dtype=cond_output.dtype)


def parse_cfg_interval(cfg_interval: Optional[str]) -> Tuple[float, float, str]:
    """Parse `--cfg-interval` string `'start,end'` into `(start, end, normalized_str)` in `[0.0, 1.0]`."""
    raw = (cfg_interval or "0.0,1.0").strip()
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Invalid cfg_interval '{cfg_interval}'. Expected 'start,end' (e.g. '0.0,0.65').")
    start = max(0.0, min(1.0, float(parts[0])))
    end = max(0.0, min(1.0, float(parts[1])))
    if start > end:
        raise ValueError(f"Invalid cfg_interval '{cfg_interval}': start ({start}) must be <= end ({end}).")
    return start, end, f"{start},{end}"


# ---------------------------------------------------------------------------
# Request & Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class SynthesisRequest:
    prompt_tags: str
    lyrics: str = ""
    duration_seconds: float = 30.0
    solver_name: str = "heun"
    solver_eta: float = 0.10
    num_inference_steps: int = 32
    guidance_scale: float = 7.0
    timestep_shift: float = 3.0
    seed: int = 42
    dit_variant: str = DEFAULT_DIT_VARIANT
    dit_render_mode: str = "auto"
    lm_variant: str = DEFAULT_LM_VARIANT
    lm_render_mode: str = "auto"
    lm_backend: str = "hf"
    lm_gguf_path: Optional[str] = None
    lm_static_cache: bool = True
    lm_best_of_n: int = 1
    lm_temperature: float = 0.85
    lm_top_p: float = 0.90
    lm_cfg_scale: float = 2.0
    lm_repetition_penalty: float = 1.12
    cfg_type: str = "apg"
    cfg_interval_start: float = 0.0
    cfg_interval_end: float = 1.0
    cfg_interval: str = "0.0,1.0"
    teacache_thresh: float = 0.0
    use_lm_planner: bool = True
    compute_clap: bool = True
    eval_dual_clap: bool = True
    negative_prompt: str = ""
    execution_mode: str = "sequential"
    batch_id: str = ""
    batch_wall_clock_s: float = 0.0
    # Two-Stage Selective Refinement (runs in-place while DiT is already resident on CUDA)
    refine: bool = False
    refine_denoise: float = 0.20
    refine_steps: int = 0
    bpm: Optional[int] = None
    key_scale: Optional[str] = None
    time_signature: Optional[str] = None
    vocal_language: Optional[str] = None
    audio_format: str = "wav"
    budget_mode: str = "single"
    # Audio Repaint / Inpainting controls
    repaint_enable: bool = False
    src_audio_path: Optional[str] = None
    repaint_start_sec: float = 0.0
    repaint_end_sec: float = 10.0
    repaint_injection_ratio: float = 0.5
    # Audio-to-Audio Remix / Cover Mode controls
    reference_audio_path: Optional[str] = None
    remix_strength: float = 0.80
    remix_mode: str = REMIX_MODE_STYLE_COVER
    # First-class Instrumental Mode (overrides lyrics with canonical [Instrumental] + vocal-suppression CFG)
    instrumental: bool = False
    # Suno-style Auto-Adapt Song Structure blueprint when Instrumental Mode is enabled
    auto_structure: bool = True
    # Structure planner backend: "instruct" (Stage 0 Qwen3-1.7B), "lm_two_step" (Stage 1a 5Hz-LM), "template" (CPU), "off"
    auto_structure_mode: str = "instruct"
    # Optional CPU-only Japanese Auto-Hiragana pre-processor (active when vocal_language == "ja")
    auto_hiragana: bool = True
    # Optional Stage 3A VAE decoder selection (`default`, `scragvae`, `scragvae_gguf`) & custom path
    vae_variant: str = DEFAULT_VAE_VARIANT
    vae_custom_path: Optional[str] = None
    # Optional Stage 3B Post-Process VAE round-trip refiner (`HOT-Step-CPP-PP-VAE`)
    pp_vae_enable: bool = False
    pp_vae_variant: str = DEFAULT_PP_VAE_VARIANT
    pp_vae_mix: float = 1.0
    pp_vae_dir: Optional[str] = None
    # Optional Studio Mix Polish DSP post-processor (default OFF for raw thesis baseline parity)
    mix_polish: bool = False
    # Optional Stage 3 Dual-Profile Stem-Aware Mastering (`none`, `rock_warmth`, `clean_air`)
    master_profile: str = "none"
    # Optional Ephemeral 6-Stem Separation (`htdemucs_6s`) after Stage 3 purge
    separate_stems: bool = False
    skip_stems: bool = False
    # Zero-VRAM 3-Checkpoint Closed-Loop On-the-Go Adaptive Controller
    auto_adaptive: bool = True
    allow_download: bool = True
    output_dir: str = "outputs"


@dataclass
class SynthesisResult:
    audio_path: str
    sample_rate: int
    record: ExperimentRecord
    stage_telemetry: Dict[str, Dict[str, object]]
    stem_result: Optional[StemSeparationResult] = None
    adaptive_telemetry: Dict[str, Any] = field(default_factory=dict)


class CustomACEStepPipeline:
    """ACE-Step 1.5 (2B Non-Distilled) Stage-Offloaded Pipeline with LM Planner Caching."""

    def __init__(
        self,
        checkpoints_root: Optional[str | Path] = None,
        device_index: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        benchmark_dir: str | Path = "benchmarks",
    ):
        self.hardware_info = configure_hardware_environment(omp_threads=8, device_index=device_index)
        self.sdpa_flags = configure_global_sdpa_backends(disable_math_fallback=True)
        self.device = torch.device(f"cuda:{device_index}") if torch.cuda.is_available() else torch.device("cpu")
        self.dtype = dtype if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.checkpoints_root = Path(
            checkpoints_root
            or os.environ.get("ACESTEP_CHECKPOINTS_DIR")
            or (Path("checkpoints") / "ace-step-1.5")
        )
        self.benchmark_logger = ExperimentLogger(benchmark_dir=benchmark_dir)

        # Single-entry bf16 LM Planner + Conditioning Cache (Confounding-Variable Lock)
        self._cached_plan: Optional[ConditioningPlanCache] = None
        self._cached_repaint_src: Optional[torch.Tensor] = None
        self._cached_ref_latents: Optional[torch.Tensor] = None

    def clear_plan_cache(self) -> None:
        if self._cached_plan is not None:
            self._cached_plan.release()
            self._cached_plan = None
        self._cached_repaint_src = None
        self._cached_ref_latents = None
        purge_memory("plan_cache_clear", device=self.device, log=False)

    def resolve_v15_checkpoints(
        self,
        dit_variant: str = DEFAULT_DIT_VARIANT,
        allow_download: bool = True,
        lm_variant: str = DEFAULT_LM_VARIANT,
        use_lm_planner: bool = True,
        vae_variant: str = DEFAULT_VAE_VARIANT,
        vae_custom_path: Optional[str] = None,
    ) -> Dict[str, Path]:
        """Resolve or lazy-download selected MIT-licensed ACE-Step 1.5 components (2B/4B XL, LM, and VAE)."""
        variant = validate_dit_variant(dit_variant)
        lm_var = validate_lm_variant(lm_variant)
        vae_key = (vae_variant or DEFAULT_VAE_VARIANT).strip().lower()
        if vae_key not in ALLOWED_VAE_VARIANTS:
            vae_key = DEFAULT_VAE_VARIANT
        root = self.checkpoints_root

        # Resolve Stage 3A VAE path without overwriting default `checkpoints/ace-step-1.5/vae`
        if vae_custom_path and str(vae_custom_path).strip():
            vae_path = Path(str(vae_custom_path).strip())
        elif vae_key == "scragvae":
            vae_path = root / "vae_scrag"
        elif vae_key == "scragvae_gguf":
            vae_path = root / "vae_scrag" / "scragvae-BF16.gguf"
        else:
            vae_path = root / "vae"

        paths = {
            "dit": root / variant,
            "vae": vae_path,
            "vae_default": root / "vae",
            "text_encoder": root / "Qwen3-Embedding-0.6B",
            "lm_5hz": root / lm_var,
        }

        def _has_weights(d: Path) -> bool:
            if d.is_file() and d.suffix.lower() in (".safetensors", ".gguf", ".bin"):
                return True
            return d.is_dir() and (
                any(d.glob("*.safetensors")) or any(d.glob("*.bin")) or any(d.glob("*.gguf"))
            )

        if not allow_download:
            missing = [k for k in ("dit", "vae", "text_encoder") if not _has_weights(paths[k])]
            if missing:
                raise FileNotFoundError(
                    f"ACE-Step 1.5 checkpoints missing ({missing}) under {root}."
                )
            return paths

        root.mkdir(parents=True, exist_ok=True)

        # 1. Selectively pull ONLY `vae/*` and `Qwen3-Embedding-0.6B/*` from ACE-Step/Ace-Step1.5 (NO turbo!)
        if not _has_weights(paths["vae_default"]) or not _has_weights(paths["text_encoder"]):
            logger.info("Downloading ACE-Step 1.5 core components (vae + Qwen3-Embedding-0.6B) -> %s", root)
            snapshot_download(
                repo_id=MAIN_CORE_REPO,
                local_dir=str(root),
                allow_patterns=["vae/*", "Qwen3-Embedding-0.6B/*"],
            )

        # 1b. Lazy-download ScragVAE (Safetensors or GGUF BF16) ONLY when explicitly requested
        if not vae_custom_path and vae_key in ("scragvae", "scragvae_gguf"):
            scrag_dir = root / "vae_scrag"
            scrag_repo = ALLOWED_VAE_VARIANTS[vae_key]["repo"]
            if vae_key == "scragvae" and not (scrag_dir.is_dir() and any(scrag_dir.glob("*.safetensors"))):
                logger.info("Lazy-downloading ScragVAE (safetensors) from %s -> %s", scrag_repo, scrag_dir)
                scrag_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id=scrag_repo,
                    local_dir=str(scrag_dir),
                    allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
                )
            elif vae_key == "scragvae_gguf" and not (scrag_dir / "scragvae-BF16.gguf").is_file():
                from huggingface_hub import hf_hub_download

                logger.info("Lazy-downloading ScragVAE GGUF BF16 from %s -> %s", scrag_repo, scrag_dir)
                scrag_dir.mkdir(parents=True, exist_ok=True)
                hf_hub_download(
                    repo_id=scrag_repo,
                    filename="scragvae-BF16.gguf",
                    local_dir=str(scrag_dir),
                )
                # Ensure config.json is alongside the GGUF file if absent
                if not (scrag_dir / "config.json").is_file():
                    hf_hub_download(
                        repo_id=scrag_repo,
                        filename="config.json",
                        local_dir=str(scrag_dir),
                    )

        # 2. Lazy-download ONLY the chosen non-distilled DiT (`2B` or `4B XL`)
        if not _has_weights(paths["dit"]):
            dit_repo = ALLOWED_DIT_VARIANTS[variant]
            logger.info("Lazy-downloading Non-Distilled DiT (%s) -> %s", dit_repo, paths["dit"])
            snapshot_download(repo_id=dit_repo, local_dir=str(paths["dit"]))

        # 3. Lazy-download ONLY the chosen 5Hz LM Planner when LM planning is actually enabled
        if use_lm_planner and not _has_weights(paths["lm_5hz"]):
            lm_repo, lm_patterns = ALLOWED_LM_VARIANTS[lm_var]
            if lm_patterns:
                logger.info("Lazy-downloading 5Hz LM Planner (%s %s) -> %s", lm_repo, lm_patterns, root)
                snapshot_download(
                    repo_id=lm_repo,
                    local_dir=str(root),
                    allow_patterns=lm_patterns,
                )
            else:
                logger.info("Lazy-downloading 5Hz LM Planner (%s) -> %s", lm_repo, paths["lm_5hz"])
                snapshot_download(repo_id=lm_repo, local_dir=str(paths["lm_5hz"]))

        return paths

    def _load_dit_backbone(self, dit_dir: Path, render_mode: str = "bf16") -> AceStepV15DiTBackbone:
        """Stream ONLY `decoder.*` from 2B or 4B XL safetensors using the resolved render mode."""
        cfg = AceStepV15Config.from_checkpoint_dir(dit_dir)
        with init_empty_weights():
            dit = AceStepV15DiTBackbone(cfg)
        scale_tag = "4b_xl" if cfg.is_xl else "2b"
        stream_safetensors_to_dit_with_mode(
            dit,
            checkpoint_dir=dit_dir,
            device=self.device,
            dtype=self.dtype,
            render_mode=render_mode,
            key_filter=lambda k: k.startswith(V15_DIT_KEY_PREFIXES),
            tag=f"stage2_v15_dit_{scale_tag}_{render_mode}",
        )
        dit.eval()
        dit.requires_grad_(False)
        return dit

    def _load_dit_backbone_bf16(self, dit_dir: Path) -> AceStepV15DiTBackbone:
        """Backward-compatible helper loading `decoder.*` in native bf16."""
        return self._load_dit_backbone(dit_dir, render_mode="bf16")

    @torch.no_grad()
    def _ensure_conditioning_plan(
        self,
        req: SynthesisRequest,
        paths: Dict[str, Path],
        force_recompute: bool = False,
        resolved_lm_render_mode: str = "bf16",
        loop_detector: Optional[OnTheGoLoopDetector] = None,
    ) -> Tuple[ConditioningPlanCache, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Confounding-Variable Lock: compute LM planner + conditioning ONCE per tuple & cache in bf16."""
        is_remix_req = (not req.repaint_enable) and bool(req.reference_audio_path)
        # Enforce strict 240s ACE-Step 1.5 ceiling before Stage 1 VAE encoding in Remix mode
        effective_duration = (
            min(float(req.duration_seconds), float(AcousticVAEV15.MAX_DURATION_SECONDS))
            if is_remix_req
            else float(req.duration_seconds)
        )
        if is_remix_req and float(req.duration_seconds) > float(AcousticVAEV15.MAX_DURATION_SECONDS):
            logger.info(
                "Remix Duration Clamped: requested %.1fs exceeds ACE-Step 1.5 ceiling -> trimmed to %.1fs BEFORE Stage 1 VAE encoding.",
                float(req.duration_seconds),
                effective_duration,
            )

        cache_key = build_plan_cache_key(
            prompt_tags=req.prompt_tags,
            lyrics=req.lyrics,
            duration_seconds=effective_duration,
            seed=req.seed,
            dit_variant=req.dit_variant,
            use_lm_planner=req.use_lm_planner,
            bpm=req.bpm,
            key_scale=req.key_scale,
            time_signature=req.time_signature,
            vocal_language=req.vocal_language,
            repaint_enable=req.repaint_enable,
            src_audio_path=req.src_audio_path,
            repaint_start_sec=req.repaint_start_sec,
            repaint_end_sec=req.repaint_end_sec,
            reference_audio_path=req.reference_audio_path,
            instrumental=req.instrumental,
            auto_structure=req.auto_structure,
            auto_structure_mode=req.auto_structure_mode,
            auto_hiragana=req.auto_hiragana,
            lm_variant=req.lm_variant,
            lm_render_mode=resolved_lm_render_mode,
            lm_best_of_n=req.lm_best_of_n,
            lm_temperature=req.lm_temperature,
            lm_top_p=req.lm_top_p,
            lm_cfg_scale=req.lm_cfg_scale,
            lm_repetition_penalty=req.lm_repetition_penalty,
            auto_adaptive=bool(req.auto_adaptive),
            negative_prompt=req.negative_prompt,
        )
        if not force_recompute and self._cached_plan is not None and self._cached_plan.cache_key == cache_key:
            logger.info("Confounding-Variable Lock HIT: reusing cached bf16 LM plan & conditioning (%s).", cache_key)
            return self._cached_plan, self._cached_repaint_src, self._cached_ref_latents

        # Release stale cache before building new plan
        self.clear_plan_cache()

        src_latents_25hz: Optional[torch.Tensor] = None
        ref_latents_25hz: Optional[torch.Tensor] = None
        if req.repaint_enable and req.src_audio_path and os.path.exists(req.src_audio_path):
            vae = AcousticVAEV15(paths["vae"], device=self.device, dtype=self.dtype)
            src_latents_25hz = vae.encode_audio_to_latents(req.src_audio_path)
            del vae
        elif is_remix_req and req.reference_audio_path:
            if not os.path.exists(req.reference_audio_path):
                raise FileNotFoundError(
                    f"Reference audio file not found: {req.reference_audio_path}"
                )
            vae = AcousticVAEV15(paths["vae"], device=self.device, dtype=self.dtype)
            ref_latents_25hz = vae.encode_audio_to_latents(
                req.reference_audio_path,
                target_duration_seconds=effective_duration,
                purge_tag="stage1_oobleck_encoder",
            )
            del vae

        cond_engine = ACE15ConditioningEngine(
            text_encoder_dir=paths["text_encoder"],
            dit_checkpoint_dir=paths["dit"],
            lm_checkpoint_dir=paths["lm_5hz"] if req.use_lm_planner else None,
            device=self.device,
            dtype=self.dtype,
            lm_render_mode=resolved_lm_render_mode,
            lm_static_cache=bool(req.lm_static_cache),
            lm_backend=req.lm_backend,
            lm_gguf_path=req.lm_gguf_path,
        )
        plan = cond_engine.build_conditioning_plan(
            cache_key=cache_key,
            prompt_tags=req.prompt_tags,
            lyrics=req.lyrics,
            duration_seconds=effective_duration,
            seed=req.seed,
            use_lm_planner=req.use_lm_planner,
            bpm=req.bpm,
            key_scale=req.key_scale,
            time_signature=req.time_signature,
            vocal_language=req.vocal_language,
            repaint_enable=req.repaint_enable,
            src_latents_25hz=src_latents_25hz,
            repaint_start_sec=req.repaint_start_sec,
            repaint_end_sec=req.repaint_end_sec,
            ref_latents_25hz=ref_latents_25hz,
            instrumental=req.instrumental,
            auto_structure=req.auto_structure,
            auto_structure_mode=req.auto_structure_mode,
            auto_hiragana=req.auto_hiragana,
            lm_best_of_n=req.lm_best_of_n,
            lm_temperature=req.lm_temperature,
            lm_top_p=req.lm_top_p,
            lm_cfg_scale=req.lm_cfg_scale,
            lm_repetition_penalty=req.lm_repetition_penalty,
            loop_detector=loop_detector,
            negative_prompt=req.negative_prompt,
        )
        del cond_engine

        self._cached_plan = plan
        self._cached_repaint_src = src_latents_25hz
        self._cached_ref_latents = ref_latents_25hz
        return plan, src_latents_25hz, ref_latents_25hz

    @torch.inference_mode()
    def generate(
        self,
        req: SynthesisRequest,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        keep_plan_cache: bool = False,
        telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> SynthesisResult:
        """Execute full end-to-end ACE-Step 1.5 synthesis with strict RAM/VRAM telemetry & CLAP scoring."""
        req = replace(req, prompt_tags=sanitize_prompt_text(req.prompt_tags))
        adaptive_enabled = bool(req.auto_adaptive)
        rhythm_conflict_detected = False
        adaptive_init: Dict[str, Any] = {}
        if adaptive_enabled:
            adaptive_init = resolve_initial_adaptive_plan(
                req.prompt_tags,
                req.duration_seconds,
                lm_variant=req.lm_variant,
                lm_render_mode=req.lm_render_mode,
                negative_prompt=req.negative_prompt,
                instrumental=bool(req.instrumental),
            )
            rhythm_conflict_detected = bool(adaptive_init["rhythm_conflict_detected"])
            req = replace(
                req,
                prompt_tags=sanitize_prompt_text(str(adaptive_init["prompt_tags"])),
                negative_prompt=str(adaptive_init["negative_prompt"]),
                duration_seconds=float(adaptive_init["duration_seconds"]),
                lm_variant=str(adaptive_init["lm_variant"]),
                lm_render_mode=str(adaptive_init["lm_render_mode"]),
                lm_best_of_n=int(adaptive_init["lm_best_of_n"]),
                lm_static_cache=bool(adaptive_init["lm_static_cache"]),
                lm_repetition_penalty=float(adaptive_init["base_rep_penalty"]),
                solver_name=(req.solver_name or str(adaptive_init["solver_name"])),
                num_inference_steps=(int(req.num_inference_steps) if req.num_inference_steps else int(adaptive_init["num_inference_steps"])),
                refine=bool(adaptive_init["refine"]),
                refine_denoise=float(adaptive_init["refine_denoise"]),
                guidance_scale=float(adaptive_init["guidance_scale"]),
                timestep_shift=float(adaptive_init["timestep_shift"]),
                teacache_thresh=float(adaptive_init["teacache_thresh"]),
                cfg_interval=str(adaptive_init["cfg_interval"]),
            )
        else:
            _, neg_sanitized = sanitize_clap_positive_prompt(
                req.prompt_tags,
                negative_prompt=req.negative_prompt,
                force_vocal_suppression=bool(req.instrumental),
            )
            if neg_sanitized != req.negative_prompt:
                req = replace(req, negative_prompt=neg_sanitized)
        if adaptive_enabled:
            logger.info(
                "Auto-Adaptive Plan Active | duration=%.1fs (clamped=%s) | rhythm_conflict=%s | "
                "LM=%s (%s, base_rep=%.2f, static_cache=%s) | DiT=%s (steps=%d, cfg=%.2f, teacache=%.2f, interval=%s)",
                req.duration_seconds,
                adaptive_init["duration_clamped"],
                rhythm_conflict_detected,
                req.lm_variant,
                req.lm_render_mode,
                req.lm_repetition_penalty,
                req.lm_static_cache,
                req.solver_name,
                req.num_inference_steps,
                req.guidance_scale,
                req.teacache_thresh,
                req.cfg_interval,
            )

        validate_dit_variant(req.dit_variant)
        validate_lm_variant(req.lm_variant)
        total_vram_mb = float(self.hardware_info.get("total_vram_mb") or 8192.0)
        eff_dit_render_mode = resolve_dit_render_mode(
            req.dit_variant, req.dit_render_mode, total_vram_mb=total_vram_mb
        )
        eff_lm_render_mode = resolve_lm_render_mode(
            req.lm_variant, req.lm_render_mode, total_vram_mb=total_vram_mb
        )
        if req.solver_name.lower() not in SUPPORTED_SOLVERS:
            raise ValueError(f"Unknown solver '{req.solver_name}'. Valid: {SUPPORTED_SOLVERS}")

        def _report(msg: str, frac: float) -> None:
            logger.info("[%.0f%%] %s", frac * 100.0, msg)
            if progress_callback is not None:
                progress_callback(msg, frac)

        is_remix_req = (not req.repaint_enable) and bool(req.reference_audio_path)
        eff_lm_backend = (req.lm_backend or "hf").strip().lower()
        need_lm_weights = (
            bool(req.use_lm_planner)
            and (eff_lm_backend != "llama_cpp")
            and (not req.repaint_enable)
            and (not is_remix_req)
        )
        cfg_start, cfg_end, cfg_interval_norm = parse_cfg_interval(
            req.cfg_interval
            if (req.cfg_interval and req.cfg_interval.strip() != "0.0,1.0")
            else f"{req.cfg_interval_start},{req.cfg_interval_end}"
        )
        eff_teacache_thresh = max(0.0, float(req.teacache_thresh))
        paths = self.resolve_v15_checkpoints(
            req.dit_variant,
            allow_download=bool(req.allow_download),
            lm_variant=req.lm_variant,
            use_lm_planner=need_lm_weights,
            vae_variant=req.vae_variant,
            vae_custom_path=req.vae_custom_path,
        )
        reset_peak_vram_stats(self.device)
        stage_telemetry: Dict[str, Dict[str, object]] = {
            "execution_config": {
                "auto_adaptive": adaptive_enabled,
                "rhythm_conflict_detected": rhythm_conflict_detected,
                "dit_variant": req.dit_variant,
                "dit_render_mode": eff_dit_render_mode,
                "lm_variant": req.lm_variant,
                "lm_render_mode": eff_lm_render_mode,
                "lm_backend": eff_lm_backend,
                "lm_static_cache": bool(req.lm_static_cache),
                "lm_repetition_penalty": float(req.lm_repetition_penalty),
                "teacache_thresh": eff_teacache_thresh,
                "teacache_skipped_steps": 0,
                "cfg_interval": cfg_interval_norm,
                "use_lm_planner": bool(req.use_lm_planner),
            }
        }

        t_start = time.perf_counter()

        # ------------------------------------------------------------------
        # STAGE 1: Cached LM Planner + Dual-Tokenizer Conditioning (ONCE)
        # ------------------------------------------------------------------
        t_stage1_start = time.perf_counter()
        _report(
            f"Stage 1/4: Preparing/reusing conditioning ({req.lm_variant} [{eff_lm_render_mode}])...",
            0.08,
        )
        loop_detector: Optional[OnTheGoLoopDetector] = (
            OnTheGoLoopDetector(base_rep_penalty=req.lm_repetition_penalty)
            if adaptive_enabled
            else None
        )
        plan, src_latents_25hz, ref_latents_25hz = self._ensure_conditioning_plan(
            req,
            paths,
            resolved_lm_render_mode=eff_lm_render_mode,
            loop_detector=loop_detector,
        )
        if adaptive_enabled:
            s1_tel = (
                loop_detector.get_telemetry()
                if (loop_detector is not None and len(loop_detector.codes_history) > 0)
                else (plan.loop_telemetry or (loop_detector.get_telemetry() if loop_detector is not None else {}))
            )
        else:
            s1_tel = {
                "stage1a_initial_rep_penalty": round(float(req.lm_repetition_penalty), 4),
                "stage1a_final_rep_penalty": round(float(req.lm_repetition_penalty), 4),
                "stage1a_max_rep_penalty": round(float(req.lm_repetition_penalty), 4),
                "stage1a_loop_interventions": 0,
                "stage1a_min_window_diversity": 1.0,
            }
        del loop_detector
        stage1_time_sec = round(time.perf_counter() - t_stage1_start, 4)
        stage1_post_snap = get_memory_snapshot("stage1_post_purge", device=self.device)
        stage_telemetry["stage1_post_conditioning_purge"] = stage1_post_snap.to_dict()

        # Deterministic initial Gaussian noise x_1 (identical across every solver for the same seed!)
        generator = set_deterministic_seed(req.seed, device=self.device)
        latent_shape = (1, plan.latent_frames_25hz, 64)
        noise_x1 = torch.randn(latent_shape, generator=generator, device=self.device, dtype=self.dtype)
        assert noise_x1.shape == (1, plan.latent_frames_25hz, 64), (
            f"Expected noise_x1 shape (1, {plan.latent_frames_25hz}, 64), got {tuple(noise_x1.shape)}"
        )
        assert plan.context_latents.shape == (1, plan.latent_frames_25hz, 128), (
            f"Expected context_latents shape (1, {plan.latent_frames_25hz}, 128), "
            f"got {tuple(plan.context_latents.shape)}"
        )
        stage_shapes: Dict[str, object] = {
            "encoder_hidden_states": list(plan.encoder_hidden_states.shape),
            "context_latents": list(plan.context_latents.shape),
            "dit_latent_input": list(noise_x1.shape),
            "dit_proj_in_combined": [
                2 if req.guidance_scale > 1.0 else 1,
                plan.latent_frames_25hz,
                int(plan.context_latents.shape[-1] + noise_x1.shape[-1]),
            ],
        }
        logger.info(
            "Pipeline Tensor Shapes [Encoder -> DiT Input] | encoder_hidden_states=%s | "
            "context_latents=%s | x_T=%s | DiT proj_in=%s",
            tuple(plan.encoder_hidden_states.shape),
            tuple(plan.context_latents.shape),
            tuple(noise_x1.shape),
            tuple(stage_shapes["dit_proj_in_combined"]),
        )

        repaint_mask: Optional[torch.Tensor] = None
        if req.repaint_enable and src_latents_25hz is not None:
            repaint_mask = torch.zeros((1, plan.latent_frames_25hz), device=self.device, dtype=torch.bool)
            s_f = max(0, min(plan.latent_frames_25hz, int(round(req.repaint_start_sec * 25.0))))
            e_f = max(s_f + 1, min(plan.latent_frames_25hz, int(round(req.repaint_end_sec * 25.0))))
            repaint_mask[:, s_f:e_f] = True

        # ------------------------------------------------------------------
        # STAGE 2: DiT Backbone (2B / 4B XL) + Selectable Order 1/2/3 ODE Solver
        # ------------------------------------------------------------------
        t_stage2_start = time.perf_counter()
        reset_peak_vram_stats(self.device)
        _report(
            f"Stage 2/4: Streaming {req.dit_variant} ({eff_dit_render_mode}) & running '{req.solver_name}' ODE solver...",
            0.22,
        )
        dit = self._load_dit_backbone(paths["dit"], render_mode=eff_dit_render_mode)

        do_cfg = req.guidance_scale > 1.0
        enc_h = plan.encoder_hidden_states.to(device=self.device, dtype=self.dtype)
        enc_m = plan.encoder_attention_mask.to(device=self.device, dtype=torch.bool)
        ctx_lat = plan.context_latents.to(device=self.device, dtype=self.dtype)

        if do_cfg:
            if (
                plan.is_instrumental
                and plan.uncond_encoder_hidden_states is not None
                and plan.uncond_encoder_attention_mask is not None
            ):
                # Instrumental Mode CFG: push unconditional branch toward negative vocal prompt
                # ("vocals, singing, voice, choir, humming, speech") to suppress vocal formants.
                neg_h = plan.uncond_encoder_hidden_states.to(device=self.device, dtype=self.dtype)
                neg_m = plan.uncond_encoder_attention_mask.to(device=self.device, dtype=torch.bool)
                pos_len = int(enc_h.shape[1])
                neg_len = int(neg_h.shape[1])
                max_len = max(pos_len, neg_len)
                pos_h_pad = F.pad(enc_h, (0, 0, 0, max_len - pos_len)) if pos_len < max_len else enc_h
                neg_h_pad = F.pad(neg_h, (0, 0, 0, max_len - neg_len)) if neg_len < max_len else neg_h
                pos_m_pad = F.pad(enc_m, (0, max_len - pos_len), value=False) if pos_len < max_len else enc_m
                neg_m_pad = F.pad(neg_m, (0, max_len - neg_len), value=False) if neg_len < max_len else neg_m
                enc_h_cat = torch.cat([pos_h_pad, neg_h_pad], dim=0).to(dtype=self.dtype)
                enc_m_cat = torch.cat([pos_m_pad, neg_m_pad], dim=0)
                del neg_h, neg_m, pos_h_pad, neg_h_pad, pos_m_pad, neg_m_pad
                logger.info(
                    "Instrumental Mode CFG active | negative vocal-suppression conditioning=%s (L_pos=%d, L_neg=%d)",
                    tuple(enc_h_cat.shape),
                    pos_len,
                    neg_len,
                )
            else:
                null_h = plan.null_condition_emb.to(device=self.device, dtype=self.dtype).expand_as(enc_h)
                enc_h_cat = torch.cat([enc_h, null_h], dim=0).to(dtype=self.dtype)
                enc_m_cat = torch.cat([enc_m, enc_m], dim=0)
                del null_h
            ctx_cat = torch.cat([ctx_lat, ctx_lat], dim=0).to(dtype=self.dtype)
        else:
            enc_h_cat, enc_m_cat, ctx_cat = enc_h, enc_m, ctx_lat

        # Remix Mode Dispatch:
        #   1. "Style Cover (Full Steps, No Stutter)" (Default): pure Gaussian x_init + full 1.0->0.0
        #      steps, relying on refer_packed=(1, 750, 64) in encoder_hidden_states + unmasked
        #      silence_latent in context_latents (zero 25 Hz envelope collision / zero step starvation).
        #   2. "Timbral SDEdit (Envelope Lock)": mixes ref_latents at sigma_start and constructs a
        #      dedicated FULL N=num_inference_steps shifted schedule spanning [sigma_start, 0.0].
        x_init = noise_x1
        sdedit_schedule: Optional[torch.Tensor] = None
        remix_strength_eff = float(max(0.10, min(1.00, req.remix_strength)))
        remix_mode_eff = req.remix_mode if req.remix_mode in SUPPORTED_REMIX_MODES else REMIX_MODE_STYLE_COVER
        if plan.is_remix_mode and ref_latents_25hz is not None:
            ref_lat = ref_latents_25hz.to(device=self.device, dtype=self.dtype)
            assert ref_lat.shape == latent_shape, (
                f"Expected ref_latents shape {latent_shape}, got {tuple(ref_lat.shape)}"
            )
            if remix_mode_eff == REMIX_MODE_STYLE_COVER or remix_strength_eff >= 1.0:
                sdedit_schedule = None
                sigma_start = 1.0
                x_init = noise_x1
                active_steps = int(req.num_inference_steps)
                stage_telemetry["remix_mode"] = {
                    "enabled": True,
                    "mode": REMIX_MODE_STYLE_COVER,
                    "remix_strength": remix_strength_eff,
                    "sigma_start": sigma_start,
                    "active_steps": active_steps,
                    "scheduled_steps": int(req.num_inference_steps),
                }
                logger.info(
                    "Remix Style Cover Mode | full_steps=%d (t: 1.0000 -> 0.0000) | "
                    "x_init=pure_noise %s (%s) | refer_packed=(1, 750, 64) | "
                    "ctx_cat=%s (T2M silence_latent, mask=1.0 generate)",
                    active_steps,
                    tuple(x_init.shape),
                    x_init.dtype,
                    tuple(ctx_cat.shape),
                )
            else:
                # Dedicated full-step shifted schedule spanning [sigma_start, 0.0] with N=num_inference_steps
                # so Steps=30 always runs a full 30 solver steps instead of discarding half the schedule.
                unit_sched = build_shifted_schedule_v15(
                    req.num_inference_steps,
                    shift=req.timestep_shift,
                    device=self.device,
                    dtype=torch.float32,
                )
                scaled_sched = unit_sched * remix_strength_eff
                scaled_sched[-1] = 0.0
                sdedit_schedule = scaled_sched.to(device=self.device, dtype=self.dtype)
                sigma_start = float(sdedit_schedule[0].item())
                x_init = (
                    (1.0 - sigma_start) * ref_lat + sigma_start * noise_x1
                ).to(device=self.device, dtype=self.dtype)
                active_steps = int(sdedit_schedule.numel()) - 1
                assert active_steps == int(req.num_inference_steps), (
                    f"Expected full {req.num_inference_steps} SDEdit steps, got {active_steps}"
                )
                stage_telemetry["remix_mode"] = {
                    "enabled": True,
                    "mode": REMIX_MODE_SDEDIT,
                    "remix_strength": remix_strength_eff,
                    "sigma_start": sigma_start,
                    "active_steps": active_steps,
                    "scheduled_steps": int(req.num_inference_steps),
                }
                logger.info(
                    "Remix Timbral SDEdit Mode | remix_strength=%.2f | sigma_start=%.4f | "
                    "full_dedicated_steps=%d/%d (t: %.4f -> 0.0000) | "
                    "x_init=%s (%s) | ctx_cat=%s (T2M silence_latent, mask=1.0 generate)",
                    remix_strength_eff,
                    sigma_start,
                    active_steps,
                    req.num_inference_steps,
                    sigma_start,
                    tuple(x_init.shape),
                    x_init.dtype,
                    tuple(ctx_cat.shape),
                )
                del unit_sched, scaled_sched
            del ref_lat

        # Cross-attention K/V are constant across the entire ODE trajectory — cache once in bf16!
        # Separate single-batch cache handles Interval CFG conditional-only steps cleanly without recomputing K/V.
        cross_kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        cross_kv_cache_single: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        denoising_guard: Optional[OnTheGoDenoisingGuard] = (
            OnTheGoDenoisingGuard(base_cfg_end=cfg_end, expected_total_steps=int(req.num_inference_steps))
            if adaptive_enabled
            else None
        )
        teacache_state = TeaCacheState(thresh=eff_teacache_thresh, denoising_guard=denoising_guard)
        momentum_buffer = MomentumBuffer() if req.cfg_type == "apg" else None
        last_apg_step = [-1]
        active_guidance = [float(req.guidance_scale)]
        active_total_steps = [int(req.num_inference_steps)]

        def velocity_fn(x_curr: torch.Tensor, t_scalar: torch.Tensor, step_idx: int) -> torch.Tensor:
            tot_steps = max(1, active_total_steps[0])
            progress = float(step_idx) / float(tot_steps)
            cur_cfg_end = denoising_guard.effective_cfg_end if denoising_guard is not None else cfg_end
            in_cfg_window = cfg_start <= progress <= cur_cfg_end
            g_scale = active_guidance[0]
            if do_cfg and in_cfg_window and g_scale > 1.0:
                x_in = torch.cat([x_curr, x_curr], dim=0).to(device=self.device, dtype=self.dtype)
                t_vec = t_scalar.expand(x_in.shape[0]).to(device=self.device, dtype=self.dtype)
                v_cat = dit(
                    hidden_states=x_in,
                    timestep=t_vec,
                    encoder_hidden_states=enc_h_cat,
                    encoder_attention_mask=enc_m_cat,
                    context_latents=ctx_cat,
                    cross_kv_cache=cross_kv_cache,
                    teacache_state=teacache_state,
                    step_idx=step_idx,
                    total_steps=tot_steps,
                )
                v_cond, v_uncond = v_cat.chunk(2, dim=0)
                if req.cfg_type == "apg":
                    # Update APG momentum once per ODE step (matching upstream Heun corrector behavior)
                    if step_idx != last_apg_step[0]:
                        last_apg_step[0] = step_idx
                        return apg_forward_v15(v_cond, v_uncond, g_scale, momentum_buffer=momentum_buffer)
                    return apg_forward_v15(v_cond, v_uncond, g_scale, momentum_buffer=None)
                return cfg_forward_v15(v_cond, v_uncond, g_scale)

            t_vec = t_scalar.expand(x_curr.shape[0]).to(device=self.device, dtype=self.dtype)
            return dit(
                hidden_states=x_curr.to(device=self.device, dtype=self.dtype),
                timestep=t_vec,
                encoder_hidden_states=enc_h,
                encoder_attention_mask=enc_m,
                context_latents=ctx_lat,
                cross_kv_cache=cross_kv_cache_single if do_cfg else cross_kv_cache,
                teacache_state=teacache_state,
                step_idx=step_idx,
                total_steps=tot_steps,
            )

        sampler = FlowMatchingODESampler(
            solver_name=req.solver_name,
            shift=req.timestep_shift,
            time_scale=1.0,
            buffer_dtype=self.dtype,
            eta=req.solver_eta,
            sde_seed=int(req.seed) + 31337,
        )

        is_remix_mode = bool(plan.is_remix_mode)
        is_instrumental = bool(plan.is_instrumental)
        effective_caption = plan.effective_caption or req.prompt_tags
        clap_sanitized_prompt = (
            plan.clap_sanitized_prompt
            or sanitize_clap_positive_prompt(
                effective_caption,
                negative_prompt=req.negative_prompt,
                force_vocal_suppression=is_instrumental,
            )[0]
        )
        actual_duration_sec = float(plan.latent_frames_25hz) / 25.0
        refined_applied = False
        refine_denoise_eff = 0.0
        try:
            with bf16_autocast_context(self.device, self.dtype):
                integration = sampler.integrate(
                    latents=x_init,
                    velocity_fn=velocity_fn,
                    num_inference_steps=req.num_inference_steps,
                    repaint_clean_src=src_latents_25hz if req.repaint_enable else None,
                    repaint_mask=repaint_mask,
                    repaint_noise=noise_x1 if req.repaint_enable else None,
                    repaint_injection_ratio=req.repaint_injection_ratio,
                    custom_schedule=sdedit_schedule,
                    progress_callback=lambda s, tot: _report(
                        f"Stage 2/4 [{req.solver_name} O{sampler.order}]: step {s}/{tot} (NFE={sampler.nfe_count})",
                        0.25 + 0.45 * (s / max(1, tot)),
                    ),
                    step_telemetry_callback=telemetry_callback,
                )
                denoised_latents = integration.latents.detach().to(device=self.device, dtype=self.dtype)
                int_solver_name = integration.solver_name
                int_solver_order = integration.solver_order
                int_scheduler_steps = integration.scheduler_steps
                int_total_nfe = integration.total_nfe
                del integration

                # Optional Pass 2: Two-Stage Selective Refinement (in-place while DiT stays resident on CUDA)
                if req.refine and float(req.refine_denoise) > 0.0:
                    refine_denoise_eff = float(max(0.05, min(0.60, req.refine_denoise)))
                    r_steps = (
                        int(req.refine_steps)
                        if (req.refine_steps and int(req.refine_steps) > 0)
                        else max(6, int(req.num_inference_steps) // 3)
                    )
                    ref_gen = set_deterministic_seed(int(req.seed) + 7919, device=self.device)
                    ref_eps = torch.randn(latent_shape, generator=ref_gen, device=self.device, dtype=self.dtype)
                    x_ref_init = ((1.0 - refine_denoise_eff) * denoised_latents + refine_denoise_eff * ref_eps).to(
                        device=self.device, dtype=self.dtype
                    )
                    del ref_eps

                    ref_unit = build_shifted_schedule_v15(
                        r_steps,
                        shift=max(1.0, float(req.timestep_shift) * 0.5),
                        device=self.device,
                        dtype=torch.float32,
                    )
                    ref_sched = (ref_unit * refine_denoise_eff).to(device=self.device, dtype=self.dtype)
                    ref_sched[-1] = 0.0
                    del ref_unit

                    sampler.clear_buffers()
                    teacache_state.reset()
                    if momentum_buffer is not None:
                        momentum_buffer.reset()
                    last_apg_step[0] = -1
                    active_guidance[0] = min(float(req.guidance_scale), 4.5)
                    active_total_steps[0] = int(r_steps)

                    logger.info(
                        "Stage 2 Selective Refinement | denoise=%.2f | steps=%d | cfg=%.1f",
                        refine_denoise_eff,
                        r_steps,
                        active_guidance[0],
                    )
                    ref_integration = sampler.integrate(
                        latents=x_ref_init,
                        velocity_fn=velocity_fn,
                        num_inference_steps=r_steps,
                        custom_schedule=ref_sched,
                        progress_callback=lambda s, tot: _report(
                            f"Stage 2b/4 [Refine {refine_denoise_eff:.2f}]: step {s}/{tot}",
                            0.70 + 0.08 * (s / max(1, tot)),
                        ),
                    )
                    denoised_latents = ref_integration.latents.detach().to(device=self.device, dtype=self.dtype)
                    int_scheduler_steps += ref_integration.scheduler_steps
                    int_total_nfe += ref_integration.total_nfe
                    refined_applied = True
                    stage_telemetry["refinement"] = {
                        "enabled": True,
                        "denoise": refine_denoise_eff,
                        "steps": ref_integration.scheduler_steps,
                        "nfe": ref_integration.total_nfe,
                        "cfg": active_guidance[0],
                    }
                    del ref_integration, x_ref_init, ref_sched
            assert denoised_latents.shape == (1, plan.latent_frames_25hz, 64), (
                f"Expected denoised_latents shape (1, {plan.latent_frames_25hz}, 64), "
                f"got {tuple(denoised_latents.shape)}"
            )
            stage_shapes["dit_latent_output"] = list(denoised_latents.shape)
            lat_f32 = denoised_latents.detach().float()
            lat_min = float(lat_f32.min().item())
            lat_max = float(lat_f32.max().item())
            lat_mean = float(lat_f32.mean().item())
            lat_std = float(lat_f32.std().item())
            lat_finite = bool(torch.isfinite(lat_f32).all().item())
            del lat_f32
            stage_telemetry["denoised_latent_stats"] = {
                "min": round(lat_min, 5),
                "max": round(lat_max, 5),
                "mean": round(lat_mean, 5),
                "std": round(lat_std, 5),
                "finite": lat_finite,
            }
            logger.info(
                "Pipeline Tensor Shapes [DiT Output] | denoised_latents=%s (dtype=%s) | "
                "min=%.4f | max=%.4f | mean=%.4f | std=%.4f | finite=%s",
                tuple(denoised_latents.shape),
                denoised_latents.dtype,
                lat_min,
                lat_max,
                lat_mean,
                lat_std,
                lat_finite,
            )
            teacache_skipped_steps = int(teacache_state.skipped_steps)
            s2_tel = (
                denoising_guard.get_telemetry()
                if denoising_guard is not None
                else {
                    "stage2_guard_forced_evals": 0,
                    "stage2_effective_cfg_end": round(float(cfg_end), 4),
                    "stage2_mean_adaln_drift": 0.0,
                }
            )
            eff_cfg_end_final = float(s2_tel["stage2_effective_cfg_end"])
            cfg_interval_norm = f"{cfg_start},{eff_cfg_end_final}"
            stage_telemetry["execution_config"]["teacache_skipped_steps"] = teacache_skipped_steps
            stage_telemetry["execution_config"]["cfg_interval"] = cfg_interval_norm
            if teacache_state.enabled or denoising_guard is not None:
                logger.info(
                    "TeaCache & Guard Summary | thresh=%.3f | skipped_nfe=%d | evaluated_nfe=%d | total_nfe=%d | "
                    "guard_forced=%d | cfg_interval=%s",
                    eff_teacache_thresh,
                    teacache_skipped_steps,
                    int(teacache_state.evaluated_steps),
                    int_total_nfe,
                    int(s2_tel["stage2_guard_forced_evals"]),
                    cfg_interval_norm,
                )
            stage_telemetry["stage2_peak_dit"] = enforce_vram_ceiling("stage2_dit_2b", device=self.device).to_dict()
            denoised_latents = denoised_latents.detach().cpu()
        finally:
            sampler.clear_buffers()
            teacache_state.reset()
            teacache_state.denoising_guard = None
            denoising_guard = None
            cross_kv_cache.clear()
            cross_kv_cache_single.clear()
            if momentum_buffer is not None:
                momentum_buffer.reset()
            del velocity_fn, enc_h, enc_m, ctx_lat, enc_h_cat, enc_m_cat, ctx_cat, noise_x1, x_init, sdedit_schedule, repaint_mask
            if not keep_plan_cache:
                self.clear_plan_cache()
                plan = None  # type: ignore[assignment]
                src_latents_25hz = None
                ref_latents_25hz = None
            purge_memory("stage2_v15_dit_backbone", dit, device=self.device)
            del dit

        stage2_dit_time_sec = round(time.perf_counter() - t_stage2_start, 4)
        stage2_post_snap = get_memory_snapshot("stage2_post_purge", device=self.device)
        stage_telemetry["stage2_post_dit_purge"] = stage2_post_snap.to_dict()

        # ------------------------------------------------------------------
        # STAGE 3: Ephemeral AutoencoderOobleck Decoder (fp32) -> Save 48 kHz Audio
        # ------------------------------------------------------------------
        t_stage3_dcae_start = time.perf_counter()
        reset_peak_vram_stats(self.device)
        _report("Stage 3/4: Decoding 25 Hz latents -> 48 kHz stereo waveform (Oobleck VAE fp32)...", 0.80)
        vae = AcousticVAEV15(paths["vae"], device=self.device, dtype=self.dtype)
        stage_shapes["vae_latent_input_bct"] = [
            int(denoised_latents.shape[0]),
            int(denoised_latents.shape[2]),
            int(denoised_latents.shape[1]),
        ]
        waveform, sr = vae.decode_latents_to_waveform(
            denoised_latents,
            chunk_callback=telemetry_callback,
        )
        stage_shapes["vae_audio_output"] = list(waveform.shape)
        stage_telemetry["stage_shapes"] = stage_shapes
        logger.info(
            "Pipeline Tensor Shapes [DCAE/VAE Audio] | vae_input=%s -> waveform=%s @ %d Hz",
            tuple(stage_shapes["vae_latent_input_bct"]),
            tuple(waveform.shape),
            sr,
        )
        del denoised_latents, vae
        _, post_decode_snap = purge_memory("stage3_post_vae_purge", device=self.device)
        stage3_dcae_time_sec = round(time.perf_counter() - t_stage3_dcae_start, 4)
        stage3_dcae_peak_mb = post_decode_snap.vram_peak_mb

        # Optional Stage 3B: Ephemeral HOT-Step-CPP-PP-VAE round-trip refiner (isolated 0.0 MB purge)
        eff_pp_vae_var = (req.pp_vae_variant or DEFAULT_PP_VAE_VARIANT).strip().lower()
        if (bool(req.pp_vae_enable) or eff_pp_vae_var != "none") and (eff_pp_vae_var != "none" or req.pp_vae_dir):
            from src.postprocess.pp_vae import PostProcessVAERefiner, resolve_pp_vae_checkpoint

            pp_path = resolve_pp_vae_checkpoint(
                self.checkpoints_root,
                pp_vae_variant=eff_pp_vae_var if eff_pp_vae_var != "none" else "hotstep_pp_vae_f32",
                pp_vae_dir=req.pp_vae_dir,
                allow_download=bool(req.allow_download),
            )
            if pp_path is not None:
                _report(f"Stage 3B/4: Running HOT-Step-PP-VAE ({eff_pp_vae_var}, mix={req.pp_vae_mix:.2f})...", 0.83)
                pp_refiner = PostProcessVAERefiner(pp_path, device=self.device, dtype=torch.float32)
                pp_res = pp_refiner.refine_waveform(
                    waveform,
                    sample_rate=sr,
                    mix=float(req.pp_vae_mix),
                    variant_label=eff_pp_vae_var,
                )
                waveform = pp_res.waveform
                del pp_refiner
                stage_telemetry["stage3b_pp_vae"] = {
                    "applied": pp_res.applied,
                    "variant": pp_res.variant,
                    "mix": pp_res.mix,
                    "elapsed_sec": pp_res.elapsed_sec,
                    "reason": pp_res.reason,
                    "peak_vram_mb": pp_res.vram.peak_vram_mb if pp_res.vram else 0.0,
                    "post_purge_vram_mb": pp_res.vram.post_purge_vram_mb if pp_res.vram else 0.0,
                }

        # Checkpoint 3: Post-VAE CPU Spectral Probe (< 20 ms, 0 MB VRAM) -> Dynamic Stage 3B/3C Routing
        eff_mix_polish = bool(req.mix_polish)
        master_profile_eff = (req.master_profile or "none").strip().lower()
        if master_profile_eff not in MASTER_PROFILES:
            master_profile_eff = "none"
        if adaptive_enabled:
            probe_res = probe_and_route_post_vae(waveform, sample_rate=sr)
            eff_mix_polish = bool(probe_res["mix_polish"])
            master_profile_eff = str(probe_res["master_profile"]).strip().lower()
            if master_profile_eff not in MASTER_PROFILES:
                master_profile_eff = "clean_air"
            s3_tel = {
                "stage3_probe_centroid_hz": float(probe_res["probe_centroid_hz"]),
                "stage3_probe_hf_ratio": float(probe_res["probe_hf_power_ratio"]),
                "stage3_probe_low_mid_ratio": float(probe_res["probe_low_mid_ratio"]),
                "stage3_probe_crest_db": float(probe_res["probe_crest_db"]),
                "stage3_selected_mix_polish": eff_mix_polish,
                "stage3_selected_master_profile": master_profile_eff,
                "stage3_adaptive_reason": str(probe_res["reason"]),
            }
            logger.info(
                "Checkpoint 3 Post-VAE Spectral Probe | centroid=%.1f Hz | hf_ratio=%.4f | "
                "low_mid=%.3f | crest=%.2f dB -> mix_polish=%s | master_profile=%s (%s)",
                s3_tel["stage3_probe_centroid_hz"],
                s3_tel["stage3_probe_hf_ratio"],
                s3_tel["stage3_probe_low_mid_ratio"],
                s3_tel["stage3_probe_crest_db"],
                eff_mix_polish,
                master_profile_eff,
                s3_tel["stage3_adaptive_reason"],
            )
        else:
            s3_tel = {
                "stage3_probe_centroid_hz": 0.0,
                "stage3_probe_hf_ratio": 0.0,
                "stage3_probe_low_mid_ratio": 0.0,
                "stage3_probe_crest_db": 0.0,
                "stage3_selected_mix_polish": eff_mix_polish,
                "stage3_selected_master_profile": master_profile_eff,
                "stage3_adaptive_reason": "manual_config",
            }

        # Optional Studio Mix Polish DSP Post-Processor
        if eff_mix_polish:
            _report("Stage 3b/4: Applying Studio Mix Polish DSP mastering chain (48 kHz fp32)...", 0.85)
            waveform = apply_studio_mix_polish(waveform, sample_rate=sr)

        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ext = "flac" if req.audio_format.lower() == "flac" else "wav"
        remix_tag = (
            f"_cover" if (is_remix_mode and remix_mode_eff == REMIX_MODE_STYLE_COVER)
            else (f"_sdedit{int(round(remix_strength_eff * 100))}" if is_remix_mode else "")
        )
        inst_tag = "_inst" if is_instrumental else ""
        ref_tag = f"_ref{int(round(refine_denoise_eff * 100))}" if refined_applied else ""
        polish_tag = "_polish" if eff_mix_polish else ""
        out_path = out_dir / (
            f"acestep15_{req.solver_name}_O{int_solver_order}_"
            f"s{int_scheduler_steps}_nfe{int_total_nfe}_seed{req.seed}{remix_tag}{ref_tag}{inst_tag}{polish_tag}_{stamp}.{ext}"
        )
        saved_path = AcousticVAEV15.save_audio(waveform, out_path, sample_rate=sr, audio_format=ext)
        del waveform

        peak_vram_synthesis = max(
            stage1_post_snap.vram_peak_mb,
            stage2_post_snap.vram_peak_mb,
            stage3_dcae_peak_mb,
        )

        # Optional Stage 3c: Dual-Profile Stem-Aware Mastering (`rock_warmth` / `clean_air`) OR 6-Stem Separation
        # Runs `htdemucs_6s` AT MOST ONCE (even if both mastering & stem export are enabled!).

        stem_result: Optional[StemSeparationResult] = None
        stage3_master_time_sec = 0.0
        stage3_master_peak_mb = 0.0
        stage3_master_post_mb = 0.0
        used_htdemucs = False
        if master_profile_eff != "none":
            _report(
                f"Stage 3c/4: Ephemeral htdemucs_6s + '{master_profile_eff}' stem-aware mastering (CUDA -> purge)...",
                0.88,
            )
            master_res = separate_and_master_stage3(
                input_wav_path=saved_path,
                output_dir=out_dir,
                master_profile=master_profile_eff,
                save_stems=bool(req.separate_stems),
                skip_stems=bool(req.skip_stems),
                device=self.device,
            )
            saved_path = master_res.mastered_wav_path
            stage3_master_time_sec = master_res.elapsed_sec
            used_htdemucs = bool(master_res.used_htdemucs)
            stage3_master_peak_mb = master_res.vram.peak_vram_mb if master_res.vram is not None else 0.0
            stage3_master_post_mb = master_res.vram.post_purge_vram_mb if master_res.vram is not None else 0.0
            peak_vram_synthesis = max(peak_vram_synthesis, stage3_master_peak_mb)
            stage_telemetry["stage3c_stem_mastering"] = {
                "master_profile": master_profile_eff,
                "mastered_wav_path": master_res.mastered_wav_path,
                "used_htdemucs": master_res.used_htdemucs,
                "wall_clock_sec": master_res.elapsed_sec,
                "peak_vram_mb": stage3_master_peak_mb,
                "post_purge_vram_mb": stage3_master_post_mb,
            }
            if req.separate_stems and master_res.stem_paths:
                first_stem = next(iter(master_res.stem_paths.values()))
                stem_result = StemSeparationResult(
                    stem_paths=master_res.stem_paths,
                    zip_path=master_res.stems_zip_path or "",
                    output_dir=str(Path(first_stem).parent),
                    wall_clock_sec=master_res.elapsed_sec,
                    peak_vram_mb=stage3_master_peak_mb,
                )
        elif req.separate_stems and not req.skip_stems:
            _report("Stage 3c/4: Separating 6 stems via ephemeral htdemucs_6s (CUDA -> purge)...", 0.88)
            stem_result = separate_audio_6stems(
                saved_path,
                stems_root=out_dir / "stems",
                device=self.device,
            )
            stage3_master_time_sec = stem_result.wall_clock_sec
            stage3_master_peak_mb = stem_result.peak_vram_mb
            used_htdemucs = True
            peak_vram_synthesis = max(peak_vram_synthesis, stem_result.peak_vram_mb)
            stage_telemetry["stage3c_htdemucs_6s"] = {
                "output_dir": stem_result.output_dir,
                "zip_path": stem_result.zip_path,
                "wall_clock_sec": stem_result.wall_clock_sec,
                "peak_vram_mb": stem_result.peak_vram_mb,
            }

        wall_clock = time.perf_counter() - t_start
        ms_per_nfe = (wall_clock * 1000.0) / max(1, int_total_nfe)
        stage_telemetry["stage_metrics"] = {
            "stage1_time_sec": stage1_time_sec,
            "stage1_peak_vram_mb": stage1_post_snap.vram_peak_mb,
            "stage1_post_purge_vram_mb": stage1_post_snap.vram_allocated_mb,
            "stage2_dit_time_sec": stage2_dit_time_sec,
            "stage2_peak_vram_mb": stage2_post_snap.vram_peak_mb,
            "stage2_post_purge_vram_mb": stage2_post_snap.vram_allocated_mb,
            "stage3_dcae_time_sec": stage3_dcae_time_sec,
            "stage3_dcae_peak_vram_mb": stage3_dcae_peak_mb,
            "stage3_dcae_post_purge_vram_mb": post_decode_snap.vram_allocated_mb,
            "stage3_master_time_sec": stage3_master_time_sec,
            "stage3_master_peak_vram_mb": stage3_master_peak_mb,
            "stage3_master_post_purge_vram_mb": stage3_master_post_mb,
            "used_htdemucs": used_htdemucs,
        }

        # ------------------------------------------------------------------
        # STAGE 4: Acoustic Quality Proxies + Ephemeral Dual-CLAP (Post-Purge)
        # ------------------------------------------------------------------
        _report("Stage 4/4: Computing acoustic quality proxies & ephemeral CLAP alignment...", 0.92)
        proxies = compute_acoustic_proxies(saved_path)
        clap_score: Optional[float] = None
        clap_peak_window_score: Optional[float] = None
        clap_music_fused_score: Optional[float] = None
        if req.compute_clap:
            clap_score, clap_peak_window_score = compute_clap_windowed_ephemeral(
                clap_sanitized_prompt,
                saved_path,
                device=self.device,
                allow_download=bool(req.allow_download),
            )
            if req.eval_dual_clap:
                clap_music_fused_score = compute_larger_clap_music_ephemeral(
                    clap_sanitized_prompt,
                    saved_path,
                    device=self.device,
                    allow_download=bool(req.allow_download),
                )

        _, final_snap = purge_memory("stage4_final_purge", device=self.device)
        stage_telemetry["stage4_post_final_purge"] = final_snap.to_dict()

        adaptive_summary: Dict[str, Any] = {
            "auto_adaptive": adaptive_enabled,
            "rhythm_conflict_detected": rhythm_conflict_detected,
            **s1_tel,
            **s2_tel,
            **s3_tel,
        }
        stage_telemetry["adaptive_controller"] = adaptive_summary
        stage_telemetry["execution_config"].update(adaptive_summary)

        record = ExperimentRecord(
            solver_name=int_solver_name,
            solver_order=int_solver_order,
            scheduler_steps=int_scheduler_steps,
            total_nfe=int_total_nfe,
            wall_clock_sec=wall_clock,
            ms_per_nfe=ms_per_nfe,
            peak_vram_mb=max(peak_vram_synthesis, final_snap.vram_peak_mb),
            post_purge_ram_mb=final_snap.ram_rss_mb,
            seed=req.seed,
            guidance_scale=req.guidance_scale,
            wav_path=saved_path,
            clap_score=clap_score,
            clap_peak_window_score=clap_peak_window_score,
            clap_music_fused_score=clap_music_fused_score,
            clap_sanitized_prompt=clap_sanitized_prompt,
            spectral_centroid=proxies["spectral_centroid"],
            spectral_rolloff=proxies["spectral_rolloff"],
            dynamic_range_db=proxies["dynamic_range_db"],
            high_freq_energy_ratio=proxies["high_freq_energy_ratio"],
            timestep_shift=req.timestep_shift,
            duration_seconds=actual_duration_sec,
            dit_variant=req.dit_variant,
            dit_render_mode=eff_dit_render_mode,
            lm_variant=req.lm_variant,
            lm_render_mode=eff_lm_render_mode,
            lm_backend=eff_lm_backend,
            lm_static_cache=bool(req.lm_static_cache),
            lm_best_of_n=int(req.lm_best_of_n),
            lm_repetition_penalty=float(s1_tel["stage1a_final_rep_penalty"]),
            teacache_thresh=eff_teacache_thresh,
            teacache_skipped_steps=int(stage_telemetry["execution_config"].get("teacache_skipped_steps", 0)),
            cfg_interval=cfg_interval_norm,
            refine=bool(refined_applied),
            refine_denoise=float(refine_denoise_eff),
            master_profile=master_profile_eff,
            budget_mode=req.budget_mode,
            instrumental=is_instrumental,
            mix_polish=bool(eff_mix_polish),
            auto_adaptive=adaptive_enabled,
            rhythm_conflict_detected=rhythm_conflict_detected,
            stage1a_initial_rep_penalty=float(s1_tel["stage1a_initial_rep_penalty"]),
            stage1a_final_rep_penalty=float(s1_tel["stage1a_final_rep_penalty"]),
            stage1a_loop_interventions=int(s1_tel["stage1a_loop_interventions"]),
            stage1a_min_window_diversity=float(s1_tel["stage1a_min_window_diversity"]),
            stage2_guard_forced_evals=int(s2_tel["stage2_guard_forced_evals"]),
            stage2_effective_cfg_end=float(s2_tel["stage2_effective_cfg_end"]),
            stage3_probe_centroid_hz=float(s3_tel["stage3_probe_centroid_hz"]),
            stage3_probe_hf_ratio=float(s3_tel["stage3_probe_hf_ratio"]),
            stage3_selected_mix_polish=bool(s3_tel["stage3_selected_mix_polish"]),
            stage3_selected_master_profile=str(s3_tel["stage3_selected_master_profile"]),
            stage3_adaptive_reason=str(s3_tel["stage3_adaptive_reason"]),
            execution_mode=str(req.execution_mode or "sequential"),
            batch_id=str(req.batch_id or ""),
            batch_wall_clock_s=float(req.batch_wall_clock_s or wall_clock),
            prompt_tags=effective_caption,
        )
        self.benchmark_logger.log_record(record)
        _report(f"Completed in {wall_clock:.2f}s (Peak VRAM: {record.peak_vram_mb:.1f} MB)", 1.0)

        return SynthesisResult(
            audio_path=saved_path,
            sample_rate=sr,
            record=record,
            stage_telemetry=stage_telemetry,
            stem_result=stem_result,
            adaptive_telemetry=adaptive_summary,
        )

    def run_multi_order_benchmark(
        self,
        solvers: Sequence[str],
        base_request: SynthesisRequest,
        budget_mode: str = "equal_steps",
        target_nfe_budget: int = 30,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Tuple[List[SynthesisResult], Optional[Path]]:
        """Run confounding-variable-locked multi-order ODE sweep (Equal-Steps or Equal-NFE Budget).

        Executes LM planner & conditioning ONCE, caches in bf16, unloads upstream encoders,
        runs every selected solver back-to-back on identical conditioning & noise seed,
        and auto-exports an anonymized MOS listener evaluation bundle (.zip).
        """
        validate_dit_variant(base_request.dit_variant)
        results: List[SynthesisResult] = []
        total = len(solvers)

        try:
            for idx, solver in enumerate(solvers):
                if budget_mode == "equal_nfe":
                    steps = compute_steps_for_nfe_budget(solver, target_nfe_budget)
                else:
                    steps = int(base_request.num_inference_steps)

                req = replace(
                    base_request,
                    solver_name=solver,
                    num_inference_steps=steps,
                    budget_mode=budget_mode,
                    auto_adaptive=False,
                )

                def _sub_cb(msg: str, frac: float) -> None:
                    if progress_callback is not None:
                        overall = (idx + frac) / max(1, total)
                        progress_callback(f"[{idx + 1}/{total} {solver} (steps={steps})] {msg}", overall)

                # Keep cached LM plan & conditioning locked across all solvers in this sweep!
                res = self.generate(req, progress_callback=_sub_cb, keep_plan_cache=(idx < total - 1))
                results.append(res)
        finally:
            self.clear_plan_cache()

        mos_zip: Optional[Path] = None
        if results:
            _, _, mos_zip = self.benchmark_logger.export_mos_bundle([r.record for r in results])
        return results, mos_zip

    # ======================================================================
    # REUSABLE STAGE LIFECYCLE HOOKS FOR WAVEFRONT COALESCED BATCH EXECUTION
    # ======================================================================
    def _inter_wave_cuda_cleanup(self, tag: str, *objects: object) -> Tuple[float, float]:
        """Full inter-wave teardown asserting `< 5.0 MB` residual VRAM and `< 7,200 MB` peak VRAM."""
        import gc

        _, after = purge_memory(tag, *objects, device=self.device)
        gc.collect()
        gc.collect()
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        snap = get_memory_snapshot(f"{tag}:verified", device=self.device)
        residual_mb = round(float(snap.vram_allocated_mb), 2)
        peak_mb = round(float(after.vram_peak_mb), 2)
        assert residual_mb < 5.0, f"[{tag}] Inter-wave residual VRAM {residual_mb:.2f} MB >= 5.0 MB!"
        assert peak_mb < 7200.0, f"[{tag}] Wave Peak VRAM {peak_mb:.2f} MB >= 7,200.0 MB!"
        return residual_mb, peak_mb

    def load_stage1_group(
        self,
        lm_model_id: str,
        lm_quant: str = "auto",
        lm_static_cache: bool = True,
        dit_model_id: str = "acestep-v15-xl-sft",
        allow_download: bool = True,
    ) -> Dict[str, Any]:
        """Wave 1 Load: stream `(5Hz-LM, Qwen3-Embedding-0.6B, V15 ConditioningBundle)` ONCE for a planner group."""
        reset_peak_vram_stats(self.device)
        use_lm = (lm_model_id or "").strip().lower() not in ("", "none", "off", "disabled")
        lm_var = validate_lm_variant(lm_model_id) if use_lm else DEFAULT_LM_VARIANT
        total_vram_mb = float(self.hardware_info.get("total_vram_mb") or 8192.0)
        eff_lm_mode = resolve_lm_render_mode(lm_var, lm_quant, total_vram_mb=total_vram_mb) if use_lm else "bf16"
        paths = self.resolve_v15_checkpoints(
            dit_model_id,
            allow_download=allow_download,
            lm_variant=lm_var,
            use_lm_planner=use_lm,
        )
        cond_engine = ACE15ConditioningEngine(
            text_encoder_dir=paths["text_encoder"],
            dit_checkpoint_dir=paths["dit"],
            lm_checkpoint_dir=paths["lm_5hz"] if use_lm else None,
            device=self.device,
            dtype=self.dtype,
            lm_render_mode=eff_lm_mode,
            lm_static_cache=bool(lm_static_cache),
        )
        lm_mod = None
        lm_tok = None
        if use_lm:
            lm_loader = FiveHzLMPlanner(
                paths["lm_5hz"],
                device=self.device,
                dtype=self.dtype,
                render_mode=eff_lm_mode,
                use_static_cache=bool(lm_static_cache),
            )
            lm_mod, lm_tok = lm_loader._load_lm_bf16()
            del lm_loader
        text_encoder = cond_engine._load_text_encoder_bf16()
        cond_bundle = cond_engine._load_conditioning_bundle_bf16()
        return {
            "lm_model_id": lm_var if use_lm else "disabled",
            "lm_quant": eff_lm_mode,
            "lm_static_cache": bool(lm_static_cache),
            "dit_model_id": dit_model_id,
            "paths": paths,
            "cond_engine": cond_engine,
            "lm": lm_mod,
            "lm_tokenizer": lm_tok,
            "text_encoder": text_encoder,
            "cond_bundle": cond_bundle,
        }

    @torch.inference_mode()
    def run_stage1_item(
        self,
        ctx: Dict[str, Any],
        req: SynthesisRequest,
        loop_detector: Optional[OnTheGoLoopDetector] = None,
    ) -> Dict[str, Any]:
        """Wave 1 Item Forward: isolated RNG + Best-of-N CP1 isolation -> CPU-serializable `stage1.pt` dict."""
        t0 = time.perf_counter()
        set_deterministic_seed(req.seed, device=self.device)
        req_clean = replace(req, prompt_tags=sanitize_prompt_text(req.prompt_tags))
        adaptive_enabled = bool(req_clean.auto_adaptive)
        adaptive_plan: Dict[str, Any] = {}
        rhythm_conflict = False
        if adaptive_enabled:
            adaptive_plan = resolve_initial_adaptive_plan(
                req_clean.prompt_tags,
                req_clean.duration_seconds,
                lm_variant=ctx.get("lm_model_id", req_clean.lm_variant),
                lm_render_mode=ctx.get("lm_quant", req_clean.lm_render_mode),
                negative_prompt=req_clean.negative_prompt,
                instrumental=bool(req_clean.instrumental),
            )
            rhythm_conflict = bool(adaptive_plan["rhythm_conflict_detected"])
            req_clean = replace(
                req_clean,
                prompt_tags=sanitize_prompt_text(str(adaptive_plan["prompt_tags"])),
                negative_prompt=str(adaptive_plan["negative_prompt"]),
                duration_seconds=float(adaptive_plan["duration_seconds"]),
                lm_variant=str(adaptive_plan["lm_variant"]),
                lm_render_mode=str(adaptive_plan["lm_render_mode"]),
                lm_best_of_n=max(int(adaptive_plan["lm_best_of_n"]), int(req_clean.lm_best_of_n)),
                lm_static_cache=bool(adaptive_plan["lm_static_cache"]),
                lm_repetition_penalty=float(adaptive_plan["base_rep_penalty"]),
                solver_name=str(adaptive_plan["solver_name"]),
                num_inference_steps=int(adaptive_plan["num_inference_steps"]),
                refine=bool(adaptive_plan["refine"]),
                refine_denoise=float(adaptive_plan["refine_denoise"]),
                guidance_scale=float(adaptive_plan["guidance_scale"]),
                timestep_shift=float(adaptive_plan["timestep_shift"]),
                teacache_thresh=float(adaptive_plan["teacache_thresh"]),
                cfg_interval=str(adaptive_plan["cfg_interval"]),
            )
        else:
            clap_pos, neg_sanitized = sanitize_clap_positive_prompt(
                req_clean.prompt_tags,
                negative_prompt=req_clean.negative_prompt,
                force_vocal_suppression=bool(req_clean.instrumental),
            )
            req_clean = replace(req_clean, negative_prompt=neg_sanitized)
            adaptive_plan = {
                "clap_sanitized_prompt": clap_pos,
                "negative_prompt": neg_sanitized,
                "rhythm_conflict_detected": False,
            }

        det = loop_detector
        if det is None and adaptive_enabled:
            det = OnTheGoLoopDetector(base_rep_penalty=req_clean.lm_repetition_penalty)
        elif det is not None:
            det.base_rep_penalty = max(det.MIN_PENALTY, min(det.MAX_PENALTY, round(float(req_clean.lm_repetition_penalty), 4)))
            det.reset()

        cond_engine: ACE15ConditioningEngine = ctx["cond_engine"]
        plan = cond_engine.build_conditioning_plan_with_loaded_group(
            cache_key=f"wf_seed{req_clean.seed}",
            prompt_tags=req_clean.prompt_tags,
            lyrics=req_clean.lyrics,
            duration_seconds=req_clean.duration_seconds,
            seed=req_clean.seed,
            lm=ctx.get("lm"),
            lm_tokenizer=ctx.get("lm_tokenizer"),
            text_encoder=ctx["text_encoder"],
            cond_bundle=ctx["cond_bundle"],
            use_lm_planner=bool(req_clean.use_lm_planner),
            bpm=req_clean.bpm,
            key_scale=req_clean.key_scale,
            time_signature=req_clean.time_signature,
            vocal_language=req_clean.vocal_language,
            instrumental=bool(req_clean.instrumental),
            auto_hiragana=bool(req_clean.auto_hiragana),
            lm_best_of_n=int(req_clean.lm_best_of_n),
            lm_temperature=float(req_clean.lm_temperature),
            lm_top_p=float(req_clean.lm_top_p),
            lm_cfg_scale=float(req_clean.lm_cfg_scale),
            lm_repetition_penalty=float(req_clean.lm_repetition_penalty),
            loop_detector=det,
            negative_prompt=req_clean.negative_prompt,
        )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        s1_tel = (
            dict(plan.loop_telemetry)
            if plan.loop_telemetry
            else (
                det.get_telemetry()
                if det is not None
                else {
                    "stage1a_initial_rep_penalty": round(float(req_clean.lm_repetition_penalty), 4),
                    "stage1a_final_rep_penalty": round(float(req_clean.lm_repetition_penalty), 4),
                    "stage1a_max_rep_penalty": round(float(req_clean.lm_repetition_penalty), 4),
                    "stage1a_loop_interventions": 0,
                    "stage1a_min_window_diversity": 1.0,
                    "stage1a_code_diversity_pct": 0.0,
                }
            )
        )
        elapsed_s = round(time.perf_counter() - t0, 4)
        snap = get_memory_snapshot("wave1_item_end", device=self.device)
        return {
            "seed": int(req_clean.seed),
            "audio_code_ids": list(plan.audio_code_ids),
            "encoder_hidden_states": plan.encoder_hidden_states.detach().cpu(),
            "encoder_attention_mask": plan.encoder_attention_mask.detach().cpu(),
            "null_condition_emb": plan.null_condition_emb.detach().cpu(),
            "context_latents": plan.context_latents.detach().cpu(),
            "uncond_encoder_hidden_states": (
                plan.uncond_encoder_hidden_states.detach().cpu()
                if plan.uncond_encoder_hidden_states is not None
                else None
            ),
            "uncond_encoder_attention_mask": (
                plan.uncond_encoder_attention_mask.detach().cpu()
                if plan.uncond_encoder_attention_mask is not None
                else None
            ),
            "latent_frames_25hz": int(plan.latent_frames_25hz),
            "is_instrumental": bool(plan.is_instrumental),
            "is_remix_mode": bool(plan.is_remix_mode),
            "effective_caption": plan.effective_caption,
            "clap_sanitized_prompt": plan.clap_sanitized_prompt,
            "negative_prompt": plan.negative_prompt,
            "planned_metadata": dict(plan.planned_metadata),
            "resolved_request": {
                "solver_name": req_clean.solver_name,
                "num_inference_steps": int(req_clean.num_inference_steps),
                "guidance_scale": float(req_clean.guidance_scale),
                "timestep_shift": float(req_clean.timestep_shift),
                "teacache_thresh": float(req_clean.teacache_thresh),
                "cfg_interval": str(req_clean.cfg_interval),
                "cfg_type": str(req_clean.cfg_type),
                "refine": bool(req_clean.refine),
                "refine_denoise": float(req_clean.refine_denoise),
                "refine_steps": int(req_clean.refine_steps),
                "lm_variant": str(ctx.get("lm_model_id", req_clean.lm_variant)),
                "lm_render_mode": str(ctx.get("lm_quant", req_clean.lm_render_mode)),
                "lm_best_of_n": int(req_clean.lm_best_of_n),
                "lm_static_cache": bool(req_clean.lm_static_cache),
                "auto_adaptive": adaptive_enabled,
                "rhythm_conflict_detected": rhythm_conflict,
                "duration_seconds": float(req_clean.duration_seconds),
            },
            "adaptive_plan": adaptive_plan,
            "cp1_telemetry": s1_tel,
            "stage1_time_sec": elapsed_s,
            "stage1_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
        }

    def unload_stage1_group(self, ctx: Dict[str, Any]) -> float:
        """Wave 1 Unload: release 5Hz-LM + Qwen3-Emb + CondBundle and assert `< 5.0 MB` residual."""
        lm_mod = ctx.pop("lm", None)
        text_enc = ctx.pop("text_encoder", None)
        cond_bun = ctx.pop("cond_bundle", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave1_stage1_group_unload", lm_mod, text_enc, cond_bun)
        del lm_mod, text_enc, cond_bun
        return residual_mb

    # ------------------------------------------------------------------
    # Strictly Isolated Wave 1A (5Hz-LM ONLY, <= 6.2 GB) & Wave 1B (Cond)
    # ------------------------------------------------------------------
    def load_stage1a_lm_group(
        self,
        lm_model_id: str,
        lm_quant: str = "auto",
        lm_static_cache: bool = True,
        dit_model_id: str = "acestep-v15-xl-sft",
        allow_download: bool = True,
    ) -> Dict[str, Any]:
        """Wave 1A Load: stream ONLY 5Hz-LM into dedicated VRAM (full ~6.0-6.2 GB isolated budget)."""
        reset_peak_vram_stats(self.device)
        use_lm = (lm_model_id or "").strip().lower() not in ("", "none", "off", "disabled")
        lm_var = validate_lm_variant(lm_model_id) if use_lm else DEFAULT_LM_VARIANT
        total_vram_mb = float(self.hardware_info.get("total_vram_mb") or 8192.0)
        eff_lm_mode = resolve_lm_render_mode(lm_var, lm_quant, total_vram_mb=total_vram_mb) if use_lm else "bf16"
        paths = self.resolve_v15_checkpoints(
            dit_model_id,
            allow_download=allow_download,
            lm_variant=lm_var,
            use_lm_planner=use_lm,
        )
        lm_mod = None
        lm_tok = None
        if use_lm:
            lm_loader = FiveHzLMPlanner(
                paths["lm_5hz"],
                device=self.device,
                dtype=self.dtype,
                render_mode=eff_lm_mode,
                use_static_cache=bool(lm_static_cache),
            )
            lm_mod, lm_tok = lm_loader._load_lm_bf16()
            del lm_loader
        return {
            "lm_model_id": lm_var if use_lm else "disabled",
            "lm_quant": eff_lm_mode,
            "lm_static_cache": bool(lm_static_cache),
            "dit_model_id": dit_model_id,
            "paths": paths,
            "lm": lm_mod,
            "lm_tokenizer": lm_tok,
        }

    @torch.inference_mode()
    def run_stage1a_lm_item(
        self,
        ctx: Dict[str, Any],
        req: SynthesisRequest,
        loop_detector: Optional[OnTheGoLoopDetector] = None,
    ) -> Dict[str, Any]:
        """Wave 1A Item Forward: run ONLY 5Hz-LM planning with full 6.2 GB VRAM isolation."""
        from src.models.lm_planner import ShardedLMPlanner
        from src.tokenizer import (
            CANONICAL_INSTRUMENTAL_LANGUAGE,
            CANONICAL_INSTRUMENTAL_LYRICS,
            LMPlanOutput,
            enrich_instrumental_caption,
        )

        t0 = time.perf_counter()
        set_deterministic_seed(req.seed, device=self.device)
        req_clean = replace(req, prompt_tags=sanitize_prompt_text(req.prompt_tags))
        adaptive_enabled = bool(req_clean.auto_adaptive)
        adaptive_plan: Dict[str, Any] = {}
        rhythm_conflict = False
        if adaptive_enabled:
            adaptive_plan = resolve_initial_adaptive_plan(
                req_clean.prompt_tags,
                req_clean.duration_seconds,
                lm_variant=ctx.get("lm_model_id", req_clean.lm_variant),
                lm_render_mode=ctx.get("lm_quant", req_clean.lm_render_mode),
                negative_prompt=req_clean.negative_prompt,
                instrumental=bool(req_clean.instrumental),
            )
            rhythm_conflict = bool(adaptive_plan["rhythm_conflict_detected"])
            req_clean = replace(
                req_clean,
                prompt_tags=sanitize_prompt_text(str(adaptive_plan["prompt_tags"])),
                negative_prompt=str(adaptive_plan["negative_prompt"]),
                duration_seconds=float(adaptive_plan["duration_seconds"]),
                lm_variant=str(adaptive_plan["lm_variant"]),
                lm_render_mode=str(adaptive_plan["lm_render_mode"]),
                lm_best_of_n=max(int(adaptive_plan["lm_best_of_n"]), int(req_clean.lm_best_of_n)),
                lm_static_cache=bool(adaptive_plan["lm_static_cache"]),
                lm_repetition_penalty=float(adaptive_plan["base_rep_penalty"]),
                solver_name=str(adaptive_plan["solver_name"]),
                num_inference_steps=int(adaptive_plan["num_inference_steps"]),
                refine=bool(adaptive_plan["refine"]),
                refine_denoise=float(adaptive_plan["refine_denoise"]),
                guidance_scale=float(adaptive_plan["guidance_scale"]),
                timestep_shift=float(adaptive_plan["timestep_shift"]),
                teacache_thresh=float(adaptive_plan["teacache_thresh"]),
                cfg_interval=str(adaptive_plan["cfg_interval"]),
            )
        else:
            clap_pos, neg_sanitized = sanitize_clap_positive_prompt(
                req_clean.prompt_tags,
                negative_prompt=req_clean.negative_prompt,
                force_vocal_suppression=bool(req_clean.instrumental),
            )
            req_clean = replace(req_clean, negative_prompt=neg_sanitized)
            adaptive_plan = {
                "clap_sanitized_prompt": clap_pos,
                "negative_prompt": neg_sanitized,
                "rhythm_conflict_detected": False,
            }

        det = loop_detector
        if det is None and adaptive_enabled:
            det = OnTheGoLoopDetector(base_rep_penalty=req_clean.lm_repetition_penalty)
        elif det is not None:
            det.base_rep_penalty = max(det.MIN_PENALTY, min(det.MAX_PENALTY, round(float(req_clean.lm_repetition_penalty), 4)))
            det.reset()

        is_inst = bool(req_clean.instrumental)
        eff_prompt = enrich_instrumental_caption(req_clean.prompt_tags) if is_inst else req_clean.prompt_tags
        eff_lyrics = CANONICAL_INSTRUMENTAL_LYRICS if is_inst else req_clean.lyrics
        lm_plan = LMPlanOutput(planned_caption=eff_prompt)
        sel_tel: Dict[str, Any] = {}
        lm_mod = ctx.get("lm")
        lm_tok = ctx.get("lm_tokenizer")
        if bool(req_clean.use_lm_planner) and lm_mod is not None and lm_tok is not None and not req_clean.repaint_enable:
            lm_ckpt_path = Path(ctx["paths"]["lm_5hz"])
            sharded_helper = ShardedLMPlanner(
                checkpoints_root=lm_ckpt_path.parent,
                lm_variant=lm_ckpt_path.name,
                precision=str(ctx.get("lm_quant", req_clean.lm_render_mode)),
                device=self.device,
                dtype=self.dtype,
                use_static_cache=bool(ctx.get("lm_static_cache", True)),
            )
            lm_res = sharded_helper.plan_with_loaded_lm(
                lm=lm_mod,
                tokenizer=lm_tok,
                caption=eff_prompt,
                lyrics=eff_lyrics,
                duration_seconds=req_clean.duration_seconds,
                seed=req_clean.seed,
                bpm=req_clean.bpm,
                key_scale=req_clean.key_scale,
                time_signature=req_clean.time_signature,
                lm_temperature=float(req_clean.lm_temperature),
                lm_top_p=float(req_clean.lm_top_p),
                lm_cfg_scale=float(req_clean.lm_cfg_scale),
                lm_repetition_penalty=float(req_clean.lm_repetition_penalty),
                best_of_n=max(1, int(req_clean.lm_best_of_n)),
                instrumental=is_inst,
                loop_detector=det,
            )
            lm_plan = lm_res.plan
            sel_tel = dict(lm_res.selected_loop_telemetry)
            del sharded_helper, lm_res
            if is_inst:
                lm_plan.planned_caption = enrich_instrumental_caption(lm_plan.planned_caption or eff_prompt)
                lm_plan.planned_metadata["language"] = CANONICAL_INSTRUMENTAL_LANGUAGE
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed_s = round(time.perf_counter() - t0, 4)
        snap = get_memory_snapshot("wave1a_lm_item_end", device=self.device)
        return {
            "req_clean": req_clean,
            "adaptive_enabled": adaptive_enabled,
            "adaptive_plan": adaptive_plan,
            "rhythm_conflict": rhythm_conflict,
            "lm_plan": lm_plan,
            "loop_telemetry": sel_tel,
            "lm_model_id": str(ctx.get("lm_model_id", req_clean.lm_variant)),
            "lm_quant": str(ctx.get("lm_quant", req_clean.lm_render_mode)),
            "stage1a_time_sec": elapsed_s,
            "stage1a_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
        }

    def unload_stage1a_lm_group(self, ctx: Dict[str, Any]) -> float:
        """Wave 1A Unload: strictly release 5Hz-LM from VRAM to 0.0 MB before Wave 1B conditioning."""
        lm_mod = ctx.pop("lm", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave1a_5hz_lm_unload", lm_mod)
        del lm_mod
        return residual_mb

    def load_stage1b_cond_group(
        self,
        dit_model_id: str = "acestep-v15-xl-sft",
        allow_download: bool = True,
    ) -> Dict[str, Any]:
        """Wave 1B Load: stream ONLY Qwen3-Embedding-0.6B + V15 ConditioningBundle (~2.7 GB VRAM)."""
        reset_peak_vram_stats(self.device)
        paths = self.resolve_v15_checkpoints(
            dit_model_id,
            allow_download=allow_download,
            use_lm_planner=False,
        )
        cond_engine = ACE15ConditioningEngine(
            text_encoder_dir=paths["text_encoder"],
            dit_checkpoint_dir=paths["dit"],
            lm_checkpoint_dir=None,
            device=self.device,
            dtype=self.dtype,
        )
        text_encoder = cond_engine._load_text_encoder_bf16()
        cond_bundle = cond_engine._load_conditioning_bundle_bf16()
        return {
            "dit_model_id": dit_model_id,
            "paths": paths,
            "cond_engine": cond_engine,
            "text_encoder": text_encoder,
            "cond_bundle": cond_bundle,
        }

    @torch.inference_mode()
    def run_stage1b_cond_item(
        self,
        ctx1b: Dict[str, Any],
        s1a_item: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Wave 1B Item Forward: encode text/lyrics + detokenize 5Hz codes -> CPU-serializable `stage1.pt`."""
        t0 = time.perf_counter()
        req_clean: SynthesisRequest = s1a_item["req_clean"]
        cond_engine: ACE15ConditioningEngine = ctx1b["cond_engine"]
        plan = cond_engine.build_conditioning_plan_with_loaded_group(
            cache_key=f"wf_seed{req_clean.seed}",
            prompt_tags=req_clean.prompt_tags,
            lyrics=req_clean.lyrics,
            duration_seconds=req_clean.duration_seconds,
            seed=req_clean.seed,
            lm=None,
            lm_tokenizer=None,
            text_encoder=ctx1b["text_encoder"],
            cond_bundle=ctx1b["cond_bundle"],
            use_lm_planner=bool(req_clean.use_lm_planner),
            bpm=req_clean.bpm,
            key_scale=req_clean.key_scale,
            time_signature=req_clean.time_signature,
            vocal_language=req_clean.vocal_language,
            instrumental=bool(req_clean.instrumental),
            auto_hiragana=bool(req_clean.auto_hiragana),
            lm_best_of_n=int(req_clean.lm_best_of_n),
            lm_temperature=float(req_clean.lm_temperature),
            lm_top_p=float(req_clean.lm_top_p),
            lm_cfg_scale=float(req_clean.lm_cfg_scale),
            lm_repetition_penalty=float(req_clean.lm_repetition_penalty),
            negative_prompt=req_clean.negative_prompt,
            precomputed_lm_plan=(s1a_item["lm_plan"], s1a_item["loop_telemetry"]),
        )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        s1_tel = (
            dict(plan.loop_telemetry)
            if plan.loop_telemetry
            else {
                "stage1a_initial_rep_penalty": round(float(req_clean.lm_repetition_penalty), 4),
                "stage1a_final_rep_penalty": round(float(req_clean.lm_repetition_penalty), 4),
                "stage1a_max_rep_penalty": round(float(req_clean.lm_repetition_penalty), 4),
                "stage1a_loop_interventions": 0,
                "stage1a_min_window_diversity": 1.0,
                "stage1a_code_diversity_pct": 0.0,
            }
        )
        s1b_elapsed_s = round(time.perf_counter() - t0, 4)
        snap = get_memory_snapshot("wave1b_cond_item_end", device=self.device)
        return {
            "seed": int(req_clean.seed),
            "audio_code_ids": list(plan.audio_code_ids),
            "encoder_hidden_states": plan.encoder_hidden_states.detach().cpu(),
            "encoder_attention_mask": plan.encoder_attention_mask.detach().cpu(),
            "null_condition_emb": plan.null_condition_emb.detach().cpu(),
            "context_latents": plan.context_latents.detach().cpu(),
            "uncond_encoder_hidden_states": (
                plan.uncond_encoder_hidden_states.detach().cpu()
                if plan.uncond_encoder_hidden_states is not None
                else None
            ),
            "uncond_encoder_attention_mask": (
                plan.uncond_encoder_attention_mask.detach().cpu()
                if plan.uncond_encoder_attention_mask is not None
                else None
            ),
            "latent_frames_25hz": int(plan.latent_frames_25hz),
            "is_instrumental": bool(plan.is_instrumental),
            "is_remix_mode": bool(plan.is_remix_mode),
            "effective_caption": plan.effective_caption,
            "clap_sanitized_prompt": plan.clap_sanitized_prompt,
            "negative_prompt": plan.negative_prompt,
            "planned_metadata": dict(plan.planned_metadata),
            "resolved_request": {
                "solver_name": req_clean.solver_name,
                "num_inference_steps": int(req_clean.num_inference_steps),
                "guidance_scale": float(req_clean.guidance_scale),
                "timestep_shift": float(req_clean.timestep_shift),
                "teacache_thresh": float(req_clean.teacache_thresh),
                "cfg_interval": str(req_clean.cfg_interval),
                "cfg_type": str(req_clean.cfg_type),
                "refine": bool(req_clean.refine),
                "refine_denoise": float(req_clean.refine_denoise),
                "refine_steps": int(req_clean.refine_steps),
                "lm_variant": s1a_item["lm_model_id"],
                "lm_render_mode": s1a_item["lm_quant"],
                "lm_best_of_n": int(req_clean.lm_best_of_n),
                "lm_static_cache": bool(req_clean.lm_static_cache),
                "auto_adaptive": bool(s1a_item["adaptive_enabled"]),
                "rhythm_conflict_detected": bool(s1a_item["rhythm_conflict"]),
                "duration_seconds": float(req_clean.duration_seconds),
            },
            "adaptive_plan": s1a_item["adaptive_plan"],
            "cp1_telemetry": s1_tel,
            "stage1a_time_sec": round(float(s1a_item["stage1a_time_sec"]), 4),
            "stage1b_time_sec": s1b_elapsed_s,
            "stage1a_peak_vram_mb": round(float(s1a_item["stage1a_peak_vram_mb"]), 2),
            "stage1b_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
            "stage1_time_sec": round(float(s1a_item["stage1a_time_sec"]) + s1b_elapsed_s, 4),
            "stage1_peak_vram_mb": round(max(float(s1a_item["stage1a_peak_vram_mb"]), float(snap.vram_peak_mb)), 2),
        }

    def unload_stage1b_cond_group(self, ctx: Dict[str, Any]) -> float:
        """Wave 1B Unload: strictly release Qwen3-Emb + CondBundle to 0.0 MB before Wave 2 DiT."""
        text_enc = ctx.pop("text_encoder", None)
        cond_bun = ctx.pop("cond_bundle", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave1b_cond_group_unload", text_enc, cond_bun)
        del text_enc, cond_bun
        return residual_mb

    def load_stage2_group(
        self,
        dit_model_id: str,
        dit_render_mode: str = "auto",
        allow_download: bool = True,
    ) -> Dict[str, Any]:
        """Wave 2 Load: stream `AceStepV15DiTBackbone` (e.g. 4B-XL INT8) ONCE into VRAM."""
        reset_peak_vram_stats(self.device)
        variant = validate_dit_variant(dit_model_id)
        total_vram_mb = float(self.hardware_info.get("total_vram_mb") or 8192.0)
        eff_mode = resolve_dit_render_mode(variant, dit_render_mode, total_vram_mb=total_vram_mb)
        paths = self.resolve_v15_checkpoints(
            variant,
            allow_download=allow_download,
            lm_variant=DEFAULT_LM_VARIANT,
            use_lm_planner=False,
        )
        dit = self._load_dit_backbone(paths["dit"], render_mode=eff_mode)
        return {
            "dit_variant": variant,
            "dit_render_mode": eff_mode,
            "dit": dit,
        }

    @torch.inference_mode()
    def run_stage2_item(
        self,
        ctx: Dict[str, Any],
        req: SynthesisRequest,
        stage1_payload: Dict[str, Any],
        denoising_guard: Optional[OnTheGoDenoisingGuard] = None,
    ) -> Dict[str, Any]:
        """Wave 2 Item Forward: isolated RNG + fresh TeaCache/CP2 guard -> CPU-serializable `stage2.pt` dict."""
        t0 = time.perf_counter()
        res_req = stage1_payload.get("resolved_request", {})
        eff_seed = int(stage1_payload.get("seed", req.seed))
        solver_name = str(res_req.get("solver_name", req.solver_name))
        solver_eta = float(res_req.get("solver_eta", req.solver_eta))
        steps = int(res_req.get("num_inference_steps", req.num_inference_steps))
        guidance = float(res_req.get("guidance_scale", req.guidance_scale))
        shift = float(res_req.get("timestep_shift", req.timestep_shift))
        teacache_thresh = max(0.0, float(res_req.get("teacache_thresh", req.teacache_thresh)))
        cfg_interval_raw = str(res_req.get("cfg_interval", req.cfg_interval))
        cfg_type = str(res_req.get("cfg_type", req.cfg_type))
        refine_flag = bool(res_req.get("refine", req.refine))
        refine_denoise = float(res_req.get("refine_denoise", req.refine_denoise))
        refine_steps_req = int(res_req.get("refine_steps", req.refine_steps))
        adaptive_enabled = bool(res_req.get("auto_adaptive", req.auto_adaptive))

        cfg_start, cfg_end, cfg_interval_norm = parse_cfg_interval(cfg_interval_raw)
        dit: AceStepV15DiTBackbone = ctx["dit"]

        generator = set_deterministic_seed(eff_seed, device=self.device)
        frames_25hz = int(stage1_payload["latent_frames_25hz"])
        latent_shape = (1, frames_25hz, 64)
        noise_x1 = torch.randn(latent_shape, generator=generator, device=self.device, dtype=self.dtype)

        do_cfg = guidance > 1.0
        enc_h = stage1_payload["encoder_hidden_states"].to(device=self.device, dtype=self.dtype)
        enc_m = stage1_payload["encoder_attention_mask"].to(device=self.device, dtype=torch.bool)
        ctx_lat = stage1_payload["context_latents"].to(device=self.device, dtype=self.dtype)
        uncond_h_raw = stage1_payload.get("uncond_encoder_hidden_states")
        uncond_m_raw = stage1_payload.get("uncond_encoder_attention_mask")

        if do_cfg:
            if uncond_h_raw is not None and uncond_m_raw is not None:
                neg_h = uncond_h_raw.to(device=self.device, dtype=self.dtype)
                neg_m = uncond_m_raw.to(device=self.device, dtype=torch.bool)
                pos_len = int(enc_h.shape[1])
                neg_len = int(neg_h.shape[1])
                max_len = max(pos_len, neg_len)
                pos_h_pad = F.pad(enc_h, (0, 0, 0, max_len - pos_len)) if pos_len < max_len else enc_h
                neg_h_pad = F.pad(neg_h, (0, 0, 0, max_len - neg_len)) if neg_len < max_len else neg_h
                pos_m_pad = F.pad(enc_m, (0, max_len - pos_len), value=False) if pos_len < max_len else enc_m
                neg_m_pad = F.pad(neg_m, (0, max_len - neg_len), value=False) if neg_len < max_len else neg_m
                enc_h_cat = torch.cat([pos_h_pad, neg_h_pad], dim=0).to(dtype=self.dtype)
                enc_m_cat = torch.cat([pos_m_pad, neg_m_pad], dim=0)
                del neg_h, neg_m, pos_h_pad, neg_h_pad, pos_m_pad, neg_m_pad
            else:
                null_h = stage1_payload["null_condition_emb"].to(device=self.device, dtype=self.dtype).expand_as(enc_h)
                enc_h_cat = torch.cat([enc_h, null_h], dim=0).to(dtype=self.dtype)
                enc_m_cat = torch.cat([enc_m, enc_m], dim=0)
                del null_h
            ctx_cat = torch.cat([ctx_lat, ctx_lat], dim=0).to(dtype=self.dtype)
        else:
            enc_h_cat, enc_m_cat, ctx_cat = enc_h, enc_m, ctx_lat

        guard = denoising_guard
        if guard is None and adaptive_enabled:
            guard = OnTheGoDenoisingGuard(base_cfg_end=cfg_end, expected_total_steps=steps)

        cross_kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        cross_kv_cache_single: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        teacache_state = TeaCacheState(thresh=teacache_thresh, denoising_guard=guard)
        momentum_buffer = MomentumBuffer() if cfg_type == "apg" else None
        last_apg_step = [-1]
        active_guidance = [guidance]
        active_total_steps = [steps]

        def velocity_fn(x_curr: torch.Tensor, t_scalar: torch.Tensor, step_idx: int) -> torch.Tensor:
            tot_s = max(1, active_total_steps[0])
            prog = float(step_idx) / float(tot_s)
            cur_end = guard.effective_cfg_end if guard is not None else cfg_end
            in_win = cfg_start <= prog <= cur_end
            g_s = active_guidance[0]
            if do_cfg and in_win and g_s > 1.0:
                x_in = torch.cat([x_curr, x_curr], dim=0).to(device=self.device, dtype=self.dtype)
                t_vec = t_scalar.expand(x_in.shape[0]).to(device=self.device, dtype=self.dtype)
                v_cat = dit(
                    hidden_states=x_in,
                    timestep=t_vec,
                    encoder_hidden_states=enc_h_cat,
                    encoder_attention_mask=enc_m_cat,
                    context_latents=ctx_cat,
                    cross_kv_cache=cross_kv_cache,
                    teacache_state=teacache_state,
                    step_idx=step_idx,
                    total_steps=tot_s,
                )
                v_cond, v_uncond = v_cat.chunk(2, dim=0)
                if cfg_type == "apg":
                    if step_idx != last_apg_step[0]:
                        last_apg_step[0] = step_idx
                        return apg_forward_v15(v_cond, v_uncond, g_s, momentum_buffer=momentum_buffer)
                    return apg_forward_v15(v_cond, v_uncond, g_s, momentum_buffer=None)
                return cfg_forward_v15(v_cond, v_uncond, g_s)

            t_vec = t_scalar.expand(x_curr.shape[0]).to(device=self.device, dtype=self.dtype)
            return dit(
                hidden_states=x_curr.to(device=self.device, dtype=self.dtype),
                timestep=t_vec,
                encoder_hidden_states=enc_h,
                encoder_attention_mask=enc_m,
                context_latents=ctx_lat,
                cross_kv_cache=cross_kv_cache_single if do_cfg else cross_kv_cache,
                teacache_state=teacache_state,
                step_idx=step_idx,
                total_steps=tot_s,
            )

        sampler = FlowMatchingODESampler(
            solver_name=solver_name,
            shift=shift,
            time_scale=1.0,
            buffer_dtype=self.dtype,
            eta=solver_eta,
            sde_seed=eff_seed + 31337,
        )
        refined_applied = False
        refine_denoise_eff = 0.0
        try:
            with bf16_autocast_context(self.device, self.dtype):
                integration = sampler.integrate(
                    latents=noise_x1,
                    velocity_fn=velocity_fn,
                    num_inference_steps=steps,
                )
                denoised = integration.latents.detach().to(device=self.device, dtype=self.dtype)
                int_solver_name = integration.solver_name
                int_solver_order = integration.solver_order
                int_scheduler_steps = integration.scheduler_steps
                int_total_nfe = integration.total_nfe
                del integration

                if refine_flag and refine_denoise > 0.0:
                    refine_denoise_eff = float(max(0.05, min(0.60, refine_denoise)))
                    r_steps = refine_steps_req if refine_steps_req > 0 else max(6, steps // 3)
                    ref_gen = set_deterministic_seed(eff_seed + 7919, device=self.device)
                    ref_eps = torch.randn(latent_shape, generator=ref_gen, device=self.device, dtype=self.dtype)
                    x_ref = ((1.0 - refine_denoise_eff) * denoised + refine_denoise_eff * ref_eps).to(
                        device=self.device, dtype=self.dtype
                    )
                    del ref_eps
                    ref_unit = build_shifted_schedule_v15(
                        r_steps,
                        shift=max(1.0, shift * 0.5),
                        device=self.device,
                        dtype=torch.float32,
                    )
                    ref_sched = (ref_unit * refine_denoise_eff).to(device=self.device, dtype=self.dtype)
                    ref_sched[-1] = 0.0
                    del ref_unit
                    sampler.clear_buffers()
                    teacache_state.reset()
                    if momentum_buffer is not None:
                        momentum_buffer.reset()
                    last_apg_step[0] = -1
                    active_guidance[0] = min(guidance, 4.5)
                    active_total_steps[0] = r_steps
                    ref_int = sampler.integrate(
                        latents=x_ref,
                        velocity_fn=velocity_fn,
                        num_inference_steps=r_steps,
                        custom_schedule=ref_sched,
                    )
                    denoised = ref_int.latents.detach().to(device=self.device, dtype=self.dtype)
                    int_scheduler_steps += ref_int.scheduler_steps
                    int_total_nfe += ref_int.total_nfe
                    refined_applied = True
                    del ref_int, x_ref, ref_sched

            teacache_skipped = int(teacache_state.skipped_steps)
            s2_tel = (
                guard.get_telemetry()
                if guard is not None
                else {
                    "stage2_guard_forced_evals": 0,
                    "stage2_effective_cfg_end": round(float(cfg_end), 4),
                    "stage2_mean_adaln_drift": 0.0,
                }
            )
            eff_cfg_interval = f"{cfg_start},{float(s2_tel['stage2_effective_cfg_end'])}"
            denoised_cpu = denoised.detach().cpu()
            del denoised
        finally:
            sampler.clear_buffers()
            teacache_state.reset()
            teacache_state.denoising_guard = None
            cross_kv_cache.clear()
            cross_kv_cache_single.clear()
            if momentum_buffer is not None:
                momentum_buffer.reset()
            del velocity_fn, enc_h, enc_m, ctx_lat, enc_h_cat, enc_m_cat, ctx_cat, noise_x1
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        elapsed_s = round(time.perf_counter() - t0, 4)
        snap = get_memory_snapshot("wave2_item_end", device=self.device)
        return {
            "seed": eff_seed,
            "denoised_latents": denoised_cpu,
            "solver_name": int_solver_name,
            "solver_order": int(int_solver_order),
            "scheduler_steps": int(int_scheduler_steps),
            "total_nfe": int(int_total_nfe),
            "teacache_thresh": teacache_thresh,
            "teacache_skipped_steps": teacache_skipped,
            "cfg_interval": eff_cfg_interval,
            "guidance_scale": guidance,
            "timestep_shift": shift,
            "refine": refined_applied,
            "refine_denoise": refine_denoise_eff,
            "dit_variant": str(ctx["dit_variant"]),
            "dit_render_mode": str(ctx["dit_render_mode"]),
            "cp2_telemetry": s2_tel,
            "stage2_time_sec": elapsed_s,
            "stage2_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
        }

    def unload_stage2_group(self, ctx: Dict[str, Any]) -> float:
        """Wave 2 Unload: release `AceStepV15DiTBackbone` and assert `< 5.0 MB` residual."""
        dit_mod = ctx.pop("dit", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave2_stage2_dit_unload", dit_mod)
        del dit_mod
        return residual_mb

    def load_stage3a_vae(
        self,
        allow_download: bool = True,
        vae_variant: str = DEFAULT_VAE_VARIANT,
        vae_custom_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Wave 3 Load: stream `AutoencoderOobleck` (default / ScragVAE / custom GGUF) FP32 decoder ONCE into VRAM."""
        reset_peak_vram_stats(self.device)
        paths = self.resolve_v15_checkpoints(
            DEFAULT_DIT_VARIANT,
            allow_download=allow_download,
            lm_variant=DEFAULT_LM_VARIANT,
            use_lm_planner=False,
            vae_variant=vae_variant,
            vae_custom_path=vae_custom_path,
        )
        vae_helper = AcousticVAEV15(paths["vae"], device=self.device, dtype=self.dtype)
        vae_decoder = vae_helper._load_oobleck_bf16(load_encoder=False, load_decoder=True, load_dtype=torch.float32)
        return {
            "vae_helper": vae_helper,
            "vae_decoder": vae_decoder,
            "vae_variant": vae_variant,
            "vae_path": str(paths["vae"]),
        }

    @torch.inference_mode()
    def run_stage3a_item(
        self,
        ctx: Dict[str, Any],
        req: SynthesisRequest,
        stage2_payload: Dict[str, Any],
        raw_wav_path: str | Path,
    ) -> Dict[str, Any]:
        """Wave 3 Item Forward: decode `stage2.pt` latents to 48 kHz 24-bit `raw_wav_path` on CPU."""
        t0 = time.perf_counter()
        set_deterministic_seed(int(stage2_payload.get("seed", req.seed)), device=self.device)
        vae_helper: AcousticVAEV15 = ctx["vae_helper"]
        vae_decoder = ctx["vae_decoder"]
        waveform, sr = vae_helper.decode_with_loaded_decoder(vae_decoder, stage2_payload["denoised_latents"])
        saved_raw = AcousticVAEV15.save_audio(waveform, raw_wav_path, sample_rate=sr, audio_format="wav")
        duration_sec = round(float(waveform.shape[-1]) / float(max(1, sr)), 3)
        del waveform
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elapsed_s = round(time.perf_counter() - t0, 4)
        snap = get_memory_snapshot("wave3_item_end", device=self.device)
        return {
            "raw_wav_path": saved_raw,
            "sample_rate": int(sr),
            "duration_seconds": duration_sec,
            "stage3a_time_sec": elapsed_s,
            "stage3a_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
        }

    def unload_stage3a_vae(self, ctx: Dict[str, Any]) -> float:
        """Wave 3 Unload: release `AutoencoderOobleck` decoder and assert `< 5.0 MB` residual."""
        vae_dec = ctx.pop("vae_decoder", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave3_stage3a_vae_unload", vae_dec)
        del vae_dec
        return residual_mb

    def run_stage3bc_batch(self, items_with_raw_wavs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Wave 4A Coalesced Stage 3B/3C: run CPU CP3 probe on all items, then load `htdemucs_6s` AT MOST ONCE."""
        import shutil

        if not items_with_raw_wavs:
            return []

        batch_specs: List[Dict[str, object]] = []
        cp3_per_item: List[Dict[str, Any]] = []
        pre_master_paths: List[Path] = []

        for entry in items_with_raw_wavs:
            req: SynthesisRequest = entry["req"]
            raw_wav = Path(str(entry["raw_wav_path"]))
            adaptive_enabled = bool(entry.get("auto_adaptive", req.auto_adaptive))
            wav_tensor, sr = AcousticVAEV15.load_stereo_audio(raw_wav, target_sr=AcousticVAEV15.SAMPLE_RATE)

            eff_mix_polish = bool(req.mix_polish)
            master_profile_eff = (req.master_profile or "none").strip().lower()
            if master_profile_eff not in MASTER_PROFILES:
                master_profile_eff = "none"

            if adaptive_enabled:
                probe_res = probe_and_route_post_vae(wav_tensor, sample_rate=sr)
                eff_mix_polish = bool(probe_res["mix_polish"])
                master_profile_eff = str(probe_res["master_profile"]).strip().lower()
                if master_profile_eff not in MASTER_PROFILES:
                    master_profile_eff = "clean_air"
                s3_tel = {
                    "stage3_probe_centroid_hz": float(probe_res["probe_centroid_hz"]),
                    "stage3_probe_hf_ratio": float(probe_res["probe_hf_power_ratio"]),
                    "stage3_probe_low_mid_ratio": float(probe_res["probe_low_mid_ratio"]),
                    "stage3_probe_crest_db": float(probe_res["probe_crest_db"]),
                    "stage3_selected_mix_polish": eff_mix_polish,
                    "stage3_selected_master_profile": master_profile_eff,
                    "stage3_adaptive_reason": str(probe_res["reason"]),
                }
            else:
                s3_tel = {
                    "stage3_probe_centroid_hz": 0.0,
                    "stage3_probe_hf_ratio": 0.0,
                    "stage3_probe_low_mid_ratio": 0.0,
                    "stage3_probe_crest_db": 0.0,
                    "stage3_selected_mix_polish": eff_mix_polish,
                    "stage3_selected_master_profile": master_profile_eff,
                    "stage3_adaptive_reason": "manual_config",
                }

            out_dir = Path(req.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            base_name = str(entry.get("output_stem") or raw_wav.stem.removesuffix("_stage3a_raw"))
            polish_tag = "_polish" if eff_mix_polish else ""
            staged_input = out_dir / f"{base_name}{polish_tag}_raw.wav"

            if eff_mix_polish:
                polished = apply_studio_mix_polish(wav_tensor, sample_rate=sr)
                AcousticVAEV15.save_audio(polished, staged_input, sample_rate=sr, audio_format="wav")
                del polished
            else:
                if raw_wav.resolve() != staged_input.resolve():
                    shutil.copy2(raw_wav, staged_input)
            del wav_tensor

            cp3_per_item.append(s3_tel)
            pre_master_paths.append(staged_input)
            batch_specs.append(
                {
                    "input_wav_path": str(staged_input),
                    "output_dir": str(out_dir),
                    "master_profile": master_profile_eff,
                    "save_stems": bool(req.separate_stems),
                    "skip_stems": bool(req.skip_stems),
                }
            )

        master_results, demucs_loaded, vram_rec = separate_and_master_stage3_coalesced(
            batch_specs=batch_specs,
            device=self.device,
        )
        residual_mb = float(vram_rec.post_purge_vram_mb) if vram_rec is not None else 0.0
        peak_mb = float(vram_rec.peak_vram_mb) if vram_rec is not None else 0.0
        assert residual_mb < 5.0, f"[wave4_demucs] Residual VRAM {residual_mb:.2f} MB >= 5.0 MB!"
        assert peak_mb < 7200.0, f"[wave4_demucs] Peak VRAM {peak_mb:.2f} MB >= 7,200.0 MB!"

        outputs: List[Dict[str, Any]] = []
        for idx, (entry, m_res, s3_tel, staged_p) in enumerate(
            zip(items_with_raw_wavs, master_results, cp3_per_item, pre_master_paths)
        ):
            final_wav = Path(m_res.mastered_wav_path)
            if final_wav.resolve() != staged_p.resolve() and staged_p.exists():
                try:
                    staged_p.unlink()
                except OSError:
                    pass
            outputs.append(
                {
                    "item_idx": entry.get("item_idx", idx),
                    "final_wav_path": str(final_wav),
                    "master_profile": m_res.master_profile,
                    "mix_polish": bool(s3_tel["stage3_selected_mix_polish"]),
                    "used_htdemucs": bool(m_res.used_htdemucs),
                    "demucs_model_loaded_once": bool(demucs_loaded),
                    "stage3bc_time_sec": float(m_res.elapsed_sec),
                    "stage3bc_peak_vram_mb": round(peak_mb if m_res.used_htdemucs else 0.0, 2),
                    "stage3bc_post_purge_vram_mb": round(residual_mb, 2),
                    "cp3_telemetry": s3_tel,
                    "stem_paths": dict(m_res.stem_paths),
                    "stems_zip_path": m_res.stems_zip_path,
                }
            )
        return outputs

    def load_primary_clap_group(self, allow_download: bool = True) -> Dict[str, Any]:
        """Wave 4B Load: load primary `laion/clap-htsat-unfused` evaluator ONCE."""
        reset_peak_vram_stats(self.device)
        model, processor, dev, clap_dtype = load_clap_model_pair(
            model_id=CLAP_MODEL_ID,
            revision=CLAP_SAFETENSORS_REVISION,
            device=self.device,
            allow_download=allow_download,
            enable_fusion=False,
        )
        return {"model": model, "processor": processor, "device": dev, "clap_dtype": clap_dtype}

    @torch.no_grad()
    def run_primary_clap_item(
        self,
        ctx: Dict[str, Any],
        sanitized_prompt: str,
        wav_path: str | Path,
    ) -> Dict[str, Any]:
        """Wave 4B Item Forward: evaluate 10s mean & peak-window CLAP + CPU spectral proxies."""
        clean_pos = sanitize_clap_positive_prompt(sanitize_prompt_text(sanitized_prompt))[0]
        mean_s, peak_s, _ = score_clap_windows_with_loaded(
            model=ctx["model"],
            processor=ctx["processor"],
            prompt_text=clean_pos,
            wav_path=wav_path,
            device=ctx["device"],
            clap_dtype=ctx["clap_dtype"],
            fuse_global_and_windows=False,
        )
        proxies = compute_acoustic_proxies(wav_path)
        snap = get_memory_snapshot("wave4_primary_clap_item", device=self.device)
        return {
            "clap_score": mean_s,
            "clap_peak_window_score": peak_s,
            "clap_sanitized_prompt": clean_pos,
            "clap_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
            **proxies,
        }

    def unload_primary_clap_group(self, ctx: Dict[str, Any]) -> float:
        """Wave 4B Unload: purge primary CLAP and assert `< 5.0 MB` residual."""
        mod = ctx.pop("model", None)
        proc = ctx.pop("processor", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave4_primary_clap_unload", mod, proc)
        del mod, proc
        return residual_mb

    def load_secondary_music_clap_group(self, allow_download: bool = True) -> Dict[str, Any]:
        """Wave 4C Load: load secondary `laion/larger_clap_music` (`enable_fusion=True`) ONCE."""
        reset_peak_vram_stats(self.device)
        model, processor, dev, clap_dtype = load_clap_model_pair(
            model_id=LARGER_CLAP_MUSIC_MODEL_ID,
            revision=LARGER_CLAP_MUSIC_REVISION,
            device=self.device,
            allow_download=allow_download,
            enable_fusion=True,
        )
        return {"model": model, "processor": processor, "device": dev, "clap_dtype": clap_dtype}

    @torch.no_grad()
    def run_secondary_music_clap_item(
        self,
        ctx: Dict[str, Any],
        sanitized_prompt: str,
        wav_path: str | Path,
    ) -> Dict[str, Any]:
        """Wave 4C Item Forward: compute global+local fused `clap_music_fused_score`."""
        clean_pos = sanitize_clap_positive_prompt(sanitize_prompt_text(sanitized_prompt))[0]
        _, _, fused_s = score_clap_windows_with_loaded(
            model=ctx["model"],
            processor=ctx["processor"],
            prompt_text=clean_pos,
            wav_path=wav_path,
            device=ctx["device"],
            clap_dtype=ctx["clap_dtype"],
            fuse_global_and_windows=True,
        )
        snap = get_memory_snapshot("wave4_music_clap_item", device=self.device)
        return {
            "clap_music_fused_score": fused_s,
            "music_clap_peak_vram_mb": round(float(snap.vram_peak_mb), 2),
        }

    def unload_secondary_music_clap_group(self, ctx: Dict[str, Any]) -> float:
        """Wave 4C Unload: purge secondary music CLAP and assert `< 5.0 MB` residual."""
        mod = ctx.pop("model", None)
        proc = ctx.pop("processor", None)
        ctx.clear()
        residual_mb, _ = self._inter_wave_cuda_cleanup("wave4_secondary_music_clap_unload", mod, proc)
        del mod, proc
        return residual_mb

    def diagnostics(self, dit_variant: str = DEFAULT_DIT_VARIANT) -> Dict[str, object]:
        sdpa_probe = verify_sdpa_backends(self.device)
        ckpt_ready = False
        ckpt_paths = None
        try:
            resolved = self.resolve_v15_checkpoints(dit_variant, allow_download=False)
            ckpt_paths = {k: str(v) for k, v in resolved.items()}
            ckpt_ready = True
        except FileNotFoundError:
            ckpt_ready = False

        return {
            "architecture": "ACE-Step 1.5 (2B & 4B XL Non-Distilled)",
            "allowed_dit_variants": list(ALLOWED_DIT_VARIANTS.keys()),
            "allowed_lm_variants": list(ALLOWED_LM_VARIANTS.keys()),
            "supported_dit_render_modes": list(SUPPORTED_DIT_RENDER_MODES),
            "supported_lm_render_modes": list(SUPPORTED_LM_RENDER_MODES),
            "excluded_variants": ["*turbo*"],
            "hardware": self.hardware_info,
            "sdpa_probe": sdpa_probe,
            "dtype": str(self.dtype),
            "vram_ceiling_mb": VRAM_CEILING_MB,
            "checkpoint_ready": ckpt_ready,
            "checkpoint_paths": ckpt_paths,
            "supported_solvers": list(SUPPORTED_SOLVERS),
        }
