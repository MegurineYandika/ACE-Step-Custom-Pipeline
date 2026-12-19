"""Stage-Coalesced Wavefront Batch Execution Engine for ACE-Step 1.5 (`<= 7.2 GB` VRAM).

Eliminates redundant per-track checkpoint load/purge thrashing across multi-track batches
by inverting the execution loop from `[for item in batch: for stage in 1..4]` to
`[for wave in 1..4: load_once -> process_all_items -> unload_and_purge]`:

  - Wave 1 (Stage 1A/1B/1C — Grouped by `(lm_model_id, lm_quant)`):
      Loads 5Hz-LM + Qwen3-Embedding + ConditioningBundle ONCE per planner group,
      executes isolated seeded planning (Best-of-N with per-candidate CP1 isolation),
      persists `item_{idx:03d}_stage1.pt` on CPU disk, and purges VRAM (`< 5.0 MB`).
  - Wave 2 (Stage 2 — Coalesced DiT Backbone, 1x Load):
      Loads DiT (e.g. `acestep-v15-xl-sft` INT8) ONCE, integrates all items with isolated
      RNG + fresh `OnTheGoDenoisingGuard` + `TeaCacheState`, saves `item_{idx:03d}_stage2.pt`,
      and purges VRAM (`< 5.0 MB`).
  - Wave 3 (Stage 3A — Coalesced Oobleck FP32 VAE, 1x Load):
      Loads `AutoencoderOobleck` decoder ONCE, decodes all items to 48 kHz 24-bit
      `item_{idx:03d}_stage3a_raw.wav`, and purges VRAM (`< 5.0 MB`).
  - Wave 4 (Stage 3B/3C + Sequential Dual-CLAP, 1x Load Each):
      Runs CPU `probe_and_route_post_vae()` on all raw WAVs, loads `htdemucs_6s` AT MOST ONCE
      for stem-aware mastering (`clean_air` / `rock_warmth`), purges VRAM, then sequentially
      loads `laion/clap-htsat-unfused` ONCE (10s mean + 10s peak window) and optional
      `laion/larger_clap_music` ONCE (`enable_fusion=True`), purging VRAM (`< 5.0 MB`) after each.

Supports fault-tolerant auto-resume (`resume=True`) from `benchmarks/wavefront_cache/<batch_id>/`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.adaptive_controller import (
    OnTheGoDenoisingGuard,
    OnTheGoLoopDetector,
    resolve_initial_adaptive_plan,
    sanitize_clap_positive_prompt,
)
from src.benchmark import ExperimentRecord, compute_acoustic_proxies, sanitize_prompt_text
from src.eval.metrics import BenchmarkLogger, ExperimentTelemetryRecord
from src.pipeline import (
    CustomACEStepPipeline,
    DEFAULT_LM_VARIANT,
    SynthesisRequest,
    SynthesisResult,
    resolve_dit_render_mode,
    resolve_lm_render_mode,
    validate_dit_variant,
    validate_lm_variant,
)
from src.stemmer import StemSeparationResult

logger = logging.getLogger("acestep.wavefront")


class WavefrontInterruptedAfterWave(RuntimeError):
    """Raised intentionally when `stop_after_wave` is set for fault-tolerant resume testing."""


@dataclass
class WavefrontJobItem:
    """Single synthesis specification inside a coalesced Wavefront batch."""

    req: SynthesisRequest
    item_idx: int = 0
    label: str = ""


@dataclass
class WavefrontBatchResult:
    """Complete execution telemetry and per-item results for a Wavefront batch run."""

    batch_id: str
    cache_dir: str
    execution_mode: str
    results: List[SynthesisResult]
    telemetry_records: List[ExperimentTelemetryRecord]
    total_model_loads: int
    total_vram_purges: int
    estimated_loads_saved: int
    wave1_wall_s: float
    wave2_wall_s: float
    wave3_wall_s: float
    wave4_wall_s: float
    total_batch_wall_s: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "batch_id": self.batch_id,
            "cache_dir": self.cache_dir,
            "num_items": len(self.results),
            "total_model_loads": self.total_model_loads,
            "total_vram_purges": self.total_vram_purges,
            "estimated_loads_saved": self.estimated_loads_saved,
            "wave1_wall_s": round(self.wave1_wall_s, 4),
            "wave2_wall_s": round(self.wave2_wall_s, 4),
            "wave3_wall_s": round(self.wave3_wall_s, 4),
            "wave4_wall_s": round(self.wave4_wall_s, 4),
            "total_batch_wall_s": round(self.total_batch_wall_s, 4),
        }


def _reset_isolated_item_seed(seed: int) -> None:
    """Reset Python, NumPy, CPU Torch, and CUDA RNG states for bit-exact per-item isolation."""
    s = int(seed) % (2**32)
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)


def _atomic_torch_save_cpu(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp), _use_new_zipfile_serialization=True)
    os.replace(tmp, path)


def _atomic_json_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class WavefrontBatchRunner:
    """Stage-Coalesced 4-Wave Batch Runner with CPU `.pt` checkpointing & fault-tolerant resume."""

    def __init__(
        self,
        pipeline: CustomACEStepPipeline,
        cache_root: str | Path = "benchmarks/wavefront_cache",
        benchmark_logger: Optional[BenchmarkLogger] = None,
    ):
        self.pipeline = pipeline
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.metrics_logger = benchmark_logger or BenchmarkLogger(
            benchmark_dir=self.pipeline.benchmark_logger.benchmark_dir
        )

    # ------------------------------------------------------------------
    # Artifact Paths & Disk Integrity Validators
    # ------------------------------------------------------------------
    @staticmethod
    def _stage1_path(batch_dir: Path, idx: int) -> Path:
        return batch_dir / f"item_{idx:03d}_stage1.pt"

    @staticmethod
    def _stage2_path(batch_dir: Path, idx: int) -> Path:
        return batch_dir / f"item_{idx:03d}_stage2.pt"

    @staticmethod
    def _stage3a_wav_path(batch_dir: Path, idx: int) -> Path:
        return batch_dir / f"item_{idx:03d}_stage3a_raw.wav"

    @staticmethod
    def _stage3a_meta_path(batch_dir: Path, idx: int) -> Path:
        return batch_dir / f"item_{idx:03d}_stage3a_meta.json"

    @staticmethod
    def _final_json_path(batch_dir: Path, idx: int) -> Path:
        return batch_dir / f"item_{idx:03d}_final.json"

    @staticmethod
    def _load_valid_pt(path: Path, required_keys: Sequence[str]) -> Optional[Dict[str, Any]]:
        if not path.exists() or path.stat().st_size <= 0:
            return None
        try:
            data = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(data, dict) and all(k in data for k in required_keys):
                return data
        except Exception as exc:
            logger.warning("Corrupt or incomplete cache file %s (%s); will recompute.", path.name, exc)
        return None

    @staticmethod
    def _is_valid_wav(path: Path) -> bool:
        return path.exists() and path.stat().st_size > 44

    @staticmethod
    def _load_valid_final_json(path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists() or path.stat().st_size <= 0:
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "final_wav_path" in data and "experiment_record" in data:
                if Path(str(data["final_wav_path"])).exists():
                    return data
        except Exception:
            pass
        return None

    def _resolve_stage1_group_key(self, req: SynthesisRequest) -> Tuple[str, str, bool]:
        """Determine canonical `(lm_model_id, lm_quant, lm_static_cache)` group key for Wave 1."""
        if not req.use_lm_planner or req.repaint_enable or bool(req.reference_audio_path):
            return ("disabled", "bf16", True)
        if req.auto_adaptive:
            plan_cfg = resolve_initial_adaptive_plan(
                req.prompt_tags,
                req.duration_seconds,
                lm_variant=req.lm_variant,
                lm_render_mode=req.lm_render_mode,
                negative_prompt=req.negative_prompt,
                instrumental=bool(req.instrumental),
            )
            return (
                str(plan_cfg["lm_variant"]),
                str(plan_cfg["lm_render_mode"]),
                bool(plan_cfg["lm_static_cache"]),
            )
        lm_var = validate_lm_variant(req.lm_variant or DEFAULT_LM_VARIANT)
        total_vram_mb = float(self.pipeline.hardware_info.get("total_vram_mb") or 8192.0)
        lm_mode = resolve_lm_render_mode(lm_var, req.lm_render_mode, total_vram_mb=total_vram_mb)
        return (lm_var, lm_mode, bool(req.lm_static_cache))

    def _resolve_stage2_group_key(self, req: SynthesisRequest) -> Tuple[str, str]:
        variant = validate_dit_variant(req.dit_variant)
        total_vram_mb = float(self.pipeline.hardware_info.get("total_vram_mb") or 8192.0)
        mode = resolve_dit_render_mode(variant, req.dit_render_mode, total_vram_mb=total_vram_mb)
        return (variant, mode)

    def _clear_inter_item_gpu_tensors(self) -> None:
        if torch.cuda.is_available() and self.pipeline.device.type == "cuda":
            torch.cuda.empty_cache()

    def run_batch(
        self,
        items: Sequence[WavefrontJobItem | SynthesisRequest],
        batch_id: Optional[str] = None,
        resume: bool = True,
        eval_clap: bool = True,
        eval_dual_clap: bool = True,
        keep_cache: bool = True,
        log_to_benchmarks: bool = True,
        stop_after_wave: Optional[int] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> WavefrontBatchResult:
        """Execute a multi-track batch across Waves 1..4 with 1x model load per stage & auto-resume."""
        t_batch_start = time.perf_counter()
        resolved_batch_id = (
            batch_id.strip()
            if (batch_id and batch_id.strip())
            else datetime.now(timezone.utc).strftime("wf_%Y%m%d_%H%M%S")
        )
        batch_dir = self.cache_root / resolved_batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)

        job_items: List[WavefrontJobItem] = []
        for idx, raw in enumerate(items):
            if isinstance(raw, WavefrontJobItem):
                job_items.append(WavefrontJobItem(req=raw.req, item_idx=idx, label=raw.label or f"item_{idx:03d}"))
            else:
                job_items.append(WavefrontJobItem(req=raw, item_idx=idx, label=f"item_{idx:03d}"))

        n_items = len(job_items)
        if n_items == 0:
            return WavefrontBatchResult(
                batch_id=resolved_batch_id,
                cache_dir=str(batch_dir),
                execution_mode="wavefront_coalesced",
                results=[],
                telemetry_records=[],
                total_model_loads=0,
                total_vram_purges=0,
                estimated_loads_saved=0,
                wave1_wall_s=0.0,
                wave2_wall_s=0.0,
                wave3_wall_s=0.0,
                wave4_wall_s=0.0,
                total_batch_wall_s=0.0,
            )

        def _report(msg: str, frac: float) -> None:
            logger.info("[Wavefront %s | %.0f%%] %s", resolved_batch_id, frac * 100.0, msg)
            if progress_callback is not None:
                progress_callback(msg, frac)

        total_model_loads = 0
        total_vram_purges = 0
        allow_download_any = any(bool(it.req.allow_download) for it in job_items)

        # Pre-check already completed final items when `resume=True`
        completed_finals: Dict[int, Dict[str, Any]] = {}
        if resume:
            for it in job_items:
                fin = self._load_valid_final_json(self._final_json_path(batch_dir, it.item_idx))
                if fin is not None:
                    completed_finals[it.item_idx] = fin

        # ==================================================================
        # WAVE 1: Coalesced Stage 1A/1B/1C (Grouped by `(lm_model_id, lm_quant)`)
        # ==================================================================
        t_w1 = time.perf_counter()
        w1_pending: List[WavefrontJobItem] = []
        for it in job_items:
            if it.item_idx in completed_finals:
                continue
            s1_path = self._stage1_path(batch_dir, it.item_idx)
            if resume and self._load_valid_pt(
                s1_path,
                ("encoder_hidden_states", "context_latents", "cp1_telemetry", "resolved_request"),
            ) is not None:
                logger.info("[Wave 1 Resume] Skipping item %03d (valid %s found).", it.item_idx, s1_path.name)
                continue
            w1_pending.append(it)

        if w1_pending:
            w1_groups: "OrderedDict[Tuple[str, str, bool], List[WavefrontJobItem]]" = OrderedDict()
            for it in w1_pending:
                g_key = self._resolve_stage1_group_key(it.req)
                w1_groups.setdefault(g_key, []).append(it)

            # Strictly Isolated Wave 1A: 5Hz-LM ONLY (full ~6.0-6.2 GB VRAM budget, zero co-resident encoders)
            s1a_results: Dict[int, Dict[str, Any]] = {}
            done_w1a = 0
            for (lm_id, lm_q, lm_sc), grp_items in w1_groups.items():
                _report(f"Wave 1A/4: 5Hz-LM [{lm_id} ({lm_q})] — isolated load for {len(grp_items)} track(s)...", 0.04)
                ctx1a = self.pipeline.load_stage1a_lm_group(
                    lm_model_id=lm_id,
                    lm_quant=lm_q,
                    lm_static_cache=lm_sc,
                    dit_model_id=grp_items[0].req.dit_variant,
                    allow_download=bool(grp_items[0].req.allow_download),
                )
                total_model_loads += 1
                try:
                    for it in grp_items:
                        _reset_isolated_item_seed(it.req.seed)
                        det = OnTheGoLoopDetector() if it.req.auto_adaptive else None
                        s1a_results[it.item_idx] = self.pipeline.run_stage1a_lm_item(ctx1a, it.req, loop_detector=det)
                        del det
                        self._clear_inter_item_gpu_tensors()
                        done_w1a += 1
                        _report(
                            f"Wave 1A/4: 5Hz-LM [{lm_id}] planned {done_w1a}/{len(w1_pending)} (seed={it.req.seed})",
                            0.05 + 0.14 * (done_w1a / float(max(1, len(w1_pending)))),
                        )
                finally:
                    res_mb = self.pipeline.unload_stage1a_lm_group(ctx1a)
                    total_vram_purges += 1
                    assert res_mb < 5.0, f"Wave 1A residual VRAM {res_mb:.2f} MB >= 5.0 MB!"

            # Strictly Isolated Wave 1B: Qwen3-Emb + V15 ConditioningBundle ONLY (~2.7 GB VRAM -> 0.0 MB purge)
            w1b_groups: "OrderedDict[str, List[WavefrontJobItem]]" = OrderedDict()
            for it in w1_pending:
                w1b_groups.setdefault(it.req.dit_variant, []).append(it)

            done_w1b = 0
            for dit_id, grp_items in w1b_groups.items():
                _report(f"Wave 1B/4: Qwen3-Emb + CondBundle [{dit_id}] — loading once for {len(grp_items)} track(s)...", 0.20)
                ctx1b = self.pipeline.load_stage1b_cond_group(
                    dit_model_id=dit_id,
                    allow_download=bool(grp_items[0].req.allow_download),
                )
                total_model_loads += 1
                try:
                    for it in grp_items:
                        s1_payload = self.pipeline.run_stage1b_cond_item(ctx1b, s1a_results.pop(it.item_idx))
                        _atomic_torch_save_cpu(s1_payload, self._stage1_path(batch_dir, it.item_idx))
                        del s1_payload
                        self._clear_inter_item_gpu_tensors()
                        done_w1b += 1
                        _report(
                            f"Wave 1B/4: Conditioned {done_w1b}/{len(w1_pending)} (seed={it.req.seed})",
                            0.20 + 0.06 * (done_w1b / float(max(1, len(w1_pending)))),
                        )
                finally:
                    res_mb = self.pipeline.unload_stage1b_cond_group(ctx1b)
                    total_vram_purges += 1
                    assert res_mb < 5.0, f"Wave 1B residual VRAM {res_mb:.2f} MB >= 5.0 MB!"
            s1a_results.clear()
        wave1_wall_s = round(time.perf_counter() - t_w1, 4)

        if stop_after_wave == 1:
            raise WavefrontInterruptedAfterWave("Stopped intentionally after Wave 1.")

        # ==================================================================
        # WAVE 2: Coalesced Stage 2 DiT Backbone (1x Load per DiT variant/mode)
        # ==================================================================
        t_w2 = time.perf_counter()
        w2_pending: List[WavefrontJobItem] = []
        for it in job_items:
            if it.item_idx in completed_finals:
                continue
            s2_path = self._stage2_path(batch_dir, it.item_idx)
            if resume and self._load_valid_pt(
                s2_path,
                ("denoised_latents", "solver_name", "total_nfe", "cp2_telemetry"),
            ) is not None:
                logger.info("[Wave 2 Resume] Skipping item %03d (valid %s found).", it.item_idx, s2_path.name)
                continue
            w2_pending.append(it)

        if w2_pending:
            w2_groups: "OrderedDict[Tuple[str, str], List[WavefrontJobItem]]" = OrderedDict()
            for it in w2_pending:
                d_key = self._resolve_stage2_group_key(it.req)
                w2_groups.setdefault(d_key, []).append(it)

            done_w2 = 0
            for (dit_id, dit_mode), grp_items in w2_groups.items():
                _report(f"Wave 2/4: DiT 4B-XL [{dit_id} ({dit_mode})] — loading once for {len(grp_items)} track(s)...", 0.28)
                ctx2 = self.pipeline.load_stage2_group(
                    dit_model_id=dit_id,
                    dit_render_mode=dit_mode,
                    allow_download=bool(grp_items[0].req.allow_download),
                )
                total_model_loads += 1
                try:
                    for it in grp_items:
                        s1_payload = self._load_valid_pt(
                            self._stage1_path(batch_dir, it.item_idx),
                            ("encoder_hidden_states", "context_latents", "cp1_telemetry", "resolved_request"),
                        )
                        if s1_payload is None:
                            raise RuntimeError(f"Missing stage1.pt for item {it.item_idx} during Wave 2.")
                        _reset_isolated_item_seed(it.req.seed)
                        res_req = s1_payload.get("resolved_request", {})
                        steps_eff = int(res_req.get("num_inference_steps", it.req.num_inference_steps))
                        cfg_raw = str(res_req.get("cfg_interval", it.req.cfg_interval))
                        cfg_end_base = float(cfg_raw.split(",")[-1]) if "," in cfg_raw else 0.95
                        guard = (
                            OnTheGoDenoisingGuard(base_cfg_end=cfg_end_base, expected_total_steps=steps_eff)
                            if bool(res_req.get("auto_adaptive", it.req.auto_adaptive))
                            else None
                        )
                        s2_payload = self.pipeline.run_stage2_item(ctx2, it.req, s1_payload, denoising_guard=guard)
                        _atomic_torch_save_cpu(s2_payload, self._stage2_path(batch_dir, it.item_idx))
                        del s1_payload, s2_payload, guard
                        self._clear_inter_item_gpu_tensors()
                        done_w2 += 1
                        _report(
                            f"Wave 2/4: DiT [{dit_id}] denoised {done_w2}/{len(w2_pending)} (seed={it.req.seed})",
                            0.30 + 0.32 * (done_w2 / float(max(1, len(w2_pending)))),
                        )
                finally:
                    res_mb = self.pipeline.unload_stage2_group(ctx2)
                    total_vram_purges += 1
                    assert res_mb < 5.0, f"Wave 2 residual VRAM {res_mb:.2f} MB >= 5.0 MB!"
        wave2_wall_s = round(time.perf_counter() - t_w2, 4)

        if stop_after_wave == 2:
            raise WavefrontInterruptedAfterWave("Stopped intentionally after Wave 2.")

        # ==================================================================
        # WAVE 3: Coalesced Stage 3A Oobleck VAE Decoder (1x Load)
        # ==================================================================
        t_w3 = time.perf_counter()
        w3_pending: List[WavefrontJobItem] = []
        for it in job_items:
            if it.item_idx in completed_finals:
                continue
            raw_wav = self._stage3a_wav_path(batch_dir, it.item_idx)
            if resume and self._is_valid_wav(raw_wav) and self._stage3a_meta_path(batch_dir, it.item_idx).exists():
                logger.info("[Wave 3 Resume] Skipping item %03d (valid %s found).", it.item_idx, raw_wav.name)
                continue
            w3_pending.append(it)

        if w3_pending:
            w3_groups: "OrderedDict[Tuple[str, str], List[WavefrontJobItem]]" = OrderedDict()
            for it in w3_pending:
                vk = (str(it.req.vae_variant or "default").strip().lower(), str(it.req.vae_custom_path or "").strip())
                w3_groups.setdefault(vk, []).append(it)

            done_w3 = 0
            for (v_var, v_custom), grp_items in w3_groups.items():
                _report(
                    f"Wave 3/4: VAE [{v_var}] — loading FP32 decoder once for {len(grp_items)} track(s)...",
                    0.65,
                )
                ctx3 = self.pipeline.load_stage3a_vae(
                    allow_download=allow_download_any,
                    vae_variant=v_var,
                    vae_custom_path=v_custom or None,
                )
                total_model_loads += 1
                try:
                    for it in grp_items:
                        s2_payload = self._load_valid_pt(
                            self._stage2_path(batch_dir, it.item_idx),
                            ("denoised_latents", "solver_name", "total_nfe", "cp2_telemetry"),
                        )
                        if s2_payload is None:
                            raise RuntimeError(f"Missing stage2.pt for item {it.item_idx} during Wave 3.")
                        _reset_isolated_item_seed(it.req.seed)
                        raw_wav = self._stage3a_wav_path(batch_dir, it.item_idx)
                        s3a_meta = self.pipeline.run_stage3a_item(ctx3, it.req, s2_payload, raw_wav)
                        _atomic_json_save(s3a_meta, self._stage3a_meta_path(batch_dir, it.item_idx))
                        del s2_payload, s3a_meta
                        self._clear_inter_item_gpu_tensors()
                        done_w3 += 1
                        _report(
                            f"Wave 3/4: VAE [{v_var}] decoded {done_w3}/{len(w3_pending)} -> 48 kHz PCM24",
                            0.66 + 0.12 * (done_w3 / float(max(1, len(w3_pending)))),
                        )
                finally:
                    res_mb = self.pipeline.unload_stage3a_vae(ctx3)
                    total_vram_purges += 1
                    assert res_mb < 5.0, f"Wave 3 residual VRAM {res_mb:.2f} MB >= 5.0 MB!"
        wave3_wall_s = round(time.perf_counter() - t_w3, 4)

        if stop_after_wave == 3:
            raise WavefrontInterruptedAfterWave("Stopped intentionally after Wave 3.")

        # ==================================================================
        # WAVE 4: Coalesced Stage 3B/3C (Demucs 1x) + Sequential Dual-CLAP (1x Each)
        # ==================================================================
        t_w4 = time.perf_counter()
        w4_pending = [it for it in job_items if it.item_idx not in completed_finals]

        if w4_pending:
            _report(f"Wave 4/4: Demucs + Dual-CLAP — running CP3 probe & coalesced mastering on {len(w4_pending)} track(s)...", 0.80)
            s1_map: Dict[int, Dict[str, Any]] = {}
            s2_map: Dict[int, Dict[str, Any]] = {}
            s3a_map: Dict[int, Dict[str, Any]] = {}
            stage3bc_inputs: List[Dict[str, Any]] = []
            stamp = time.strftime("%Y%m%d_%H%M%S")

            for it in w4_pending:
                s1_p = self._load_valid_pt(
                    self._stage1_path(batch_dir, it.item_idx),
                    ("encoder_hidden_states", "context_latents", "cp1_telemetry", "resolved_request"),
                )
                s2_p = self._load_valid_pt(
                    self._stage2_path(batch_dir, it.item_idx),
                    ("denoised_latents", "solver_name", "total_nfe", "cp2_telemetry"),
                )
                s3a_m_path = self._stage3a_meta_path(batch_dir, it.item_idx)
                if s1_p is None or s2_p is None or not s3a_m_path.exists():
                    raise RuntimeError(f"Incomplete upstream artifacts for item {it.item_idx} before Wave 4.")
                s3a_m = json.loads(s3a_m_path.read_text(encoding="utf-8"))
                s1_map[it.item_idx] = s1_p
                s2_map[it.item_idx] = s2_p
                s3a_map[it.item_idx] = s3a_m

                inst_tag = "_inst" if bool(s1_p.get("is_instrumental", it.req.instrumental)) else ""
                ref_tag = (
                    f"_ref{int(round(float(s2_p.get('refine_denoise', 0.0)) * 100))}"
                    if bool(s2_p.get("refine", False))
                    else ""
                )
                out_stem = (
                    f"acestep15_{s2_p['solver_name']}_O{s2_p['solver_order']}_"
                    f"s{s2_p['scheduler_steps']}_nfe{s2_p['total_nfe']}_seed{it.req.seed}"
                    f"{ref_tag}{inst_tag}_{stamp}_i{it.item_idx:03d}"
                )
                stage3bc_inputs.append(
                    {
                        "item_idx": it.item_idx,
                        "req": it.req,
                        "raw_wav_path": str(self._stage3a_wav_path(batch_dir, it.item_idx)),
                        "auto_adaptive": bool(s1_p.get("resolved_request", {}).get("auto_adaptive", it.req.auto_adaptive)),
                        "output_stem": out_stem,
                    }
                )

            s3bc_outputs = self.pipeline.run_stage3bc_batch(stage3bc_inputs)
            if any(bool(o.get("demucs_model_loaded_once", False)) for o in s3bc_outputs):
                total_model_loads += 1
                total_vram_purges += 1
            s3bc_by_idx = {int(o["item_idx"]): o for o in s3bc_outputs}

            # --- Wave 4B: Primary CLAP (`laion/clap-htsat-unfused`, 1x Load) ---
            primary_clap_by_idx: Dict[int, Dict[str, Any]] = {}
            if eval_clap:
                _report(f"Wave 4/4: Primary CLAP (htsat-unfused, 10s mean+peak) — loading once for {len(w4_pending)} track(s)...", 0.88)
                p_ctx = self.pipeline.load_primary_clap_group(allow_download=allow_download_any)
                total_model_loads += 1
                try:
                    for it in w4_pending:
                        s1_p = s1_map[it.item_idx]
                        s3bc_o = s3bc_by_idx[it.item_idx]
                        san_prompt = str(
                            s1_p.get("clap_sanitized_prompt")
                            or sanitize_clap_positive_prompt(
                                str(s1_p.get("effective_caption") or it.req.prompt_tags),
                                force_vocal_suppression=bool(s1_p.get("is_instrumental", it.req.instrumental)),
                            )[0]
                        )
                        primary_clap_by_idx[it.item_idx] = self.pipeline.run_primary_clap_item(
                            p_ctx,
                            sanitized_prompt=san_prompt,
                            wav_path=s3bc_o["final_wav_path"],
                        )
                        self._clear_inter_item_gpu_tensors()
                finally:
                    res_mb = self.pipeline.unload_primary_clap_group(p_ctx)
                    total_vram_purges += 1
                    assert res_mb < 5.0, f"Wave 4B primary CLAP residual VRAM {res_mb:.2f} MB >= 5.0 MB!"
            else:
                for it in w4_pending:
                    s1_p = s1_map[it.item_idx]
                    s3bc_o = s3bc_by_idx[it.item_idx]
                    san_prompt = sanitize_clap_positive_prompt(
                        str(s1_p.get("effective_caption") or it.req.prompt_tags),
                        force_vocal_suppression=bool(s1_p.get("is_instrumental", it.req.instrumental)),
                    )[0]
                    proxies = compute_acoustic_proxies(s3bc_o["final_wav_path"])
                    primary_clap_by_idx[it.item_idx] = {
                        "clap_score": None,
                        "clap_peak_window_score": None,
                        "clap_sanitized_prompt": san_prompt,
                        "clap_peak_vram_mb": 0.0,
                        **proxies,
                    }

            # --- Wave 4C: Secondary Music-Domain CLAP (`laion/larger_clap_music`, 1x Load) ---
            music_clap_by_idx: Dict[int, Dict[str, Any]] = {}
            if eval_clap and eval_dual_clap:
                _report(f"Wave 4/4: Secondary Music CLAP (larger_clap_music, fused) — loading once for {len(w4_pending)} track(s)...", 0.94)
                m_ctx: Optional[Dict[str, Any]] = None
                try:
                    m_ctx = self.pipeline.load_secondary_music_clap_group(allow_download=allow_download_any)
                    total_model_loads += 1
                    for it in w4_pending:
                        san_prompt = primary_clap_by_idx[it.item_idx]["clap_sanitized_prompt"]
                        s3bc_o = s3bc_by_idx[it.item_idx]
                        music_clap_by_idx[it.item_idx] = self.pipeline.run_secondary_music_clap_item(
                            m_ctx,
                            sanitized_prompt=san_prompt,
                            wav_path=s3bc_o["final_wav_path"],
                        )
                        self._clear_inter_item_gpu_tensors()
                except Exception as exc:
                    logger.warning("Wave 4C Secondary Music CLAP unavailable (%s: %s); continuing cleanly.", type(exc).__name__, exc)
                finally:
                    if m_ctx is not None:
                        res_mb = self.pipeline.unload_secondary_music_clap_group(m_ctx)
                        total_vram_purges += 1
                        assert res_mb < 5.0, f"Wave 4C music CLAP residual VRAM {res_mb:.2f} MB >= 5.0 MB!"

            batch_wall_so_far = round(time.perf_counter() - t_batch_start, 4)

            for it in w4_pending:
                idx = it.item_idx
                s1_p = s1_map[idx]
                s2_p = s2_map[idx]
                s3a_m = s3a_map[idx]
                s3bc_o = s3bc_by_idx[idx]
                p_clap = primary_clap_by_idx[idx]
                m_clap = music_clap_by_idx.get(idx, {})

                res_req = s1_p.get("resolved_request", {})
                cp1 = s1_p.get("cp1_telemetry", {})
                cp2 = s2_p.get("cp2_telemetry", {})
                cp3 = s3bc_o.get("cp3_telemetry", {})

                s1_t = float(s1_p.get("stage1_time_sec", 0.0))
                s2_t = float(s2_p.get("stage2_time_sec", 0.0))
                s3a_t = float(s3a_m.get("stage3a_time_sec", 0.0))
                s3bc_t = float(s3bc_o.get("stage3bc_time_sec", 0.0))
                item_wall = round(s1_t + s2_t + s3a_t + s3bc_t, 4)
                total_nfe = max(1, int(s2_p["total_nfe"]))
                ms_per_nfe = round((item_wall * 1000.0) / float(total_nfe), 3)

                s1_peak = float(s1_p.get("stage1_peak_vram_mb", 0.0))
                s2_peak = float(s2_p.get("stage2_peak_vram_mb", 0.0))
                s3a_peak = float(s3a_m.get("stage3a_peak_vram_mb", 0.0))
                s3bc_peak = float(s3bc_o.get("stage3bc_peak_vram_mb", 0.0))
                clap_peak = max(
                    float(p_clap.get("clap_peak_vram_mb", 0.0)),
                    float(m_clap.get("music_clap_peak_vram_mb", 0.0)),
                )
                item_peak_vram = round(max(s1_peak, s2_peak, s3a_peak, s3bc_peak, clap_peak), 2)

                exp_rec = ExperimentRecord(
                    solver_name=str(s2_p["solver_name"]),
                    solver_order=int(s2_p["solver_order"]),
                    scheduler_steps=int(s2_p["scheduler_steps"]),
                    total_nfe=int(s2_p["total_nfe"]),
                    wall_clock_sec=item_wall,
                    ms_per_nfe=ms_per_nfe,
                    peak_vram_mb=item_peak_vram,
                    post_purge_ram_mb=0.0,
                    seed=int(s1_p.get("seed", it.req.seed)),
                    guidance_scale=float(s2_p.get("guidance_scale", it.req.guidance_scale)),
                    wav_path=str(s3bc_o["final_wav_path"]),
                    clap_score=p_clap.get("clap_score"),
                    clap_peak_window_score=p_clap.get("clap_peak_window_score"),
                    clap_music_fused_score=m_clap.get("clap_music_fused_score"),
                    clap_peak_vram_mb=clap_peak,
                    clap_sanitized_prompt=str(p_clap.get("clap_sanitized_prompt", "")),
                    spectral_centroid=float(p_clap.get("spectral_centroid", 0.0)),
                    spectral_rolloff=float(p_clap.get("spectral_rolloff", 0.0)),
                    dynamic_range_db=float(p_clap.get("dynamic_range_db", 0.0)),
                    high_freq_energy_ratio=float(p_clap.get("high_freq_energy_ratio", 0.0)),
                    timestep_shift=float(s2_p.get("timestep_shift", it.req.timestep_shift)),
                    duration_seconds=float(s3a_m.get("duration_seconds", res_req.get("duration_seconds", it.req.duration_seconds))),
                    dit_variant=str(s2_p.get("dit_variant", it.req.dit_variant)),
                    dit_render_mode=str(s2_p.get("dit_render_mode", it.req.dit_render_mode)),
                    lm_variant=str(res_req.get("lm_variant", it.req.lm_variant)),
                    lm_render_mode=str(res_req.get("lm_render_mode", it.req.lm_render_mode)),
                    lm_backend=str(it.req.lm_backend),
                    lm_static_cache=bool(res_req.get("lm_static_cache", it.req.lm_static_cache)),
                    lm_best_of_n=int(res_req.get("lm_best_of_n", it.req.lm_best_of_n)),
                    lm_repetition_penalty=float(cp1.get("stage1a_final_rep_penalty", it.req.lm_repetition_penalty)),
                    teacache_thresh=float(s2_p.get("teacache_thresh", it.req.teacache_thresh)),
                    teacache_skipped_steps=int(s2_p.get("teacache_skipped_steps", 0)),
                    cfg_interval=str(s2_p.get("cfg_interval", it.req.cfg_interval)),
                    refine=bool(s2_p.get("refine", False)),
                    refine_denoise=float(s2_p.get("refine_denoise", 0.0)),
                    master_profile=str(s3bc_o.get("master_profile", "none")),
                    budget_mode=str(it.req.budget_mode),
                    instrumental=bool(s1_p.get("is_instrumental", it.req.instrumental)),
                    mix_polish=bool(s3bc_o.get("mix_polish", False)),
                    auto_adaptive=bool(res_req.get("auto_adaptive", it.req.auto_adaptive)),
                    rhythm_conflict_detected=bool(res_req.get("rhythm_conflict_detected", False)),
                    stage1a_initial_rep_penalty=float(cp1.get("stage1a_initial_rep_penalty", 1.12)),
                    stage1a_final_rep_penalty=float(cp1.get("stage1a_final_rep_penalty", 1.12)),
                    stage1a_loop_interventions=int(cp1.get("stage1a_loop_interventions", 0)),
                    stage1a_min_window_diversity=float(cp1.get("stage1a_min_window_diversity", 1.0)),
                    stage2_guard_forced_evals=int(cp2.get("stage2_guard_forced_evals", 0)),
                    stage2_effective_cfg_end=float(cp2.get("stage2_effective_cfg_end", 1.0)),
                    stage3_probe_centroid_hz=float(cp3.get("stage3_probe_centroid_hz", 0.0)),
                    stage3_probe_hf_ratio=float(cp3.get("stage3_probe_hf_ratio", 0.0)),
                    stage3_selected_mix_polish=bool(cp3.get("stage3_selected_mix_polish", False)),
                    stage3_selected_master_profile=str(cp3.get("stage3_selected_master_profile", "none")),
                    stage3_adaptive_reason=str(cp3.get("stage3_adaptive_reason", "manual_config")),
                    execution_mode="wavefront_coalesced",
                    batch_id=resolved_batch_id,
                    batch_wall_clock_s=batch_wall_so_far,
                    prompt_tags=str(s1_p.get("effective_caption") or it.req.prompt_tags),
                )

                tel_rec = ExperimentTelemetryRecord(
                    seed=exp_rec.seed,
                    model_variant="4b-xl" if "xl" in exp_rec.dit_variant.lower() else "2b",
                    dit_dirname=exp_rec.dit_variant,
                    dit_precision=exp_rec.dit_render_mode,
                    lm_variant=exp_rec.lm_variant,
                    lm_precision=exp_rec.lm_render_mode,
                    lm_best_of_n=exp_rec.lm_best_of_n,
                    solver_name=exp_rec.solver_name,
                    solver_order=exp_rec.solver_order,
                    steps=exp_rec.scheduler_steps,
                    total_nfe=exp_rec.total_nfe,
                    guidance_scale=exp_rec.guidance_scale,
                    timestep_shift=exp_rec.timestep_shift,
                    refine=exp_rec.refine,
                    refine_denoise=exp_rec.refine_denoise,
                    master_profile=exp_rec.master_profile,
                    used_htdemucs=bool(s3bc_o.get("used_htdemucs", False)),
                    instrumental=exp_rec.instrumental,
                    auto_hiragana_applied=False,
                    duration_seconds=exp_rec.duration_seconds,
                    stage0_time_sec=0.0,
                    stage1a_lm_time_sec=s1_t,
                    stage1b_dit_time_sec=s2_t,
                    stage2_dcae_time_sec=s3a_t,
                    stage3_master_time_sec=s3bc_t,
                    stage1a_peak_vram_mb=s1_peak,
                    stage1a_post_purge_vram_mb=0.0,
                    stage1b_peak_vram_mb=s2_peak,
                    stage1b_post_purge_vram_mb=0.0,
                    stage2_peak_vram_mb=s3a_peak,
                    stage2_post_purge_vram_mb=0.0,
                    stage3_peak_vram_mb=s3bc_peak,
                    stage3_post_purge_vram_mb=0.0,
                    clap_score=exp_rec.clap_score,
                    clap_peak_window_score=exp_rec.clap_peak_window_score,
                    clap_music_fused_score=exp_rec.clap_music_fused_score,
                    clap_peak_vram_mb=clap_peak,
                    clap_post_purge_vram_mb=0.0,
                    clap_sanitized_prompt=exp_rec.clap_sanitized_prompt,
                    spectral_centroid=exp_rec.spectral_centroid,
                    spectral_rolloff=exp_rec.spectral_rolloff,
                    dynamic_range_db=exp_rec.dynamic_range_db,
                    high_freq_energy_ratio=exp_rec.high_freq_energy_ratio,
                    lm_backend=exp_rec.lm_backend,
                    lm_static_cache=exp_rec.lm_static_cache,
                    lm_repetition_penalty=exp_rec.lm_repetition_penalty,
                    teacache_thresh=exp_rec.teacache_thresh,
                    teacache_skipped_steps=exp_rec.teacache_skipped_steps,
                    cfg_interval=exp_rec.cfg_interval,
                    auto_adaptive=exp_rec.auto_adaptive,
                    rhythm_conflict_detected=exp_rec.rhythm_conflict_detected,
                    stage1a_initial_rep_penalty=exp_rec.stage1a_initial_rep_penalty,
                    stage1a_final_rep_penalty=exp_rec.stage1a_final_rep_penalty,
                    stage1a_loop_interventions=exp_rec.stage1a_loop_interventions,
                    stage1a_min_window_diversity=exp_rec.stage1a_min_window_diversity,
                    stage2_guard_forced_evals=exp_rec.stage2_guard_forced_evals,
                    stage2_effective_cfg_end=exp_rec.stage2_effective_cfg_end,
                    stage3_probe_centroid_hz=exp_rec.stage3_probe_centroid_hz,
                    stage3_probe_hf_ratio=exp_rec.stage3_probe_hf_ratio,
                    stage3_selected_mix_polish=exp_rec.stage3_selected_mix_polish,
                    stage3_selected_master_profile=exp_rec.stage3_selected_master_profile,
                    stage3_adaptive_reason=exp_rec.stage3_adaptive_reason,
                    execution_mode="wavefront_coalesced",
                    batch_id=resolved_batch_id,
                    batch_wall_clock_s=batch_wall_so_far,
                    output_wav=exp_rec.wav_path,
                    prompt=exp_rec.prompt_tags,
                )

                if log_to_benchmarks:
                    self.pipeline.benchmark_logger.log_record(exp_rec)
                    self.metrics_logger.log(tel_rec)

                adaptive_summary = {
                    "auto_adaptive": exp_rec.auto_adaptive,
                    "rhythm_conflict_detected": exp_rec.rhythm_conflict_detected,
                    **cp1,
                    **cp2,
                    **cp3,
                }
                final_payload = {
                    "item_idx": idx,
                    "batch_id": resolved_batch_id,
                    "final_wav_path": exp_rec.wav_path,
                    "sample_rate": int(s3a_m.get("sample_rate", 48000)),
                    "experiment_record": exp_rec.to_dict(),
                    "telemetry_record": tel_rec.to_dict(),
                    "adaptive_telemetry": adaptive_summary,
                    "stem_paths": s3bc_o.get("stem_paths", {}),
                    "stems_zip_path": s3bc_o.get("stems_zip_path"),
                }
                _atomic_json_save(final_payload, self._final_json_path(batch_dir, idx))
                completed_finals[idx] = final_payload

        wave4_wall_s = round(time.perf_counter() - t_w4, 4)
        total_batch_wall_s = round(time.perf_counter() - t_batch_start, 4)

        # Assemble ordered SynthesisResult & ExperimentTelemetryRecord lists across all N items
        final_results: List[SynthesisResult] = []
        final_telemetries: List[ExperimentTelemetryRecord] = []
        valid_exp_fields = set(ExperimentRecord.__dataclass_fields__.keys())
        valid_tel_fields = set(ExperimentTelemetryRecord.__dataclass_fields__.keys())

        for it in job_items:
            fin = completed_finals[it.item_idx]
            exp_dict = {k: v for k, v in fin["experiment_record"].items() if k in valid_exp_fields}
            exp_dict["batch_wall_clock_s"] = total_batch_wall_s
            exp_obj = ExperimentRecord(**exp_dict)

            tel_dict = {k: v for k, v in fin["telemetry_record"].items() if k in valid_tel_fields}
            tel_dict["batch_wall_clock_s"] = total_batch_wall_s
            tel_obj = ExperimentTelemetryRecord(**tel_dict)

            stem_res: Optional[StemSeparationResult] = None
            stem_paths = fin.get("stem_paths") or {}
            if stem_paths:
                first_s = next(iter(stem_paths.values()))
                stem_res = StemSeparationResult(
                    stem_paths=stem_paths,
                    zip_path=str(fin.get("stems_zip_path") or ""),
                    output_dir=str(Path(first_s).parent),
                    wall_clock_sec=float(tel_obj.stage3_master_time_sec),
                    peak_vram_mb=float(tel_obj.stage3_peak_vram_mb),
                )

            final_results.append(
                SynthesisResult(
                    audio_path=str(fin["final_wav_path"]),
                    sample_rate=int(fin.get("sample_rate", 48000)),
                    record=exp_obj,
                    stage_telemetry={"adaptive_controller": fin.get("adaptive_telemetry", {})},
                    stem_result=stem_res,
                    adaptive_telemetry=fin.get("adaptive_telemetry", {}),
                )
            )
            final_telemetries.append(tel_obj)

        if not keep_cache:
            for it in job_items:
                for p in (
                    self._stage1_path(batch_dir, it.item_idx),
                    self._stage2_path(batch_dir, it.item_idx),
                    self._stage3a_wav_path(batch_dir, it.item_idx),
                    self._stage3a_meta_path(batch_dir, it.item_idx),
                ):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            gc.collect()

        seq_loads_per_item = 6 if (eval_clap and eval_dual_clap) else (5 if eval_clap else 4)
        estimated_loads_saved = max(0, (seq_loads_per_item * n_items) - total_model_loads)
        _report(
            f"Wavefront Batch Complete ({n_items} tracks in {total_batch_wall_s:.2f}s | "
            f"loads={total_model_loads} vs {seq_loads_per_item * n_items} seq | saved={estimated_loads_saved} reloads)",
            1.0,
        )

        return WavefrontBatchResult(
            batch_id=resolved_batch_id,
            cache_dir=str(batch_dir),
            execution_mode="wavefront_coalesced",
            results=final_results,
            telemetry_records=final_telemetries,
            total_model_loads=total_model_loads,
            total_vram_purges=total_vram_purges,
            estimated_loads_saved=estimated_loads_saved,
            wave1_wall_s=wave1_wall_s,
            wave2_wall_s=wave2_wall_s,
            wave3_wall_s=wave3_wall_s,
            wave4_wall_s=wave4_wall_s,
            total_batch_wall_s=total_batch_wall_s,
        )
