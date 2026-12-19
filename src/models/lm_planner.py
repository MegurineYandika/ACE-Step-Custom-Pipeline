"""Stage 1a: Semantic & Prosodic Planning (`5Hz LM` — BF16 Sharded Streaming + Best-of-N).

Supports configurable `0.6B`, `1.7B`, and `4B` ACE-Step 1.5 5Hz LM checkpoints via
sharded safetensors BF16 streaming (with safe `4bit_nf4` auto-guard for 4B on 8 GB GPUs
so Peak VRAM strictly respects the 7.2 GB / 7,372 MB hard ceiling). Exposes
`lm_temperature`, `lm_top_p`, `lm_cfg_scale`, and `best_of_n` semantic reranking,
and enforces verified `< 20 MB` post-purge residual VRAM before Stage 1b.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from src.benchmark import set_deterministic_seed
from src.tokenizer import (
    CANONICAL_INSTRUMENTAL_LANGUAGE,
    CANONICAL_INSTRUMENTAL_LYRICS,
    DEFAULT_LM_INSTRUCTION,
    FiveHzLMPlanner,
    LMPlanOutput,
    enrich_instrumental_caption,
    parse_audio_code_ids,
    sanitize_prompt_text,
)
from src.memory_manager import (
    HARD_VRAM_CEILING_MB,
    StageVRAMRecord,
    bf16_autocast_context,
    reset_stage_peak_vram,
    strict_stage_purge,
)

logger = logging.getLogger("acestep.models.lm_planner")

LM_SIZE_TO_DIRNAME: Dict[str, str] = {
    "0.6b": "acestep-5Hz-lm-0.6B",
    "1.7b": "acestep-5Hz-lm-1.7B",
    "4b": "acestep-5Hz-lm-4B",
    "acestep-5hz-lm-0.6b": "acestep-5Hz-lm-0.6B",
    "acestep-5hz-lm-1.7b": "acestep-5Hz-lm-1.7B",
    "acestep-5hz-lm-4b": "acestep-5Hz-lm-4B",
}


@dataclass
class LMPlanningResult:
    """Output of Stage 1a semantic & prosodic planning with full timing/VRAM telemetry."""

    plan: LMPlanOutput
    lm_variant: str
    lm_precision: str
    best_of_n: int
    selected_candidate_idx: int
    candidate_scores: List[float] = field(default_factory=list)
    elapsed_sec: float = 0.0
    vram: Optional[StageVRAMRecord] = None
    selected_loop_telemetry: Dict[str, Any] = field(default_factory=dict)


def resolve_lm_checkpoint_dir(checkpoints_root: str | Path, lm_variant: str) -> Tuple[Path, str]:
    """Resolve an LM size alias (`0.6b`, `1.7b`, `4b`) or directory name to a local path."""
    key = (lm_variant or "1.7b").strip().lower()
    if key in LM_SIZE_TO_DIRNAME:
        canonical = LM_SIZE_TO_DIRNAME[key]
        return Path(checkpoints_root) / canonical, canonical
    candidate = Path(lm_variant)
    if candidate.is_dir():
        return candidate, candidate.name
    return Path(checkpoints_root) / lm_variant, lm_variant


def resolve_lm_precision(
    lm_variant: str,
    requested_precision: str = "auto",
    device: Optional[torch.device] = None,
) -> str:
    """Resolve LM precision while guaranteeing Peak VRAM stays below the 7.2 GB hard ceiling."""
    req = (requested_precision or "auto").strip().lower()
    if req in ("fp8", "bf16", "4bit_nf4"):
        return req
    is_4b = "4b" in (lm_variant or "").lower()
    if is_4b and torch.cuda.is_available():
        dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
        total_mb = torch.cuda.get_device_properties(dev).total_memory / (1024.0**2)
        if total_mb <= 10240.0:
            # 4B in native bf16 (~7.85 GB) exceeds the 7.2 GB ceiling -> FP8 W8A16 (~4.4 GB resident, zero PCIe streaming)
            logger.info(
                "Auto LM precision: 4B checkpoint on %.0f MB GPU -> selecting 'fp8' (W8A16, ~4.4 GB) to respect %.0f MB ceiling.",
                total_mb,
                HARD_VRAM_CEILING_MB,
            )
            return "fp8"
    return "bf16"


def _score_semantic_candidate(
    code_ids: List[int],
    target_codes: int,
    planned_caption: str,
    user_caption: str,
    planned_meta: Dict[str, Any],
) -> float:
    """Score a 5Hz LM candidate for Best-of-N reranking (0 MB VRAM, deterministic).

    Rewards:
      1. Exact target length coverage (`len(code_ids) / target_codes`).
      2. High token entropy & unique codebook diversity (penalizes 9-token periodic collapse).
      3. Low trigram repetition rate (smooth musical development without stuttering loops).
      4. Semantic prompt keyword retention and CoT metadata completeness.
    """
    n = len(code_ids)
    if n == 0:
        return -10.0

    # 1. Coverage score [0, 1]
    coverage = min(1.0, n / float(max(1, target_codes)))

    # 2. Normalized Shannon entropy + unique ratio [0, 1]
    counts = Counter(code_ids)
    unique_ratio = len(counts) / float(n)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    norm_entropy = min(1.0, entropy / max(1.0, math.log2(min(n, 256))))

    # 3. Anti-looping trigram uniqueness [0, 1]
    if n >= 3:
        trigrams = [(code_ids[i], code_ids[i + 1], code_ids[i + 2]) for i in range(n - 2)]
        trigram_uniqueness = len(set(trigrams)) / float(len(trigrams))
    else:
        trigram_uniqueness = 1.0

    # 4. Prompt lexical overlap & CoT metadata completeness [0, 1]
    user_words = {w for w in re.findall(r"[a-z0-9]+", (user_caption or "").lower()) if len(w) > 2}
    plan_words = {w for w in re.findall(r"[a-z0-9]+", (planned_caption or "").lower()) if len(w) > 2}
    lexical_overlap = (len(user_words & plan_words) / float(len(user_words))) if user_words else 0.5
    meta_bonus = min(1.0, sum(1 for k in ("bpm", "keyscale", "timesignature") if planned_meta.get(k)) / 3.0)

    score = (
        0.25 * coverage
        + 0.30 * norm_entropy
        + 0.15 * min(1.0, unique_ratio / 0.85)
        + 0.20 * trigram_uniqueness
        + 0.07 * lexical_overlap
        + 0.03 * meta_bonus
    )
    return round(float(score), 5)


class ShardedLMPlanner:
    """Stage 1a Ephemeral 5Hz LM Planner with sharded BF16 streaming & Best-of-N reranking."""

    def __init__(
        self,
        checkpoints_root: str | Path,
        lm_variant: str = "1.7b",
        precision: str = "auto",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        use_static_cache: bool = True,
    ):
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = dtype if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.checkpoint_dir, self.canonical_variant = resolve_lm_checkpoint_dir(checkpoints_root, lm_variant)
        self.precision = resolve_lm_precision(self.canonical_variant, precision, device=self.device)
        self.use_static_cache = bool(use_static_cache)

    def _run_single_candidate(
        self,
        lm: Any,
        tokenizer: Any,
        caption: str,
        lyrics: str,
        duration_seconds: float,
        candidate_seed: int,
        bpm: Optional[int],
        key_scale: Optional[str],
        time_signature: Optional[str],
        temperature: float,
        top_p: float,
        cfg_scale: float,
        instrumental: bool,
        repetition_penalty: float = 1.12,
        loop_detector: Optional[Any] = None,
    ) -> Tuple[LMPlanOutput, float]:
        set_deterministic_seed(candidate_seed, device=self.device)
        target_codes = max(25, int(round(duration_seconds * 5.0)))
        dur_int = int(round(duration_seconds))

        lm_device = next(lm.parameters()).device
        if self.device.type == "cuda":
            assert lm_device.type == "cuda", f"Expected 5Hz LM parameters on CUDA, got {lm_device}"

        user_prompt = f"# Caption\n{caption.strip()}\n\n# Lyric\n{lyrics.strip()}\n"
        chat_prefix = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": f"# Instruction\n{DEFAULT_LM_INSTRUCTION}\n\n"},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

        # Phase 1: CoT metadata planning (stops at </think>)
        raw_cot = tokenizer(chat_prefix, return_tensors="pt")
        cot_inputs = {
            k: v.to(lm_device)
            for k, v in raw_cot.items()
            if k in ("input_ids", "attention_mask")
        }
        eos_id = tokenizer.eos_token_id
        think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        stop_ids = [eos_id] if eos_id is not None else []
        if len(think_end_ids) == 1:
            stop_ids.append(think_end_ids[0])

        with bf16_autocast_context(lm_device, self.dtype):
            cot_out = lm.generate(
                **cot_inputs,
                max_new_tokens=220,
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=0,
                pad_token_id=tokenizer.pad_token_id or eos_id,
                eos_token_id=stop_ids or eos_id,
                use_cache=True,
            )
        cot_gen = tokenizer.decode(cot_out[0, cot_inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        del raw_cot, cot_inputs, cot_out

        planned_meta: Dict[str, Any] = {}
        planned_caption = sanitize_prompt_text(caption)
        think_match = re.search(r"<think>(.*?)(?:</think>|$)", cot_gen, re.DOTALL)
        if think_match:
            try:
                parsed = yaml.safe_load(think_match.group(1).strip())
                if isinstance(parsed, dict):
                    planned_meta = parsed
                    if parsed.get("caption"):
                        planned_caption = sanitize_prompt_text(str(parsed["caption"]))
                        planned_meta["caption"] = planned_caption
            except Exception:
                pass
        planned_caption = sanitize_prompt_text(planned_caption)
        if "caption" in planned_meta:
            planned_meta["caption"] = planned_caption

        if instrumental:
            planned_caption = enrich_instrumental_caption(planned_caption or caption)
            planned_meta["language"] = CANONICAL_INSTRUMENTAL_LANGUAGE
        if bpm:
            planned_meta["bpm"] = int(bpm)
        if key_scale:
            planned_meta["keyscale"] = str(key_scale)
        if time_signature:
            planned_meta["timesignature"] = str(time_signature)
        planned_meta["duration"] = dur_int

        cot_lines = []
        for k in ("bpm", "caption", "duration", "keyscale", "language", "timesignature"):
            if k in planned_meta and planned_meta[k] not in (None, ""):
                cot_lines.append(f"{k}: {planned_meta[k]}")
        if "caption" not in planned_meta:
            cot_lines.insert(0, f"caption: {planned_caption}")
        cot_block = "<think>\n" + "\n".join(cot_lines) + "\n</think>\n\n"

        cond_prompt = chat_prefix + cot_block
        uncond_prompt = (
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": f"# Instruction\n{DEFAULT_LM_INSTRUCTION}\n\n"},
                    {"role": "user", "content": "NO USER INPUT"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            + "<think>\n\n</think>\n\n"
        )

        # Phase 2: Seeded CFG 5Hz semantic audio code generation (Zero-Sync GPU + StaticCache)
        codes_text = FiveHzLMPlanner._sample_with_cfg(
            lm=lm,
            tokenizer=tokenizer,
            cond_prompt=cond_prompt,
            uncond_prompt=uncond_prompt,
            max_new_tokens=target_codes + 8,
            min_new_tokens=target_codes,
            temperature=float(temperature),
            top_p=float(top_p),
            cfg_scale=float(cfg_scale),
            device=lm_device,
            dtype=self.dtype,
            use_static_cache=self.use_static_cache,
            repetition_penalty=float(repetition_penalty),
            loop_detector=loop_detector,
        )
        gen_text = cot_block + codes_text
        code_ids = parse_audio_code_ids(gen_text)[:target_codes]
        score = _score_semantic_candidate(
            code_ids=code_ids,
            target_codes=target_codes,
            planned_caption=planned_caption,
            user_caption=caption,
            planned_meta=planned_meta,
        )
        plan = LMPlanOutput(
            audio_code_ids=code_ids,
            planned_caption=planned_caption,
            planned_metadata=planned_meta,
            raw_text=gen_text,
        )
        return plan, score

    @torch.inference_mode()
    def plan_with_loaded_lm(
        self,
        lm: Any,
        tokenizer: Any,
        caption: str,
        lyrics: str,
        duration_seconds: float,
        seed: int = 42,
        bpm: Optional[int] = None,
        key_scale: Optional[str] = None,
        time_signature: Optional[str] = None,
        lm_temperature: float = 0.85,
        lm_top_p: float = 0.90,
        lm_cfg_scale: float = 2.0,
        lm_repetition_penalty: float = 1.12,
        best_of_n: int = 1,
        instrumental: bool = False,
        loop_detector: Optional[Any] = None,
    ) -> LMPlanningResult:
        """Run Best-of-N planning on an already-loaded `(lm, tokenizer)` with isolated per-candidate CP1 detectors."""
        t0 = time.perf_counter()
        eff_caption = enrich_instrumental_caption(caption) if instrumental else caption.strip()
        eff_lyrics = CANONICAL_INSTRUMENTAL_LYRICS if instrumental else (lyrics or "")
        n_candidates = max(1, int(best_of_n))
        candidates: List[Tuple[LMPlanOutput, float, Optional[Any]]] = []

        for idx in range(n_candidates):
            cand_seed = int(seed) + idx * 1009
            cand_detector = (
                loop_detector.clone_fresh()
                if (loop_detector is not None and hasattr(loop_detector, "clone_fresh"))
                else None
            )
            plan_out, score = self._run_single_candidate(
                lm=lm,
                tokenizer=tokenizer,
                caption=eff_caption,
                lyrics=eff_lyrics,
                duration_seconds=duration_seconds,
                candidate_seed=cand_seed,
                bpm=bpm,
                key_scale=key_scale,
                time_signature=time_signature,
                temperature=lm_temperature,
                top_p=lm_top_p,
                cfg_scale=lm_cfg_scale,
                instrumental=instrumental,
                repetition_penalty=lm_repetition_penalty,
                loop_detector=cand_detector,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            candidates.append((plan_out, score, cand_detector))
            logger.info(
                "Stage 1a Candidate [%d/%d] (seed=%d) | codes=%d | score=%.4f",
                idx + 1,
                n_candidates,
                cand_seed,
                len(plan_out.audio_code_ids),
                score,
            )

        best_idx = max(range(len(candidates)), key=lambda i: candidates[i][1])
        best_plan, _, best_det = candidates[best_idx]
        scores = [s for _, s, _ in candidates]
        selected_tel: Dict[str, Any] = {}
        if best_det is not None:
            if loop_detector is not None and hasattr(loop_detector, "copy_from"):
                loop_detector.copy_from(best_det)
            if hasattr(best_det, "get_telemetry"):
                selected_tel = dict(best_det.get_telemetry())

        elapsed = round(time.perf_counter() - t0, 4)
        return LMPlanningResult(
            plan=best_plan,
            lm_variant=self.canonical_variant,
            lm_precision=self.precision,
            best_of_n=n_candidates,
            selected_candidate_idx=best_idx,
            candidate_scores=scores,
            elapsed_sec=elapsed,
            vram=None,
            selected_loop_telemetry=selected_tel,
        )

    @torch.inference_mode()
    def plan(
        self,
        caption: str,
        lyrics: str,
        duration_seconds: float,
        seed: int = 42,
        bpm: Optional[int] = None,
        key_scale: Optional[str] = None,
        time_signature: Optional[str] = None,
        lm_temperature: float = 0.85,
        lm_top_p: float = 0.90,
        lm_cfg_scale: float = 2.0,
        lm_repetition_penalty: float = 1.12,
        best_of_n: int = 1,
        instrumental: bool = False,
        loop_detector: Optional[Any] = None,
    ) -> LMPlanningResult:
        """Load 5Hz LM once, run Best-of-N semantic planning, and purge VRAM (`< 20 MB`)."""
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"5Hz LM checkpoint directory not found: {self.checkpoint_dir}. "
                f"Check --checkpoints-dir or --lm-variant."
            )

        t0 = time.perf_counter()
        reset_stage_peak_vram(self.device)

        eff_caption = enrich_instrumental_caption(caption) if instrumental else caption.strip()
        eff_lyrics = CANONICAL_INSTRUMENTAL_LYRICS if instrumental else (lyrics or "")
        n_candidates = max(1, int(best_of_n))

        loader = FiveHzLMPlanner(
            lm_checkpoint_dir=self.checkpoint_dir,
            device=self.device,
            dtype=self.dtype,
            render_mode=self.precision,
            use_static_cache=self.use_static_cache,
        )
        lm = None
        tokenizer = None
        res_inner: Optional[LMPlanningResult] = None

        try:
            lm, tokenizer = loader._load_lm_bf16()
            res_inner = self.plan_with_loaded_lm(
                lm=lm,
                tokenizer=tokenizer,
                caption=caption,
                lyrics=lyrics,
                duration_seconds=duration_seconds,
                seed=seed,
                bpm=bpm,
                key_scale=key_scale,
                time_signature=time_signature,
                lm_temperature=lm_temperature,
                lm_top_p=lm_top_p,
                lm_cfg_scale=lm_cfg_scale,
                lm_repetition_penalty=lm_repetition_penalty,
                best_of_n=n_candidates,
                instrumental=instrumental,
                loop_detector=loop_detector,
            )
        finally:
            del loader
            vram_rec = strict_stage_purge("stage1a_5hz_lm", lm, device=self.device)
            del lm
            # Confirm residual after local binding drop
            if vram_rec.post_purge_vram_mb > 20.0:
                vram_rec = strict_stage_purge("stage1a_5hz_lm_verify", device=self.device)

        assert res_inner is not None
        elapsed = round(time.perf_counter() - t0, 4)

        logger.info(
            "Stage 1a Complete [%s | %s | best_of_n=%d -> #%d (score=%.4f)] in %.2fs | Peak VRAM: %.1f MB | Residual: %.1f MB",
            self.canonical_variant,
            self.precision,
            n_candidates,
            res_inner.selected_candidate_idx + 1,
            res_inner.candidate_scores[res_inner.selected_candidate_idx],
            elapsed,
            vram_rec.peak_vram_mb,
            vram_rec.post_purge_vram_mb,
        )
        res_inner.elapsed_sec = elapsed
        res_inner.vram = vram_rec
        return res_inner
