"""Stage 0 Ephemeral Instruct Structure Planner (`Qwen3-1.7B`) & Shared Sanitizer.

Freely invents bespoke, non-prefab instrumental song structures (`[Intro]`, `[Verse]`,
`[Pre-Chorus]`, `[Chorus]`, `[Breakdown]`, `[Bridge]`, `[Solo]`, `[Build-Up]`, `[Outro]`,
with optional brief instrumental/energy cues) tailored to the user's style prompt, target
duration, and deterministic seed.

Hardware Discipline (RTX 4060 8 GB WDDM):
  - Loads `Qwen3-1.7B` (~3.4 GB BF16) via zero-mmap `stream_safetensors_to_module_bf16`.
  - Runs a fast ~120-token chat completion with `enable_thinking=False` (~2-4 seconds).
  - Immediately deletes all references and calls `purge_memory("stage0_structure_planner")`
    so residual VRAM returns strictly to `0.0 MB` BEFORE Stage 1a (`5Hz-LM-4B FP8`) loads.
  - Falls back deterministically to CPU template (`src/preprocess/instrumental_structure.py`)
    if the checkpoint is absent or if fewer than 3 valid bracketed tags are emitted.
"""

from __future__ import annotations

import gc
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.memory_manager import (
    bf16_autocast_context,
    purge_memory,
    stream_safetensors_to_module_bf16,
)
from src.preprocess.instrumental_structure import (
    CANONICAL_INSTRUMENTAL_TAG,
    InstrumentalStructurePlan,
    _extract_user_section_tags,
    build_instrumental_structure,
)

logger = logging.getLogger("acestep.structure_planner")

SUPPORTED_STRUCTURE_MODES: Tuple[str, ...] = ("instruct", "lm_two_step", "template", "off")
DEFAULT_STRUCTURE_MODEL_DIRNAME = "Qwen3-1.7B"
DEFAULT_STRUCTURE_MODEL_REPO = "Qwen/Qwen3-1.7B"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_BRACKET_TAG_RE = re.compile(r"\[([^\[\]\r\n]{2,64})\]")
_FORBIDDEN_VOCAL_WORDS_RE = re.compile(
    r"\b(vocal|vocals|sing|singing|singer|lyric|lyrics|choir|rap|spoken|speech|hum|humming|chant|voice|acappella)\b",
    re.IGNORECASE,
)
_META_SKIP_TAGS = frozenset({"instrumental", "end", "stop", "silence", "none", "song", "track", "music"})


@dataclass(frozen=True)
class DynamicStructureResult:
    """Output of Stage 0 Instruct or Stage 1a Two-Step dynamic structure planning."""

    plan: InstrumentalStructurePlan
    mode_used: str  # "instruct" | "lm_two_step" | "template" | "user_tags"
    raw_llm_output: str = ""
    peak_vram_mb: float = 0.0
    post_purge_vram_mb: float = 0.0


def recommended_section_range(duration_seconds: float) -> Tuple[int, int]:
    """Return sensible `(min_sections, max_sections)` for a target track duration."""
    dur = max(15.0, float(duration_seconds))
    if dur <= 60.0:
        return (4, 6)
    if dur <= 105.0:
        return (5, 8)
    if dur <= 155.0:
        return (7, 11)
    if dur <= 220.0:
        return (9, 14)
    return (11, 16)


def build_structure_planner_messages(
    prompt_tags: str,
    duration_seconds: float,
    bpm: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Build concise, zero-vocal arrangement prompt shared by Qwen3-1.7B and 5Hz-LM two-step."""
    min_sec, max_sec = recommended_section_range(duration_seconds)
    dur_int = int(round(max(15.0, float(duration_seconds))))
    bpm_hint = f"\nTarget BPM: {int(bpm)}" if bpm else ""

    system_msg = (
        "You are an expert instrumental music arranger and producer. "
        "Design an original, cohesive, dynamic song structure progression tailored specifically "
        "to the requested genre, mood, instrumentation, and duration. "
        "Avoid generic copy-paste formulas: vary transitions, dynamic drops/breakdowns, solos, "
        "and climaxes naturally to fit the style. "
        "STRICT OUTPUT RULES:\n"
        "1. Output ONLY short bracketed section tags, one tag per line.\n"
        "2. Keep every tag VERY SHORT (1 to 4 words max inside brackets, NO commas or long instrument lists).\n"
        "   Good examples: [Intro - clean guitar], [Opening Riff], [Verse 1], [Pre-Chorus], [Chorus 1], "
        "[Breakdown - bass drop], [Guitar Solo], [Build-Up], [Final Chorus], [Outro - abrupt hit].\n"
        "3. NEVER write lyrics, vocal words, singing cues, explanations, numbering, or markdown.\n"
        "4. Always write the FULL arc from [Intro] all the way to [Outro]."
    )
    user_msg = (
        f"Style & Instruments: {prompt_tags.strip()}\n"
        f"Target Duration: {dur_int} seconds (~{dur_int // 60}:{dur_int % 60:02d}){bpm_hint}\n"
        f"Target Section Count: {min_sec} to {max_sec} sections.\n\n"
        "Output the bracketed instrumental section progression now:"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def sanitize_llm_structure_tags(
    raw_text: str,
    duration_seconds: float,
) -> List[str]:
    """Extract clean, vocal-free `[Section]` markers from raw LLM output."""
    if not raw_text:
        return []
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    _, max_sec = recommended_section_range(duration_seconds)

    sections: List[str] = []
    prev_norm = ""
    for match in _BRACKET_TAG_RE.finditer(cleaned):
        inner = re.sub(r"\s+", " ", match.group(1)).strip(" -:|,;")
        if len(inner) < 2 or len(inner) > 60:
            continue
        low = inner.lower()
        if low in _META_SKIP_TAGS:
            continue
        if _FORBIDDEN_VOCAL_WORDS_RE.search(inner):
            continue
        if "<|" in inner or "|>" in inner:
            continue
        if low == prev_norm:
            continue
        sections.append(f"[{inner}]")
        prev_norm = low
        if len(sections) >= max_sec:
            break
    return sections


def _materialize_qwen_buffers(model: Any, target_device: torch.device) -> None:
    """Materialize any non-persistent `meta` RoPE buffers (`inv_freq`) on `target_device`."""
    for sub in model.modules():
        inv_freq = getattr(sub, "inv_freq", None)
        if isinstance(inv_freq, torch.Tensor) and (
            inv_freq.device.type == "meta" or inv_freq.device != target_device
        ):
            if hasattr(sub, "rope_init_fn") and callable(sub.rope_init_fn) and hasattr(sub, "config"):
                recomputed, attn_scale = sub.rope_init_fn(sub.config, target_device)
                sub.register_buffer(
                    "inv_freq",
                    recomputed.to(device=target_device, dtype=torch.float32),
                    persistent=False,
                )
                if hasattr(sub, "attention_scaling"):
                    sub.attention_scaling = attn_scale
            else:
                cfg = getattr(sub, "config", getattr(model, "config", None))
                head_dim = getattr(cfg, "head_dim", None) or (
                    getattr(cfg, "hidden_size", 2048) // max(1, getattr(cfg, "num_attention_heads", 16))
                )
                base = float(getattr(cfg, "rope_theta", 1000000.0))
                recomputed = 1.0 / (
                    base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=target_device) / head_dim)
                )
                sub.register_buffer("inv_freq", recomputed, persistent=False)

    for buf_name, buf in list(model.named_buffers()):
        if not isinstance(buf, torch.Tensor):
            continue
        if buf.device.type == "meta" or buf.device != target_device:
            parts = buf_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            leaf = parts[-1]
            is_persistent = leaf not in getattr(parent, "_non_persistent_buffers_set", set())
            mat = (
                torch.zeros(buf.shape, device=target_device, dtype=buf.dtype)
                if buf.device.type == "meta"
                else buf.to(device=target_device)
            )
            parent.register_buffer(leaf, mat, persistent=is_persistent)


def resolve_instruct_planner_dir(checkpoints_root: str | Path) -> Path:
    """Resolve local directory for Stage 0 `Qwen3-1.7B` structure planner."""
    root = Path(checkpoints_root)
    candidates = [
        root / DEFAULT_STRUCTURE_MODEL_DIRNAME,
        root / "qwen3-1.7b",
        root.parent / DEFAULT_STRUCTURE_MODEL_DIRNAME,
    ]
    for cand in candidates:
        if (cand / "config.json").exists():
            return cand
    return root / DEFAULT_STRUCTURE_MODEL_DIRNAME


class QwenInstructStructurePlanner:
    """Stage 0 Ephemeral `Qwen3-1.7B` Instruct Structure Planner (~3.4 GB BF16 -> 0.0 MB purge)."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = dtype if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    @torch.inference_mode()
    def plan_ephemeral(
        self,
        prompt_tags: str,
        duration_seconds: float,
        seed: int = 42,
        bpm: Optional[int] = None,
        user_lyrics: str = "",
        temperature: float = 0.80,
        top_p: float = 0.90,
    ) -> DynamicStructureResult:
        """Generate a bespoke instrumental progression with Qwen3-1.7B and purge VRAM to 0.0 MB."""
        # Respect explicit manual `[Section]` tags supplied by the user
        user_tags = _extract_user_section_tags(user_lyrics)
        if user_tags:
            plan = InstrumentalStructurePlan(
                archetype="user_custom",
                sections=tuple(user_tags),
                formatted_lyrics="\n".join([CANONICAL_INSTRUMENTAL_TAG] + user_tags),
                source="user_tags",
            )
            return DynamicStructureResult(plan=plan, mode_used="user_tags")

        if not (self.checkpoint_dir / "config.json").exists():
            logger.warning(
                "Stage 0 Qwen3-1.7B checkpoint not found at '%s'; falling back to CPU template.",
                self.checkpoint_dir,
            )
            fallback = build_instrumental_structure(prompt_tags, duration_seconds, user_lyrics="")
            return DynamicStructureResult(plan=fallback, mode_used="template")

        eff_seed = int(seed) + 777
        torch.manual_seed(eff_seed)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(eff_seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        model = None
        tokenizer = None
        raw_out = ""
        peak_vram_mb = 0.0
        post_purge_mb = 0.0
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(self.checkpoint_dir))
            cfg = AutoConfig.from_pretrained(str(self.checkpoint_dir))
            if hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = "sdpa"
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(cfg, torch_dtype=self.dtype)

            stream_safetensors_to_module_bf16(
                model,
                checkpoint_dir=self.checkpoint_dir,
                device=self.device,
                dtype=self.dtype,
                strict_keys=False,
                tag="stage0_structure_planner_qwen3_1.7b",
            )
            # Re-tie lm_head if weight tying is enabled and lm_head stayed uninitialized
            if getattr(cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
                model.tie_weights()
            _materialize_qwen_buffers(model, self.device)
            model.eval()
            model.requires_grad_(False)

            messages = build_structure_planner_messages(
                prompt_tags=prompt_tags,
                duration_seconds=duration_seconds,
                bpm=bpm,
            )
            try:
                chat_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                chat_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = tokenizer(chat_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
            prompt_len = int(inputs["input_ids"].shape[1])

            with bf16_autocast_context(self.device, self.dtype):
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    repetition_penalty=1.08,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            raw_out = tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()
            del inputs, out_ids
            if self.device.type == "cuda":
                peak_vram_mb = round(torch.cuda.max_memory_allocated(self.device) / (1024.0**2), 2)
        except Exception as exc:
            logger.warning("Stage 0 Qwen3-1.7B structure planning failed (%s); falling back to CPU template.", exc)
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            gc.collect()
            _, after_snap = purge_memory("stage0_structure_planner_qwen3_1.7b", device=self.device)
            post_purge_mb = float(after_snap.vram_allocated_mb)

        sections = sanitize_llm_structure_tags(raw_out, duration_seconds=duration_seconds)
        min_sec, _ = recommended_section_range(duration_seconds)
        if len(sections) >= max(4, min_sec - 2):
            plan = InstrumentalStructurePlan(
                archetype="qwen3_1.7b_instruct",
                sections=tuple(sections),
                formatted_lyrics="\n".join([CANONICAL_INSTRUMENTAL_TAG] + sections),
                source="instruct",
            )
            logger.info(
                "Stage 0 Instruct Structure Planner [Qwen3-1.7B | %.1fs | %d sections | Peak=%.1f MB | Residual=%.1f MB]: %s",
                float(duration_seconds),
                len(sections),
                peak_vram_mb,
                post_purge_mb,
                " -> ".join(sections),
            )
            return DynamicStructureResult(
                plan=plan,
                mode_used="instruct",
                raw_llm_output=raw_out,
                peak_vram_mb=peak_vram_mb,
                post_purge_vram_mb=post_purge_mb,
            )

        logger.warning(
            "Stage 0 Qwen3-1.7B emitted only %d valid tags (raw=%r); falling back to CPU template.",
            len(sections),
            raw_out[:120],
        )
        fallback = build_instrumental_structure(prompt_tags, duration_seconds, user_lyrics="")
        return DynamicStructureResult(
            plan=fallback,
            mode_used="template",
            raw_llm_output=raw_out,
            peak_vram_mb=peak_vram_mb,
            post_purge_vram_mb=post_purge_mb,
        )
