"""ACE-Step 1.5 Dual-Tokenization, Qwen3 5Hz LM Planner & Ephemeral Conditioning Engine.

Cleanly extracted from `references/ACE-Step-1.5` (MIT License):
1. Dual-Branch Tokenization (`DualPromptLyricTokenizer`):
   - Caption + Metadata branch formatted with `SFT_GEN_PROMPT` (`max_length=256`).
   - Structured Lyric branch formatted with `# Languages\\n{lang}\\n\\n# Lyric\\n{lyrics}<|endoftext|>`
     (`max_length=2048`), preserving `[intro]`, `[verse]`, `[chorus]`, `[bridge]`, `[outro]` tags.
2. Deterministic Qwen3 5Hz LM Planner (`FiveHzLMPlanner`):
   - Runs `acestep-5Hz-lm-0.6B` in deterministic seeded `torch.bfloat16` mode to plan
     metadata + 5Hz `<|audio_code_k|>` semantic tokens (`5 codes/sec`), then immediately purges.
3. Confounding-Variable Lock (`ConditioningPlanCache` & `ACE15ConditioningEngine`):
   - Executes LM Planner + `Qwen3-Embedding-0.6B` + `AceStepV15ConditioningBundle` ONCE per
     `(prompt, lyrics, duration, metadata, seed, repaint)` tuple.
   - Caches ONLY compact `torch.bfloat16` conditioning tensors (`encoder_hidden_states`,
     `encoder_attention_mask`, `null_condition_emb`, `context_latents`) and completely purges
     the LM, text encoder, and conditioning encoder from VRAM & System RAM BEFORE the DiT ODE sweep!
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from src.benchmark import set_deterministic_seed
from src.jp_phonetics import to_hiragana_lyrics
from src.memory_manager import (
    bf16_autocast_context,
    purge_memory,
    stream_safetensors_to_module_bf16,
    stream_safetensors_to_module_fp8,
)
from src.models.dit_v15 import (
    AceStepV15ConditioningBundle,
    AceStepV15Config,
    V15_CONDITIONING_KEY_PREFIXES,
)

logger = logging.getLogger("acestep.tokenizer")

DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
DEFAULT_LM_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
REPAINT_DIT_INSTRUCTION = "Repaint the mask area based on the given conditions:"

# Upstream ACE-Step 1.5 canonical instrumental conditioning constants
CANONICAL_INSTRUMENTAL_LYRICS = "[Instrumental]"
CANONICAL_INSTRUMENTAL_LANGUAGE = "unknown"
INSTRUMENTAL_POSITIVE_TERMS: Tuple[str, ...] = ("instrumental", "no vocals", "no singing")
INSTRUMENTAL_NEGATIVE_CAPTION = "vocals, singing, voice, choir, humming, speech"
INSTRUMENTAL_NEGATIVE_LYRICS = "[verse]\nvocals singing voice choir humming"


SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+?\|>")


def sanitize_prompt_text(prompt: str) -> str:
    """Strip leaked special control tokens (`<|...|>`) and normalize whitespace."""
    if not prompt:
        return ""
    cleaned = SPECIAL_TOKEN_RE.sub("", str(prompt))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


def enrich_instrumental_caption(caption: str) -> str:
    """Append canonical instrumental phrases without duplicating existing terms."""
    base = sanitize_prompt_text(caption)
    lower = base.lower()
    missing = [term for term in INSTRUMENTAL_POSITIVE_TERMS if term not in lower]
    if not missing:
        return base
    suffix = ", ".join(missing)
    if not base:
        return suffix
    sep = " " if base.endswith(",") else ", "
    return f"{base}{sep}{suffix}"

SFT_GEN_PROMPT = """# Instruction
{}

# Caption
{}

# Metas
{}<|endoftext|>
"""

VALID_LANGUAGES = frozenset(
    {
        "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en",
        "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id",
        "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
        "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw",
        "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh",
        "unknown",
    }
)

_AUDIO_CODE_RE = re.compile(r"<\|audio_code_(\d+)\|>")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")


def detect_lyric_language(lyrics: str, fallback: str = "en") -> str:
    """Detect vocal language from lyric content (ignoring `[section]` headers)."""
    if not lyrics or not lyrics.strip():
        return "unknown"
    stripped = re.sub(r"\[.*?\]", " ", lyrics).strip()
    if not stripped:
        return "unknown"
    if _KANA_RE.search(stripped):
        return "ja"
    if _HANGUL_RE.search(stripped):
        return "ko"
    if _CJK_RE.search(stripped):
        return "zh"
    if _ARABIC_RE.search(stripped):
        return "ar"
    if _CYRILLIC_RE.search(stripped):
        return "ru"
    try:
        from py3langid.langid import LanguageIdentifier, MODEL_FILE

        identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        lang, _prob = identifier.classify(stripped)
        if lang in VALID_LANGUAGES:
            return lang
    except Exception:
        pass
    return fallback if fallback in VALID_LANGUAGES else "en"


def parse_audio_code_ids(code_str: str, max_code: int = 63999) -> List[int]:
    """Extract clamped 5Hz audio code integers from `<|audio_code_N|>` token strings."""
    if not code_str:
        return []
    return [max(0, min(int(m), max_code)) for m in _AUDIO_CODE_RE.findall(code_str)]


def format_metadata_block(
    bpm: Optional[int | str] = None,
    time_signature: Optional[str] = None,
    key_scale: Optional[str] = None,
    duration_seconds: float = 30.0,
) -> str:
    bpm_s = str(bpm) if bpm not in (None, "", 0, "N/A") else "N/A"
    ts_s = str(time_signature) if time_signature not in (None, "", "N/A") else "N/A"
    key_s = str(key_scale) if key_scale not in (None, "", "N/A") else "N/A"
    dur_s = f"{int(round(duration_seconds))} seconds"
    return (
        f"- bpm: {bpm_s}\n"
        f"- timesignature: {ts_s}\n"
        f"- keyscale: {key_s}\n"
        f"- duration: {dur_s}\n"
    )


class DualPromptLyricTokenizer:
    """ACE-Step 1.5 Dual-Branch Formatter & Qwen3-Embedding-0.6B Tokenizer (CPU-only)."""

    def __init__(
        self,
        text_encoder_dir: str | Path,
        caption_max_length: int = 256,
        lyric_max_length: int = 2048,
    ):
        self.text_encoder_dir = str(text_encoder_dir)
        self.caption_max_length = caption_max_length
        self.lyric_max_length = lyric_max_length
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.text_encoder_dir)
        return self._tokenizer

    @staticmethod
    def format_caption_prompt(
        caption: str,
        meta_block: str,
        instruction: str = DEFAULT_DIT_INSTRUCTION,
    ) -> str:
        instr = instruction if instruction.endswith(":") else instruction + ":"
        return SFT_GEN_PROMPT.format(instr, caption.strip(), meta_block)

    @staticmethod
    def format_lyric_prompt(lyrics: str, vocal_language: Optional[str] = None) -> str:
        lang = vocal_language if (vocal_language and vocal_language in VALID_LANGUAGES) else detect_lyric_language(lyrics)
        return f"# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|>"

    def tokenize_dual(
        self,
        caption: str,
        lyrics: str,
        meta_block: str,
        instruction: str = DEFAULT_DIT_INSTRUCTION,
        vocal_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        caption_text = self.format_caption_prompt(caption, meta_block, instruction=instruction)
        lyric_text = self.format_lyric_prompt(lyrics, vocal_language=vocal_language)

        text_enc = self.tokenizer(
            caption_text,
            padding="longest",
            truncation=True,
            max_length=self.caption_max_length,
            return_tensors="pt",
        )
        lyric_enc = self.tokenizer(
            lyric_text,
            padding="longest",
            truncation=True,
            max_length=self.lyric_max_length,
            return_tensors="pt",
        )
        return {
            "caption_text": caption_text,
            "lyric_text": lyric_text,
            "text_input_ids": text_enc.input_ids,
            "text_attention_mask": text_enc.attention_mask.bool(),
            "lyric_input_ids": lyric_enc.input_ids,
            "lyric_attention_mask": lyric_enc.attention_mask.bool(),
        }


@dataclass
class LMPlanOutput:
    """Deterministic output from the Qwen3 5Hz LM planner."""

    audio_code_ids: List[int] = field(default_factory=list)
    planned_caption: str = ""
    planned_metadata: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    planned_lyrics: Optional[str] = None


_LM_TOKENIZER_CACHE: Dict[str, Any] = {}
STATIC_CACHE_VRAM_GUARD_MB: float = 6200.0


def _load_lm_tokenizer_fast(lm_checkpoint_dir: Path) -> Any:
    """Load 5Hz LM tokenizer via fast direct Rust path + process-level CPU cache (0 MB VRAM).

    Avoids HuggingFace `AutoTokenizer.from_pretrained`'s ~46s Python `added_tokens_decoder` rebuild
    on 64,000 audio_code tokens while preserving exact chat templates & token IDs.
    """
    cache_key = str(lm_checkpoint_dir.resolve())
    cached = _LM_TOKENIZER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    tok = None
    tok_json = lm_checkpoint_dir / "tokenizer.json"
    tok_cfg_path = lm_checkpoint_dir / "tokenizer_config.json"
    if tok_json.exists() and tok_cfg_path.exists():
        try:
            from transformers import PreTrainedTokenizerFast

            cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            chat_tpl = cfg.get("chat_template")
            jinja_path = lm_checkpoint_dir / "chat_template.jinja"
            if not chat_tpl and jinja_path.exists():
                chat_tpl = jinja_path.read_text(encoding="utf-8")
            if chat_tpl:
                cand = PreTrainedTokenizerFast(
                    tokenizer_file=str(tok_json),
                    bos_token=cfg.get("bos_token"),
                    eos_token=cfg.get("eos_token"),
                    pad_token=cfg.get("pad_token"),
                    unk_token=cfg.get("unk_token"),
                    chat_template=chat_tpl,
                    model_input_names=["input_ids", "attention_mask"],
                )
                probe_ids = cand.encode("<|audio_code_0|>", add_special_tokens=False)
                if len(probe_ids) == 1 and cand.eos_token_id is not None:
                    tok = cand
        except Exception as exc:
            logger.debug("Fast direct tokenizer init fell back to AutoTokenizer: %s", exc)

    if tok is None:
        tok = AutoTokenizer.from_pretrained(str(lm_checkpoint_dir))

    _LM_TOKENIZER_CACHE[cache_key] = tok
    return tok


LM_LAYERWISE_STREAM_THRESHOLD_BYTES: int = int(5.2e9)
LM_RESIDENT_WEIGHT_BUDGET_MB: float = 6000.0  # Full 6.0 GB isolated Stage 1A budget (leaves ~1.2 GB margin < 7.2 GB ceiling)


def install_layerwise_cpu_streaming(
    lm: Any,
    target_dev: torch.device,
    resident_budget_mb: float = LM_RESIDENT_WEIGHT_BUDGET_MB,
) -> Dict[str, Any]:
    """Exact-BF16 hybrid residency: pin trailing decoder layers in CPU RAM and stream them to CUDA per forward.

    Embeddings / final norm / RoPE / (tied) lm_head and the first `R` decoder layers stay resident on
    `target_dev` (budget `resident_budget_mb`); the remaining layers keep pinned CPU weights and are
    swapped onto the GPU by forward pre-hooks and swapped back (zero-copy pointer swap) by post-hooks,
    so at most ONE streamed layer is GPU-resident at a time. Numerics are bit-identical to monolithic BF16.
    """
    base = lm.model
    layers = list(base.layers)
    for mod in (base.embed_tokens, base.norm, base.rotary_emb, lm.lm_head):
        mod.to(target_dev)

    seen: set[int] = set()

    def _unique_bytes(mod: torch.nn.Module) -> int:
        total = 0
        for p in mod.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel() * p.element_size()
        return total

    used_bytes = sum(_unique_bytes(m) for m in (base.embed_tokens, base.norm, lm.lm_head))
    layer_bytes = max(1, sum(p.numel() * p.element_size() for p in layers[0].parameters()))
    budget_bytes = int(resident_budget_mb * 1024 * 1024)
    n_resident = max(0, min(len(layers), (budget_bytes - used_bytes) // layer_bytes))

    for i, layer in enumerate(layers):
        if i < n_resident:
            layer.to(target_dev)
            continue
        pairs = []
        for p in layer.parameters():
            cpu_t = p.data.to("cpu").contiguous()
            try:
                cpu_t = cpu_t.pin_memory()
            except Exception:
                pass
            p.data = cpu_t
            pairs.append((p, cpu_t))

        def _pre(mod, args, kwargs, _pairs=pairs):
            for prm, cpu_tensor in _pairs:
                prm.data = cpu_tensor.to(target_dev, non_blocking=True)
            return None

        def _post(mod, args, kwargs, output, _pairs=pairs):
            for prm, cpu_tensor in _pairs:
                prm.data = cpu_tensor
            return None

        layer.register_forward_pre_hook(_pre, with_kwargs=True)
        layer.register_forward_hook(_post, with_kwargs=True)

    info = {
        "num_layers": len(layers),
        "resident_layers": int(n_resident),
        "streamed_layers": int(len(layers) - n_resident),
        "resident_weight_mb": round((used_bytes + n_resident * layer_bytes) / (1024.0**2), 1),
        "streamed_per_token_mb": round((len(layers) - n_resident) * layer_bytes / (1024.0**2), 1),
    }
    logger.info("5Hz LM exact-BF16 layerwise CPU->GPU streaming installed: %s", info)
    return info


class FiveHzLMPlanner:
    """Ephemeral Deterministic Qwen3 5Hz LM Planner (`0.6B` / `1.7B` / `4B`, bf16 / 4bit_nf4 / llama_cpp).

    Generates structured musical metadata + 5Hz `<|audio_code_k|>` tokens (`5 codes/sec`)
    using SDPA + pre-allocated `StaticCache` + zero-sync GPU sampling (or optional GGUF `llama.cpp`),
    then immediately unloads and purges VRAM & System RAM (`< 5 MB` residual).
    """

    def __init__(
        self,
        lm_checkpoint_dir: str | Path,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        render_mode: str = "bf16",
        use_static_cache: bool = True,
        lm_backend: str = "hf",
        lm_gguf_path: Optional[str | Path] = None,
    ):
        self.lm_checkpoint_dir = Path(lm_checkpoint_dir)
        self.device = device
        self.dtype = dtype
        self.render_mode = (render_mode or "bf16").strip().lower()
        self.use_static_cache = bool(use_static_cache)
        self.lm_backend = (lm_backend or "hf").strip().lower()
        self.lm_gguf_path = Path(lm_gguf_path) if lm_gguf_path else None

    @staticmethod
    def _materialize_meta_buffers_and_verify_device(lm: Any, target_device: torch.device) -> torch.device:
        """Ensure zero `meta` parameters/buffers remain on `lm` (especially `rotary_emb.inv_freq`)."""
        # 1. Explicitly materialize/re-initialize rotary_emb.inv_freq on target_device (Qwen3 non-persistent buffer)
        rotary_candidates = []
        base_model = getattr(lm, "model", None)
        if base_model is not None and hasattr(base_model, "rotary_emb"):
            rotary_candidates.append(base_model.rotary_emb)
        for sub in lm.modules():
            if hasattr(sub, "inv_freq") and sub not in rotary_candidates:
                rotary_candidates.append(sub)

        for sub in rotary_candidates:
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
                elif inv_freq.device.type != "meta":
                    sub.register_buffer("inv_freq", inv_freq.to(device=target_device), persistent=False)
                else:
                    # Fallback RoPE inverse frequency calculation if rope_init_fn is absent
                    cfg = getattr(sub, "config", getattr(lm, "config", None))
                    head_dim = getattr(cfg, "head_dim", None) or (
                        getattr(cfg, "hidden_size", 1024) // max(1, getattr(cfg, "num_attention_heads", 16))
                    )
                    base = float(getattr(cfg, "rope_theta", 1000000.0))
                    recomputed = 1.0 / (
                        base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=target_device) / head_dim)
                    )
                    sub.register_buffer("inv_freq", recomputed, persistent=False)

        # 2. Sweep all remaining named_buffers() so zero `meta` or mis-placed CPU buffers survive
        for buf_name, buf in list(lm.named_buffers()):
            if not isinstance(buf, torch.Tensor):
                continue
            if buf.device.type == "meta" or buf.device != target_device:
                parts = buf_name.split(".")
                parent = lm
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                leaf = parts[-1]
                is_persistent = leaf not in getattr(parent, "_non_persistent_buffers_set", set())
                if buf.device.type == "meta":
                    materialized = torch.zeros(buf.shape, device=target_device, dtype=buf.dtype)
                else:
                    materialized = buf.to(device=target_device)
                parent.register_buffer(leaf, materialized, persistent=is_persistent)

        # 3. Verify zero parameters remain on `meta` and return actual parameter device
        meta_params = [name for name, p in lm.named_parameters() if p.device.type == "meta"]
        if meta_params:
            raise RuntimeError(
                f"5Hz LM failed to materialize {len(meta_params)} parameter(s) from meta device: "
                f"{meta_params[:8]}"
            )
        param_dev = next(lm.parameters()).device
        if target_device.type == "cuda":
            assert param_dev.type == "cuda", (
                f"Expected 5Hz LM parameters on CUDA ({target_device}), got {param_dev}"
            )
        return param_dev

    def _load_lm_bf16(self) -> Tuple[Any, Any]:
        tokenizer = _load_lm_tokenizer_fast(self.lm_checkpoint_dir)
        cuda_idx = int(self.device.index) if (self.device.type == "cuda" and self.device.index is not None) else 0
        target_dev = torch.device("cuda", cuda_idx) if self.device.type == "cuda" else self.device

        if self.render_mode == "4bit_nf4":
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit NF4 LM loading requires `bitsandbytes` and `transformers`. "
                    "Install with `pip install bitsandbytes`."
                ) from exc
            if self.device.type != "cuda":
                raise RuntimeError("4-bit NF4 LM render mode requires a CUDA GPU.")
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
            logger.info(
                "Loading 5Hz LM Planner in 4-bit NF4 [%s] onto cuda:%d (device_map={'': %d})...",
                self.lm_checkpoint_dir.name,
                cuda_idx,
                cuda_idx,
            )
            lm = AutoModelForCausalLM.from_pretrained(
                str(self.lm_checkpoint_dir),
                quantization_config=bnb_cfg,
                device_map={"": cuda_idx},
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
            self._materialize_meta_buffers_and_verify_device(lm, target_dev)
            lm.eval()
            lm.requires_grad_(False)
            return lm, tokenizer

        safetensors = list(self.lm_checkpoint_dir.glob("*.safetensors"))
        if safetensors:
            cfg = AutoConfig.from_pretrained(str(self.lm_checkpoint_dir))
            if hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = "sdpa"
            with init_empty_weights():
                lm = AutoModelForCausalLM.from_config(cfg)
            expected_lm_keys = {n for n, _ in lm.named_parameters()} | {n for n, _ in lm.named_buffers()}

            def _lm_key_remap(raw_key: str) -> str:
                if raw_key in expected_lm_keys:
                    return raw_key
                prefixed = f"model.{raw_key}"
                if prefixed in expected_lm_keys:
                    return prefixed
                if raw_key.startswith("model.") and raw_key[6:] in expected_lm_keys:
                    return raw_key[6:]
                return raw_key

            ckpt_bytes = sum(f.stat().st_size for f in safetensors)
            if self.render_mode == "fp8":
                stream_safetensors_to_module_fp8(
                    lm,
                    checkpoint_dir=self.lm_checkpoint_dir,
                    device=target_dev,
                    dtype=self.dtype,
                    quant_prefixes=("model.layers.",),
                    key_remap=_lm_key_remap,
                    tag="stage1a_5hz_lm_fp8",
                )
                if getattr(cfg, "tie_word_embeddings", False) and hasattr(lm, "tie_weights"):
                    lm.tie_weights()
            else:
                use_layer_stream = (
                    self.device.type == "cuda"
                    and ckpt_bytes > LM_LAYERWISE_STREAM_THRESHOLD_BYTES
                    and hasattr(lm, "model")
                    and hasattr(lm.model, "layers")
                )
                stream_safetensors_to_module_bf16(
                    lm,
                    checkpoint_dir=self.lm_checkpoint_dir,
                    device=torch.device("cpu") if use_layer_stream else target_dev,
                    dtype=self.dtype,
                    key_remap=_lm_key_remap,
                    strict_keys=False,
                    tag="stage1a_5hz_lm_bf16",
                )
                if getattr(cfg, "tie_word_embeddings", False) and hasattr(lm, "tie_weights"):
                    lm.tie_weights()
                if use_layer_stream:
                    self.layer_stream_info = install_layerwise_cpu_streaming(lm, target_dev)
        else:
            lm = AutoModelForCausalLM.from_pretrained(
                str(self.lm_checkpoint_dir),
                torch_dtype=self.dtype,
                device_map={"": cuda_idx} if self.device.type == "cuda" else None,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
            if self.device.type != "cuda":
                lm = lm.to(target_dev)
        self._materialize_meta_buffers_and_verify_device(lm, target_dev)
        lm.eval()
        lm.requires_grad_(False)
        return lm, tokenizer

    @staticmethod
    def _try_build_static_cache(
        lm: Any,
        max_batch_size: int,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
        enable: bool = True,
    ) -> Optional[Any]:
        """Pre-allocate `transformers.StaticCache` with automatic 5,800 MB VRAM & length guard."""
        if not enable or device.type != "cuda":
            return None
        cfg = getattr(lm, "config", None)
        if cfg is None:
            return None
        max_pos = int(getattr(cfg, "max_position_embeddings", 32768) or 32768)
        if max_cache_len > max_pos:
            logger.info(
                "StaticCache fallback -> DynamicCache: max_cache_len=%d exceeds max_position_embeddings=%d.",
                max_cache_len,
                max_pos,
            )
            return None

        num_layers = int(getattr(cfg, "num_hidden_layers", 28))
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8)))
        head_dim = int(getattr(cfg, "head_dim", None) or (int(getattr(cfg, "hidden_size", 2048)) // max(1, int(getattr(cfg, "num_attention_heads", 16)))))
        elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
        est_cache_mb = (2 * num_layers * max_batch_size * num_kv_heads * max_cache_len * head_dim * elem_bytes) / (1024.0**2)
        cur_vram_mb = torch.cuda.memory_allocated(device) / (1024.0**2)
        if cur_vram_mb + est_cache_mb > STATIC_CACHE_VRAM_GUARD_MB:
            logger.info(
                "StaticCache fallback -> DynamicCache: projected VRAM %.1f MB (cur %.1f + cache %.1f) > %.0f MB guard.",
                cur_vram_mb + est_cache_mb,
                cur_vram_mb,
                est_cache_mb,
                STATIC_CACHE_VRAM_GUARD_MB,
            )
            return None

        try:
            from transformers import StaticCache

            cache = StaticCache(
                config=cfg,
                max_batch_size=max_batch_size,
                max_cache_len=max_cache_len,
                device=device,
                dtype=dtype,
            )
            logger.debug(
                "Allocated StaticCache (batch=%d, max_len=%d, est=%.1f MB, cur_vram=%.1f MB).",
                max_batch_size,
                max_cache_len,
                est_cache_mb,
                cur_vram_mb,
            )
            return cache
        except Exception as exc:
            logger.info("StaticCache unavailable (%s); falling back to DynamicCache.", exc)
            return None

    @staticmethod
    def _sample_next_token_gpu(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        eos_id: Optional[int],
        allow_eos: bool,
        repetition_penalty: float = 1.0,
        seen_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pure-GPU logits processing + multinomial sampling with ZERO `.item()` / `.cpu()` syncs."""
        work = logits.float()
        if repetition_penalty != 1.0 and seen_tokens is not None and seen_tokens.numel() > 0:
            if seen_tokens.dtype == torch.bool:
                penalized = torch.where(work < 0, work * repetition_penalty, work / repetition_penalty)
                work = torch.where(seen_tokens, penalized, work)
            else:
                gathered = work.gather(-1, seen_tokens)
                penalized = torch.where(gathered < 0, gathered * repetition_penalty, gathered / repetition_penalty)
                work.scatter_(-1, seen_tokens, penalized)

        if eos_id is not None and not allow_eos:
            work[:, eos_id] = float("-inf")

        scaled = work / max(float(temperature), 1e-5)

        if top_k > 0 and top_k < scaled.shape[-1]:
            top_vals, _ = torch.topk(scaled, top_k, dim=-1)
            kth = top_vals[:, -1:]
            scaled = torch.where(scaled < kth, torch.full_like(scaled, float("-inf")), scaled)

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            probs_sorted = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs_sorted, dim=-1)
            remove = cum_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            filtered = torch.full_like(scaled, float("-inf"))
            filtered.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
            scaled = filtered

        probs = torch.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)  # [1, 1] on GPU

    @staticmethod
    def _sample_with_cfg(
        lm: Any,
        tokenizer: Any,
        cond_prompt: str,
        uncond_prompt: str,
        max_new_tokens: int,
        min_new_tokens: int,
        temperature: float,
        top_p: float,
        cfg_scale: float,
        device: torch.device,
        dtype: torch.dtype,
        use_static_cache: bool = True,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        loop_detector: Optional[Any] = None,
    ) -> str:
        """Zero-sync GPU batched CFG decoding with SDPA + pre-allocated `StaticCache` (DynamicCache fallback)."""
        lm_device = next(lm.parameters()).device
        if device.type == "cuda":
            assert lm_device.type == "cuda", f"Expected 5Hz LM on CUDA before sampling, got {lm_device}"

        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id if eos_id is not None else 0)
        do_cfg = float(cfg_scale) > 1.0 + 1e-6

        cond_ids_1d = tokenizer(cond_prompt, return_tensors="pt").input_ids[0].to(lm_device)
        cond_len = int(cond_ids_1d.shape[0])

        if do_cfg:
            uncond_ids_1d = tokenizer(uncond_prompt, return_tensors="pt").input_ids[0].to(lm_device)
            uncond_len = int(uncond_ids_1d.shape[0])
            prompt_len = max(cond_len, uncond_len)
            batch_size = 2
            batch_ids = torch.full((2, prompt_len), pad_id, device=lm_device, dtype=torch.long)
            prefill_mask = torch.zeros((2, prompt_len), device=lm_device, dtype=torch.long)
            # Left-align valid tokens at the right end of prompt window for batched CFG
            batch_ids[0, prompt_len - cond_len :] = cond_ids_1d
            prefill_mask[0, prompt_len - cond_len :] = 1
            batch_ids[1, prompt_len - uncond_len :] = uncond_ids_1d
            prefill_mask[1, prompt_len - uncond_len :] = 1
            del cond_ids_1d, uncond_ids_1d
        else:
            prompt_len = cond_len
            batch_size = 1
            batch_ids = cond_ids_1d.unsqueeze(0)
            prefill_mask = torch.ones((1, prompt_len), device=lm_device, dtype=torch.long)
            del cond_ids_1d

        max_cache_len = prompt_len + max_new_tokens + 16
        static_cache = FiveHzLMPlanner._try_build_static_cache(
            lm=lm,
            max_batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=lm_device,
            dtype=dtype,
            enable=use_static_cache,
        )
        using_static = static_cache is not None

        # Pre-compute left-padded position_ids on GPU (no host sync!)
        prefill_pos = prefill_mask.long().cumsum(-1) - 1
        prefill_pos.masked_fill_(prefill_mask == 0, 0)

        out_tokens = torch.full((max_new_tokens,), eos_id if eos_id is not None else pad_id, device=lm_device, dtype=torch.long)
        eos_tensor = torch.tensor(eos_id if eos_id is not None else -1, device=lm_device, dtype=torch.long)
        finished = torch.zeros((), device=lm_device, dtype=torch.bool)

        with bf16_autocast_context(lm_device, dtype):
            # --- Prefill ---
            if using_static:
                full_attn_mask = torch.zeros((batch_size, max_cache_len), device=lm_device, dtype=torch.long)
                full_attn_mask[:, :prompt_len] = prefill_mask
                prefill_cache_pos = torch.arange(prompt_len, device=lm_device, dtype=torch.long)
                try:
                    out = lm(
                        input_ids=batch_ids,
                        attention_mask=full_attn_mask,
                        position_ids=prefill_pos,
                        past_key_values=static_cache,
                        cache_position=prefill_cache_pos,
                        use_cache=True,
                    )
                    kv_cache = static_cache
                except Exception as exc:
                    logger.info("StaticCache prefill fallback -> DynamicCache (%s).", exc)
                    using_static = False
                    del static_cache, full_attn_mask, prefill_cache_pos
                    out = lm(
                        input_ids=batch_ids,
                        attention_mask=prefill_mask,
                        position_ids=prefill_pos,
                        use_cache=True,
                    )
                    kv_cache = out.past_key_values
                    dyn_mask = prefill_mask
            else:
                out = lm(
                    input_ids=batch_ids,
                    attention_mask=prefill_mask,
                    position_ids=prefill_pos,
                    use_cache=True,
                )
                kv_cache = out.past_key_values
                dyn_mask = prefill_mask

            last_logits = out.logits[:, -1, :]  # [B, V]
            del out, batch_ids

            # Running GPU-side position_ids and cache_position (zero host-device syncs inside loop!)
            step_pos_ids = (prefill_pos[:, -1:] + 1).contiguous()  # [B, 1]
            cur_cache_pos = torch.tensor([prompt_len], device=lm_device, dtype=torch.long)
            one_mask_col = torch.ones((batch_size, 1), device=lm_device, dtype=torch.long)
            use_rep_mask = (repetition_penalty != 1.0) or (loop_detector is not None)
            seen_buf: Optional[torch.Tensor] = (
                torch.zeros((1, last_logits.shape[-1]), device=lm_device, dtype=torch.bool)
                if use_rep_mask
                else None
            )

            for step in range(max_new_tokens):
                if do_cfg:
                    logits = last_logits[1:2].float() + float(cfg_scale) * (last_logits[0:1].float() - last_logits[1:2].float())
                else:
                    logits = last_logits[0:1].float()

                eff_rep_penalty = (
                    float(loop_detector.current_rep_penalty)
                    if loop_detector is not None
                    else float(repetition_penalty)
                )
                eff_temp = (
                    float(temperature) + float(loop_detector.current_temp_offset)
                    if loop_detector is not None
                    else float(temperature)
                )

                next_tok = FiveHzLMPlanner._sample_next_token_gpu(
                    logits=logits,
                    temperature=eff_temp,
                    top_k=top_k,
                    top_p=top_p,
                    eos_id=eos_id,
                    allow_eos=(step >= min_new_tokens),
                    repetition_penalty=eff_rep_penalty,
                    seen_tokens=seen_buf,
                )  # [1, 1] on GPU
                if seen_buf is not None:
                    seen_buf.scatter_(-1, next_tok, True)

                tok_scalar = next_tok.squeeze()
                out_tokens[step] = torch.where(finished, eos_tensor, tok_scalar)
                if eos_id is not None and step >= min_new_tokens:
                    finished = finished | (tok_scalar == eos_tensor)

                if loop_detector is not None:
                    tok_id_cpu = int(tok_scalar.item())
                    if eos_id is None or tok_id_cpu != eos_id:
                        loop_detector.step(tok_id_cpu)

                if step + 1 < max_new_tokens:
                    next_in = next_tok.expand(batch_size, 1)
                    if using_static:
                        full_attn_mask[:, prompt_len + step] = 1
                        out = lm(
                            input_ids=next_in,
                            attention_mask=full_attn_mask,
                            position_ids=step_pos_ids,
                            past_key_values=kv_cache,
                            cache_position=cur_cache_pos,
                            use_cache=True,
                        )
                        cur_cache_pos.add_(1)
                    else:
                        dyn_mask = torch.cat([dyn_mask, one_mask_col], dim=-1)
                        out = lm(
                            input_ids=next_in,
                            attention_mask=dyn_mask,
                            position_ids=step_pos_ids,
                            past_key_values=kv_cache,
                            use_cache=True,
                        )
                        kv_cache = out.past_key_values
                    last_logits = out.logits[:, -1, :]
                    step_pos_ids.add_(1)
                    del out

            del kv_cache, last_logits, step_pos_ids, cur_cache_pos, one_mask_col, prefill_pos, prefill_mask, seen_buf
            if using_static:
                del full_attn_mask

        # Single host-device transfer after loop finishes (zero per-step sync stalls!)
        gen_ids = out_tokens.detach().cpu().tolist()
        del out_tokens, finished, eos_tensor
        if eos_id is not None:
            for idx in range(min_new_tokens, len(gen_ids)):
                if gen_ids[idx] == eos_id:
                    gen_ids = gen_ids[:idx]
                    break
        return tokenizer.decode(gen_ids, skip_special_tokens=False)

    def _plan_with_llama_cpp(
        self,
        caption: str,
        lyrics: str,
        duration_seconds: float,
        seed: int,
        bpm: Optional[int],
        key_scale: Optional[str],
        time_signature: Optional[str],
        temperature: float,
        top_p: float,
        repetition_penalty: float = 1.12,
    ) -> LMPlanOutput:
        """Optional Stage 1A `llama.cpp` CUDA backend (GGUF Q8_0, `n_gpu_layers=-1`, strict < 5 MB purge)."""
        if self.lm_gguf_path is None or not self.lm_gguf_path.exists():
            raise FileNotFoundError(
                f"--lm-backend llama_cpp requires an existing GGUF checkpoint via --lm-gguf-path (got: {self.lm_gguf_path})."
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "--lm-backend llama_cpp requires `llama-cpp-python` (with CUDA support). "
                "Install it or use `--lm-backend hf`."
            ) from exc

        target_codes = max(25, int(round(duration_seconds * 5.0)))
        dur_int = int(round(duration_seconds))
        n_ctx = max(2048, target_codes + 640)
        llm = None
        try:
            logger.info(
                "Loading 5Hz LM via llama.cpp CUDA backend [%s] (n_gpu_layers=-1, n_ctx=%d)...",
                self.lm_gguf_path.name,
                n_ctx,
            )
            llm = Llama(
                model_path=str(self.lm_gguf_path),
                n_gpu_layers=-1,
                n_ctx=n_ctx,
                seed=int(seed),
                verbose=False,
            )
            user_prompt = f"# Caption\n{sanitize_prompt_text(caption)}\n\n# Lyric\n{lyrics.strip()}\n"
            chat_prefix = (
                f"<|im_start|>system\n# Instruction\n{DEFAULT_LM_INSTRUCTION}\n\n<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
            cot_resp = llm(
                chat_prefix,
                max_tokens=220,
                temperature=float(temperature),
                top_p=float(top_p),
                stop=["</think>", "<|im_end|>"],
            )
            cot_gen = str(cot_resp["choices"][0]["text"])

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
            if bpm:
                planned_meta["bpm"] = int(bpm)
            if key_scale:
                planned_meta["keyscale"] = str(key_scale)
            if time_signature:
                planned_meta["timesignature"] = str(time_signature)
            planned_meta["duration"] = dur_int
            planned_meta["caption"] = planned_caption

            cot_lines = [
                f"{k}: {planned_meta[k]}"
                for k in ("bpm", "caption", "duration", "keyscale", "language", "timesignature")
                if k in planned_meta and planned_meta[k] not in (None, "")
            ]
            cot_block = "<think>\n" + "\n".join(cot_lines) + "\n</think>\n\n"
            codes_resp = llm(
                chat_prefix + cot_block,
                max_tokens=target_codes + 8,
                temperature=float(temperature),
                top_p=float(top_p),
                repeat_penalty=float(repetition_penalty),
                stop=["<|im_end|>"],
            )
            gen_text = cot_block + str(codes_resp["choices"][0]["text"])
        finally:
            if llm is not None:
                try:
                    if hasattr(llm, "close"):
                        llm.close()
                except Exception:
                    pass
                del llm
            import gc as _gc

            _gc.collect()
            _gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            purge_memory("stage1a_5hz_lm_llama_cpp", device=self.device)

        code_ids = parse_audio_code_ids(gen_text)[:target_codes]
        return LMPlanOutput(
            audio_code_ids=code_ids,
            planned_caption=planned_caption,
            planned_metadata=planned_meta,
            raw_text=gen_text,
            planned_lyrics=effective_lyrics,
        )

    @torch.inference_mode()
    def plan_ephemeral(
        self,
        caption: str,
        lyrics: str,
        duration_seconds: float,
        seed: int,
        bpm: Optional[int] = None,
        key_scale: Optional[str] = None,
        time_signature: Optional[str] = None,
        temperature: float = 0.85,
        top_p: float = 0.9,
        cfg_scale: float = 2.0,
        repetition_penalty: float = 1.12,
        loop_detector: Optional[Any] = None,
        self_plan_structure: bool = False,
    ) -> LMPlanOutput:
        """Run seeded deterministic two-phase 5Hz LM planning ONCE and immediately purge VRAM & RAM.

        Matches upstream `references/ACE-Step-1.5/acestep/llm_inference.py`:
        - Phase 1: Generate `<think>...</think>` CoT metadata (with target duration injected).
        - Phase 2: Generate `duration_seconds * 5` 5Hz `<|audio_code_k|>` tokens using seeded
          stochastic sampling (`temperature=0.85, top_p=0.9, cfg_scale=2.0`) — preventing the
          periodic repetition loops caused by greedy (`do_sample=False`) audio-codec decoding
          while remaining 100% reproducible for any given `seed`.
        """
        set_deterministic_seed(seed, device=self.device)
        if self.lm_backend == "llama_cpp":
            return self._plan_with_llama_cpp(
                caption=caption,
                lyrics=lyrics,
                duration_seconds=duration_seconds,
                seed=seed,
                bpm=bpm,
                key_scale=key_scale,
                time_signature=time_signature,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )

        target_codes = max(25, int(round(duration_seconds * 5.0)))
        dur_int = int(round(duration_seconds))

        lm, tokenizer = self._load_lm_bf16()
        cot_static = None
        cot_inputs = None
        effective_lyrics = lyrics
        try:
            # --- Optional Phase 0 (Two-Stage Self-Planning on the ALREADY-LOADED 5Hz LM, 0 MB extra VRAM) ---
            if bool(self_plan_structure):
                from src.models.structure_planner import (
                    build_structure_planner_messages,
                    sanitize_llm_structure_tags,
                )
                from src.preprocess.instrumental_structure import CANONICAL_INSTRUMENTAL_TAG

                lm_device = next(lm.parameters()).device
                struct_msgs = build_structure_planner_messages(
                    prompt_tags=caption,
                    duration_seconds=duration_seconds,
                    bpm=bpm,
                )
                try:
                    struct_chat = tokenizer.apply_chat_template(
                        struct_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    struct_chat = tokenizer.apply_chat_template(
                        struct_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                raw_s_in = tokenizer(struct_chat, return_tensors="pt")
                s_in = {
                    k: v.to(lm_device)
                    for k, v in raw_s_in.items()
                    if k in ("input_ids", "attention_mask")
                }
                s_prompt_len = int(s_in["input_ids"].shape[1])
                with bf16_autocast_context(lm_device, self.dtype):
                    s_out = lm.generate(
                        **s_in,
                        max_new_tokens=256,
                        do_sample=True,
                        temperature=min(0.85, float(temperature)),
                        top_p=float(top_p),
                        repetition_penalty=1.08,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                s_text = tokenizer.decode(s_out[0, s_prompt_len:], skip_special_tokens=True).strip()
                del raw_s_in, s_in, s_out
                s_tags = sanitize_llm_structure_tags(s_text, duration_seconds=duration_seconds)
                if len(s_tags) >= 3:
                    effective_lyrics = "\n".join([CANONICAL_INSTRUMENTAL_TAG] + s_tags)
                    logger.info(
                        "Stage 1a Two-Step Self-Planned Structure [5Hz-LM | %.1fs | %d sections]: %s",
                        float(duration_seconds),
                        len(s_tags),
                        " -> ".join(s_tags),
                    )
                else:
                    logger.warning(
                        "Stage 1a Two-Step 5Hz-LM emitted only %d valid tags (raw=%r); keeping fallback structure.",
                        len(s_tags),
                        s_text[:120],
                    )

            user_prompt = f"# Caption\n{caption.strip()}\n\n# Lyric\n{effective_lyrics.strip()}\n"
            chat_prefix = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": f"# Instruction\n{DEFAULT_LM_INSTRUCTION}\n\n"},
                    {"role": "user", "content": user_prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )

            # --- Phase 1: Seeded CoT metadata generation (stops at </think>) ---
            lm_device = next(lm.parameters()).device
            if self.device.type == "cuda":
                assert lm_device.type == "cuda", f"Expected 5Hz LM on CUDA before generate(), got {lm_device}"
            raw_cot_inputs = tokenizer(chat_prefix, return_tensors="pt")
            cot_inputs = {
                k: v.to(lm_device)
                for k, v in raw_cot_inputs.items()
                if k in ("input_ids", "attention_mask")
            }
            eos_id = tokenizer.eos_token_id
            think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
            stop_ids = [eos_id] if eos_id is not None else []
            if len(think_end_ids) == 1:
                stop_ids.append(think_end_ids[0])

            cot_cache_len = int(cot_inputs["input_ids"].shape[1]) + 236
            cot_static = self._try_build_static_cache(
                lm=lm,
                max_batch_size=1,
                max_cache_len=cot_cache_len,
                device=lm_device,
                dtype=self.dtype,
                enable=self.use_static_cache,
            )
            cot_gen_kwargs: Dict[str, Any] = dict(
                **cot_inputs,
                max_new_tokens=220,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=0,
                pad_token_id=tokenizer.pad_token_id or eos_id,
                eos_token_id=stop_ids or eos_id,
                use_cache=True,
            )
            if cot_static is not None:
                cot_gen_kwargs["past_key_values"] = cot_static
            with bf16_autocast_context(lm_device, self.dtype):
                try:
                    cot_out = lm.generate(**cot_gen_kwargs)
                except Exception:
                    cot_gen_kwargs.pop("past_key_values", None)
                    cot_out = lm.generate(**cot_gen_kwargs)
            cot_gen = tokenizer.decode(cot_out[0, cot_inputs["input_ids"].shape[1] :], skip_special_tokens=False)
            del raw_cot_inputs, cot_out, cot_gen_kwargs
            cot_inputs = None
            cot_static = None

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

            if bpm:
                planned_meta["bpm"] = int(bpm)
            if key_scale:
                planned_meta["keyscale"] = str(key_scale)
            if time_signature:
                planned_meta["timesignature"] = str(time_signature)
            planned_meta["duration"] = dur_int

            # Build clean CoT block matching upstream `build_formatted_prompt_with_cot`
            cot_lines = []
            for k in ("bpm", "caption", "duration", "keyscale", "language", "timesignature"):
                if k in planned_meta and planned_meta[k] not in (None, ""):
                    cot_lines.append(f"{k}: {planned_meta[k]}")
            if "caption" not in planned_meta:
                cot_lines.insert(0, f"caption: {planned_caption}")
            cot_block = "<think>\n" + "\n".join(cot_lines) + "\n</think>\n\n"

            cond_codes_prompt = chat_prefix + cot_block
            uncond_codes_prompt = (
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

            # --- Phase 2: Seeded CFG 5Hz Audio Code Generation (Zero-Sync GPU + StaticCache) ---
            codes_text = self._sample_with_cfg(
                lm=lm,
                tokenizer=tokenizer,
                cond_prompt=cond_codes_prompt,
                uncond_prompt=uncond_codes_prompt,
                max_new_tokens=target_codes + 8,
                min_new_tokens=target_codes,
                temperature=temperature,
                top_p=top_p,
                cfg_scale=cfg_scale,
                device=self.device,
                dtype=self.dtype,
                use_static_cache=self.use_static_cache,
                repetition_penalty=float(repetition_penalty),
                loop_detector=loop_detector,
            )
            gen_text = cot_block + codes_text
        finally:
            cot_inputs = None
            cot_static = None
            # Keep CPU tokenizer cached in `_LM_TOKENIZER_CACHE` (0 MB VRAM) to avoid 46s reload penalty
            purge_memory("stage1a_5hz_lm_planner", lm, device=self.device)
            del lm

        code_ids = parse_audio_code_ids(gen_text)[:target_codes]
        unique_count = len(set(code_ids))
        logger.info(
            "5Hz LM Planner completed (seeded T=%.2f, top_p=%.2f, cfg=%.1f, rep_penalty=%.2f): %d codes (%d unique, %.1f%% diversity).",
            temperature,
            top_p,
            cfg_scale,
            float(repetition_penalty),
            len(code_ids),
            unique_count,
            100.0 * unique_count / max(1, len(code_ids)),
        )
        return LMPlanOutput(
            audio_code_ids=code_ids,
            planned_caption=planned_caption,
            planned_metadata=planned_meta,
            raw_text=gen_text,
            planned_lyrics=effective_lyrics,
        )

    # Alias `generate` -> `plan_ephemeral` for closed-loop adaptive controller hooks
    generate = plan_ephemeral


# Backwards-compatible alias for Qwen 5Hz LM Planner
Qwen5HzLMPlanner = FiveHzLMPlanner


@dataclass
class ConditioningPlanCache:
    """Cached bf16 DiT conditioning tensors (Confounding-Variable Lock for ODE Solver Sweeps).

    Retained in compact `torch.bfloat16` across back-to-back ODE solver evaluations on the same
    `(prompt, lyrics, duration, seed)` tuple so LM Planner, Qwen3-Embedding-0.6B, and Condition
    Encoders execute ONCE and are completely purged before the DiT ODE solver sweep starts!
    """

    cache_key: str
    encoder_hidden_states: torch.Tensor       # [1, L_cond, 2048] bf16
    encoder_attention_mask: torch.Tensor      # [1, L_cond] bool/long
    null_condition_emb: torch.Tensor          # [1, 1, 2048] bf16
    context_latents: torch.Tensor             # [1, T_25hz, 128] bf16
    latent_frames_25hz: int
    lm_audio_code_count: int = 0
    planned_metadata: Dict[str, Any] = field(default_factory=dict)
    caption_token_count: int = 0
    lyric_token_count: int = 0
    is_remix_mode: bool = False
    is_instrumental: bool = False
    effective_caption: str = ""
    clap_sanitized_prompt: str = ""
    negative_prompt: str = ""
    audio_code_ids: List[int] = field(default_factory=list)
    uncond_encoder_hidden_states: Optional[torch.Tensor] = None  # [1, L_neg, 2048] bf16
    uncond_encoder_attention_mask: Optional[torch.Tensor] = None  # [1, L_neg] bool
    loop_telemetry: Dict[str, Any] = field(default_factory=dict)

    def to_device(self, device: torch.device, dtype: torch.dtype) -> "ConditioningPlanCache":
        self.encoder_hidden_states = self.encoder_hidden_states.to(device=device, dtype=dtype)
        self.encoder_attention_mask = self.encoder_attention_mask.to(device=device)
        self.null_condition_emb = self.null_condition_emb.to(device=device, dtype=dtype)
        self.context_latents = self.context_latents.to(device=device, dtype=dtype)
        if self.uncond_encoder_hidden_states is not None:
            self.uncond_encoder_hidden_states = self.uncond_encoder_hidden_states.to(device=device, dtype=dtype)
        if self.uncond_encoder_attention_mask is not None:
            self.uncond_encoder_attention_mask = self.uncond_encoder_attention_mask.to(device=device)
        return self

    def release(self) -> None:
        self.encoder_hidden_states = None  # type: ignore[assignment]
        self.encoder_attention_mask = None  # type: ignore[assignment]
        self.null_condition_emb = None  # type: ignore[assignment]
        self.context_latents = None  # type: ignore[assignment]
        self.uncond_encoder_hidden_states = None
        self.uncond_encoder_attention_mask = None


def build_plan_cache_key(
    prompt_tags: str,
    lyrics: str,
    duration_seconds: float,
    seed: int,
    dit_variant: str,
    use_lm_planner: bool,
    bpm: Optional[int],
    key_scale: Optional[str],
    time_signature: Optional[str],
    vocal_language: Optional[str],
    repaint_enable: bool,
    src_audio_path: Optional[str],
    repaint_start_sec: float,
    repaint_end_sec: float,
    reference_audio_path: Optional[str] = None,
    instrumental: bool = False,
    auto_structure: bool = True,
    auto_structure_mode: str = "instruct",
    auto_hiragana: bool = True,
    lm_variant: str = "acestep-5Hz-lm-0.6B",
    lm_render_mode: str = "bf16",
    lm_best_of_n: int = 1,
    lm_temperature: float = 0.85,
    lm_top_p: float = 0.90,
    lm_cfg_scale: float = 2.0,
    lm_repetition_penalty: float = 1.12,
    auto_adaptive: bool = False,
    negative_prompt: str = "",
) -> str:
    payload = json.dumps(
        {
            "prompt": prompt_tags.strip(),
            "negative_prompt": (negative_prompt or "").strip(),
            "lyrics": CANONICAL_INSTRUMENTAL_LYRICS if instrumental else lyrics,
            "duration": round(float(duration_seconds), 2),
            "seed": int(seed),
            "dit_variant": dit_variant,
            "use_lm_planner": bool(use_lm_planner),
            "lm_variant": lm_variant,
            "lm_render_mode": lm_render_mode,
            "lm_best_of_n": int(lm_best_of_n),
            "lm_temperature": round(float(lm_temperature), 3),
            "lm_top_p": round(float(lm_top_p), 3),
            "lm_cfg_scale": round(float(lm_cfg_scale), 3),
            "lm_repetition_penalty": round(float(lm_repetition_penalty), 3),
            "auto_adaptive": bool(auto_adaptive),
            "bpm": bpm,
            "key_scale": key_scale,
            "time_signature": time_signature,
            "vocal_language": CANONICAL_INSTRUMENTAL_LANGUAGE if instrumental else vocal_language,
            "repaint_enable": bool(repaint_enable),
            "src_audio_path": src_audio_path or "",
            "repaint_start_sec": round(float(repaint_start_sec), 2),
            "repaint_end_sec": round(float(repaint_end_sec), 2),
            "reference_audio_path": reference_audio_path or "",
            "instrumental": bool(instrumental),
            "auto_structure": bool(auto_structure),
            "auto_structure_mode": str(auto_structure_mode or "instruct"),
            "auto_hiragana": bool(auto_hiragana),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ACE15ConditioningEngine:
    """Stage-1 Ephemeral Conditioning Engine for ACE-Step 1.5 (LM -> Qwen3-Emb -> CondBundle -> Purge)."""

    def __init__(
        self,
        text_encoder_dir: str | Path,
        dit_checkpoint_dir: str | Path,
        lm_checkpoint_dir: Optional[str | Path],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        lm_render_mode: str = "bf16",
        lm_static_cache: bool = True,
        lm_backend: str = "hf",
        lm_gguf_path: Optional[str | Path] = None,
    ):
        self.text_encoder_dir = Path(text_encoder_dir)
        self.dit_checkpoint_dir = Path(dit_checkpoint_dir)
        self.lm_checkpoint_dir = Path(lm_checkpoint_dir) if lm_checkpoint_dir else None
        self.device = device
        self.dtype = dtype
        self.lm_render_mode = (lm_render_mode or "bf16").strip().lower()
        self.lm_static_cache = bool(lm_static_cache)
        self.lm_backend = (lm_backend or "hf").strip().lower()
        self.lm_gguf_path = Path(lm_gguf_path) if lm_gguf_path else None
        self.dual_tokenizer = DualPromptLyricTokenizer(self.text_encoder_dir)

    def _load_text_encoder_bf16(self) -> torch.nn.Module:
        safetensors = list(self.text_encoder_dir.glob("*.safetensors"))
        if safetensors:
            cfg = AutoConfig.from_pretrained(str(self.text_encoder_dir))
            if hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = "sdpa"
            with init_empty_weights():
                model = AutoModel.from_config(cfg)
            stream_safetensors_to_module_bf16(
                model,
                checkpoint_dir=self.text_encoder_dir,
                device=self.device,
                dtype=self.dtype,
                strict_keys=False,
                tag="stage1b_qwen3_embedding_bf16",
            )
        else:
            model = AutoModel.from_pretrained(
                str(self.text_encoder_dir),
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
        model.eval()
        model.requires_grad_(False)
        return model

    def _load_conditioning_bundle_bf16(self) -> AceStepV15ConditioningBundle:
        cfg = AceStepV15Config.from_checkpoint_dir(self.dit_checkpoint_dir)
        with init_empty_weights():
            bundle = AceStepV15ConditioningBundle(cfg)
        stream_safetensors_to_module_bf16(
            bundle,
            checkpoint_dir=self.dit_checkpoint_dir,
            device=self.device,
            dtype=self.dtype,
            key_filter=lambda k: k.startswith(V15_CONDITIONING_KEY_PREFIXES),
            strict_keys=False,
            tag="stage1c_v15_conditioning_bundle_bf16",
        )
        bundle.eval()
        bundle.requires_grad_(False)
        return bundle

    def _load_silence_latent(self, target_frames: int) -> torch.Tensor:
        """Load ACE-Step 1.5 `silence_latent.pt` normalized to `[1, target_frames, 64]`.

        Note: On disk, `acestep-v15-sft/silence_latent.pt` is stored in `[1, 64, 15000]`
        (`[Batch, Channels=64, Frames]`) layout and MUST be transposed `(1, 2)` to
        `[1, Frames, 64]` (matching `references/ACE-Step-1.5/acestep/training_v2/model_loader.py`).
        """
        latent_dim = 64
        sil_path = self.dit_checkpoint_dir / "silence_latent.pt"
        if sil_path.exists():
            sil = torch.load(str(sil_path), map_location="cpu", weights_only=True)
            if sil.ndim == 2:
                sil = sil.unsqueeze(0)
            if sil.ndim != 3:
                raise ValueError(f"Expected 3D silence_latent tensor, got shape {tuple(sil.shape)}")
            # Convert [B, 64, T] -> [B, T, 64] (exact upstream convention)
            if sil.shape[1] == latent_dim and sil.shape[2] != latent_dim:
                sil = sil.transpose(1, 2).contiguous()
            if sil.shape[-1] != latent_dim:
                raise ValueError(
                    f"silence_latent channel width mismatch: expected last dim {latent_dim}, "
                    f"got {tuple(sil.shape)}"
                )
            sil = sil[:1]
            if sil.shape[1] < target_frames:
                reps = (target_frames // sil.shape[1]) + 1
                sil = sil.repeat(1, reps, 1)
            out = sil[:, :target_frames, :].contiguous().to(device=self.device, dtype=self.dtype)
            del sil
            assert out.shape == (1, target_frames, latent_dim), (
                f"Expected silence_latent shape (1, {target_frames}, {latent_dim}), got {tuple(out.shape)}"
            )
            return out
        return torch.zeros((1, target_frames, latent_dim), device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def build_conditioning_plan(
        self,
        cache_key: str,
        prompt_tags: str,
        lyrics: str,
        duration_seconds: float,
        seed: int,
        use_lm_planner: bool = True,
        bpm: Optional[int] = None,
        key_scale: Optional[str] = None,
        time_signature: Optional[str] = None,
        vocal_language: Optional[str] = None,
        repaint_enable: bool = False,
        src_latents_25hz: Optional[torch.Tensor] = None,
        repaint_start_sec: float = 0.0,
        repaint_end_sec: float = 10.0,
        ref_latents_25hz: Optional[torch.Tensor] = None,
        instrumental: bool = False,
        auto_structure: bool = True,
        auto_structure_mode: str = "instruct",
        auto_hiragana: bool = True,
        lm_best_of_n: int = 1,
        lm_temperature: float = 0.85,
        lm_top_p: float = 0.90,
        lm_cfg_scale: float = 2.0,
        lm_repetition_penalty: float = 1.12,
        loop_detector: Optional[Any] = None,
        negative_prompt: str = "",
        precomputed_lm_plan: Optional[Tuple[LMPlanOutput, Dict[str, Any]]] = None,
    ) -> ConditioningPlanCache:
        """Execute full Stage-1 conditioning (LM -> Qwen3-Emb -> V15 CondBundle) & purge all encoders."""
        is_remix = (ref_latents_25hz is not None) and (not repaint_enable)
        is_instrumental = bool(instrumental)

        clean_prompt_tags = sanitize_prompt_text(prompt_tags)
        effective_prompt = enrich_instrumental_caption(clean_prompt_tags) if is_instrumental else clean_prompt_tags
        eff_struct_mode = (auto_structure_mode or "instruct").strip().lower()
        lm_self_plan_structure = False
        if is_instrumental:
            if bool(auto_structure) and eff_struct_mode != "off":
                from src.preprocess.instrumental_structure import (
                    _extract_user_section_tags,
                    build_instrumental_structure,
                )

                user_manual_tags = _extract_user_section_tags(lyrics)
                if user_manual_tags:
                    struct_plan = build_instrumental_structure(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        user_lyrics=lyrics,
                    )
                    effective_lyrics = struct_plan.formatted_lyrics
                    logger.info(
                        "Instrumental Structure [user_tags | %.1fs | %d sections]: %s",
                        float(duration_seconds),
                        len(struct_plan.sections),
                        " -> ".join(struct_plan.sections),
                    )
                elif eff_struct_mode == "instruct":
                    from src.models.structure_planner import (
                        QwenInstructStructurePlanner,
                        resolve_instruct_planner_dir,
                    )

                    planner_dir = resolve_instruct_planner_dir(self.dit_checkpoint_dir.parent)
                    stage0_planner = QwenInstructStructurePlanner(
                        checkpoint_dir=planner_dir,
                        device=self.device,
                        dtype=self.dtype,
                    )
                    dyn_res = stage0_planner.plan_ephemeral(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        seed=seed,
                        bpm=bpm,
                        user_lyrics=lyrics,
                    )
                    effective_lyrics = dyn_res.plan.formatted_lyrics
                    del stage0_planner, dyn_res
                elif eff_struct_mode == "lm_two_step":
                    # Pre-build CPU template as fallback; Stage 1a 5Hz-LM will overwrite via Phase 0 self-planning
                    fallback_plan = build_instrumental_structure(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        user_lyrics="",
                    )
                    effective_lyrics = fallback_plan.formatted_lyrics
                    lm_self_plan_structure = True
                else:
                    struct_plan = build_instrumental_structure(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        user_lyrics=lyrics,
                    )
                    effective_lyrics = struct_plan.formatted_lyrics
                    logger.info(
                        "Instrumental Auto-Structure [%s | %s | %.1fs | %d sections]: %s",
                        struct_plan.archetype,
                        struct_plan.source,
                        float(duration_seconds),
                        len(struct_plan.sections),
                        " -> ".join(struct_plan.sections),
                    )
            else:
                effective_lyrics = CANONICAL_INSTRUMENTAL_LYRICS
        else:
            effective_lyrics = lyrics
        effective_vocal_lang = CANONICAL_INSTRUMENTAL_LANGUAGE if is_instrumental else vocal_language

        # Optional CPU-only Japanese Auto-Hiragana pre-processor (0 MB VRAM, active when lang == "ja")
        if bool(auto_hiragana) and not is_instrumental:
            resolved_lang = (
                effective_vocal_lang
                if (effective_vocal_lang and effective_vocal_lang in VALID_LANGUAGES)
                else detect_lyric_language(effective_lyrics)
            )
            if resolved_lang == "ja":
                effective_lyrics = to_hiragana_lyrics(effective_lyrics)
                effective_vocal_lang = "ja"

        # --- Step 1a: Optional Deterministic Qwen3 5Hz LM Planner -> Immediate Purge ---
        # Skipped in Repaint and Audio-to-Audio Remix/Cover mode (reference audio drives structure).
        lm_plan = LMPlanOutput(planned_caption=effective_prompt)
        if (
            use_lm_planner
            and (
                (self.lm_backend == "llama_cpp" and self.lm_gguf_path is not None)
                or (self.lm_checkpoint_dir is not None and self.lm_checkpoint_dir.exists())
            )
            and not repaint_enable
            and not is_remix
        ):
            if int(lm_best_of_n) > 1 and self.lm_backend != "llama_cpp":
                from src.models.lm_planner import ShardedLMPlanner

                sharded_planner = ShardedLMPlanner(
                    checkpoints_root=self.lm_checkpoint_dir.parent,
                    lm_variant=self.lm_checkpoint_dir.name,
                    precision=self.lm_render_mode,
                    device=self.device,
                    dtype=self.dtype,
                    use_static_cache=self.lm_static_cache,
                )
                lm_res = sharded_planner.plan(
                    caption=effective_prompt,
                    lyrics=effective_lyrics,
                    duration_seconds=duration_seconds,
                    seed=seed,
                    bpm=bpm,
                    key_scale=key_scale,
                    time_signature=time_signature,
                    lm_temperature=float(lm_temperature),
                    lm_top_p=float(lm_top_p),
                    lm_cfg_scale=float(lm_cfg_scale),
                    lm_repetition_penalty=float(lm_repetition_penalty),
                    best_of_n=int(lm_best_of_n),
                    instrumental=is_instrumental,
                    loop_detector=loop_detector,
                )
                lm_plan = lm_res.plan
                del sharded_planner, lm_res
            else:
                planner = FiveHzLMPlanner(
                    self.lm_checkpoint_dir or Path("."),
                    device=self.device,
                    dtype=self.dtype,
                    render_mode=self.lm_render_mode,
                    use_static_cache=self.lm_static_cache,
                    lm_backend=self.lm_backend,
                    lm_gguf_path=self.lm_gguf_path,
                )
                lm_plan = planner.plan_ephemeral(
                    caption=effective_prompt,
                    lyrics=effective_lyrics,
                    duration_seconds=duration_seconds,
                    seed=seed,
                    bpm=bpm,
                    key_scale=key_scale,
                    time_signature=time_signature,
                    temperature=float(lm_temperature),
                    top_p=float(lm_top_p),
                    cfg_scale=float(lm_cfg_scale),
                    repetition_penalty=float(lm_repetition_penalty),
                    loop_detector=loop_detector,
                    self_plan_structure=lm_self_plan_structure,
                )
                del planner
            if lm_self_plan_structure and lm_plan.planned_lyrics:
                effective_lyrics = lm_plan.planned_lyrics
            if is_instrumental:
                lm_plan.planned_caption = enrich_instrumental_caption(lm_plan.planned_caption or effective_prompt)
                lm_plan.planned_metadata["language"] = CANONICAL_INSTRUMENTAL_LANGUAGE

        final_caption = sanitize_prompt_text(
            enrich_instrumental_caption(lm_plan.planned_caption or effective_prompt)
            if is_instrumental
            else (lm_plan.planned_caption or effective_prompt)
        )

        # --- Step 1b: Pure CPU Dual Tokenization (Caption+Metas + Structured Lyrics) ---
        meta_block = format_metadata_block(
            bpm=lm_plan.planned_metadata.get("bpm", bpm),
            time_signature=lm_plan.planned_metadata.get("timesignature", time_signature),
            key_scale=lm_plan.planned_metadata.get("keyscale", key_scale),
            duration_seconds=duration_seconds,
        )
        if repaint_enable:
            instruction = REPAINT_DIT_INSTRUCTION
        elif len(lm_plan.audio_code_ids) > 0:
            # Matches upstream `_resolve_generate_music_task`: 5Hz code hints use LM instruction
            instruction = DEFAULT_LM_INSTRUCTION
        else:
            # Standard Text-to-Music and SDEdit Remix / Cover Mode: free synthesis from Style Prompt + Lyrics
            instruction = DEFAULT_DIT_INSTRUCTION
        tok_out = self.dual_tokenizer.tokenize_dual(
            caption=final_caption,
            lyrics=effective_lyrics,
            meta_block=meta_block,
            instruction=instruction,
            vocal_language=effective_vocal_lang,
        )
        neg_tok_out: Optional[Dict[str, Any]] = None
        merged_neg_caption = (negative_prompt or "").strip()
        if is_instrumental:
            if merged_neg_caption:
                existing_low = INSTRUMENTAL_NEGATIVE_CAPTION.lower()
                extra_terms = [
                    t.strip() for t in merged_neg_caption.split(",")
                    if t.strip() and t.strip().lower() not in existing_low
                ]
                merged_neg_caption = (
                    f"{INSTRUMENTAL_NEGATIVE_CAPTION}, {', '.join(extra_terms)}"
                    if extra_terms
                    else INSTRUMENTAL_NEGATIVE_CAPTION
                )
            else:
                merged_neg_caption = INSTRUMENTAL_NEGATIVE_CAPTION
        if is_instrumental or merged_neg_caption:
            neg_tok_out = self.dual_tokenizer.tokenize_dual(
                caption=merged_neg_caption,
                lyrics=INSTRUMENTAL_NEGATIVE_LYRICS if is_instrumental else "",
                meta_block=meta_block,
                instruction=instruction,
                vocal_language="en",
            )

        # --- Step 1c: Ephemeral Qwen3-Embedding-0.6B (GPU bf16) -> Immediate Purge ---
        neg_text_hidden: Optional[torch.Tensor] = None
        neg_text_mask: Optional[torch.Tensor] = None
        neg_lyric_hidden: Optional[torch.Tensor] = None
        neg_lyric_mask: Optional[torch.Tensor] = None
        text_encoder = self._load_text_encoder_bf16()
        try:
            with bf16_autocast_context(self.device, self.dtype):
                text_ids = tok_out["text_input_ids"].to(device=self.device)
                text_mask = tok_out["text_attention_mask"].to(device=self.device, dtype=torch.bool)
                lyric_ids = tok_out["lyric_input_ids"].to(device=self.device)
                lyric_mask = tok_out["lyric_attention_mask"].to(device=self.device, dtype=torch.bool)

                text_hidden = text_encoder(input_ids=text_ids, attention_mask=text_mask).last_hidden_state.to(
                    device=self.device, dtype=self.dtype
                )
                embed_layer = (
                    text_encoder.embed_tokens
                    if hasattr(text_encoder, "embed_tokens")
                    else text_encoder.get_input_embeddings()
                )
                lyric_hidden = embed_layer(lyric_ids).to(device=self.device, dtype=self.dtype)
                del text_ids, lyric_ids

                if neg_tok_out is not None:
                    neg_text_ids = neg_tok_out["text_input_ids"].to(device=self.device)
                    neg_text_mask = neg_tok_out["text_attention_mask"].to(device=self.device, dtype=torch.bool)
                    neg_lyric_ids = neg_tok_out["lyric_input_ids"].to(device=self.device)
                    neg_lyric_mask = neg_tok_out["lyric_attention_mask"].to(device=self.device, dtype=torch.bool)
                    neg_text_hidden = text_encoder(
                        input_ids=neg_text_ids, attention_mask=neg_text_mask
                    ).last_hidden_state.to(device=self.device, dtype=self.dtype)
                    neg_lyric_hidden = embed_layer(neg_lyric_ids).to(device=self.device, dtype=self.dtype)
                    del neg_text_ids, neg_lyric_ids
        finally:
            purge_memory("stage1b_qwen3_embedding", text_encoder, device=self.device)
            del text_encoder

        # --- Step 1d: Ephemeral ACE-Step 1.5 Conditioning Bundle + 5Hz->25Hz Detokenizer -> Purge ---
        if repaint_enable and src_latents_25hz is not None:
            target_frames_25hz = int(src_latents_25hz.shape[1])
        elif is_remix and ref_latents_25hz is not None:
            target_frames_25hz = int(ref_latents_25hz.shape[1])
        else:
            target_frames_25hz = max(25, int(round(duration_seconds * 25.0)))

        silence_latent = self._load_silence_latent(max(target_frames_25hz, 750))
        sil_refer_packed = silence_latent[:, :750, :].contiguous().to(device=self.device, dtype=self.dtype)
        if is_remix and ref_latents_25hz is not None:
            # Style Cover / Remix: feed a 30s (750-frame) reference latent slice into `refer_packed`
            # (`AceStepTimbreEncoder` -> `encoder_hidden_states`) so full-step Style Cover preserves
            # the reference song's melody and chord structure without 25 Hz SDEdit envelope collisions.
            ref_t = int(ref_latents_25hz.shape[1])
            if ref_t >= 750:
                ref_start = max(0, (ref_t - 750) // 2)
                refer_packed = (
                    ref_latents_25hz[:, ref_start : ref_start + 750, :]
                    .contiguous()
                    .to(device=self.device, dtype=self.dtype)
                )
            else:
                pad_len = 750 - ref_t
                refer_packed = torch.cat(
                    [
                        ref_latents_25hz.to(device=self.device, dtype=self.dtype),
                        sil_refer_packed[:, :pad_len, :],
                    ],
                    dim=1,
                ).contiguous()
        else:
            refer_packed = sil_refer_packed
        assert refer_packed.shape == (1, 750, 64), (
            f"Expected refer_audio_packed shape (1, 750, 64), got {tuple(refer_packed.shape)}"
        )
        refer_order = torch.zeros((1,), dtype=torch.long, device=self.device)

        cond_bundle = self._load_conditioning_bundle_bf16()
        uncond_enc_hidden: Optional[torch.Tensor] = None
        uncond_enc_mask: Optional[torch.Tensor] = None
        try:
            with bf16_autocast_context(self.device, self.dtype):
                enc_hidden, enc_mask = cond_bundle.encoder(
                    text_hidden_states=text_hidden,
                    text_attention_mask=text_mask,
                    lyric_hidden_states=lyric_hidden,
                    lyric_attention_mask=lyric_mask,
                    refer_audio_packed=refer_packed,
                    refer_audio_order_mask=refer_order,
                )
                enc_hidden = enc_hidden.to(device=self.device, dtype=self.dtype)
                enc_mask = enc_mask.to(device=self.device, dtype=torch.bool)
                null_cond_emb = cond_bundle.null_condition_emb.detach().clone().to(device=self.device, dtype=self.dtype)

                if (
                    is_instrumental
                    and neg_text_hidden is not None
                    and neg_text_mask is not None
                    and neg_lyric_hidden is not None
                    and neg_lyric_mask is not None
                ):
                    uncond_enc_hidden, uncond_enc_mask = cond_bundle.encoder(
                        text_hidden_states=neg_text_hidden,
                        text_attention_mask=neg_text_mask,
                        lyric_hidden_states=neg_lyric_hidden,
                        lyric_attention_mask=neg_lyric_mask,
                        refer_audio_packed=sil_refer_packed,
                        refer_audio_order_mask=refer_order,
                    )
                    uncond_enc_hidden = uncond_enc_hidden.detach().to(device=self.device, dtype=self.dtype)
                    uncond_enc_mask = uncond_enc_mask.detach().to(device=self.device, dtype=torch.bool)

                # Build 25Hz source/hint latents + chunk mask ([1, T_25hz, 128]) strictly in bf16
                if repaint_enable and src_latents_25hz is not None:
                    base_src = src_latents_25hz.to(device=self.device, dtype=self.dtype)
                    chunk_mask = torch.zeros((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                    s_f = max(0, min(target_frames_25hz, int(round(repaint_start_sec * 25.0))))
                    e_f = max(s_f + 1, min(target_frames_25hz, int(round(repaint_end_sec * 25.0))))
                    chunk_mask[:, s_f:e_f, :] = 1.0
                    sil_slice = silence_latent[:, :target_frames_25hz, :]
                    masked_src = torch.where(chunk_mask > 0.5, sil_slice, base_src)
                    context_latents = torch.cat([masked_src, chunk_mask], dim=-1).detach().to(self.dtype)
                elif is_remix and ref_latents_25hz is not None:
                    # Remix / Cover Mode (SDEdit): populate context_latents identically to unmasked
                    # Text-to-Music mode (`channels 0:64` = learned `silence_latent`, `channels 64:128`
                    # = 1.0 generate mask per upstream `conditioning_masks.py`, where 1.0 = generate and
                    # 0.0 = preserve source verbatim). Raw zeros caused OOD static buzz!
                    sil_slice = silence_latent[:, :target_frames_25hz, :]
                    chunk_mask = torch.ones((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                    context_latents = torch.cat([sil_slice, chunk_mask], dim=-1).detach().to(self.dtype)
                elif len(lm_plan.audio_code_ids) > 0:
                    hints_25hz = cond_bundle.detokenize_5hz_codes(
                        lm_plan.audio_code_ids, device=self.device, dtype=self.dtype
                    ).to(device=self.device, dtype=self.dtype)
                    if hints_25hz.shape[1] < target_frames_25hz:
                        pad_len = target_frames_25hz - hints_25hz.shape[1]
                        hints_25hz = torch.cat([hints_25hz, silence_latent[:, :pad_len, :]], dim=1)
                    else:
                        hints_25hz = hints_25hz[:, :target_frames_25hz, :]
                    chunk_mask = torch.ones((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                    context_latents = torch.cat([hints_25hz, chunk_mask], dim=-1).detach().to(self.dtype)
                else:
                    sil_slice = silence_latent[:, :target_frames_25hz, :]
                    chunk_mask = torch.ones((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                    context_latents = torch.cat([sil_slice, chunk_mask], dim=-1).detach().to(self.dtype)

            assert context_latents.shape == (1, target_frames_25hz, 128), (
                f"Expected context_latents shape (1, {target_frames_25hz}, 128), got {tuple(context_latents.shape)}"
            )
            assert enc_hidden.dtype == self.dtype and context_latents.dtype == self.dtype and null_cond_emb.dtype == self.dtype, (
                f"Conditioning dtype mismatch: enc={enc_hidden.dtype}, ctx={context_latents.dtype}, "
                f"null={null_cond_emb.dtype} (expected {self.dtype})"
            )
            logger.info(
                "Stage 1 Shapes & Dtypes (remix=%s, instrumental=%s) | text_hidden=%s (%s) | lyric_hidden=%s (%s) | "
                "refer_packed=%s (%s) | encoder_hidden_states=%s (%s) | uncond_neg=%s | context_latents=%s (%s)",
                is_remix,
                is_instrumental,
                tuple(text_hidden.shape),
                text_hidden.dtype,
                tuple(lyric_hidden.shape),
                lyric_hidden.dtype,
                tuple(refer_packed.shape),
                refer_packed.dtype,
                tuple(enc_hidden.shape),
                enc_hidden.dtype,
                tuple(uncond_enc_hidden.shape) if uncond_enc_hidden is not None else None,
                tuple(context_latents.shape),
                context_latents.dtype,
            )

            from src.adaptive_controller import sanitize_clap_positive_prompt

            clap_pos_clean, merged_neg_final = sanitize_clap_positive_prompt(
                final_caption,
                negative_prompt=merged_neg_caption,
                force_vocal_suppression=is_instrumental,
            )
            cache = ConditioningPlanCache(
                cache_key=cache_key,
                encoder_hidden_states=enc_hidden.detach().to(device="cpu", dtype=self.dtype),
                encoder_attention_mask=enc_mask.detach().to(device="cpu", dtype=torch.bool),
                null_condition_emb=null_cond_emb.detach().to(device="cpu", dtype=self.dtype),
                context_latents=context_latents.detach().to(device="cpu", dtype=self.dtype),
                latent_frames_25hz=target_frames_25hz,
                lm_audio_code_count=len(lm_plan.audio_code_ids),
                planned_metadata=lm_plan.planned_metadata,
                caption_token_count=int(text_mask.shape[-1]),
                lyric_token_count=int(lyric_mask.shape[-1]),
                is_remix_mode=is_remix,
                is_instrumental=is_instrumental,
                effective_caption=final_caption,
                clap_sanitized_prompt=clap_pos_clean,
                negative_prompt=merged_neg_final,
                audio_code_ids=list(lm_plan.audio_code_ids),
                uncond_encoder_hidden_states=(
                    uncond_enc_hidden.detach().to(device="cpu", dtype=self.dtype)
                    if uncond_enc_hidden is not None
                    else None
                ),
                uncond_encoder_attention_mask=(
                    uncond_enc_mask.detach().to(device="cpu", dtype=torch.bool)
                    if uncond_enc_mask is not None
                    else None
                ),
                loop_telemetry=loop_detector.get_telemetry() if loop_detector is not None else {},
            )
            del (
                enc_hidden,
                enc_mask,
                null_cond_emb,
                context_latents,
                uncond_enc_hidden,
                uncond_enc_mask,
                text_hidden,
                text_mask,
                lyric_hidden,
                lyric_mask,
                neg_text_hidden,
                neg_text_mask,
                neg_lyric_hidden,
                neg_lyric_mask,
                refer_packed,
                sil_refer_packed,
                refer_order,
                silence_latent,
            )
        finally:
            purge_memory("stage1c_v15_conditioning_bundle", cond_bundle, device=self.device)
            del cond_bundle

        return cache

    @torch.inference_mode()
    def build_conditioning_plan_with_loaded_group(
        self,
        cache_key: str,
        prompt_tags: str,
        lyrics: str,
        duration_seconds: float,
        seed: int,
        lm: Optional[Any],
        lm_tokenizer: Optional[Any],
        text_encoder: torch.nn.Module,
        cond_bundle: AceStepV15ConditioningBundle,
        use_lm_planner: bool = True,
        bpm: Optional[int] = None,
        key_scale: Optional[str] = None,
        time_signature: Optional[str] = None,
        vocal_language: Optional[str] = None,
        repaint_enable: bool = False,
        src_latents_25hz: Optional[torch.Tensor] = None,
        repaint_start_sec: float = 0.0,
        repaint_end_sec: float = 10.0,
        ref_latents_25hz: Optional[torch.Tensor] = None,
        instrumental: bool = False,
        auto_structure: bool = True,
        auto_structure_mode: str = "instruct",
        auto_hiragana: bool = True,
        lm_best_of_n: int = 1,
        lm_temperature: float = 0.85,
        lm_top_p: float = 0.90,
        lm_cfg_scale: float = 2.0,
        lm_repetition_penalty: float = 1.12,
        loop_detector: Optional[Any] = None,
        negative_prompt: str = "",
        precomputed_lm_plan: Optional[Tuple[LMPlanOutput, Dict[str, Any]]] = None,
    ) -> ConditioningPlanCache:
        """Wavefront Stage-1 forward pass reusing pre-loaded `(lm, text_encoder, cond_bundle)` in VRAM."""
        from src.adaptive_controller import sanitize_clap_positive_prompt
        from src.models.lm_planner import ShardedLMPlanner

        is_remix = (ref_latents_25hz is not None) and (not repaint_enable)
        is_instrumental = bool(instrumental)

        clean_prompt_tags = sanitize_prompt_text(prompt_tags)
        effective_prompt = enrich_instrumental_caption(clean_prompt_tags) if is_instrumental else clean_prompt_tags
        eff_struct_mode = (auto_structure_mode or "instruct").strip().lower()
        lm_self_plan_structure = False
        if is_instrumental:
            if bool(auto_structure) and eff_struct_mode != "off":
                from src.preprocess.instrumental_structure import (
                    _extract_user_section_tags,
                    build_instrumental_structure,
                )

                user_manual_tags = _extract_user_section_tags(lyrics)
                if user_manual_tags:
                    struct_plan = build_instrumental_structure(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        user_lyrics=lyrics,
                    )
                    effective_lyrics = struct_plan.formatted_lyrics
                    logger.info(
                        "Instrumental Structure [user_tags | %.1fs | %d sections]: %s",
                        float(duration_seconds),
                        len(struct_plan.sections),
                        " -> ".join(struct_plan.sections),
                    )
                elif eff_struct_mode == "instruct":
                    from src.models.structure_planner import (
                        QwenInstructStructurePlanner,
                        resolve_instruct_planner_dir,
                    )

                    planner_dir = resolve_instruct_planner_dir(self.dit_checkpoint_dir.parent)
                    stage0_planner = QwenInstructStructurePlanner(
                        checkpoint_dir=planner_dir,
                        device=self.device,
                        dtype=self.dtype,
                    )
                    dyn_res = stage0_planner.plan_ephemeral(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        seed=seed,
                        bpm=bpm,
                        user_lyrics=lyrics,
                    )
                    effective_lyrics = dyn_res.plan.formatted_lyrics
                    del stage0_planner, dyn_res
                elif eff_struct_mode == "lm_two_step":
                    # Pre-build CPU template as fallback; Stage 1a 5Hz-LM will overwrite via Phase 0 self-planning
                    fallback_plan = build_instrumental_structure(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        user_lyrics="",
                    )
                    effective_lyrics = fallback_plan.formatted_lyrics
                    lm_self_plan_structure = True
                else:
                    struct_plan = build_instrumental_structure(
                        prompt_tags=clean_prompt_tags,
                        duration_seconds=duration_seconds,
                        user_lyrics=lyrics,
                    )
                    effective_lyrics = struct_plan.formatted_lyrics
                    logger.info(
                        "Instrumental Auto-Structure [%s | %s | %.1fs | %d sections]: %s",
                        struct_plan.archetype,
                        struct_plan.source,
                        float(duration_seconds),
                        len(struct_plan.sections),
                        " -> ".join(struct_plan.sections),
                    )
            else:
                effective_lyrics = CANONICAL_INSTRUMENTAL_LYRICS
        else:
            effective_lyrics = lyrics
        effective_vocal_lang = CANONICAL_INSTRUMENTAL_LANGUAGE if is_instrumental else vocal_language

        if bool(auto_hiragana) and not is_instrumental:
            resolved_lang = (
                effective_vocal_lang
                if (effective_vocal_lang and effective_vocal_lang in VALID_LANGUAGES)
                else detect_lyric_language(effective_lyrics)
            )
            if resolved_lang == "ja":
                effective_lyrics = to_hiragana_lyrics(effective_lyrics)
                effective_vocal_lang = "ja"

        lm_plan = LMPlanOutput(planned_caption=effective_prompt)
        selected_loop_tel: Dict[str, Any] = {}
        if precomputed_lm_plan is not None:
            lm_plan, selected_loop_tel = precomputed_lm_plan[0], dict(precomputed_lm_plan[1])
            if is_instrumental:
                lm_plan.planned_caption = enrich_instrumental_caption(lm_plan.planned_caption or effective_prompt)
                lm_plan.planned_metadata["language"] = CANONICAL_INSTRUMENTAL_LANGUAGE
        elif use_lm_planner and lm is not None and lm_tokenizer is not None and not repaint_enable and not is_remix:
            sharded_helper = ShardedLMPlanner(
                checkpoints_root=(self.lm_checkpoint_dir.parent if self.lm_checkpoint_dir else Path(".")),
                lm_variant=(self.lm_checkpoint_dir.name if self.lm_checkpoint_dir else "1.7b"),
                precision=self.lm_render_mode,
                device=self.device,
                dtype=self.dtype,
                use_static_cache=self.lm_static_cache,
            )
            lm_res = sharded_helper.plan_with_loaded_lm(
                lm=lm,
                tokenizer=lm_tokenizer,
                caption=effective_prompt,
                lyrics=effective_lyrics,
                duration_seconds=duration_seconds,
                seed=seed,
                bpm=bpm,
                key_scale=key_scale,
                time_signature=time_signature,
                lm_temperature=float(lm_temperature),
                lm_top_p=float(lm_top_p),
                lm_cfg_scale=float(lm_cfg_scale),
                lm_repetition_penalty=float(lm_repetition_penalty),
                best_of_n=max(1, int(lm_best_of_n)),
                instrumental=is_instrumental,
                loop_detector=loop_detector,
            )
            lm_plan = lm_res.plan
            selected_loop_tel = dict(lm_res.selected_loop_telemetry)
            del sharded_helper, lm_res
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            if is_instrumental:
                lm_plan.planned_caption = enrich_instrumental_caption(lm_plan.planned_caption or effective_prompt)
                lm_plan.planned_metadata["language"] = CANONICAL_INSTRUMENTAL_LANGUAGE

        final_caption = sanitize_prompt_text(
            enrich_instrumental_caption(lm_plan.planned_caption or effective_prompt)
            if is_instrumental
            else (lm_plan.planned_caption or effective_prompt)
        )

        meta_block = format_metadata_block(
            bpm=lm_plan.planned_metadata.get("bpm", bpm),
            time_signature=lm_plan.planned_metadata.get("timesignature", time_signature),
            key_scale=lm_plan.planned_metadata.get("keyscale", key_scale),
            duration_seconds=duration_seconds,
        )
        if repaint_enable:
            instruction = REPAINT_DIT_INSTRUCTION
        elif len(lm_plan.audio_code_ids) > 0:
            instruction = DEFAULT_LM_INSTRUCTION
        else:
            instruction = DEFAULT_DIT_INSTRUCTION

        tok_out = self.dual_tokenizer.tokenize_dual(
            caption=final_caption,
            lyrics=effective_lyrics,
            meta_block=meta_block,
            instruction=instruction,
            vocal_language=effective_vocal_lang,
        )
        neg_tok_out: Optional[Dict[str, Any]] = None
        merged_neg_caption = (negative_prompt or "").strip()
        if is_instrumental:
            if merged_neg_caption:
                existing_low = INSTRUMENTAL_NEGATIVE_CAPTION.lower()
                extra_terms = [
                    t.strip() for t in merged_neg_caption.split(",")
                    if t.strip() and t.strip().lower() not in existing_low
                ]
                merged_neg_caption = (
                    f"{INSTRUMENTAL_NEGATIVE_CAPTION}, {', '.join(extra_terms)}"
                    if extra_terms
                    else INSTRUMENTAL_NEGATIVE_CAPTION
                )
            else:
                merged_neg_caption = INSTRUMENTAL_NEGATIVE_CAPTION
        if is_instrumental or merged_neg_caption:
            neg_tok_out = self.dual_tokenizer.tokenize_dual(
                caption=merged_neg_caption,
                lyrics=INSTRUMENTAL_NEGATIVE_LYRICS if is_instrumental else "",
                meta_block=meta_block,
                instruction=instruction,
                vocal_language="en",
            )

        neg_text_hidden: Optional[torch.Tensor] = None
        neg_text_mask: Optional[torch.Tensor] = None
        neg_lyric_hidden: Optional[torch.Tensor] = None
        neg_lyric_mask: Optional[torch.Tensor] = None
        with bf16_autocast_context(self.device, self.dtype):
            text_ids = tok_out["text_input_ids"].to(device=self.device)
            text_mask = tok_out["text_attention_mask"].to(device=self.device, dtype=torch.bool)
            lyric_ids = tok_out["lyric_input_ids"].to(device=self.device)
            lyric_mask = tok_out["lyric_attention_mask"].to(device=self.device, dtype=torch.bool)

            text_hidden = text_encoder(input_ids=text_ids, attention_mask=text_mask).last_hidden_state.to(
                device=self.device, dtype=self.dtype
            )
            embed_layer = (
                text_encoder.embed_tokens
                if hasattr(text_encoder, "embed_tokens")
                else text_encoder.get_input_embeddings()
            )
            lyric_hidden = embed_layer(lyric_ids).to(device=self.device, dtype=self.dtype)
            del text_ids, lyric_ids

            if neg_tok_out is not None:
                neg_text_ids = neg_tok_out["text_input_ids"].to(device=self.device)
                neg_text_mask = neg_tok_out["text_attention_mask"].to(device=self.device, dtype=torch.bool)
                neg_lyric_ids = neg_tok_out["lyric_input_ids"].to(device=self.device)
                neg_lyric_mask = neg_tok_out["lyric_attention_mask"].to(device=self.device, dtype=torch.bool)
                neg_text_hidden = text_encoder(
                    input_ids=neg_text_ids, attention_mask=neg_text_mask
                ).last_hidden_state.to(device=self.device, dtype=self.dtype)
                neg_lyric_hidden = embed_layer(neg_lyric_ids).to(device=self.device, dtype=self.dtype)
                del neg_text_ids, neg_lyric_ids

        if repaint_enable and src_latents_25hz is not None:
            target_frames_25hz = int(src_latents_25hz.shape[1])
        elif is_remix and ref_latents_25hz is not None:
            target_frames_25hz = int(ref_latents_25hz.shape[1])
        else:
            target_frames_25hz = max(25, int(round(duration_seconds * 25.0)))

        silence_latent = self._load_silence_latent(max(target_frames_25hz, 750))
        sil_refer_packed = silence_latent[:, :750, :].contiguous().to(device=self.device, dtype=self.dtype)
        if is_remix and ref_latents_25hz is not None:
            ref_t = int(ref_latents_25hz.shape[1])
            if ref_t >= 750:
                ref_start = max(0, (ref_t - 750) // 2)
                refer_packed = (
                    ref_latents_25hz[:, ref_start : ref_start + 750, :]
                    .contiguous()
                    .to(device=self.device, dtype=self.dtype)
                )
            else:
                pad_len = 750 - ref_t
                refer_packed = torch.cat(
                    [
                        ref_latents_25hz.to(device=self.device, dtype=self.dtype),
                        sil_refer_packed[:, :pad_len, :],
                    ],
                    dim=1,
                ).contiguous()
        else:
            refer_packed = sil_refer_packed
        refer_order = torch.zeros((1,), dtype=torch.long, device=self.device)

        uncond_enc_hidden: Optional[torch.Tensor] = None
        uncond_enc_mask: Optional[torch.Tensor] = None
        with bf16_autocast_context(self.device, self.dtype):
            enc_hidden, enc_mask = cond_bundle.encoder(
                text_hidden_states=text_hidden,
                text_attention_mask=text_mask,
                lyric_hidden_states=lyric_hidden,
                lyric_attention_mask=lyric_mask,
                refer_audio_packed=refer_packed,
                refer_audio_order_mask=refer_order,
            )
            enc_hidden = enc_hidden.detach().to(device=self.device, dtype=self.dtype)
            enc_mask = enc_mask.detach().to(device=self.device, dtype=torch.bool)
            null_cond_emb = cond_bundle.null_condition_emb.detach().to(device=self.device, dtype=self.dtype)

            if (
                neg_text_hidden is not None
                and neg_text_mask is not None
                and neg_lyric_hidden is not None
                and neg_lyric_mask is not None
            ):
                uncond_enc_hidden, uncond_enc_mask = cond_bundle.encoder(
                    text_hidden_states=neg_text_hidden,
                    text_attention_mask=neg_text_mask,
                    lyric_hidden_states=neg_lyric_hidden,
                    lyric_attention_mask=neg_lyric_mask,
                    refer_audio_packed=sil_refer_packed,
                    refer_audio_order_mask=refer_order,
                )
                uncond_enc_hidden = uncond_enc_hidden.detach().to(device=self.device, dtype=self.dtype)
                uncond_enc_mask = uncond_enc_mask.detach().to(device=self.device, dtype=torch.bool)

            if repaint_enable and src_latents_25hz is not None:
                base_src = src_latents_25hz.to(device=self.device, dtype=self.dtype)
                chunk_mask = torch.zeros((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                s_f = max(0, min(target_frames_25hz, int(round(repaint_start_sec * 25.0))))
                e_f = max(s_f + 1, min(target_frames_25hz, int(round(repaint_end_sec * 25.0))))
                chunk_mask[:, s_f:e_f, :] = 1.0
                sil_slice = silence_latent[:, :target_frames_25hz, :]
                masked_src = torch.where(chunk_mask > 0.5, sil_slice, base_src)
                context_latents = torch.cat([masked_src, chunk_mask], dim=-1).detach().to(self.dtype)
            elif is_remix and ref_latents_25hz is not None:
                sil_slice = silence_latent[:, :target_frames_25hz, :]
                chunk_mask = torch.ones((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                context_latents = torch.cat([sil_slice, chunk_mask], dim=-1).detach().to(self.dtype)
            elif len(lm_plan.audio_code_ids) > 0:
                hints_25hz = cond_bundle.detokenize_5hz_codes(
                    lm_plan.audio_code_ids, device=self.device, dtype=self.dtype
                ).to(device=self.device, dtype=self.dtype)
                if hints_25hz.shape[1] < target_frames_25hz:
                    pad_len = target_frames_25hz - hints_25hz.shape[1]
                    hints_25hz = torch.cat([hints_25hz, silence_latent[:, :pad_len, :]], dim=1)
                else:
                    hints_25hz = hints_25hz[:, :target_frames_25hz, :]
                chunk_mask = torch.ones((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                context_latents = torch.cat([hints_25hz, chunk_mask], dim=-1).detach().to(self.dtype)
            else:
                sil_slice = silence_latent[:, :target_frames_25hz, :]
                chunk_mask = torch.ones((1, target_frames_25hz, 64), device=self.device, dtype=self.dtype)
                context_latents = torch.cat([sil_slice, chunk_mask], dim=-1).detach().to(self.dtype)

        clap_pos_clean, merged_neg_final = sanitize_clap_positive_prompt(
            final_caption,
            negative_prompt=merged_neg_caption,
            force_vocal_suppression=is_instrumental,
        )
        if not selected_loop_tel and loop_detector is not None and hasattr(loop_detector, "get_telemetry"):
            selected_loop_tel = dict(loop_detector.get_telemetry())

        cache = ConditioningPlanCache(
            cache_key=cache_key,
            encoder_hidden_states=enc_hidden.detach().to(device="cpu", dtype=self.dtype),
            encoder_attention_mask=enc_mask.detach().to(device="cpu", dtype=torch.bool),
            null_condition_emb=null_cond_emb.detach().to(device="cpu", dtype=self.dtype),
            context_latents=context_latents.detach().to(device="cpu", dtype=self.dtype),
            latent_frames_25hz=target_frames_25hz,
            lm_audio_code_count=len(lm_plan.audio_code_ids),
            planned_metadata=lm_plan.planned_metadata,
            caption_token_count=int(text_mask.shape[-1]),
            lyric_token_count=int(lyric_mask.shape[-1]),
            is_remix_mode=is_remix,
            is_instrumental=is_instrumental,
            effective_caption=final_caption,
            clap_sanitized_prompt=clap_pos_clean,
            negative_prompt=merged_neg_final,
            audio_code_ids=list(lm_plan.audio_code_ids),
            uncond_encoder_hidden_states=(
                uncond_enc_hidden.detach().to(device="cpu", dtype=self.dtype)
                if uncond_enc_hidden is not None
                else None
            ),
            uncond_encoder_attention_mask=(
                uncond_enc_mask.detach().to(device="cpu", dtype=torch.bool)
                if uncond_enc_mask is not None
                else None
            ),
            loop_telemetry=selected_loop_tel,
        )
        del (
            enc_hidden,
            enc_mask,
            null_cond_emb,
            context_latents,
            uncond_enc_hidden,
            uncond_enc_mask,
            text_hidden,
            text_mask,
            lyric_hidden,
            lyric_mask,
            neg_text_hidden,
            neg_text_mask,
            neg_lyric_hidden,
            neg_lyric_mask,
            refer_packed,
            sil_refer_packed,
            refer_order,
            silence_latent,
        )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return cache
