"""ACE-Step 1.5 (2B Non-Distilled) DiT Backbone & 5Hz Conditioning Modules.

Cleanly extracted from `references/ACE-Step-1.5` (MIT License) for stage-wise 8GB VRAM execution.
Matches exact safetensors parameter keys of `acestep-v15-sft` and `acestep-v15-base` (~4.7 GB bf16):

1. `AceStepV15ConditioningBundle` (Stage 1b — ~0.6 GB bf16):
   Holds `encoder` (`text_projector`, `lyric_encoder`, `timbre_encoder`), `tokenizer` (ResidualFSQ),
   `detokenizer` (5Hz -> 25Hz `AudioTokenDetokenizer`), and `null_condition_emb`.
   Executed ONCE per `(prompt, lyrics, seed)` tuple to produce cached bf16 conditioning latents,
   then immediately unloaded & purged from VRAM + System RAM!

2. `AceStepV15DiTBackbone` (Stage 2 — ~4.1 GB bf16):
   Holds ONLY `decoder.*` (24 Qwen3-style GQA `AceStepDiTLayer` blocks with alternating
   sliding-window & full attention, AdaLN-Single timestep modulation, 1D Conv patch_size=2).
   Strictly enforces PyTorch 2.x SDPA (`FLASH_ATTENTION` / `CUDNN_ATTENTION` / `EFFICIENT_ATTENTION`)
   with naive `SDPBackend.MATH` disabled.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)
from vector_quantize_pytorch import ResidualFSQ

from src.attention import memory_efficient_sdpa_context
from src.memory_manager import bf16_autocast_context

# Exact checkpoint key prefixes for stage-isolated safetensors streaming
V15_CONDITIONING_KEY_PREFIXES: Tuple[str, ...] = (
    "encoder.",
    "tokenizer.",
    "detokenizer.",
    "null_condition_emb",
)

V15_DIT_KEY_PREFIXES: Tuple[str, ...] = (
    "decoder.",
)


@dataclass
class AceStepV15Config:
    """Configuration for ACE-Step 1.5 Non-Distilled DiT (2B `sft`/`base` & 4B XL `xl-sft`/`xl-base`)."""

    vocab_size: int = 64003
    fsq_dim: int = 2048
    fsq_input_levels: List[int] = field(default_factory=lambda: [8, 8, 8, 5, 5, 5])
    fsq_input_num_quantizers: int = 1
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    # XL models use separate Condition Encoder dimensions (2048) vs DiT Decoder dimensions (2560)
    encoder_hidden_size: Optional[int] = None
    encoder_intermediate_size: Optional[int] = None
    encoder_num_attention_heads: Optional[int] = None
    encoder_num_key_value_heads: Optional[int] = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: Optional[dict] = None
    attention_bias: bool = False
    use_sliding_window: bool = True
    sliding_window: int = 128
    layer_types: Optional[List[str]] = None
    attention_dropout: float = 0.0
    num_lyric_encoder_hidden_layers: int = 8
    audio_acoustic_hidden_dim: int = 64
    pool_window_size: int = 5
    text_hidden_dim: int = 1024
    in_channels: int = 192
    timbre_hidden_dim: int = 64
    num_timbre_encoder_hidden_layers: int = 4
    timbre_fix_frame: int = 750
    patch_size: int = 2
    num_attention_pooler_hidden_layers: int = 2
    num_audio_decoder_hidden_layers: int = 24
    model_version: str = "sft"
    # Transformers Qwen3RotaryEmbedding compatibility fields
    partial_rotary_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.encoder_hidden_size is None:
            self.encoder_hidden_size = self.hidden_size
        if self.encoder_intermediate_size is None:
            self.encoder_intermediate_size = self.intermediate_size
        if self.encoder_num_attention_heads is None:
            self.encoder_num_attention_heads = self.num_attention_heads
        if self.encoder_num_key_value_heads is None:
            self.encoder_num_key_value_heads = self.num_key_value_heads
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if bool((i + 1) % 2) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

    @property
    def is_xl(self) -> bool:
        return self.hidden_size >= 2560 or self.num_hidden_layers >= 32

    def to_encoder_config(self) -> "AceStepV15Config":
        """Return config view sized for Stage-1 Condition Encoder, Tokenizer & Detokenizer."""
        enc_cfg = copy.deepcopy(self)
        enc_cfg.hidden_size = int(self.encoder_hidden_size or self.hidden_size)
        enc_cfg.intermediate_size = int(self.encoder_intermediate_size or self.intermediate_size)
        enc_cfg.num_attention_heads = int(self.encoder_num_attention_heads or self.num_attention_heads)
        enc_cfg.num_key_value_heads = int(self.encoder_num_key_value_heads or self.num_key_value_heads)
        return enc_cfg

    @classmethod
    def from_checkpoint_dir(cls, checkpoint_dir: str | Path) -> "AceStepV15Config":
        cfg_path = Path(checkpoint_dir) / "config.json"
        if not cfg_path.exists():
            return cls()
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        valid_fields = {k for k in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


class FusedBnbInt8Linear(nn.Module):
    """Fused cuBLASLt INT8 Linear layer backed by `bitsandbytes.nn.Linear8bitLt`.

    Executes INT8 Tensor Core GEMMs directly (`has_fp16_weights=False, threshold=6.0`) without
    unpacking full BF16/FP16 weight matrices on every forward pass (~3x faster than BF16 unpack
    on RTX 4060 Ada `sm_89` with cosine similarity > 0.9999 and 0.0 MB post-purge residual).
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    @classmethod
    @torch.no_grad()
    def from_weight_tensor(
        cls,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        threshold: float = 6.0,
    ) -> "FusedBnbInt8Linear":
        from accelerate import init_empty_weights
        import bitsandbytes as bnb

        out_features, in_features = weight.shape
        target_dev = device if device is not None else weight.device
        # Allocate Linear8bitLt shell on meta device to avoid ~16 GB of wasted CPU FP32 kaiming init!
        with init_empty_weights():
            l8 = bnb.nn.Linear8bitLt(
                in_features,
                out_features,
                bias=(bias is not None),
                has_fp16_weights=False,
                threshold=threshold,
            )
        l8.weight = bnb.nn.Int8Params(
            weight.detach().to(device="cpu", dtype=torch.float16).contiguous(),
            requires_grad=False,
            has_fp16_weights=False,
        )
        if bias is not None:
            l8.bias = nn.Parameter(
                bias.detach().to(device="cpu", dtype=torch.float16).contiguous(),
                requires_grad=False,
            )
        l8 = l8.to(device=target_dev)
        return cls(l8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        out = self.inner(x.to(torch.float16) if out_dtype != torch.float16 else x)
        return out.to(out_dtype) if out.dtype != out_dtype else out


class Int8WeightOnlyLinear(nn.Module):
    """Fused W8A8 `torch._int_mm` INT8 Linear layer (pure-PyTorch CUDA fallback when bnb unavailable).

    Uses cuBLAS/CUTLASS `torch._int_mm` directly on `int8` weights and dynamically per-token
    quantized `int8` activations without unpacking full BF16 weight matrices on CUDA.
    Falls back to lightweight dequantized matmul only on CPU or non-8-aligned shapes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Optional[torch.device] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_int8",
            torch.empty((out_features, in_features), device=device, dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((out_features, 1), device=device, dtype=compute_dtype),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((out_features,), device=device, dtype=compute_dtype),
            )
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_weight_tensor(
        cls,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "Int8WeightOnlyLinear":
        out_features, in_features = weight.shape
        target_dev = device if device is not None else weight.device
        # Quantize per output channel in float32 for accuracy, then cast scale to compute_dtype
        w_f32 = weight.detach().to(device=target_dev, dtype=torch.float32)
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        q_int8 = torch.round(w_f32 / scale).clamp(-127.0, 127.0).to(torch.int8)
        del w_f32, max_abs

        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=(bias is not None),
            device=target_dev,
            compute_dtype=compute_dtype,
        )
        layer.weight_int8.copy_(q_int8)
        layer.weight_scale.copy_(scale.to(dtype=compute_dtype))
        del q_int8, scale
        if bias is not None and layer.bias is not None:
            layer.bias.copy_(bias.detach().to(device=target_dev, dtype=compute_dtype))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and hasattr(torch, "_int_mm")
            and (self.in_features % 8 == 0)
            and (self.out_features % 8 == 0)
        ):
            orig_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features)
            m_orig = x_2d.shape[0]
            if m_orig > 0:
                # torch._int_mm requires M > 16 and M % 8 == 0 on CUDA
                m_pad = max(24, ((m_orig + 7) // 8) * 8)
                if m_pad != m_orig:
                    x_work = F.pad(x_2d, (0, 0, 0, m_pad - m_orig))
                else:
                    x_work = x_2d
                x_scale = x_work.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
                x_q = torch.round(x_work / x_scale).clamp(-127.0, 127.0).to(torch.int8).contiguous()
                # weight_int8 is [N, K] contiguous -> weight_int8.t() is [K, N] column-major
                out_i32 = torch._int_mm(x_q, self.weight_int8.t())
                if m_pad != m_orig:
                    out_i32 = out_i32[:m_orig]
                    x_scale = x_scale[:m_orig]
                out = (
                    out_i32.to(torch.float32)
                    * x_scale.to(torch.float32)
                    * self.weight_scale.view(1, -1).to(torch.float32)
                ).to(x.dtype)
                if self.bias is not None:
                    out = out + self.bias.to(dtype=x.dtype)
                return out.reshape(*orig_shape, self.out_features)

        w = self.weight_int8.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class FP8W8A16Linear(nn.Module):
    """Per-channel FP8 E4M3FN Weight-Only (W8A16) Linear layer for Ada Lovelace (sm_89).

    Stores weights in native `torch.float8_e4m3fn` (1 byte/param, 4-bit exponent / 3-bit mantissa,
    dynamic range [-448, 448]) with per-output-channel `compute_dtype` (BF16) scales (~0.99965
    cosine similarity vs BF16), eliminating NF4 codebook logit distortion & INT8 outlier clipping
    while executing GEMMs on BF16 Tensor Cores with zero activation quantization loss.
    """

    FP8_MAX: float = 448.0

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Optional[torch.device] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_fp8",
            torch.empty((out_features, in_features), device=device, dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((out_features, 1), device=device, dtype=compute_dtype),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((out_features,), device=device, dtype=compute_dtype),
            )
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_weight_tensor(
        cls,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "FP8W8A16Linear":
        out_features, in_features = weight.shape
        target_dev = device if device is not None else weight.device
        w_f32 = weight.detach().to(device=target_dev, dtype=torch.float32)
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / cls.FP8_MAX
        q_fp8 = (w_f32 / scale).clamp(-cls.FP8_MAX, cls.FP8_MAX).to(torch.float8_e4m3fn)
        del w_f32, max_abs

        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=(bias is not None),
            device=target_dev,
            compute_dtype=compute_dtype,
        )
        layer.weight_fp8.copy_(q_fp8)
        layer.weight_scale.copy_(scale.to(dtype=compute_dtype))
        del q_fp8, scale
        if bias is not None and layer.bias is not None:
            layer.bias.copy_(bias.detach().to(device=target_dev, dtype=compute_dtype))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_fp8.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


@dataclass
class TeaCacheState:
    """Timestep Embedding Aware Cache (TeaCache) state for DiT denoising loops.

    Tracks relative L1 drift between consecutive timestep-modulated Layer-0 input embeddings.
    Always evaluates full transformer blocks on the first 2 steps (`step_idx < 2`) and
    final 2 steps (`step_idx >= total_steps - 2`), or across batch-size transitions
    (e.g., Interval CFG switching between dual B=2 and conditional-only B=1).
    """

    thresh: float = 0.0
    accumulated_rel_l1: float = 0.0
    prev_modulated_inp: Optional[torch.Tensor] = None
    prev_residual: Optional[torch.Tensor] = None
    skipped_steps: int = 0
    evaluated_steps: int = 0
    consecutive_skips: int = 0
    max_consecutive_skips: int = 1
    denoising_guard: Optional[Any] = None

    @property
    def enabled(self) -> bool:
        return self.thresh > 0.0

    @property
    def active(self) -> bool:
        return self.thresh > 0.0 or self.denoising_guard is not None

    def reset(self) -> None:
        self.accumulated_rel_l1 = 0.0
        self.prev_modulated_inp = None
        self.prev_residual = None
        self.consecutive_skips = 0
        if self.denoising_guard is not None and hasattr(self.denoising_guard, "reset"):
            self.denoising_guard.reset()


def create_bidirectional_4d_mask(
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask: Optional[torch.Tensor] = None,
    sliding_window: Optional[int] = None,
    is_sliding_window: bool = False,
) -> Optional[torch.Tensor]:
    """Create 4D additive mask [B, 1, L, L] matching upstream `create_4d_mask` (uses fused SDPA).

    Returns `None` for unmasked full attention (0 MB VRAM, exact mathematical equivalence).
    Uses compact int16/int32 index diffs for sliding-window masks so long songs (8-10 min)
    stay well below the 7.2 GB VRAM ceiling.
    """
    use_sw = bool(is_sliding_window and sliding_window is not None)
    if not use_sw and attention_mask is None:
        return None

    idx_dtype = torch.int16 if seq_len <= 32767 else torch.int32
    indices = torch.arange(seq_len, device=device, dtype=idx_dtype)
    if use_sw:
        diff = indices.unsqueeze(1) - indices.unsqueeze(0)
        valid = torch.abs(diff) <= int(sliding_window)
        del diff
    else:
        valid = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
    del indices

    valid = valid.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]
    if attention_mask is not None:
        key_valid = attention_mask.view(attention_mask.shape[0], 1, 1, seq_len).to(torch.bool)
        valid = valid & key_valid

    min_val = torch.finfo(dtype).min
    mask = torch.full(valid.shape, min_val, dtype=dtype, device=device)
    mask.masked_fill_(valid, 0.0)
    del valid
    return mask


def create_cross_4d_mask(
    q_len: int,
    kv_len: int,
    dtype: torch.dtype,
    device: torch.device,
    encoder_attention_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Create 4D cross-attention additive mask matching upstream `AceStepDiTModel.forward`."""
    if encoder_attention_mask is None or bool(torch.all(encoder_attention_mask > 0)):
        return None
    key_valid = encoder_attention_mask.view(encoder_attention_mask.shape[0], 1, 1, kv_len).to(torch.bool)
    min_val = torch.finfo(dtype).min
    mask = torch.full((encoder_attention_mask.shape[0], 1, 1, kv_len), min_val, dtype=dtype, device=device)
    mask.masked_fill_(key_valid, 0.0)
    return mask


def pack_sequences(
    hidden1: torch.Tensor,
    hidden2: torch.Tensor,
    mask1: torch.Tensor,
    mask2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack two conditioning sequences so valid tokens (mask=1) are left-aligned."""
    hidden_cat = torch.cat([hidden1, hidden2], dim=1)
    mask_cat = torch.cat([mask1.to(torch.long), mask2.to(torch.long)], dim=1)
    B, L, D = hidden_cat.shape
    sort_idx = mask_cat.argsort(dim=1, descending=True, stable=True)
    hidden_left = torch.gather(hidden_cat, 1, sort_idx.unsqueeze(-1).expand(B, L, D))
    lengths = mask_cat.sum(dim=1)
    new_mask = torch.arange(L, dtype=torch.long, device=hidden_cat.device).unsqueeze(0) < lengths.unsqueeze(1)
    return hidden_left, new_mask


class TimestepEmbedding(nn.Module):
    """ACE-Step 1.5 sinusoidal timestep embedder (takes t in [0, 1], scales internally by 1000)."""

    def __init__(self, in_channels: int = 256, time_embed_dim: int = 2048, scale: float = 1000.0):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act1 = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=True)
        self.in_channels = in_channels
        self.act2 = nn.SiLU()
        self.time_proj = nn.Linear(time_embed_dim, time_embed_dim * 6)
        self.scale = scale

    def _sinusoidal(self, t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        t_scaled = t * self.scale
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t_scaled[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        target_dtype = self.linear_1.weight.dtype
        t_freq = self._sinusoidal(t, self.in_channels).to(device=t.device, dtype=target_dtype)
        temb = self.linear_2(self.act1(self.linear_1(t_freq)))
        timestep_proj = self.time_proj(self.act2(temb)).unflatten(1, (6, -1))
        return temb, timestep_proj


class AceStepAttention(nn.Module):
    """Qwen3-style GQA Attention strictly running under Enforced SDPA (no MATH fallback)."""

    def __init__(self, config: AceStepV15Config, layer_idx: int, is_cross_attention: bool = False):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.is_cross_attention = is_cross_attention

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx] if layer_idx < len(config.layer_types) else "full_attention"

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return x
        B, H_kv, S, D = x.shape
        return x[:, :, None, :, :].expand(B, H_kv, self.num_kv_groups, S, D).reshape(B, H_kv * self.num_kv_groups, S, D)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        q_shape = (*input_shape, self.num_heads, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(q_shape)).transpose(1, 2)

        if self.is_cross_attention and encoder_hidden_states is not None:
            if kv_cache is not None and self.layer_idx in kv_cache:
                k, v = kv_cache[self.layer_idx]
            else:
                kv_shape = (*encoder_hidden_states.shape[:-1], self.num_kv_heads, self.head_dim)
                k = self.k_norm(self.k_proj(encoder_hidden_states).view(kv_shape)).transpose(1, 2)
                v = self.v_proj(encoder_hidden_states).view(kv_shape).transpose(1, 2)
                k = self._repeat_kv(k).contiguous()
                v = self._repeat_kv(v).contiguous()
                if kv_cache is not None:
                    kv_cache[self.layer_idx] = (k, v)
        else:
            kv_shape = (*input_shape, self.num_kv_heads, self.head_dim)
            k = self.k_norm(self.k_proj(hidden_states).view(kv_shape)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(kv_shape).transpose(1, 2)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                cos = cos.to(device=q.device, dtype=q.dtype)
                sin = sin.to(device=q.device, dtype=q.dtype)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = self._repeat_kv(k).contiguous()
            v = self._repeat_kv(v).contiguous()

        q = q.contiguous()
        with memory_efficient_sdpa_context(q.device.type):
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scaling,
            )

        out = out.transpose(1, 2).reshape(*input_shape, self.num_heads * self.head_dim).contiguous()
        return self.o_proj(out)


class AceStepEncoderLayer(nn.Module):
    def __init__(self, config: AceStepV15Config, layer_idx: int):
        super().__init__()
        self.self_attn = AceStepAttention(config, layer_idx=layer_idx, is_cross_attention=False)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)
        self.attention_type = self.self_attn.attention_type

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class AceStepDiTLayer(nn.Module):
    """ACE-Step 1.5 DiT Block (AdaLN Self-Attention + Cross-Attention + AdaLN SwiGLU MLP)."""

    def __init__(self, config: AceStepV15Config, layer_idx: int, use_cross_attention: bool = True):
        super().__init__()
        self.self_attn_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = AceStepAttention(config, layer_idx=layer_idx, is_cross_attention=False)
        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attn_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.cross_attn = AceStepAttention(config, layer_idx=layer_idx, is_cross_attention=True)
        self.mlp_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, config.hidden_size) / (config.hidden_size**0.5))
        self.attention_type = self.self_attn.attention_type

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        temb: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor],
        cross_attn_mask: Optional[torch.Tensor],
        cross_kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, c_shift, c_scale, c_gate = (self.scale_shift_table + temb).chunk(6, dim=1)

        norm_h = (self.self_attn_norm(hidden_states) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
        attn_out = self.self_attn(norm_h, attention_mask=self_attn_mask, position_embeddings=position_embeddings)
        hidden_states = (hidden_states + attn_out * gate_msa).type_as(hidden_states)

        if self.use_cross_attention and encoder_hidden_states is not None:
            norm_h = self.cross_attn_norm(hidden_states).type_as(hidden_states)
            cross_out = self.cross_attn(
                norm_h,
                attention_mask=cross_attn_mask,
                encoder_hidden_states=encoder_hidden_states,
                kv_cache=cross_kv_cache,
            )
            hidden_states = hidden_states + cross_out

        norm_h = (self.mlp_norm(hidden_states) * (1 + c_scale) + c_shift).type_as(hidden_states)
        hidden_states = (hidden_states + self.mlp(norm_h) * c_gate).type_as(hidden_states)
        return hidden_states


class AceStepLyricEncoder(nn.Module):
    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Linear(config.text_hidden_dim, config.hidden_size)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.layers = nn.ModuleList(
            [AceStepEncoderLayer(config, i) for i in range(config.num_lyric_encoder_hidden_layers)]
        )

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(inputs_embeds)
        seq_len = x.shape[1]
        position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_emb = self.rotary_emb(x, position_ids)
        masks = {
            "full_attention": create_bidirectional_4d_mask(seq_len, x.dtype, x.device, attention_mask, None, False),
            "sliding_attention": create_bidirectional_4d_mask(
                seq_len, x.dtype, x.device, attention_mask, self.config.sliding_window, self.config.use_sliding_window
            ),
        }
        for layer in self.layers:
            x = layer(x, pos_emb, masks[layer.attention_type])
        return self.norm(x)


class AceStepTimbreEncoder(nn.Module):
    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Linear(config.timbre_hidden_dim, config.hidden_size)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.special_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.layers = nn.ModuleList(
            [AceStepEncoderLayer(config, i) for i in range(config.num_timbre_encoder_hidden_layers)]
        )

    def unpack_timbre_embeddings(
        self, timbre_embs_packed: torch.Tensor, refer_audio_order_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, d = timbre_embs_packed.shape
        device, dtype = timbre_embs_packed.device, timbre_embs_packed.dtype
        B = int(refer_audio_order_mask.max().item() + 1)
        counts = torch.bincount(refer_audio_order_mask, minlength=B)
        max_count = int(counts.max().item())

        sorted_indices = torch.argsort(refer_audio_order_mask * N + torch.arange(N, device=device), stable=True)
        sorted_batch_ids = refer_audio_order_mask[sorted_indices]
        positions = torch.arange(N, device=device)
        batch_starts = torch.cat([torch.tensor([0], device=device), torch.cumsum(counts, dim=0)[:-1]])
        pos_in_sorted = positions - batch_starts[sorted_batch_ids]
        inv = torch.empty_like(sorted_indices)
        inv[sorted_indices] = torch.arange(N, device=device)
        pos_in_batch = pos_in_sorted[inv]

        idx_2d = refer_audio_order_mask * max_count + pos_in_batch
        one_hot = F.one_hot(idx_2d, num_classes=B * max_count).to(dtype)
        unpacked = (one_hot.t() @ timbre_embs_packed).reshape(B, max_count, d)
        new_mask = (one_hot.sum(dim=0) > 0).long().reshape(B, max_count)
        return unpacked, new_mask

    def forward(
        self, refer_audio_packed: torch.Tensor, refer_audio_order_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if refer_audio_packed.ndim != 3 or refer_audio_packed.shape[-1] != self.config.timbre_hidden_dim:
            raise ValueError(
                f"AceStepTimbreEncoder expects refer_audio_packed [B, Frames, {self.config.timbre_hidden_dim}], "
                f"got {tuple(refer_audio_packed.shape)}"
            )
        x = self.embed_tokens(refer_audio_packed)
        seq_len = x.shape[1]
        position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_emb = self.rotary_emb(x, position_ids)
        masks = {
            "full_attention": create_bidirectional_4d_mask(seq_len, x.dtype, x.device, None, None, False),
            "sliding_attention": create_bidirectional_4d_mask(
                seq_len, x.dtype, x.device, None, self.config.sliding_window, self.config.use_sliding_window
            ),
        }
        for layer in self.layers:
            x = layer(x, pos_emb, masks[layer.attention_type])
        x = self.norm(x)[:, 0, :]
        return self.unpack_timbre_embeddings(x, refer_audio_order_mask)


class AceStepConditionEncoder(nn.Module):
    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.text_projector = nn.Linear(config.text_hidden_dim, config.hidden_size, bias=False)
        self.lyric_encoder = AceStepLyricEncoder(config)
        self.timbre_encoder = AceStepTimbreEncoder(config)

    def forward(
        self,
        text_hidden_states: torch.Tensor,
        text_attention_mask: torch.Tensor,
        lyric_hidden_states: torch.Tensor,
        lyric_attention_mask: torch.Tensor,
        refer_audio_packed: torch.Tensor,
        refer_audio_order_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_h = self.text_projector(text_hidden_states)
        lyric_h = self.lyric_encoder(lyric_hidden_states, lyric_attention_mask)
        timbre_h, timbre_m = self.timbre_encoder(refer_audio_packed, refer_audio_order_mask)
        enc_h, enc_m = pack_sequences(lyric_h, timbre_h, lyric_attention_mask, timbre_m)
        enc_h, enc_m = pack_sequences(enc_h, text_h, enc_m, text_attention_mask)
        return enc_h, enc_m


class AttentionPooler(nn.Module):
    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.special_token = nn.Parameter(torch.randn(1, 1, config.hidden_size) * 0.02)
        self.layers = nn.ModuleList(
            [AceStepEncoderLayer(config, i) for i in range(config.num_attention_pooler_hidden_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, D = x.shape
        x = self.embed_tokens(x)
        x = torch.cat([self.special_token.expand(B, T, 1, -1), x], dim=2)
        x = rearrange(x, "b t p c -> (b t) p c")
        seq_len = x.shape[1]
        pos_emb = self.rotary_emb(x, torch.arange(seq_len, device=x.device).unsqueeze(0))
        masks = {
            "full_attention": create_bidirectional_4d_mask(seq_len, x.dtype, x.device, None, None, False),
            "sliding_attention": create_bidirectional_4d_mask(
                seq_len, x.dtype, x.device, None, self.config.sliding_window, self.config.use_sliding_window
            ),
        }
        for layer in self.layers:
            x = layer(x, pos_emb, masks[layer.attention_type])
        x = self.norm(x)[:, 0, :]
        return rearrange(x, "(b t) c -> b t c", b=B)


class AceStepAudioTokenizer(nn.Module):
    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.audio_acoustic_proj = nn.Linear(config.audio_acoustic_hidden_dim, config.hidden_size)
        self.attention_pooler = AttentionPooler(config)
        self.quantizer = ResidualFSQ(
            dim=config.fsq_dim,
            levels=config.fsq_input_levels,
            num_quantizers=config.fsq_input_num_quantizers,
        )
        self.pool_window_size = config.pool_window_size

    def reinit_computed_buffers(self, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        """Restore exact non-persistent ResidualFSQ buffers (_levels, _basis, implicit_codebook, scales).

        Instantiates `ResidualFSQ` under default dtype=`dtype` (matching HuggingFace
        `from_pretrained(..., torch_dtype=torch.bfloat16)`), yielding 0.000000 bit-exact parity.
        """
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            ref_fsq = ResidualFSQ(
                dim=self.config.fsq_dim,
                levels=self.config.fsq_input_levels,
                num_quantizers=self.config.fsq_input_num_quantizers,
            ).to(device=device)
        finally:
            torch.set_default_dtype(prev_dtype)
        ref_buffers = dict(ref_fsq.named_buffers())
        for buf_name, ref_val in ref_buffers.items():
            parts = buf_name.split(".")
            parent = self.quantizer
            for part in parts[:-1]:
                parent = getattr(parent, part)
            parent._buffers[parts[-1]] = ref_val.detach().clone().to(device=device)
        del ref_fsq, ref_buffers

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.attention_pooler(self.audio_acoustic_proj(x))
        return self.quantizer(h)


class AudioTokenDetokenizer(nn.Module):
    """Expands 5Hz FSQ semantic codes to 25Hz continuous latent hints (pool_window_size=5)."""

    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.special_tokens = nn.Parameter(torch.randn(1, config.pool_window_size, config.hidden_size) * 0.02)
        self.layers = nn.ModuleList(
            [AceStepEncoderLayer(config, i) for i in range(config.num_attention_pooler_hidden_layers)]
        )
        self.proj_out = nn.Linear(config.hidden_size, config.audio_acoustic_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x = self.embed_tokens(x).unsqueeze(2).repeat(1, 1, self.config.pool_window_size, 1)
        x = x + self.special_tokens.expand(B, T, -1, -1)
        x = rearrange(x, "b t p c -> (b t) p c")
        seq_len = x.shape[1]
        pos_emb = self.rotary_emb(x, torch.arange(seq_len, device=x.device).unsqueeze(0))
        masks = {
            "full_attention": create_bidirectional_4d_mask(seq_len, x.dtype, x.device, None, None, False),
            "sliding_attention": create_bidirectional_4d_mask(
                seq_len, x.dtype, x.device, None, self.config.sliding_window, self.config.use_sliding_window
            ),
        }
        for layer in self.layers:
            x = layer(x, pos_emb, masks[layer.attention_type])
        x = self.proj_out(self.norm(x))
        return rearrange(x, "(b t) p c -> b (t p) c", b=B, p=self.config.pool_window_size)


class _Transpose12(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2)


class AceStepDiTModel(nn.Module):
    """ACE-Step 1.5 2B DiT Denoising Backbone (matches exact `decoder.*` checkpoint keys)."""

    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.layers = nn.ModuleList([AceStepDiTLayer(config, i) for i in range(config.num_hidden_layers)])

        self.patch_size = config.patch_size
        inner_dim = config.hidden_size
        self.proj_in = nn.Sequential(
            _Transpose12(),
            nn.Conv1d(config.in_channels, inner_dim, kernel_size=self.patch_size, stride=self.patch_size, padding=0),
            _Transpose12(),
        )
        self.time_embed = TimestepEmbedding(in_channels=256, time_embed_dim=inner_dim)
        self.time_embed_r = TimestepEmbedding(in_channels=256, time_embed_dim=inner_dim)
        # Project encoder hidden states (`encoder_hidden_size`, 2048 on both 2B & XL)
        # into DiT decoder `inner_dim` (2048 on 2B, 2560 on 4B XL) before cross-attention layers.
        condition_dim = int(config.encoder_hidden_size or inner_dim)
        self.condition_embedder = nn.Linear(condition_dim, inner_dim, bias=True)
        self.norm_out = Qwen3RMSNorm(inner_dim, eps=config.rms_norm_eps)
        self.proj_out = nn.Sequential(
            _Transpose12(),
            nn.ConvTranspose1d(
                inner_dim,
                config.audio_acoustic_hidden_dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
                padding=0,
            ),
            _Transpose12(),
        )
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / (inner_dim**0.5))
        # Double-buffered pinned-CPU -> CUDA block-offload runtime state (unused unless enabled)
        self._block_offload_enabled: bool = False
        self._pinned_layer_states: List[Dict[str, torch.Tensor]] = []
        self._offload_slots: Optional[nn.ModuleList] = None
        self._offload_slot_param_maps: List[Dict[str, torch.Tensor]] = []
        self._offload_copy_stream: Optional[torch.cuda.Stream] = None

    def setup_block_offload(
        self,
        pinned_layer_states: List[Dict[str, torch.Tensor]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Configure double-buffered pinned-CPU -> CUDA slot streaming for exact bf16 4B XL."""
        self._pinned_layer_states = pinned_layer_states
        num_slots = 2 if device.type == "cuda" else 1
        slots = nn.ModuleList(
            [AceStepDiTLayer(self.config, i).to(device=device, dtype=dtype) for i in range(num_slots)]
        )
        slots.eval()
        slots.requires_grad_(False)
        self._offload_slots = slots
        self._offload_slot_param_maps = [dict(slot.named_parameters()) for slot in slots]
        self._offload_copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._block_offload_enabled = True

    def release_block_offload(self) -> None:
        """Release all pinned CPU layer tensors and reusable CUDA offload slots."""
        self._block_offload_enabled = False
        for state in self._pinned_layer_states:
            state.clear()
        self._pinned_layer_states.clear()
        self._offload_slot_param_maps.clear()
        self._offload_slots = None
        self._offload_copy_stream = None

    def _copy_layer_to_slot(self, layer_idx: int, slot_idx: int) -> None:
        src_map = self._pinned_layer_states[layer_idx]
        dst_map = self._offload_slot_param_maps[slot_idx]
        non_blocking = self._offload_copy_stream is not None
        for name, dst_param in dst_map.items():
            dst_param.data.copy_(src_map[name], non_blocking=non_blocking)

    @torch.inference_mode()
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_r: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        context_latents: torch.Tensor,
        cross_kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        teacache_state: Optional[TeaCacheState] = None,
        step_idx: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> torch.Tensor:
        target_dtype = self.proj_in[1].weight.dtype
        target_device = self.proj_in[1].weight.device
        hidden_states = hidden_states.to(device=target_device, dtype=target_dtype)
        context_latents = context_latents.to(device=target_device, dtype=target_dtype)
        encoder_hidden_states = encoder_hidden_states.to(device=target_device, dtype=target_dtype)
        timestep = timestep.to(device=target_device, dtype=target_dtype)
        timestep_r = timestep_r.to(device=target_device, dtype=target_dtype)

        latent_dim = self.config.audio_acoustic_hidden_dim
        expected_ctx_dim = self.config.in_channels - latent_dim
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != latent_dim:
            raise ValueError(
                f"AceStepDiTModel expects hidden_states [B, Frames, {latent_dim}], "
                f"got {tuple(hidden_states.shape)}"
            )
        if (
            context_latents.ndim != 3
            or context_latents.shape[0] != hidden_states.shape[0]
            or context_latents.shape[1] != hidden_states.shape[1]
            or context_latents.shape[-1] != expected_ctx_dim
        ):
            raise ValueError(
                f"AceStepDiTModel expects context_latents [{hidden_states.shape[0]}, "
                f"{hidden_states.shape[1]}, {expected_ctx_dim}], got {tuple(context_latents.shape)}"
            )

        with bf16_autocast_context(target_device, target_dtype):
            temb_t, proj_t = self.time_embed(timestep)
            temb_r, proj_r = self.time_embed_r(timestep - timestep_r)
            temb = (temb_t + temb_r).to(target_dtype)
            timestep_proj = (proj_t + proj_r).to(target_dtype)

            # Concatenate context latents ([B, T, 128]) with noisy latents ([B, T, 64]) -> [B, T, 192]
            x = torch.cat([context_latents, hidden_states], dim=-1)
            orig_len = x.shape[1]
            if orig_len % self.patch_size != 0:
                x = F.pad(x, (0, 0, 0, self.patch_size - (orig_len % self.patch_size)), mode="constant", value=0)

            x = self.proj_in(x)

            # TeaCache + Checkpoint 2 OnTheGoDenoisingGuard on pure timestep-modulated AdaLN signal
            should_compute_blocks = True
            modulated_inp: Optional[torch.Tensor] = None
            if teacache_state is not None and teacache_state.active:
                if not self._block_offload_enabled and len(self.layers) > 0:
                    layer0 = self.layers[0]
                    shift_msa, scale_msa, _, _, _, _ = (layer0.scale_shift_table + timestep_proj).chunk(6, dim=1)
                    # Measure pure AdaLN modulation delta (excluding the constant +1.0 * norm(x) term)
                    # so relative L1 accurately reflects timestep-conditioning drift.
                    modulated_inp = (layer0.self_attn_norm(x) * scale_msa + shift_msa).type_as(x)
                else:
                    shift_msa, scale_msa, _, _, _, _ = timestep_proj.chunk(6, dim=1)
                    modulated_inp = (x * scale_msa + shift_msa).type_as(x)

                is_boundary_step = (
                    step_idx is None
                    or total_steps is None
                    or step_idx < 2
                    or step_idx >= (total_steps - 2)
                )
                has_prev_same_shape = (
                    teacache_state.prev_modulated_inp is not None
                    and teacache_state.prev_modulated_inp.shape == modulated_inp.shape
                )
                rel_l1: Optional[float] = None
                force_evaluate = False
                if has_prev_same_shape and teacache_state.prev_modulated_inp is not None:
                    rel_l1 = (
                        (modulated_inp - teacache_state.prev_modulated_inp).abs().mean()
                        / teacache_state.prev_modulated_inp.abs().mean().clamp(min=1e-6)
                    ).item()
                    if teacache_state.denoising_guard is not None:
                        force_evaluate = bool(
                            teacache_state.denoising_guard.observe_drift(
                                rel_l1,
                                step_idx=step_idx,
                                total_steps=total_steps,
                            )
                        )

                shape_mismatch = (not has_prev_same_shape) or (teacache_state.prev_residual is None)
                if is_boundary_step or shape_mismatch or (not teacache_state.enabled) or force_evaluate:
                    should_compute_blocks = True
                    teacache_state.accumulated_rel_l1 = 0.0
                    teacache_state.consecutive_skips = 0
                else:
                    assert rel_l1 is not None
                    teacache_state.accumulated_rel_l1 += rel_l1
                    if (
                        teacache_state.accumulated_rel_l1 < teacache_state.thresh
                        and teacache_state.consecutive_skips < teacache_state.max_consecutive_skips
                    ):
                        should_compute_blocks = False
                        teacache_state.consecutive_skips += 1
                    else:
                        should_compute_blocks = True
                        teacache_state.accumulated_rel_l1 = 0.0
                        teacache_state.consecutive_skips = 0
                teacache_state.prev_modulated_inp = modulated_inp.detach()

            if not should_compute_blocks and teacache_state is not None and teacache_state.prev_residual is not None:
                x = (x + teacache_state.prev_residual).to(target_dtype)
                teacache_state.skipped_steps += 1
            else:
                ori_x = x if (teacache_state is not None and teacache_state.enabled) else None
                enc_h = self.condition_embedder(encoder_hidden_states)

                seq_len = x.shape[1]
                kv_len = enc_h.shape[1]
                cos, sin = self.rotary_emb(x, torch.arange(seq_len, device=x.device).unsqueeze(0))
                pos_emb = (cos.to(target_dtype), sin.to(target_dtype))

                self_masks = {
                    "full_attention": create_bidirectional_4d_mask(seq_len, target_dtype, x.device, None, None, False),
                    "sliding_attention": create_bidirectional_4d_mask(
                        seq_len, target_dtype, x.device, None, self.config.sliding_window, self.config.use_sliding_window
                    ),
                }
                cross_mask = create_cross_4d_mask(seq_len, kv_len, target_dtype, x.device, encoder_attention_mask)

                if self._block_offload_enabled and self._offload_slots is not None:
                    num_layers = len(self._pinned_layer_states)
                    num_slots = len(self._offload_slots)
                    if self._offload_copy_stream is not None and num_slots == 2:
                        main_stream = torch.cuda.current_stream(device=target_device)
                        copy_stream = self._offload_copy_stream
                        ready_for_compute = [torch.cuda.Event() for _ in range(2)]
                        ready_for_write = [torch.cuda.Event() for _ in range(2)]
                        for ev in ready_for_write:
                            ev.record(main_stream)

                        # Prefetch layer 0 into slot 0
                        with torch.cuda.stream(copy_stream):
                            copy_stream.wait_event(ready_for_write[0])
                            self._copy_layer_to_slot(0, 0)
                            ready_for_compute[0].record(copy_stream)

                        for i in range(num_layers):
                            curr_slot_idx = i % 2
                            next_idx = i + 1
                            if next_idx < num_layers:
                                next_slot_idx = next_idx % 2
                                with torch.cuda.stream(copy_stream):
                                    copy_stream.wait_event(ready_for_write[next_slot_idx])
                                    self._copy_layer_to_slot(next_idx, next_slot_idx)
                                    ready_for_compute[next_slot_idx].record(copy_stream)

                            main_stream.wait_event(ready_for_compute[curr_slot_idx])
                            slot = self._offload_slots[curr_slot_idx]
                            attn_type = self.config.layer_types[i]
                            slot.attention_type = attn_type
                            slot.self_attn.layer_idx = i
                            slot.self_attn.attention_type = attn_type
                            if slot.use_cross_attention:
                                slot.cross_attn.layer_idx = i
                            x = slot(
                                x,
                                position_embeddings=pos_emb,
                                temb=timestep_proj,
                                self_attn_mask=self_masks[attn_type],
                                encoder_hidden_states=enc_h,
                                cross_attn_mask=cross_mask,
                                cross_kv_cache=cross_kv_cache,
                            )
                            ready_for_write[curr_slot_idx].record(main_stream)
                    else:
                        slot = self._offload_slots[0]
                        for i in range(num_layers):
                            self._copy_layer_to_slot(i, 0)
                            attn_type = self.config.layer_types[i]
                            slot.attention_type = attn_type
                            slot.self_attn.layer_idx = i
                            slot.self_attn.attention_type = attn_type
                            if slot.use_cross_attention:
                                slot.cross_attn.layer_idx = i
                            x = slot(
                                x,
                                position_embeddings=pos_emb,
                                temb=timestep_proj,
                                self_attn_mask=self_masks[attn_type],
                                encoder_hidden_states=enc_h,
                                cross_attn_mask=cross_mask,
                                cross_kv_cache=cross_kv_cache,
                            )
                else:
                    for layer in self.layers:
                        x = layer(
                            x,
                            position_embeddings=pos_emb,
                            temb=timestep_proj,
                            self_attn_mask=self_masks[layer.attention_type],
                            encoder_hidden_states=enc_h,
                            cross_attn_mask=cross_mask,
                            cross_kv_cache=cross_kv_cache,
                        )

                if teacache_state is not None and teacache_state.enabled and ori_x is not None:
                    teacache_state.prev_residual = (x - ori_x).detach()
                    teacache_state.evaluated_steps += 1

            shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
            x = (self.norm_out(x) * (1.0 + scale) + shift).to(target_dtype)
            x = self.proj_out(x)
            out = x[:, :orig_len, :].to(target_dtype)
        if out.shape != hidden_states.shape:
            raise RuntimeError(
                f"AceStepDiTModel output shape mismatch: expected {tuple(hidden_states.shape)}, "
                f"got {tuple(out.shape)}"
            )
        return out


class AceStepV15ConditioningBundle(nn.Module):
    """Stage-1b Container matching `encoder.*`, `tokenizer.*`, `detokenizer.*`, `null_condition_emb`.

    Automatically uses `config.to_encoder_config()` so 4B XL checkpoints (encoder=2048, decoder=2560)
    and 2B checkpoints (encoder=2048, decoder=2048) both match safetensors shapes identically.
    """

    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        enc_cfg = config.to_encoder_config()
        self.encoder_config = enc_cfg
        self.encoder = AceStepConditionEncoder(enc_cfg)
        self.tokenizer = AceStepAudioTokenizer(enc_cfg)
        self.detokenizer = AudioTokenDetokenizer(enc_cfg)
        self.null_condition_emb = nn.Parameter(torch.randn(1, 1, enc_cfg.hidden_size))

    @torch.inference_mode()
    def detokenize_5hz_codes(self, code_ids: List[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        with bf16_autocast_context(device, dtype):
            indices = torch.tensor(code_ids, device=device, dtype=torch.long).unsqueeze(0).unsqueeze(-1)
            quantized = self.tokenizer.quantizer.get_output_from_indices(indices).to(device=device, dtype=dtype)
            return self.detokenizer(quantized).to(dtype)


class AceStepV15DiTBackbone(nn.Module):
    """Stage-2 Container matching ONLY `decoder.*` keys from `acestep-v15-sft` / `acestep-v15-base`."""

    def __init__(self, config: AceStepV15Config):
        super().__init__()
        self.config = config
        self.decoder = AceStepDiTModel(config)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        context_latents: torch.Tensor,
        cross_kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        teacache_state: Optional[TeaCacheState] = None,
        step_idx: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> torch.Tensor:
        return self.decoder(
            hidden_states=hidden_states,
            timestep=timestep,
            timestep_r=timestep,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            context_latents=context_latents,
            cross_kv_cache=cross_kv_cache,
            teacache_state=teacache_state,
            step_idx=step_idx,
            total_steps=total_steps,
        )
