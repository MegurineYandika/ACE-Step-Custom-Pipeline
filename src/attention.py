"""Memory-Efficient Attention Enforcement for Ada Lovelace (sm_89).

Enforces PyTorch 2.x Scaled Dot-Product Attention (SDPA) strictly using
`SDPBackend.FLASH_ATTENTION` and `SDPBackend.EFFICIENT_ATTENTION`, explicitly
disabling the naive quadratic O(N^2) `SDPBackend.MATH` fallback, alongside
O(N) linear kernel attention (`LinearKernelAttnProcessor2_0`) for DiT self-attention.
"""

from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger("acestep.attention")

# PyTorch 2.3+ exposes torch.nn.attention.{SDPBackend, sdpa_kernel}
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel as _sdpa_kernel

    HAS_NEW_SDPA_API = True
except ImportError:
    SDPBackend = None
    _sdpa_kernel = None
    HAS_NEW_SDPA_API = False


def configure_global_sdpa_backends(disable_math_fallback: bool = True) -> Dict[str, bool]:
    """Configure PyTorch CUDA SDPA global flags for Ada Lovelace (sm_89)."""
    status = {
        "flash_sdp_enabled": False,
        "mem_efficient_sdp_enabled": False,
        "math_sdp_enabled": True,
        "cuda_available": torch.cuda.is_available(),
    }
    if not torch.cuda.is_available():
        logger.warning("CUDA unavailable; cannot enable CUDA Flash/Efficient SDPA kernels.")
        return status

    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(not disable_math_fallback)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        # Enable cuDNN fused FlashAttention kernel on Ada Lovelace (sm_89) Windows/Linux builds.
        torch.backends.cuda.enable_cudnn_sdp(True)

    status["flash_sdp_enabled"] = bool(torch.backends.cuda.flash_sdp_enabled())
    status["mem_efficient_sdp_enabled"] = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    status["cudnn_sdp_enabled"] = (
        bool(torch.backends.cuda.cudnn_sdp_enabled())
        if hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
        else False
    )
    status["math_sdp_enabled"] = bool(torch.backends.cuda.math_sdp_enabled())

    logger.info(
        "SDPA Global Backends | FLASH=%s | EFFICIENT=%s | CUDNN=%s | MATH_FALLBACK=%s",
        status["flash_sdp_enabled"],
        status["mem_efficient_sdp_enabled"],
        status["cudnn_sdp_enabled"],
        status["math_sdp_enabled"],
    )
    return status


def _allowed_fused_backends():
    """Return all non-MATH memory-efficient fused SDPA backends supported by this PyTorch build."""
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends.insert(1, SDPBackend.CUDNN_ATTENTION)
    return backends


@contextmanager
def memory_efficient_sdpa_context(device_type: str = "cuda"):
    """Context manager strictly permitting FLASH_ATTENTION / CUDNN / EFFICIENT_ATTENTION only (NO MATH)."""
    if device_type != "cuda" or not torch.cuda.is_available():
        yield
        return

    if HAS_NEW_SDPA_API and _sdpa_kernel is not None and SDPBackend is not None:
        with _sdpa_kernel(_allowed_fused_backends()):
            yield
    else:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=True,
        ):
            yield


def apply_rotary_emb_qkv(
    x: torch.Tensor,
    freqs_cis: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Apply Qwen2/ACE-Step interleaved rotary embeddings to [B, H, S, D] tensor."""
    cos, sin = freqs_cis
    cos = cos[None, None].to(device=x.device, dtype=torch.float32)
    sin = sin[None, None].to(device=x.device, dtype=torch.float32)

    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
    return out


class LinearKernelAttnProcessor2_0:
    """O(N) ReLU-kernel Linear Attention with RoPE for ACE-Step DiT self-attention blocks.

    Avoids materializing an O(N^2) attention matrix over long audio frame sequences.
    """

    def __init__(self) -> None:
        self.kernel_func = nn.ReLU(inplace=False)
        self.eps = 1e-15
        self.pad_val = 1.0

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        rotary_freqs_cis: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rotary_freqs_cis_cross: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        hidden_states_len = hidden_states.shape[1]
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        context_input_ndim = None
        if encoder_hidden_states is not None:
            context_input_ndim = encoder_hidden_states.ndim
            if context_input_ndim == 4:
                b_c, ch_c, h_c, w_c = encoder_hidden_states.shape
                encoder_hidden_states = encoder_hidden_states.view(b_c, ch_c, h_c * w_c).transpose(1, 2)

        batch_size = hidden_states.shape[0]
        dtype = hidden_states.dtype

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        has_encoder_proj = (
            hasattr(attn, "add_q_proj")
            and hasattr(attn, "add_k_proj")
            and hasattr(attn, "add_v_proj")
        )
        if encoder_hidden_states is not None and has_encoder_proj:
            enc_q = attn.add_q_proj(encoder_hidden_states)
            enc_k = attn.add_k_proj(encoder_hidden_states)
            enc_v = attn.add_v_proj(encoder_hidden_states)
            if not attn.is_cross_attention:
                query = torch.cat([query, enc_q], dim=1)
                key = torch.cat([key, enc_k], dim=1)
                value = torch.cat([value, enc_v], dim=1)
            else:
                query = hidden_states
                key = encoder_hidden_states
                value = encoder_hidden_states

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        # Shapes: query [B, H, D, S], key [B, H, S, D], value [B, H, D, S]
        query = query.transpose(-1, -2).reshape(batch_size, attn.heads, head_dim, -1)
        key = key.transpose(-1, -2).reshape(batch_size, attn.heads, head_dim, -1).transpose(-1, -2)
        value = value.transpose(-1, -2).reshape(batch_size, attn.heads, head_dim, -1)

        query = query.permute(0, 1, 3, 2)  # [B, H, S, D]
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if rotary_freqs_cis is not None:
            query = apply_rotary_emb_qkv(query, rotary_freqs_cis)
            if not attn.is_cross_attention:
                key = apply_rotary_emb_qkv(key, rotary_freqs_cis)
            elif rotary_freqs_cis_cross is not None and has_encoder_proj:
                key = apply_rotary_emb_qkv(key, rotary_freqs_cis_cross)

        query = query.permute(0, 1, 3, 2)  # [B, H, D, S]

        if attention_mask is not None:
            mask_4d = attention_mask[:, None, :, None].to(key.dtype)
            query = query * mask_4d.permute(0, 1, 3, 2)
            if not attn.is_cross_attention:
                key = key * mask_4d
                value = value * mask_4d.permute(0, 1, 3, 2)

        if attn.is_cross_attention and encoder_attention_mask is not None and has_encoder_proj:
            enc_mask = encoder_attention_mask[:, None, :, None].to(key.dtype)
            key = key * enc_mask
            value = value * enc_mask.permute(0, 1, 3, 2)

        query = self.kernel_func(query)
        key = self.kernel_func(key)

        # Linear attention associative product: (V K) Q in fp32 accumulation (only [B, H, D+1, D], tiny!)
        query_f, key_f, value_f = query.float(), key.float(), value.float()
        value_f = F.pad(value_f, (0, 0, 0, 1), mode="constant", value=self.pad_val)
        vk = torch.matmul(value_f, key_f)
        out = torch.matmul(vk, query_f)
        out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)

        hidden_states = out.view(batch_size, attn.heads * head_dim, -1).permute(0, 2, 1).to(dtype)
        del query_f, key_f, value_f, vk, out

        if encoder_hidden_states is not None:
            encoder_hidden_states = encoder_hidden_states.to(dtype)
            if not attn.is_cross_attention and has_encoder_proj:
                hidden_states, encoder_hidden_states = (
                    hidden_states[:, :hidden_states_len],
                    hidden_states[:, hidden_states_len:],
                )

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if (
            encoder_hidden_states is not None
            and not attn.context_pre_only
            and not attn.is_cross_attention
            and hasattr(attn, "to_add_out")
        ):
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if encoder_hidden_states is not None and context_input_ndim == 4:
            encoder_hidden_states = encoder_hidden_states.transpose(-1, -2).reshape(b_c, ch_c, h_c, w_c)

        return hidden_states, encoder_hidden_states


class EnforcedSDPAAttnProcessor2_0:
    """PyTorch 2.x SDPA Processor enforcing FLASH_ATTENTION / EFFICIENT_ATTENTION (no MATH fallback).

    Optimization for Ada Lovelace (sm_89):
    - When `combined_mask` has all valid tokens (common for single-sample inference), omits `attn_mask`
      completely so `SDPBackend.FLASH_ATTENTION` engages at peak Tensor Core throughput.
    - When masking is required, constructs a memory-efficient broadcastable bias mask (1 head dim,
      avoiding N-head expansion copy) and runs strictly under `SDPBackend.EFFICIENT_ATTENTION`.
    """

    def __init__(self) -> None:
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("PyTorch >= 2.0 is required for scaled_dot_product_attention.")
        self.flash_calls: int = 0
        self.efficient_calls: int = 0

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        rotary_freqs_cis: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rotary_freqs_cis_cross: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        has_encoder_proj = (
            hasattr(attn, "add_q_proj")
            and hasattr(attn, "add_k_proj")
            and hasattr(attn, "add_v_proj")
        )

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2).contiguous()
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2).contiguous()
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2).contiguous()

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if rotary_freqs_cis is not None:
            query = apply_rotary_emb_qkv(query, rotary_freqs_cis)
            if not attn.is_cross_attention:
                key = apply_rotary_emb_qkv(key, rotary_freqs_cis)
            elif rotary_freqs_cis_cross is not None and has_encoder_proj:
                key = apply_rotary_emb_qkv(key, rotary_freqs_cis_cross)

        sdpa_mask: Optional[torch.Tensor] = None
        if attn.is_cross_attention and encoder_attention_mask is not None and has_encoder_proj:
            # Fast path: if all query & encoder positions are valid (== 1), pass attn_mask=None
            # to engage Flash Attention directly on Ada Lovelace.
            q_all_valid = (attention_mask is None) or bool(torch.all(attention_mask > 0))
            k_all_valid = bool(torch.all(encoder_attention_mask > 0))
            if not (q_all_valid and k_all_valid):
                if attention_mask is not None:
                    combined = (attention_mask[:, :, None] > 0) & (encoder_attention_mask[:, None, :] > 0)
                else:
                    combined = (encoder_attention_mask[:, None, :] > 0).expand(-1, query.shape[2], -1)
                # Additive bias mask of shape [B, 1, S_q, S_k] (broadcast over heads without copying!)
                sdpa_mask = torch.zeros(
                    combined.shape, device=query.device, dtype=query.dtype
                ).masked_fill(~combined, float("-inf"))
                sdpa_mask = sdpa_mask.unsqueeze(1)
        elif not attn.is_cross_attention and attention_mask is not None:
            if not bool(torch.all(attention_mask > 0)):
                prepared = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
                sdpa_mask = prepared.view(batch_size, attn.heads, -1, prepared.shape[-1]).to(query.dtype)

        with memory_efficient_sdpa_context(query.device.type):
            if sdpa_mask is None:
                self.flash_calls += 1
            else:
                self.efficient_calls += 1
            hidden_states = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=sdpa_mask,
                dropout_p=0.0,
                is_causal=False,
            )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


def enforce_sdpa_attention(model: nn.Module) -> Dict[str, int]:
    """Patch all transformer attention blocks to enforce Linear Attention + Flash/Efficient SDPA."""
    configure_global_sdpa_backends(disable_math_fallback=True)

    counts = {"linear_self_attn": 0, "sdpa_cross_attn": 0, "sdpa_other_attn": 0}
    for name, module in model.named_modules():
        if hasattr(module, "set_processor") and hasattr(module, "processor"):
            if name.endswith(".attn") and not getattr(module, "is_cross_attention", False):
                module.set_processor(LinearKernelAttnProcessor2_0())
                counts["linear_self_attn"] += 1
            elif name.endswith(".cross_attn") or getattr(module, "is_cross_attention", False):
                module.set_processor(EnforcedSDPAAttnProcessor2_0())
                counts["sdpa_cross_attn"] += 1
            else:
                module.set_processor(EnforcedSDPAAttnProcessor2_0())
                counts["sdpa_other_attn"] += 1

    logger.info(
        "Attention enforcement complete: %d Linear-O(N) self-attn blocks, %d Enforced-SDPA cross-attn blocks, %d other SDPA blocks.",
        counts["linear_self_attn"],
        counts["sdpa_cross_attn"],
        counts["sdpa_other_attn"],
    )
    return counts


def verify_sdpa_backends(device: Optional[torch.device] = None) -> Dict[str, object]:
    """Run a live bf16 SDPA kernel probe on CUDA verifying fused memory-efficient kernels active and MATH blocked."""
    flags = configure_global_sdpa_backends(disable_math_fallback=True)
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    report: Dict[str, object] = {
        "device": str(dev),
        "flags": flags,
        "flash_probe_ok": False,
        "cudnn_probe_ok": False,
        "efficient_probe_ok": False,
        "enforced_fused_unmasked_ok": False,
        "enforced_fused_masked_ok": False,
        "math_fallback_blocked": False,
        "active_kernel_summary": "none",
    }

    if dev.type != "cuda" or not torch.cuda.is_available():
        logger.warning("Skipping CUDA SDPA probe (running on %s).", dev)
        return report

    q = torch.randn(1, 20, 64, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 20, 64, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 20, 64, 128, device=dev, dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 64, 64, device=dev, dtype=torch.bfloat16)

    # 1. Probe individual fused backends (Flash, cuDNN Flash, Cutlass Mem-Efficient) cleanly.
    # Suppress expected platform/isolation warnings (e.g. "Torch was not compiled with flash attention"
    # or temporary runtime-disabled notices while isolating a single backend for probing).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if HAS_NEW_SDPA_API and _sdpa_kernel is not None and SDPBackend is not None:
            try:
                with _sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    _ = F.scaled_dot_product_attention(q, k, v)
                report["flash_probe_ok"] = True
            except Exception:
                report["flash_probe_ok"] = False

            if hasattr(SDPBackend, "CUDNN_ATTENTION"):
                try:
                    with _sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                        _ = F.scaled_dot_product_attention(q, k, v)
                    report["cudnn_probe_ok"] = True
                except Exception:
                    report["cudnn_probe_ok"] = False

            try:
                with _sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                report["efficient_probe_ok"] = True
            except Exception as exc:
                logger.warning("EFFICIENT_ATTENTION probe failed: %s", exc)

        # Ensure fused backends remain explicitly enabled (never accidentally left disabled after probe).
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(bool(report["cudnn_probe_ok"]))

        # 2. Verify enforced fused context (NO MATH) succeeds for both unmasked & masked bf16 attention
        try:
            with memory_efficient_sdpa_context("cuda"):
                _ = F.scaled_dot_product_attention(q, k, v)
            report["enforced_fused_unmasked_ok"] = True
        except Exception as exc:
            logger.warning("Enforced fused SDPA (unmasked) failed: %s", exc)

        try:
            with memory_efficient_sdpa_context("cuda"):
                _ = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            report["enforced_fused_masked_ok"] = True
        except Exception as exc:
            logger.warning("Enforced fused SDPA (masked) failed: %s", exc)

    # 3. Verify MATH fallback is globally disabled (only re-enable if zero fused backends work)
    if not (report["cudnn_probe_ok"] or report["efficient_probe_ok"] or report["flash_probe_ok"]):
        logger.warning("No fused SDPA backend succeeded on %s; re-enabling MATH fallback.", dev)
        torch.backends.cuda.enable_math_sdp(True)
    report["math_fallback_blocked"] = not bool(torch.backends.cuda.math_sdp_enabled())

    active = []
    if report["flash_probe_ok"]:
        active.append("flash")
    if report["cudnn_probe_ok"]:
        active.append("cudnn")
    if report["efficient_probe_ok"]:
        active.append("mem_efficient")
    if not active and not report["math_fallback_blocked"]:
        active.append("math")
    report["active_kernel_summary"] = "+".join(active) if active else "none"

    del q, k, v, mask
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()

    logger.info(
        "SDPA Live Probe (%s) | ACTIVE=[%s] | UNMASKED_FUSED=%s | MASKED_FUSED=%s | MATH_BLOCKED=%s",
        dev,
        report["active_kernel_summary"],
        report["enforced_fused_unmasked_ok"],
        report["enforced_fused_masked_ok"],
        report["math_fallback_blocked"],
    )
    return report
