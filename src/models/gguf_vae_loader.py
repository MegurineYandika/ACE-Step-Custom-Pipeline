"""GGUF -> Diffusers `AutoencoderOobleck` Loader (Windows-Safe, Zero Dangling `mmap`).

Supports loading:
  - `scragvae-BF16.gguf` (`scragnog/Ace-Step-1.5-ScragVAE`)
  - `pp-vae-F32.gguf` / `pp-vae-F16.gguf` / `pp-vae-BF16.gguf` (`scragnog/HOT-Step-CPP-PP-VAE`)
  - Any compatible Oobleck/ACE-Step `.gguf` VAE checkpoint

Windows Safety (`0xC0000005` Prevention):
  `gguf.GGUFReader` uses `numpy.memmap` backed by the file mapping. Every tensor read
  from `reader.tensors` is immediately copied into owned CPU heap memory (`.copy()` ->
  `torch.from_numpy(...).contiguous().clone()`) BEFORE `reader` is deleted and garbage
  collected, guaranteeing zero dangling `mmap`-backed `UntypedStorage` references.
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from accelerate import init_empty_weights
from diffusers.models import AutoencoderOobleck

from src.memory_manager import enforce_vram_ceiling, get_memory_snapshot, trim_windows_working_set

logger = logging.getLogger("acestep.models.gguf_vae")

DEFAULT_OOBLECK_CONFIG: Dict[str, Any] = {
    "encoder_hidden_size": 128,
    "downsampling_ratios": [2, 4, 4, 6, 10],
    "channel_multiples": [1, 2, 4, 8, 16],
    "decoder_channels": 128,
    "decoder_input_channels": 64,
    "audio_channels": 2,
    "sampling_rate": 48000,
}


def find_gguf_file(path: str | Path, preferred_filename: Optional[str] = None) -> Optional[Path]:
    """Return a `.gguf` file path if `path` is a `.gguf` file or a directory containing one."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return p
    if not p.is_dir():
        return None
    if preferred_filename:
        cand = p / preferred_filename
        if cand.is_file():
            return cand
    ggufs = sorted(p.glob("*.gguf"))
    return ggufs[0] if ggufs else None


def _gguf_tensor_to_owned_torch(tensor_info: Any, target_dtype: torch.dtype) -> torch.Tensor:
    """Convert a `gguf.ReaderTensor` into an owned CPU `torch.Tensor` with zero `mmap` aliasing."""
    from gguf import GGMLQuantizationType, dequantize

    t_type = getattr(tensor_info, "tensor_type", None)
    raw = tensor_info.data

    if t_type == GGMLQuantizationType.F32:
        arr = np.array(raw, dtype=np.float32, copy=True)
    elif t_type == GGMLQuantizationType.F16:
        arr = np.array(raw, dtype=np.float16, copy=True)
    elif t_type == GGMLQuantizationType.BF16:
        # BF16 is stored as raw uint8 bytes (2 bytes per element) in GGML reverse-axis order.
        # Viewing as uint16 yields the exact PyTorch element shape `(..., N)`.
        u16 = np.ascontiguousarray(raw, dtype=np.uint8).copy().view(np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).reshape(u16.shape)
    else:
        arr = np.array(dequantize(raw, t_type), dtype=np.float32, copy=True)

    t = torch.from_numpy(arr).contiguous().clone()
    del arr
    if t.is_floating_point() and t.dtype != target_dtype:
        t = t.to(dtype=target_dtype).contiguous().clone()
    return t


def _remap_gguf_key_to_oobleck(raw_name: str, expected_keys: set[str]) -> Optional[str]:
    """Map GGUF tensor naming variants to Diffusers `AutoencoderOobleck` state dict keys."""
    if raw_name in expected_keys:
        return raw_name

    # Common prefixes emitted by GGUF converters (`vae.`, `autoencoder.`, `model.`)
    candidates = [raw_name]
    for pfx in ("vae.", "autoencoder.", "model.", "oobleck."):
        if raw_name.startswith(pfx):
            candidates.append(raw_name[len(pfx):])

    # Snake1d / activation parameter aliases and weight_norm parametrizations aliases
    expanded = []
    for c in candidates:
        expanded.append(c)
        if ".parametrizations.weight.original0" in c:
            expanded.append(c.replace(".parametrizations.weight.original0", ".weight_g"))
        if ".parametrizations.weight.original1" in c:
            expanded.append(c.replace(".parametrizations.weight.original1", ".weight_v"))
        if ".weight_g" in c:
            expanded.append(c.replace(".weight_g", ".parametrizations.weight.original0"))
        if ".weight_v" in c:
            expanded.append(c.replace(".weight_v", ".parametrizations.weight.original1"))

    for c in expanded:
        if c in expected_keys:
            return c
    return None


def _reconstruct_weight_norm_tensor(
    weight_g: torch.Tensor,
    weight_v: torch.Tensor,
    expected_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Recompute dense weight tensor from weight_norm `(g, v)` if a target module expects `.weight`."""
    g = weight_g.float()
    v = weight_v.float()
    dim = 0
    norm_dims = tuple(i for i in range(v.ndim) if i != dim)
    v_norm = torch.linalg.vector_norm(v, dim=norm_dims, keepdim=True).clamp(min=1e-12)
    w = g * (v / v_norm)
    return w.reshape(expected_shape)


def _read_oobleck_config(
    gguf_path: Path,
    fallback_config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load `AutoencoderOobleck` config from sibling `config.json`, fallback config, or defaults."""
    for cand in (gguf_path.parent / "config.json", fallback_config_path):
        if cand is not None and cand.is_file():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                return {k: v for k, v in raw.items() if not k.startswith("_")}
            except Exception as exc:
                logger.warning("Could not parse VAE config %s (%s); trying fallback.", cand, exc)
    return dict(DEFAULT_OOBLECK_CONFIG)


def load_oobleck_from_gguf(
    gguf_path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    load_encoder: bool = True,
    load_decoder: bool = True,
    fallback_config_path: Optional[str | Path] = None,
    key_filter: Optional[Callable[[str], bool]] = None,
    tag: str = "gguf_oobleck_vae",
) -> AutoencoderOobleck:
    """Load an `AutoencoderOobleck` directly from a `.gguf` file into `device` with zero `mmap` leaks."""
    from accelerate.utils import set_module_tensor_to_device
    from gguf import GGUFReader

    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF VAE file not found: {path}")

    before = get_memory_snapshot(f"{tag}:load_start", device=device)
    init_cfg = _read_oobleck_config(path, Path(fallback_config_path) if fallback_config_path else None)

    with init_empty_weights():
        vae = AutoencoderOobleck(**init_cfg)

    expected_params = {n: p for n, p in vae.named_parameters()}
    expected_buffers = {n: b for n, b in vae.named_buffers()}
    expected_all = set(expected_params.keys()) | set(expected_buffers.keys())

    # Materialize all needed tensors into owned CPU memory, then immediately close/drop GGUFReader.
    owned_cpu: Dict[str, torch.Tensor] = {}
    wn_pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    skipped_unmapped = 0

    reader = GGUFReader(str(path), mode="r")
    try:
        for t_info in reader.tensors:
            raw_name = str(t_info.name)
            if not load_encoder and ("encoder." in raw_name):
                continue
            if not load_decoder and ("decoder." in raw_name):
                continue

            mapped = _remap_gguf_key_to_oobleck(raw_name, expected_all)
            if mapped is not None:
                if key_filter is not None and not key_filter(mapped):
                    continue
                owned_cpu[mapped] = _gguf_tensor_to_owned_torch(t_info, target_dtype=dtype)
                continue

            # Collect weight_norm `(weight_g, weight_v)` pairs in case target expects fused `.weight`
            clean = raw_name
            for pfx in ("vae.", "autoencoder.", "model.", "oobleck."):
                if clean.startswith(pfx):
                    clean = clean[len(pfx):]
            if clean.endswith(".weight_g") or clean.endswith(".weight_v"):
                stem = clean[:-2]  # -> `...weight`
                if stem in expected_params:
                    kind = clean[-1]  # 'g' or 'v'
                    wn_pairs.setdefault(stem, {})[kind] = _gguf_tensor_to_owned_torch(t_info, target_dtype=torch.float32)
                    continue
            skipped_unmapped += 1
    finally:
        # Immediately release numpy.memmap handles before transferring to CUDA
        del reader
        gc.collect()

    # Reconstruct any fused `.weight` tensors from collected `(weight_g, weight_v)` pairs
    for stem, pair in wn_pairs.items():
        if "g" in pair and "v" in pair and stem not in owned_cpu:
            if key_filter is None or key_filter(stem):
                target_shape = tuple(expected_params[stem].shape)
                w = _reconstruct_weight_norm_tensor(pair["g"], pair["v"], target_shape)
                owned_cpu[stem] = w.to(dtype=dtype).contiguous().clone()
    wn_pairs.clear()

    loaded_count = 0
    for key, cpu_tensor in list(owned_cpu.items()):
        target_dtype = dtype if cpu_tensor.is_floating_point() else cpu_tensor.dtype
        gpu_tensor = cpu_tensor.to(device=device, dtype=target_dtype, non_blocking=False)
        del cpu_tensor
        set_module_tensor_to_device(
            vae,
            key,
            device=device,
            value=gpu_tensor,
            dtype=target_dtype,
        )
        del gpu_tensor
        loaded_count += 1
    owned_cpu.clear()

    # Zero-fill any remaining untouched parameters/buffers still on meta (e.g., skipped encoder during decode)
    for name, param in list(vae.named_parameters()):
        if param.device.type == "meta":
            set_module_tensor_to_device(
                vae,
                name,
                device=device,
                value=torch.zeros(param.shape, device=device, dtype=dtype if param.is_floating_point() else param.dtype),
            )
    for name, buf in list(vae.named_buffers()):
        if buf.device.type == "meta":
            set_module_tensor_to_device(
                vae,
                name,
                device=device,
                value=torch.zeros(buf.shape, device=device, dtype=dtype if buf.is_floating_point() else buf.dtype),
            )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trim_windows_working_set()

    after = get_memory_snapshot(f"{tag}:load_end", device=device)
    logger.info(
        "Loaded GGUF Oobleck VAE [%s] from %s (%d tensors loaded, %d skipped) | "
        "RAM: %.1f -> %.1f MB | VRAM: %.1f -> %.1f MB",
        tag,
        path.name,
        loaded_count,
        skipped_unmapped,
        before.ram_rss_mb,
        after.ram_rss_mb,
        before.vram_allocated_mb,
        after.vram_allocated_mb,
    )
    enforce_vram_ceiling(tag, device=device)
    vae.eval()
    vae.requires_grad_(False)
    return vae
