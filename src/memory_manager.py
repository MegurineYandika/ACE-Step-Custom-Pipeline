"""Strict FP32 RAM Purge & Stage-Wise 8GB VRAM Lifecycle Manager.

Engineered for:
- CPU: AMD Ryzen 7 7435HS (8C / 16T -> OMP_NUM_THREADS=8, MKL_NUM_THREADS=8)
- GPU: NVIDIA RTX 4060 Mobile 8GB GDDR6 (Ada Lovelace sm_89, native bf16, 7.2 GB ceiling)
- RAM: 32GB DDR5 4800MHz (zero persistent FP32 checkpoint bloat via safetensors mmap + bf16 streaming)
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import struct
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Type, TypeVar

import psutil
import torch
from safetensors import safe_open as _hf_safe_open

logger = logging.getLogger("acestep.memory")

_SAFETENSORS_DTYPE_MAP: Dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPE_MAP["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPE_MAP["F8_E5M2"] = torch.float8_e5m2


class _DirectSafeTensorsReader:
    """Zero-mmap safetensors shard reader using `seek` + `readinto` + `torch.frombuffer`.

    Eliminates Windows `0xC0000005` access violations inside PyTorch `UntypedStorage.__getitem__`
    on >4 GB shards (e.g. `acestep-v15-xl-sft` 4.99 GB shards) and prevents Windows virtual-memory
    commit / `pagefile.sys` spikes caused by `MapViewOfFile`.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._fh = open(self._path, "rb")
        header_len_bytes = self._fh.read(8)
        if len(header_len_bytes) != 8:
            self._fh.close()
            raise EOFError(f"Invalid safetensors header in {self._path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_raw = self._fh.read(header_len)
        if len(header_raw) != header_len:
            self._fh.close()
            raise EOFError(f"Truncated safetensors header in {self._path}")
        raw_meta = json.loads(header_raw.decode("utf-8"))
        self._data_base = 8 + header_len
        self._tensors: Dict[str, Tuple[str, Tuple[int, ...], int, int]] = {}
        for k, v in raw_meta.items():
            if k == "__metadata__":
                continue
            offsets = v["data_offsets"]
            self._tensors[k] = (
                str(v["dtype"]),
                tuple(int(d) for d in v["shape"]),
                int(offsets[0]),
                int(offsets[1]),
            )

    def keys(self) -> List[str]:
        return list(self._tensors.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        dtype_str, shape, start, end = self._tensors[key]
        tdtype = _SAFETENSORS_DTYPE_MAP.get(dtype_str)
        if tdtype is None:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for key '{key}'")
        nbytes = end - start
        if nbytes <= 0:
            return torch.empty(shape, dtype=tdtype)
        self._fh.seek(self._data_base + start)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        read_total = 0
        while read_total < nbytes:
            n = self._fh.readinto(mv[read_total:])
            if not n:
                raise EOFError(f"Truncated safetensors shard {self._path} while reading '{key}'")
            read_total += n
        return torch.frombuffer(buf, dtype=tdtype).reshape(shape)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "_DirectSafeTensorsReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def safe_open(path: str | Path, framework: str = "pt", device: str = "cpu"):
    """Drop-in `safe_open` using zero-mmap direct I/O on Windows (prevents 0xC0000005 & pagefile spikes)."""
    if framework == "pt" and str(device) == "cpu":
        return _DirectSafeTensorsReader(path)
    return _hf_safe_open(str(path), framework=framework, device=device)

VRAM_CEILING_GB: float = 7.2
VRAM_CEILING_MB: float = VRAM_CEILING_GB * 1024.0
HARD_VRAM_CEILING_MB: float = 7372.0  # Strict 7.2 GB WDDM ceiling on 8 GB GPU
RESIDUAL_VRAM_TARGET_MB: float = 20.0  # Target post-purge residual allocated VRAM
DEFAULT_OMP_THREADS: int = 8

T = TypeVar("T", bound=torch.nn.Module)


@dataclass
class MemorySnapshot:
    """Point-in-time System RAM and GPU VRAM telemetry."""

    tag: str
    ram_rss_mb: float
    ram_vms_mb: float
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_peak_mb: float
    vram_ceiling_mb: float = VRAM_CEILING_MB

    @property
    def within_vram_ceiling(self) -> bool:
        return self.vram_peak_mb <= self.vram_ceiling_mb

    def to_dict(self) -> Dict[str, float | str | bool]:
        data = asdict(self)
        data["within_vram_ceiling"] = self.within_vram_ceiling
        return data

    def summary(self) -> str:
        status = "OK" if self.within_vram_ceiling else "EXCEEDED_CEILING"
        return (
            f"[{self.tag}] RAM RSS: {self.ram_rss_mb:.1f} MB | "
            f"VRAM Alloc: {self.vram_allocated_mb:.1f} MB | "
            f"VRAM Reserved: {self.vram_reserved_mb:.1f} MB | "
            f"VRAM Peak: {self.vram_peak_mb:.1f}/{self.vram_ceiling_mb:.1f} MB ({status})"
        )


def configure_hardware_environment(
    omp_threads: int = DEFAULT_OMP_THREADS,
    device_index: int = 0,
) -> Dict[str, object]:
    """Configure thread counts, CUDA allocator fragmentation control, and Ada Lovelace flags."""
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(omp_threads)
    if sys.platform != "win32":
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    torch.set_num_threads(omp_threads)
    try:
        torch.set_num_interop_threads(min(4, omp_threads))
    except RuntimeError:
        # Interop threads can only be configured once before parallel work starts.
        pass

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    info: Dict[str, object] = {
        "omp_num_threads": omp_threads,
        "mkl_num_threads": omp_threads,
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
        "cuda_available": torch.cuda.is_available(),
        "device_name": "cpu",
        "compute_capability": None,
        "bf16_supported": False,
        "total_vram_mb": 0.0,
        "vram_ceiling_mb": VRAM_CEILING_MB,
    }

    if torch.cuda.is_available():
        torch.cuda.set_device(device_index)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        props = torch.cuda.get_device_properties(device_index)
        major, minor = props.major, props.minor
        info.update(
            {
                "device_name": props.name,
                "compute_capability": f"sm_{major}{minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "total_vram_mb": round(props.total_memory / (1024**2), 1),
            }
        )
        logger.info(
            "Hardware configured: %s (%s, %.1f MB VRAM, bf16=%s, ceiling=%.1f GB) | CPU threads=%d",
            props.name,
            info["compute_capability"],
            info["total_vram_mb"],
            info["bf16_supported"],
            VRAM_CEILING_GB,
            omp_threads,
        )
    else:
        logger.warning("CUDA not available; running in CPU fallback mode.")

    return info


def get_memory_snapshot(tag: str = "snapshot", device: Optional[torch.device] = None) -> MemorySnapshot:
    """Capture current Process System RAM (RSS/VMS) and CUDA VRAM telemetry."""
    proc = psutil.Process(os.getpid())
    mem_info = proc.memory_info()
    ram_rss_mb = mem_info.rss / (1024**2)
    ram_vms_mb = mem_info.vms / (1024**2)

    if torch.cuda.is_available():
        dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
        vram_alloc_mb = torch.cuda.memory_allocated(dev) / (1024**2)
        vram_res_mb = torch.cuda.memory_reserved(dev) / (1024**2)
        vram_peak_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
    else:
        vram_alloc_mb = 0.0
        vram_res_mb = 0.0
        vram_peak_mb = 0.0

    return MemorySnapshot(
        tag=tag,
        ram_rss_mb=round(ram_rss_mb, 2),
        ram_vms_mb=round(ram_vms_mb, 2),
        vram_allocated_mb=round(vram_alloc_mb, 2),
        vram_reserved_mb=round(vram_res_mb, 2),
        vram_peak_mb=round(vram_peak_mb, 2),
    )


def reset_peak_vram_stats(device: Optional[torch.device] = None) -> None:
    """Reset CUDA peak memory counters before a benchmarked run."""
    if torch.cuda.is_available():
        dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


def trim_windows_working_set() -> bool:
    """Safely release unused C-runtime heap pages on Windows WITHOUT forcing pagefile spikes on C:.

    NOTE: Calling `EmptyWorkingSet` / `SetProcessWorkingSetSize(-1, -1)` unconditionally on
    Windows pushes live private pages out of physical RAM into `C:\\pagefile.sys`, which can
    fill a tight `C:` system drive and trigger `STATUS_COMMITMENT_LIMIT` / silent exit during
    Stage 2 DiT allocation. Instead, we call `ucrtbase._heapmin()` (which returns truly freed
    heap segments to the OS with zero pagefile pressure) and only trim working set when system
    drive free space is ample (>= 25 GB) and physical RAM is genuinely tight (< 4 GB available).
    """
    if sys.platform != "win32":
        return False

    trimmed = False
    try:
        ucrt = ctypes.CDLL("ucrtbase")
        ucrt._heapmin.restype = ctypes.c_int
        if ucrt._heapmin() == 0:
            trimmed = True
    except Exception as exc:
        logger.debug("ucrtbase._heapmin() failed: %s", exc)

    # Guard aggressive working-set eviction so we never force page-outs onto a nearly full C: drive
    try:
        import shutil

        avail_ram_gb = psutil.virtual_memory().available / (1024**3)
        sys_drive = os.environ.get("SystemDrive", "C:") + "\\"
        sys_free_gb = shutil.disk_usage(sys_drive).free / (1024**3)
        if avail_ram_gb >= 4.0 or sys_free_gb < 25.0:
            return trimmed
    except Exception:
        return trimmed

    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        size_t_neg1 = ctypes.c_size_t(-1)
        kernel32.SetProcessWorkingSetSize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        kernel32.SetProcessWorkingSetSize.restype = ctypes.c_int
        res = kernel32.SetProcessWorkingSetSize(handle, size_t_neg1, size_t_neg1)
        trimmed = bool(res) or trimmed
    except Exception as exc:
        logger.debug("SetProcessWorkingSetSize failed: %s", exc)

    return trimmed


def _strip_module_cuda_references(module: torch.nn.Module) -> None:
    """Aggressively detach parameters, buffers, hooks, block-offload states & custom CUDA attrs."""
    try:
        for sub in module.modules():
            if hasattr(sub, "release_block_offload") and callable(sub.release_block_offload):
                sub.release_block_offload()
    except Exception:
        pass
    try:
        module.to("meta")
    except Exception:
        pass
    try:
        for sub in module.modules():
            sub._forward_hooks.clear()
            sub._forward_pre_hooks.clear()
            sub._backward_hooks.clear()
            for p_name in list(sub._parameters.keys()):
                p_val = sub._parameters[p_name]
                if p_val is not None:
                    for q_attr in ("quant_state", "CB", "SCB", "state"):
                        if hasattr(p_val, q_attr):
                            try:
                                setattr(p_val, q_attr, None)
                            except Exception:
                                pass
                sub._parameters[p_name] = None
            if hasattr(sub, "state"):
                try:
                    sub.state = None
                except Exception:
                    pass
            for b_name in list(sub._buffers.keys()):
                sub._buffers[b_name] = None
            # Catch non-parameter attributes holding CUDA storage (e.g. weight_norm `.weight`, cached masks/RoPE)
            for attr_name, attr_val in list(sub.__dict__.items()):
                if isinstance(attr_val, torch.Tensor) and attr_val.device.type != "meta":
                    sub.__dict__[attr_name] = None
    except Exception:
        pass


def purge_memory(
    tag: str = "purge",
    *objects: object,
    device: Optional[torch.device] = None,
    log: bool = True,
    reset_peak: bool = False,
) -> Tuple[MemorySnapshot, MemorySnapshot]:
    """Strict teardown of CPU/GPU tensors, modules, cuBLAS workspaces, CUDA allocator & working set.

    Sequence:
      1. Strip CUDA storages/hooks from passed modules and clear container references.
      2. Run `gc.collect()` twice BEFORE touching CUDA cache APIs to break cyclic Python refs.
      3. Synchronize CUDA, clear cuBLAS workspaces (`_cuda_clearCublasWorkspaces`), call
         `torch.cuda.empty_cache()` and `torch.cuda.ipc_collect()`.
      4. Optionally reset peak memory stats ONLY when `reset_peak=True` (e.g. manual UI purge).
      5. Trim Windows working set and log both `memory_allocated()` and `memory_reserved()`.
    """
    before = get_memory_snapshot(f"{tag}:before", device=device)

    for obj in objects:
        if obj is None:
            continue
        if isinstance(obj, torch.nn.Module):
            _strip_module_cuda_references(obj)
        elif isinstance(obj, dict):
            obj.clear()
        elif isinstance(obj, (list, set)):
            obj.clear()

    # Drop local loop references before collecting.
    del objects

    # 1. Double garbage collection BEFORE touching CUDA cache APIs so cyclic Python refs release storage.
    gc.collect()
    gc.collect()

    # 2. Strict CUDA teardown sequence: synchronize -> clear cuBLAS workspaces -> empty_cache -> ipc_collect.
    if torch.cuda.is_available():
        dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
        try:
            torch.cuda.synchronize(dev)
        except Exception:
            pass
        try:
            torch._C._cuda_clearCublasWorkspaces()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if reset_peak:
            try:
                torch.cuda.reset_peak_memory_stats(dev)
            except Exception:
                pass

    trim_windows_working_set()
    after = get_memory_snapshot(f"{tag}:after", device=device)

    if log:
        ram_delta = after.ram_rss_mb - before.ram_rss_mb
        vram_alloc_delta = after.vram_allocated_mb - before.vram_allocated_mb
        vram_res_delta = after.vram_reserved_mb - before.vram_reserved_mb
        logger.info(
            "Memory Purge [%s] | RAM: %.1f -> %.1f MB (%+.1f MB) | "
            "VRAM Alloc: %.1f -> %.1f MB (%+.1f MB) | "
            "VRAM Reserved: %.1f -> %.1f MB (%+.1f MB) | Peak VRAM: %.1f MB",
            tag,
            before.ram_rss_mb,
            after.ram_rss_mb,
            ram_delta,
            before.vram_allocated_mb,
            after.vram_allocated_mb,
            vram_alloc_delta,
            before.vram_reserved_mb,
            after.vram_reserved_mb,
            vram_res_delta,
            after.vram_peak_mb,
        )

    return before, after


def enforce_vram_ceiling(tag: str = "check", device: Optional[torch.device] = None) -> MemorySnapshot:
    """Inspect VRAM usage and warn loudly if approaching or exceeding the 7.2 GB WDDM ceiling."""
    snap = get_memory_snapshot(tag, device=device)
    if not snap.within_vram_ceiling:
        logger.warning(
            "VRAM CEILING WARNING [%s]: Peak %.1f MB > Ceiling %.1f MB (7.2 GB). Triggering cache cleanup.",
            tag,
            snap.vram_peak_mb,
            snap.vram_ceiling_mb,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return snap


def find_safetensors_files(checkpoint_dir: str | Path) -> List[Path]:
    """Return sorted list of .safetensors files inside a HuggingFace/Diffusers checkpoint directory."""
    ckpt = Path(checkpoint_dir)
    if ckpt.is_file() and ckpt.suffix == ".safetensors":
        return [ckpt]
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt}")
    files = sorted(ckpt.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt}")
    return files


def stream_safetensors_to_module_bf16(
    module: torch.nn.Module,
    checkpoint_dir: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    key_filter: Optional[Callable[[str], bool]] = None,
    key_remap: Optional[Callable[[str], str]] = None,
    strict_keys: bool = False,
    tag: str = "mmap_load",
) -> Tuple[List[str], List[str]]:
    """Populate a meta-initialized nn.Module directly from safetensors mmap into bf16 on `device`.

    Guarantees ZERO full FP32 state_dict residency in System RAM:
    each tensor is memory-mapped individually, cast to `dtype` (bf16), transferred directly
    to `device`, assigned to the target parameter/buffer, and its CPU slice is immediately deleted.
    """
    from accelerate.utils import set_module_tensor_to_device

    before = get_memory_snapshot(f"{tag}:load_start", device=device)
    weight_files = find_safetensors_files(checkpoint_dir)

    expected_params = {name for name, _ in module.named_parameters()}
    expected_buffers = {name for name, _ in module.named_buffers()}
    expected_all = expected_params | expected_buffers
    loaded_keys: set[str] = set()
    unexpected_keys: List[str] = []

    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if key_filter is not None and not key_filter(raw_key):
                    continue
                target_key = key_remap(raw_key) if key_remap is not None else raw_key
                if target_key not in expected_all:
                    unexpected_keys.append(target_key)
                    continue

                # Materialize into owned CPU memory before leaving safe_open (prevents Windows 0xC0000005)
                tensor_cpu = f.get_tensor(raw_key).contiguous().clone()
                target_dtype = dtype if tensor_cpu.is_floating_point() else tensor_cpu.dtype
                tensor_gpu = tensor_cpu.to(device=device, dtype=target_dtype, non_blocking=False)
                if tensor_gpu.device.type == "cpu":
                    tensor_gpu = tensor_gpu.contiguous().clone()
                del tensor_cpu

                set_module_tensor_to_device(
                    module,
                    target_key,
                    device=device,
                    value=tensor_gpu,
                    dtype=target_dtype,
                )
                del tensor_gpu
                loaded_keys.add(target_key)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Re-initialize computed non-persistent buffers (e.g. Qwen3RotaryEmbedding.inv_freq,
    # ResidualFSQ implicit_codebook/_levels/_basis) before falling back to zero-fill.
    for sub in module.modules():
        if hasattr(sub, "reinit_computed_buffers") and callable(sub.reinit_computed_buffers):
            sub.reinit_computed_buffers(device=device, dtype=dtype)
        elif hasattr(sub, "rope_init_fn") and hasattr(sub, "inv_freq") and hasattr(sub, "config"):
            inv_freq, attn_scale = sub.rope_init_fn(sub.config, device)
            sub.register_buffer("inv_freq", inv_freq.to(device=device, dtype=torch.float32), persistent=False)
            if hasattr(sub, "attention_scaling"):
                sub.attention_scaling = attn_scale

    # Materialize any remaining non-persistent buffers still on meta (e.g. hann windows).
    missing_keys = sorted(expected_all - loaded_keys)
    for buf_name in list(missing_keys):
        if buf_name in expected_buffers:
            parts = buf_name.split(".")
            parent = module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            buf = parent._buffers.get(parts[-1])
            if buf is not None and buf.device.type == "meta":
                parent._buffers[parts[-1]] = torch.zeros(
                    buf.shape,
                    device=device,
                    dtype=dtype if buf.is_floating_point() else buf.dtype,
                )

    if strict_keys:
        missing_params = sorted(expected_params - loaded_keys)
        if missing_params:
            raise RuntimeError(
                f"[{tag}] Missing {len(missing_params)} parameters during mmap bf16 load: "
                f"{missing_params[:10]}"
            )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trim_windows_working_set()

    after = get_memory_snapshot(f"{tag}:load_end", device=device)
    logger.info(
        "Streamed bf16 mmap [%s] (%d tensors) | RAM: %.1f -> %.1f MB | VRAM: %.1f -> %.1f MB",
        tag,
        len(loaded_keys),
        before.ram_rss_mb,
        after.ram_rss_mb,
        before.vram_allocated_mb,
        after.vram_allocated_mb,
    )
    enforce_vram_ceiling(tag, device=device)
    return missing_keys, unexpected_keys


def _reinit_non_persistent_buffers(module: torch.nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    """Re-initialize computed non-persistent buffers (RoPE inv_freq, ResidualFSQ buffers)."""
    for sub in module.modules():
        if hasattr(sub, "reinit_computed_buffers") and callable(sub.reinit_computed_buffers):
            sub.reinit_computed_buffers(device=device, dtype=dtype)
        elif hasattr(sub, "rope_init_fn") and hasattr(sub, "inv_freq") and hasattr(sub, "config"):
            inv_freq, attn_scale = sub.rope_init_fn(sub.config, device)
            sub.register_buffer("inv_freq", inv_freq.to(device=device, dtype=torch.float32), persistent=False)
            if hasattr(sub, "attention_scaling"):
                sub.attention_scaling = attn_scale


def stream_safetensors_to_module_fp8(
    module: torch.nn.Module,
    checkpoint_dir: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    quant_prefixes: Tuple[str, ...] = ("model.layers.", "decoder.layers."),
    key_filter: Optional[Callable[[str], bool]] = None,
    key_remap: Optional[Callable[[str], str]] = None,
    tag: str = "mmap_fp8_load",
) -> Tuple[List[str], List[str]]:
    """Stream safetensors shards directly into per-channel FP8 E4M3FN (W8A16) Linear layers on `device`.

    - Materializes every tensor via `.contiguous().clone()` INSIDE `with safe_open(...)` to
      prevent Windows `0xC0000005` `mmap` access violations, and runs `gc.collect()` +
      `torch.cuda.empty_cache()` after each shard.
    - Quantizes all `nn.Linear` layers matching `quant_prefixes` into `FP8W8A16Linear`
      (1 byte/param + per-channel BF16 scale), keeping embeddings, RMSNorms, and I/O projections
      in exact `dtype` (BF16) for zero codebook logit distortion.
    """
    from accelerate.utils import set_module_tensor_to_device
    from src.models.dit_v15 import FP8W8A16Linear

    before = get_memory_snapshot(f"{tag}:load_start", device=device)
    weight_files = find_safetensors_files(checkpoint_dir)

    linear_targets: Dict[str, Tuple[torch.nn.Module, str, torch.nn.Linear]] = {}
    for mod_name, mod in module.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(mod_name.startswith(pfx) for pfx in quant_prefixes):
            parent_name, attr_name = mod_name.rsplit(".", 1)
            parent_mod = module.get_submodule(parent_name)
            linear_targets[mod_name] = (parent_mod, attr_name, mod)

    expected_all = {n for n, _ in module.named_parameters()} | {n for n, _ in module.named_buffers()}
    key_to_file: Dict[str, Tuple[Path, str]] = {}
    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if key_filter is not None and not key_filter(raw_key):
                    continue
                target_key = key_remap(raw_key) if key_remap is not None else raw_key
                key_to_file[target_key] = (wf, raw_key)

    loaded_keys: set[str] = set()
    unexpected_keys: List[str] = []
    consumed_biases: set[str] = set()
    quantized_count = 0

    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if key_filter is not None and not key_filter(raw_key):
                    continue
                target_key = key_remap(raw_key) if key_remap is not None else raw_key
                if target_key in consumed_biases:
                    continue
                if target_key not in expected_all:
                    unexpected_keys.append(target_key)
                    continue

                if target_key.endswith(".weight"):
                    mod_name = target_key[:-7]
                    if mod_name in linear_targets:
                        parent_mod, attr_name, _orig_lin = linear_targets[mod_name]
                        w_cpu = f.get_tensor(raw_key).contiguous().clone()
                        bias_key = f"{mod_name}.bias"
                        b_cpu: Optional[torch.Tensor] = None
                        if bias_key in key_to_file:
                            b_wf, b_raw = key_to_file[bias_key]
                            if b_wf == wf:
                                b_cpu = f.get_tensor(b_raw).contiguous().clone()
                            else:
                                with safe_open(str(b_wf), framework="pt", device="cpu") as bf:
                                    b_cpu = bf.get_tensor(b_raw).contiguous().clone()
                            consumed_biases.add(bias_key)
                            loaded_keys.add(bias_key)

                        q_mod = FP8W8A16Linear.from_weight_tensor(
                            w_cpu,
                            bias=b_cpu,
                            device=device,
                            compute_dtype=dtype,
                        )
                        del w_cpu, b_cpu
                        setattr(parent_mod, attr_name, q_mod)
                        loaded_keys.add(target_key)
                        quantized_count += 1
                        continue

                tensor_cpu = f.get_tensor(raw_key).contiguous().clone()
                target_dtype = dtype if tensor_cpu.is_floating_point() else tensor_cpu.dtype
                tensor_gpu = tensor_cpu.to(device=device, dtype=target_dtype, non_blocking=False)
                if tensor_gpu.device.type == "cpu":
                    tensor_gpu = tensor_gpu.contiguous().clone()
                del tensor_cpu
                set_module_tensor_to_device(
                    module,
                    target_key,
                    device=device,
                    value=tensor_gpu,
                    dtype=target_dtype,
                )
                del tensor_gpu
                loaded_keys.add(target_key)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _reinit_non_persistent_buffers(module, device=device, dtype=dtype)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trim_windows_working_set()

    after = get_memory_snapshot(f"{tag}:load_end", device=device)
    logger.info(
        "Streamed fp8_w8a16 mmap [%s] (%d tensors, %d FP8 E4M3FN linear layers) | "
        "RAM: %.1f -> %.1f MB | VRAM: %.1f -> %.1f MB",
        tag,
        len(loaded_keys),
        quantized_count,
        before.ram_rss_mb,
        after.ram_rss_mb,
        before.vram_allocated_mb,
        after.vram_allocated_mb,
    )
    enforce_vram_ceiling(tag, device=device)
    return sorted(expected_all - loaded_keys), unexpected_keys


def stream_safetensors_to_dit_with_mode(
    module: torch.nn.Module,
    checkpoint_dir: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    render_mode: str = "bf16",
    key_filter: Optional[Callable[[str], bool]] = None,
    tag: str = "stage2_dit_stream",
) -> Tuple[List[str], List[str]]:
    """Stream DiT `decoder.*` weights directly from safetensors mmap using the chosen render mode.

    Supported `render_mode` values:
      - `"bf16"`               : Native bf16 directly on CUDA (fast, exact, for 2B on 8 GB VRAM).
      - `"int8"`               : Per-channel INT8 weight-only for `decoder.layers.*` Linear layers
                                 (~50% VRAM, pure PyTorch, ideal default for 4B XL on 8 GB VRAM).
      - `"nf4"`                : 4-bit NF4 via `bitsandbytes` for `decoder.layers.*` Linear layers
                                 (~2.6 GB VRAM for 4B XL).
      - `"bf16_block_offload"` : Exact `bf16` weights stored in pinned CPU RAM (~7.5 GB of 32 GB)
                                 streamed through 2 reusable CUDA layer slots (< 2.2 GB Peak VRAM).
    """
    mode = (render_mode or "bf16").strip().lower()
    if mode == "bf16":
        return stream_safetensors_to_module_bf16(
            module,
            checkpoint_dir=checkpoint_dir,
            device=device,
            dtype=dtype,
            key_filter=key_filter,
            strict_keys=False,
            tag=tag,
        )
    if mode == "fp8":
        return stream_safetensors_to_module_fp8(
            module,
            checkpoint_dir=checkpoint_dir,
            device=device,
            dtype=dtype,
            quant_prefixes=("decoder.layers.",),
            key_filter=key_filter,
            tag=tag,
        )

    from accelerate.utils import set_module_tensor_to_device

    before = get_memory_snapshot(f"{tag}:load_start", device=device)
    weight_files = find_safetensors_files(checkpoint_dir)

    if mode == "bf16_block_offload":
        num_layers = len(module.decoder.layers)
        pinned_layer_states: List[Dict[str, torch.Tensor]] = [{} for _ in range(num_layers)]
        expected_all = {n for n, _ in module.named_parameters()} | {n for n, _ in module.named_buffers()}
        loaded_keys: set[str] = set()
        unexpected_keys: List[str] = []
        use_pin = device.type == "cuda" and torch.cuda.is_available()

        for wf in weight_files:
            with safe_open(str(wf), framework="pt", device="cpu") as f:
                for raw_key in f.keys():
                    if key_filter is not None and not key_filter(raw_key):
                        continue
                    if raw_key not in expected_all:
                        unexpected_keys.append(raw_key)
                        continue
                    tensor_cpu = f.get_tensor(raw_key).contiguous().clone()
                    target_dtype = dtype if tensor_cpu.is_floating_point() else tensor_cpu.dtype

                    if raw_key.startswith("decoder.layers."):
                        parts = raw_key.split(".", 3)  # ['decoder', 'layers', idx, sub_param]
                        layer_idx = int(parts[2])
                        sub_param = parts[3]
                        t_host = tensor_cpu.to(device="cpu", dtype=target_dtype).contiguous().clone()
                        del tensor_cpu
                        if use_pin:
                            t_host = t_host.pin_memory()
                        pinned_layer_states[layer_idx][sub_param] = t_host
                        loaded_keys.add(raw_key)
                    else:
                        tensor_gpu = tensor_cpu.to(device=device, dtype=target_dtype, non_blocking=False)
                        if tensor_gpu.device.type == "cpu":
                            tensor_gpu = tensor_gpu.contiguous().clone()
                        del tensor_cpu
                        set_module_tensor_to_device(
                            module,
                            raw_key,
                            device=device,
                            value=tensor_gpu,
                            dtype=target_dtype,
                        )
                        del tensor_gpu
                        loaded_keys.add(raw_key)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _reinit_non_persistent_buffers(module, device=device, dtype=dtype)
        module.decoder.setup_block_offload(pinned_layer_states, device=device, dtype=dtype)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        after = get_memory_snapshot(f"{tag}:load_end", device=device)
        logger.info(
            "Streamed bf16_block_offload mmap [%s] (%d tensors, %d layers pinned) | "
            "RAM: %.1f -> %.1f MB | VRAM: %.1f -> %.1f MB",
            tag,
            len(loaded_keys),
            num_layers,
            before.ram_rss_mb,
            after.ram_rss_mb,
            before.vram_allocated_mb,
            after.vram_allocated_mb,
        )
        enforce_vram_ceiling(tag, device=device)
        return sorted(expected_all - loaded_keys), unexpected_keys

    if mode not in ("int8", "nf4"):
        raise ValueError(
            f"Unsupported DiT render_mode '{render_mode}'. Valid: 'bf16', 'int8', 'nf4', 'bf16_block_offload'."
        )

    bnb = None
    use_fused_bnb_int8 = False
    if mode == "nf4":
        try:
            import bitsandbytes as bnb  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "4-bit NF4 render mode requires `bitsandbytes`. Install with `pip install bitsandbytes`."
            ) from exc
        if device.type != "cuda":
            raise RuntimeError("4-bit NF4 render mode requires a CUDA GPU.")
    elif mode == "int8" and device.type == "cuda":
        try:
            import bitsandbytes as bnb  # type: ignore[no-redef]
            if hasattr(bnb.nn, "Linear8bitLt") and hasattr(bnb.nn, "Int8Params"):
                use_fused_bnb_int8 = True
        except Exception:
            bnb = None
            use_fused_bnb_int8 = False

    from src.models.dit_v15 import FusedBnbInt8Linear, Int8WeightOnlyLinear

    # Locate all nn.Linear submodules inside `decoder.layers.*` for tensor-by-tensor quantization
    linear_targets: Dict[str, Tuple[torch.nn.Module, str, torch.nn.Linear]] = {}
    for mod_name, mod in module.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod_name.startswith("decoder.layers."):
            parent_name, attr_name = mod_name.rsplit(".", 1)
            parent_mod = module.get_submodule(parent_name)
            linear_targets[mod_name] = (parent_mod, attr_name, mod)

    expected_all = {n for n, _ in module.named_parameters()} | {n for n, _ in module.named_buffers()}
    # Lightweight header index to look up optional `.bias` keys across shards without loading weights
    key_to_file: Dict[str, Path] = {}
    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if key_filter is None or key_filter(raw_key):
                    key_to_file[raw_key] = wf

    loaded_keys = set()
    unexpected_keys = []
    consumed_biases: set[str] = set()
    quantized_count = 0

    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if key_filter is not None and not key_filter(raw_key):
                    continue
                if raw_key in consumed_biases:
                    continue
                if raw_key not in expected_all:
                    unexpected_keys.append(raw_key)
                    continue

                if raw_key.endswith(".weight"):
                    mod_name = raw_key[:-7]
                    if mod_name in linear_targets:
                        parent_mod, attr_name, orig_lin = linear_targets[mod_name]
                        w_cpu = f.get_tensor(raw_key).contiguous().clone()
                        bias_key = f"{mod_name}.bias"
                        b_cpu: Optional[torch.Tensor] = None
                        if bias_key in key_to_file:
                            if key_to_file[bias_key] == wf:
                                b_cpu = f.get_tensor(bias_key).contiguous().clone()
                            else:
                                with safe_open(str(key_to_file[bias_key]), framework="pt", device="cpu") as bf:
                                    b_cpu = bf.get_tensor(bias_key).contiguous().clone()
                            consumed_biases.add(bias_key)
                            loaded_keys.add(bias_key)

                        if mode == "int8":
                            if use_fused_bnb_int8:
                                q_mod = FusedBnbInt8Linear.from_weight_tensor(
                                    w_cpu,
                                    bias=b_cpu,
                                    device=device,
                                    threshold=6.0,
                                )
                            else:
                                q_mod = Int8WeightOnlyLinear.from_weight_tensor(
                                    w_cpu,
                                    bias=b_cpu,
                                    device=device,
                                    compute_dtype=dtype,
                                )
                        else:
                            l4 = bnb.nn.Linear4bit(
                                orig_lin.in_features,
                                orig_lin.out_features,
                                bias=(b_cpu is not None),
                                compute_dtype=dtype,
                                compress_statistics=True,
                                quant_type="nf4",
                            )
                            l4.weight = bnb.nn.Params4bit(
                                w_cpu.to(dtype=dtype).contiguous(),
                                requires_grad=False,
                                quant_type="nf4",
                                compress_statistics=True,
                            )
                            if b_cpu is not None:
                                l4.bias = torch.nn.Parameter(
                                    b_cpu.to(dtype=dtype).contiguous(),
                                    requires_grad=False,
                                )
                            q_mod = l4.to(device)
                        del w_cpu, b_cpu
                        setattr(parent_mod, attr_name, q_mod)
                        loaded_keys.add(raw_key)
                        quantized_count += 1
                        continue

                # Non-quantized parameter/buffer (norms, proj_in, proj_out, time_embed, condition_embedder, scale_shift_table)
                tensor_cpu = f.get_tensor(raw_key).contiguous().clone()
                target_dtype = dtype if tensor_cpu.is_floating_point() else tensor_cpu.dtype
                tensor_gpu = tensor_cpu.to(device=device, dtype=target_dtype, non_blocking=False)
                if tensor_gpu.device.type == "cpu":
                    tensor_gpu = tensor_gpu.contiguous().clone()
                del tensor_cpu
                set_module_tensor_to_device(
                    module,
                    raw_key,
                    device=device,
                    value=tensor_gpu,
                    dtype=target_dtype,
                )
                del tensor_gpu
                loaded_keys.add(raw_key)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _reinit_non_persistent_buffers(module, device=device, dtype=dtype)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trim_windows_working_set()

    after = get_memory_snapshot(f"{tag}:load_end", device=device)
    kernel_label = (
        "fused_bnb_int8" if (mode == "int8" and use_fused_bnb_int8)
        else ("fused_torch_int_mm" if mode == "int8" else mode)
    )
    logger.info(
        "Streamed %s mmap [%s] (%d tensors, %d quantized linear layers) | "
        "RAM: %.1f -> %.1f MB | VRAM: %.1f -> %.1f MB",
        kernel_label,
        tag,
        len(loaded_keys),
        quantized_count,
        before.ram_rss_mb,
        after.ram_rss_mb,
        before.vram_allocated_mb,
        after.vram_allocated_mb,
    )
    enforce_vram_ceiling(tag, device=device)
    return sorted(expected_all - loaded_keys), unexpected_keys


def bf16_autocast_context(device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Return `torch.amp.autocast('cuda', dtype=torch.bfloat16)` when running BF16 on CUDA."""
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@contextmanager
def stage_memory_guard(stage_name: str, device: Optional[torch.device] = None):
    """Context manager logging RAM/VRAM around a pipeline stage and ensuring cleanup on exit."""
    entry = get_memory_snapshot(f"{stage_name}:enter", device=device)
    logger.info("Entering Stage %s", entry.summary())
    try:
        yield entry
    finally:
        enforce_vram_ceiling(f"{stage_name}:exit", device=device)
        purge_memory(f"{stage_name}:exit", device=device, log=True)


@dataclass
class StageVRAMRecord:
    """Per-stage GPU/RAM memory telemetry captured with 7,372 MB ceiling enforcement."""

    stage_name: str
    peak_vram_mb: float
    post_purge_vram_mb: float
    post_purge_reserved_mb: float
    post_purge_ram_mb: float
    within_ceiling: bool
    within_residual_target: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def reset_stage_peak_vram(device: Optional[torch.device] = None) -> None:
    """Reset CUDA peak memory statistics at the start of a pipeline stage."""
    reset_peak_vram_stats(device=device)


def get_stage_peak_vram_mb(
    stage_name: str,
    device: Optional[torch.device] = None,
    ceiling_mb: float = HARD_VRAM_CEILING_MB,
) -> float:
    """Read `torch.cuda.max_memory_allocated()` in MB and warn if > 7,372 MB."""
    if not torch.cuda.is_available():
        return 0.0
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
    torch.cuda.synchronize(dev)
    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024.0**2), 2)
    if peak_mb > ceiling_mb:
        logger.warning(
            "HARD VRAM CEILING EXCEEDED [%s]: Peak %.1f MB > %.1f MB (7.2 GB hard limit)!",
            stage_name,
            peak_mb,
            ceiling_mb,
        )
    return peak_mb


def strict_stage_purge(
    stage_name: str,
    *objects: object,
    device: Optional[torch.device] = None,
    ceiling_mb: float = HARD_VRAM_CEILING_MB,
    residual_target_mb: float = RESIDUAL_VRAM_TARGET_MB,
) -> StageVRAMRecord:
    """Tear down stage objects, purge CUDA/RAM, and verify `< 20 MB` residual VRAM."""
    peak_mb = get_stage_peak_vram_mb(stage_name, device=device, ceiling_mb=ceiling_mb)
    _before, after = purge_memory(stage_name, *objects, device=device, log=True, reset_peak=False)
    peak_mb = max(peak_mb, after.vram_peak_mb)
    within_ceiling = peak_mb <= ceiling_mb
    within_residual = after.vram_allocated_mb <= residual_target_mb

    if not within_ceiling:
        logger.warning(
            "VRAM ASSERTION WARNING [%s]: peak_vram_mb=%.1f MB exceeded %.1f MB ceiling.",
            stage_name,
            peak_mb,
            ceiling_mb,
        )
    if not within_residual:
        logger.warning(
            "RESIDUAL VRAM WARNING [%s]: post_purge_vram_mb=%.1f MB > target %.1f MB.",
            stage_name,
            after.vram_allocated_mb,
            residual_target_mb,
        )
    else:
        logger.info(
            "Stage Purge Verified [%s] | Peak VRAM: %.1f/%.1f MB (%s) | Residual VRAM: %.1f MB (< %.0f MB OK)",
            stage_name,
            peak_mb,
            ceiling_mb,
            "OK" if within_ceiling else "EXCEEDED",
            after.vram_allocated_mb,
            residual_target_mb,
        )

    return StageVRAMRecord(
        stage_name=stage_name,
        peak_vram_mb=round(peak_mb, 2),
        post_purge_vram_mb=round(after.vram_allocated_mb, 2),
        post_purge_reserved_mb=round(after.vram_reserved_mb, 2),
        post_purge_ram_mb=round(after.ram_rss_mb, 2),
        within_ceiling=within_ceiling,
        within_residual_target=within_residual,
    )
