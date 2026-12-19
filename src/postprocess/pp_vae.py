"""Stage 3B Optional Post-Process VAE Refiner (`HOT-Step-CPP-PP-VAE`, Safetensors + GGUF).

Performs a VRAM-isolated chunked **audio -> encode -> decode -> audio** round-trip on the
48 kHz stereo output produced by Stage 3A (`Oobleck` / `ScragVAE`) with configurable
dry/wet blending (`mix` in `[0.0, 1.0]`). Runs strictly AFTER Stage 3A VRAM has been
purged to `0.0 MB` and BEFORE Stage 3C `Studio Mix Polish` / `htdemucs_6s` mastering.

Supports both `.safetensors` + `config.json` and `.gguf` (`pp-vae-F32.gguf`,
`pp-vae-F16.gguf`, `pp-vae-BF16.gguf`) from `scragnog/HOT-Step-CPP-PP-VAE`.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import torchaudio.functional as TAF

from src.memory_manager import StageVRAMRecord, reset_stage_peak_vram, strict_stage_purge
from src.models.acoustic import AcousticVAEV15
from src.models.gguf_vae_loader import find_gguf_file

logger = logging.getLogger("acestep.postprocess.pp_vae")

HOTSTEP_PP_VAE_REPO = "scragnog/HOT-Step-CPP-PP-VAE"
PP_VAE_VARIANT_FILES = {
    "hotstep_pp_vae_f32": "pp-vae-F32.gguf",
    "hotstep_pp_vae_f16": "pp-vae-F16.gguf",
    "hotstep_pp_vae_bf16": "pp-vae-BF16.gguf",
}
ALLOWED_PP_VAE_VARIANTS: Tuple[str, ...] = (
    "none",
    "hotstep_pp_vae_f32",
    "hotstep_pp_vae_f16",
    "safetensors",
)


@dataclass
class PPVAEResult:
    """Output metadata from Stage 3B Post-Process VAE round-trip refinement."""

    waveform: torch.Tensor
    applied: bool
    variant: str
    mix: float
    model_path: Optional[str] = None
    elapsed_sec: float = 0.0
    vram: Optional[StageVRAMRecord] = None
    reason: str = ""


class PostProcessVAERefiner:
    """Ephemeral Stage 3B audio->encode->decode->audio refiner with strict 0.0 MB VRAM purge."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        chunk_seconds: float = 15.0,
        overlap_seconds: float = 1.0,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = dtype
        self.chunk_seconds = max(4.0, float(chunk_seconds))
        self.overlap_seconds = max(0.25, float(overlap_seconds))

    def _detect_model_sr(self, default_sr: int = 48000) -> int:
        cfg_dir = self.checkpoint_path.parent if self.checkpoint_path.is_file() else self.checkpoint_path
        cfg_file = cfg_dir / "config.json"
        if cfg_file.is_file():
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                sr = int(raw.get("sampling_rate") or default_sr)
                if sr > 0:
                    return sr
            except Exception:
                pass
        return default_sr

    @torch.inference_mode()
    def refine_waveform(
        self,
        waveform_48k: torch.Tensor,
        sample_rate: int = 48000,
        mix: float = 1.0,
        variant_label: str = "hotstep_pp_vae_f32",
    ) -> PPVAEResult:
        """Run chunked overlap-discard round-trip refinement and purge VRAM back to 0.0 MB."""
        mix_eff = max(0.0, min(1.0, float(mix)))
        if mix_eff <= 0.0:
            return PPVAEResult(
                waveform=waveform_48k,
                applied=False,
                variant=variant_label,
                mix=0.0,
                reason="mix_zero_bypass",
            )

        # Resolve usable weights file/dir
        has_sf = self.checkpoint_path.is_dir() and any(self.checkpoint_path.glob("*.safetensors"))
        gguf_file = None if has_sf else find_gguf_file(self.checkpoint_path)
        if not has_sf and gguf_file is None:
            logger.warning(
                "Stage 3B PP-VAE weights not found at '%s'; bypassing safely.",
                self.checkpoint_path,
            )
            return PPVAEResult(
                waveform=waveform_48k,
                applied=False,
                variant=variant_label,
                mix=mix_eff,
                reason="weights_missing_bypass",
            )

        load_target = gguf_file if gguf_file is not None else self.checkpoint_path
        t0 = time.perf_counter()
        reset_stage_peak_vram(self.device)

        dry_cpu = waveform_48k.detach().cpu().to(dtype=torch.float32).contiguous()
        if dry_cpu.ndim == 1:
            dry_cpu = dry_cpu.unsqueeze(0).repeat(2, 1)
        elif dry_cpu.shape[0] == 1:
            dry_cpu = dry_cpu.repeat(2, 1)
        orig_len = int(dry_cpu.shape[-1])

        model_sr = self._detect_model_sr(default_sr=sample_rate)
        work_wav = TAF.resample(dry_cpu, sample_rate, model_sr) if model_sr != sample_rate else dry_cpu
        hop = AcousticVAEV15.UPSAMPLE_FACTOR
        rem = work_wav.shape[-1] % hop
        pad_tail = (hop - rem) if rem != 0 else 0
        if pad_tail > 0:
            work_wav = F.pad(work_wav, (0, pad_tail))

        total_samples = int(work_wav.shape[-1])
        core_samples = int(round(self.chunk_seconds * model_sr / hop)) * hop
        ovl_samples = int(round(self.overlap_seconds * model_sr / hop)) * hop

        vae_helper = AcousticVAEV15(load_target, device=self.device, dtype=self.dtype)
        vae_mod = None
        wet_chunks = []
        vram_rec: Optional[StageVRAMRecord] = None
        try:
            logger.info(
                "Stage 3B PP-VAE [%s] loading %s (sr=%d Hz, mix=%.2f, chunk=%.1fs)...",
                variant_label,
                load_target.name,
                model_sr,
                mix_eff,
                self.chunk_seconds,
            )
            vae_mod = vae_helper._load_oobleck_bf16(
                load_encoder=True,
                load_decoder=True,
                load_dtype=torch.float32,
            )
            with torch.amp.autocast("cuda", enabled=False):
                for c_start in range(0, total_samples, core_samples):
                    c_end = min(total_samples, c_start + core_samples)
                    w_start = max(0, c_start - ovl_samples)
                    w_end = min(total_samples, c_end + ovl_samples)
                    seg = work_wav[:, w_start:w_end].unsqueeze(0).to(device=self.device, dtype=torch.float32)
                    enc_out = vae_mod.encode(seg)
                    dist = enc_out.latent_dist
                    z = dist.mode() if hasattr(dist, "mode") else dist.mean
                    dec = vae_mod.decode(z).sample[0].detach().cpu().float()
                    del seg, enc_out, dist, z

                    trim_l = c_start - w_start
                    trim_r = trim_l + (c_end - c_start)
                    wet_chunks.append(dec[:, trim_l:trim_r].contiguous())
                    del dec
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            if vae_mod is not None:
                try:
                    vae_mod.to("cpu")
                except Exception:
                    pass
            vram_rec = strict_stage_purge("stage3b_pp_vae", vae_mod, device=self.device)
            del vae_mod, vae_helper

        wet_wav = torch.cat(wet_chunks, dim=-1)
        wet_chunks.clear()
        if pad_tail > 0 and wet_wav.shape[-1] > pad_tail:
            wet_wav = wet_wav[:, :-pad_tail].contiguous()
        if model_sr != sample_rate:
            wet_wav = TAF.resample(wet_wav, model_sr, sample_rate)
        if wet_wav.shape[-1] > orig_len:
            wet_wav = wet_wav[:, :orig_len].contiguous()
        elif wet_wav.shape[-1] < orig_len:
            wet_wav = F.pad(wet_wav, (0, orig_len - wet_wav.shape[-1]))

        blended = ((1.0 - mix_eff) * dry_cpu + mix_eff * wet_wav).contiguous()
        peak = float(blended.abs().max().item())
        if peak > 1.0:
            blended = blended / peak
        del dry_cpu, wet_wav, work_wav

        elapsed = round(time.perf_counter() - t0, 4)
        logger.info(
            "Stage 3B PP-VAE Complete [%s | mix=%.2f] in %.2fs | Peak VRAM: %.1f MB | Residual: %.1f MB",
            variant_label,
            mix_eff,
            elapsed,
            vram_rec.peak_vram_mb if vram_rec else 0.0,
            vram_rec.post_purge_vram_mb if vram_rec else 0.0,
        )
        return PPVAEResult(
            waveform=blended,
            applied=True,
            variant=variant_label,
            mix=mix_eff,
            model_path=str(load_target),
            elapsed_sec=elapsed,
            vram=vram_rec,
            reason="applied",
        )


def resolve_pp_vae_checkpoint(
    checkpoints_root: str | Path,
    pp_vae_variant: str,
    pp_vae_dir: Optional[str] = None,
    allow_download: bool = True,
) -> Optional[Path]:
    """Resolve (and optionally lazy-download) `HOT-Step-CPP-PP-VAE` checkpoint path."""
    variant = (pp_vae_variant or "none").strip().lower()
    if variant == "none" and not pp_vae_dir:
        return None
    if pp_vae_dir:
        p = Path(pp_vae_dir)
        return p if p.exists() else None

    target_dir = Path(checkpoints_root) / "pp_vae"
    if variant == "safetensors":
        if target_dir.is_dir() and any(target_dir.glob("*.safetensors")):
            return target_dir
        return None

    fname = PP_VAE_VARIANT_FILES.get(variant)
    if fname is None:
        return None
    fpath = target_dir / fname
    if fpath.is_file():
        return fpath
    if not allow_download:
        return None

    try:
        from huggingface_hub import hf_hub_download

        target_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Lazy-downloading HOT-Step-CPP-PP-VAE (%s/%s) -> %s", HOTSTEP_PP_VAE_REPO, fname, fpath)
        downloaded = hf_hub_download(
            repo_id=HOTSTEP_PP_VAE_REPO,
            filename=fname,
            local_dir=str(target_dir),
        )
        return Path(downloaded)
    except Exception as exc:
        logger.warning("Failed to download PP-VAE (%s): %s; Stage 3B will bypass safely.", fname, exc)
        return None
