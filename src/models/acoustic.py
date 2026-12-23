"""ACE-Step 1.5 Acoustic VAE (`AutoencoderOobleck`, 48 kHz Stereo <-> 25 Hz 64-ch Latents).

Stage-isolated bf16 streaming for 8 GB VRAM:
- `encode_audio_to_latents`: loads ONLY `encoder.*` weights of `AutoencoderOobleck` (used solely
  for Audio Repaint / Reference Timbre encoding), outputs `[B, T_25hz, 64]`, then purges VRAM & RAM.
- `decode_latents_to_waveform`: loads ONLY `decoder.*` weights of `AutoencoderOobleck`, performs
  tiled overlap-discard decoding with CPU waveform offloading so long tracks stay tiny in VRAM,
  and immediately purges VRAM & RAM.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from accelerate import init_empty_weights
from diffusers.models import AutoencoderOobleck

from src.memory_manager import bf16_autocast_context, purge_memory, stream_safetensors_to_module_bf16

logger = logging.getLogger("acestep.acoustic")


class AcousticVAEV15:
    """Stage-isolated ACE-Step 1.5 AutoencoderOobleck (48 kHz Stereo <-> 25 Hz 64-ch Latents)."""

    SAMPLE_RATE: int = 48000
    LATENT_HZ: int = 25
    LATENT_CHANNELS: int = 64
    UPSAMPLE_FACTOR: int = 1920  # 48000 / 25 = 1920 samples per latent frame
    MAX_DURATION_SECONDS: int = 240  # ACE-Step 1.5 hard 240s (4:00) model ceiling

    def __init__(
        self,
        vae_checkpoint_dir: str | Path,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.vae_checkpoint_dir = Path(vae_checkpoint_dir)
        self.device = device
        self.dtype = dtype

    def _load_oobleck_bf16(
        self,
        load_encoder: bool,
        load_decoder: bool,
        load_dtype: Optional[torch.dtype] = None,
    ) -> AutoencoderOobleck:
        from src.models.gguf_vae_loader import find_gguf_file, load_oobleck_from_gguf

        target_dtype = load_dtype if load_dtype is not None else self.dtype
        dtype_tag = "fp32" if target_dtype == torch.float32 else "bf16"

        def _key_filter(k: str) -> bool:
            if k.startswith("encoder."):
                return load_encoder
            if k.startswith("decoder."):
                return load_decoder
            return True

        # Auto-detect `.gguf` file or directory containing only `.gguf` (e.g. `scragvae-BF16.gguf`)
        has_safetensors = self.vae_checkpoint_dir.is_dir() and any(self.vae_checkpoint_dir.glob("*.safetensors"))
        gguf_path = None if has_safetensors else find_gguf_file(self.vae_checkpoint_dir)
        if gguf_path is not None:
            fallback_cfg = Path("checkpoints") / "ace-step-1.5" / "vae" / "config.json"
            return load_oobleck_from_gguf(
                gguf_path=gguf_path,
                device=self.device,
                dtype=target_dtype,
                load_encoder=load_encoder,
                load_decoder=load_decoder,
                fallback_config_path=fallback_cfg if fallback_cfg.is_file() else None,
                key_filter=_key_filter,
                tag=f"oobleck_vae_gguf_{dtype_tag}(enc={load_encoder},dec={load_decoder})",
            )

        cfg_path = self.vae_checkpoint_dir / "config.json"
        if not cfg_path.is_file():
            cfg_path = Path("checkpoints") / "ace-step-1.5" / "vae" / "config.json"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        init_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}

        with init_empty_weights():
            vae = AutoencoderOobleck(**init_cfg)

        stream_safetensors_to_module_bf16(
            vae,
            checkpoint_dir=self.vae_checkpoint_dir,
            device=self.device,
            dtype=target_dtype,
            key_filter=_key_filter,
            strict_keys=False,
            tag=f"oobleck_vae_{dtype_tag}(enc={load_encoder},dec={load_decoder})",
        )
        vae.eval()
        vae.requires_grad_(False)
        return vae

    @staticmethod
    def get_audio_duration_seconds(audio_path: str | Path) -> Optional[float]:
        """Fast metadata-only audio duration probe (supports wav, flac, ogg, mp3, m4a)."""
        path_str = str(audio_path)
        try:
            info = sf.info(path_str)
            if info.frames > 0 and info.samplerate > 0:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass
        try:
            ta_info = torchaudio.info(path_str)
            if ta_info.num_frames > 0 and ta_info.sample_rate > 0:
                return float(ta_info.num_frames) / float(ta_info.sample_rate)
        except Exception:
            pass
        try:
            wav, sr = torchaudio.load(path_str)
            if wav.shape[-1] > 0 and sr > 0:
                return float(wav.shape[-1]) / float(sr)
        except Exception:
            pass
        return None

    @staticmethod
    def load_stereo_audio(
        audio_path: str | Path,
        target_sr: int = SAMPLE_RATE,
        max_duration_seconds: Optional[float] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Load audio as [2, T] float32 stereo tensor resampled to 48 kHz.

        When `max_duration_seconds` is provided, trims strictly to at most that duration
        BEFORE resampling/encoding to avoid decoding or allocating full multi-minute tracks.
        """
        path_str = str(audio_path)
        try:
            info = sf.info(path_str)
            native_sr = int(info.samplerate)
            read_frames = -1
            if max_duration_seconds is not None and native_sr > 0:
                # Read a tiny 0.25s margin for resampler filter tail, then trim exactly after resample
                read_frames = int(math.ceil((float(max_duration_seconds) + 0.25) * float(native_sr)))
            data, sr = sf.read(path_str, frames=read_frames, dtype="float32", always_2d=True)
            wav = torch.from_numpy(data.T.copy())
            del data
        except Exception:
            wav, sr = torchaudio.load(path_str)
            wav = wav.float()
            if max_duration_seconds is not None and int(sr) > 0:
                max_native = int(math.ceil((float(max_duration_seconds) + 0.25) * float(sr)))
                if wav.shape[-1] > max_native:
                    wav = wav[:, :max_native].contiguous()
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2, :].contiguous()
        if int(sr) != target_sr:
            wav = torchaudio.functional.resample(wav, int(sr), target_sr)
        if max_duration_seconds is not None:
            max_samples = int(round(float(max_duration_seconds) * float(target_sr)))
            if wav.shape[-1] > max_samples:
                wav = wav[:, :max_samples].contiguous()
        return wav, target_sr

    @torch.inference_mode()
    def encode_audio_to_latents(
        self,
        audio_path: str | Path,
        target_duration_seconds: Optional[float] = None,
        purge_tag: str = "stage1_oobleck_encoder",
        max_duration_seconds: float = float(MAX_DURATION_SECONDS),
    ) -> torch.Tensor:
        """Ephemeral Oobleck Encoder pass -> returns `[1, T_25hz, 64]` bf16 latents, then purges.

        Strictly trims or zero-pads the 48 kHz stereo waveform to
        `target_samples = int(min(duration, 240) * 48000)` BEFORE loading or running
        `oobleck_vae` encoder, and uses overlap-discard 15s chunked encoding so Stage 1
        stays strictly below 4.2 GB VRAM even on 240-second tracks.
        """
        cap_sec = max(1.0, float(max_duration_seconds))
        target_frames: Optional[int] = None
        if target_duration_seconds is not None:
            eff_sec = min(float(target_duration_seconds), cap_sec)
            target_frames = max(25, int(round(eff_sec * float(self.LATENT_HZ))))
            target_samples = target_frames * self.UPSAMPLE_FACTOR
            wav, _sr = self.load_stereo_audio(
                audio_path,
                target_sr=self.SAMPLE_RATE,
                max_duration_seconds=eff_sec,
            )
            if wav.shape[-1] > target_samples:
                wav = wav[:, :target_samples].contiguous()
            elif wav.shape[-1] < target_samples:
                wav = F.pad(wav, (0, target_samples - wav.shape[-1]))
        else:
            wav, _sr = self.load_stereo_audio(
                audio_path,
                target_sr=self.SAMPLE_RATE,
                max_duration_seconds=cap_sec,
            )
            max_samples = int(round(cap_sec * float(self.LATENT_HZ))) * self.UPSAMPLE_FACTOR
            if wav.shape[-1] > max_samples:
                wav = wav[:, :max_samples].contiguous()
            # Pad audio length to multiple of 1920 samples (1 latent frame @ 25 Hz)
            rem = wav.shape[-1] % self.UPSAMPLE_FACTOR
            if rem != 0:
                wav = F.pad(wav, (0, self.UPSAMPLE_FACTOR - rem))

        total_frames = wav.shape[-1] // self.UPSAMPLE_FACTOR
        assert wav.shape[-1] == total_frames * self.UPSAMPLE_FACTOR, (
            f"Reference waveform samples ({wav.shape[-1]}) must be an exact multiple of "
            f"UPSAMPLE_FACTOR={self.UPSAMPLE_FACTOR} (48kHz / 25Hz)."
        )
        logger.info(
            "Stage 1 Reference Audio Prepared | waveform=%s (%.2fs @ %d Hz, capped <= %.0fs) -> target_frames=%d",
            tuple(wav.shape),
            wav.shape[-1] / float(self.SAMPLE_RATE),
            self.SAMPLE_RATE,
            cap_sec,
            total_frames,
        )

        vae = self._load_oobleck_bf16(load_encoder=True, load_decoder=False)
        try:
            with bf16_autocast_context(self.device, self.dtype):
                # Overlap-discard 15s chunked encoding (max 17s window <= ~2.8 GB VRAM, well under 4.2 GB)
                # Strict integer hop alignment (48,000 Hz / 1920 = 25 Hz) prevents 1-frame (40 ms) seam drift.
                core_frames = self.LATENT_HZ * 15      # 375 frames = 15s exact
                overlap_frames = self.LATENT_HZ * 1    # 25 frames = 1s edge margin
                if total_frames <= core_frames + overlap_frames:
                    audio_gpu = wav.unsqueeze(0).to(device=self.device, dtype=self.dtype)  # [1, 2, T_samples]
                    enc_out = vae.encode(audio_gpu)
                    latent_dist = enc_out.latent_dist
                    latents_bct = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.mean
                    latents = latents_bct.transpose(1, 2).contiguous().detach().to(device=self.device, dtype=self.dtype)
                    del audio_gpu, enc_out, latent_dist, latents_bct
                else:
                    chunk_latents_cpu = []
                    accum_frames = 0
                    for core_start in range(0, total_frames, core_frames):
                        core_end = min(total_frames, core_start + core_frames)
                        win_start = max(0, core_start - overlap_frames)
                        win_end = min(total_frames, core_end + overlap_frames)
                        expected_win_frames = win_end - win_start
                        expected_core_frames = core_end - core_start

                        seg = wav[:, win_start * self.UPSAMPLE_FACTOR : win_end * self.UPSAMPLE_FACTOR]
                        assert seg.shape[-1] == expected_win_frames * self.UPSAMPLE_FACTOR, (
                            f"Chunk sample misalignment: got {seg.shape[-1]}, "
                            f"expected {expected_win_frames * self.UPSAMPLE_FACTOR}"
                        )
                        audio_gpu = seg.unsqueeze(0).to(device=self.device, dtype=self.dtype)
                        enc_out = vae.encode(audio_gpu)
                        latent_dist = enc_out.latent_dist
                        z_bct = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.mean
                        assert z_bct.shape[-1] == expected_win_frames, (
                            f"Oobleck encoder frame drift at window [{win_start}:{win_end}]: "
                            f"got {z_bct.shape[-1]} frames, expected exact {expected_win_frames} (hop={self.UPSAMPLE_FACTOR})"
                        )

                        trim_left = core_start - win_start
                        trim_right = trim_left + expected_core_frames
                        z_core = z_bct[:, :, trim_left:trim_right].transpose(1, 2).contiguous().detach().to(
                            device="cpu", dtype=self.dtype
                        )
                        assert z_core.shape[1] == expected_core_frames, (
                            f"Trimmed core mismatch: got {z_core.shape[1]}, expected {expected_core_frames}"
                        )
                        chunk_latents_cpu.append(z_core)
                        accum_frames += expected_core_frames
                        del seg, audio_gpu, enc_out, latent_dist, z_bct
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()

                    assert accum_frames == total_frames, (
                        f"Overlap-discard frame sum mismatch: {accum_frames} != {total_frames}"
                    )
                    latents = torch.cat(chunk_latents_cpu, dim=1).contiguous().to(device=self.device, dtype=self.dtype)
                    del chunk_latents_cpu

            if target_frames is not None:
                if latents.shape[1] > target_frames:
                    latents = latents[:, :target_frames, :].contiguous()
                elif latents.shape[1] < target_frames:
                    pad_f = target_frames - latents.shape[1]
                    pad_z = torch.zeros((1, pad_f, self.LATENT_CHANNELS), device=self.device, dtype=self.dtype)
                    latents = torch.cat([latents, pad_z], dim=1).contiguous()
                assert latents.shape == (1, target_frames, self.LATENT_CHANNELS), (
                    f"Expected encoded ref_latents shape (1, {target_frames}, {self.LATENT_CHANNELS}), "
                    f"got {tuple(latents.shape)}"
                )
            lat_f32 = latents.detach().float()
            logger.info(
                "Stage 1 Encoded ref_latents | shape=%s | dtype=%s | min=%.4f | max=%.4f | mean=%.4f | std=%.4f",
                tuple(latents.shape),
                latents.dtype,
                float(lat_f32.min().item()),
                float(lat_f32.max().item()),
                float(lat_f32.mean().item()),
                float(lat_f32.std().item()),
            )
            del lat_f32
        finally:
            del wav
            del vae
            purge_memory(purge_tag, device=self.device)
        return latents

    @torch.inference_mode()
    def decode_with_loaded_decoder(
        self,
        vae: AutoencoderOobleck,
        latents: torch.Tensor,
        chunk_size: int = 375,
        overlap: int = 50,
        chunk_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Decode `[B, T_25hz, 64]` or `[B, 64, T_25hz]` latents using a pre-loaded FP32 `AutoencoderOobleck`."""
        if latents.ndim != 3:
            raise ValueError(f"Expected 3D latents, got shape {tuple(latents.shape)}")
        if latents.shape[-1] == self.LATENT_CHANNELS and latents.shape[1] != self.LATENT_CHANNELS:
            latents_bct = latents.transpose(1, 2).contiguous()
        else:
            latents_bct = latents.contiguous()

        latents_bct = latents_bct[:1].to(device=self.device, dtype=torch.float32)
        total_frames = latents_bct.shape[-1]
        autocast_disabled = (
            torch.amp.autocast("cuda", enabled=False)
            if self.device.type == "cuda"
            else torch.amp.autocast("cpu", enabled=False)
        )
        with autocast_disabled:
            if total_frames <= chunk_size:
                t_ch = time.perf_counter()
                dec = vae.decode(latents_bct)
                wav = dec.sample[0].detach().cpu().float()
                del dec
                if chunk_callback is not None:
                    chunk_callback({
                        "stage": "vae_decode",
                        "chunk": 1,
                        "total_chunks": 1,
                        "chunk_sec": round(time.perf_counter() - t_ch, 3),
                        "peak": round(float(wav.abs().max().item()), 4),
                        "rms": round(float(wav.pow(2).mean().sqrt().item()), 4),
                    })
            else:
                stride = max(1, chunk_size - 2 * overlap)
                num_steps = math.ceil(total_frames / stride)
                total_samples = total_frames * self.UPSAMPLE_FACTOR
                final_audio = torch.zeros((2, total_samples), dtype=torch.float32, device="cpu")
                write_pos = 0
                upsample: Optional[float] = None

                for i in range(num_steps):
                    t_ch = time.perf_counter()
                    core_start = i * stride
                    core_end = min(core_start + stride, total_frames)
                    win_start = max(0, core_start - overlap)
                    win_end = min(total_frames, core_end + overlap)

                    chunk = latents_bct[:, :, win_start:win_end].to(device=self.device, dtype=torch.float32)
                    dec = vae.decode(chunk)
                    audio_chunk = dec.sample[0].detach().cpu().float()
                    del dec, chunk
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()

                    if upsample is None:
                        upsample = audio_chunk.shape[-1] / float(win_end - win_start)
                    trim_start = int(round((core_start - win_start) * upsample))
                    trim_end = int(round((win_end - core_end) * upsample))
                    end_idx = audio_chunk.shape[-1] - trim_end if trim_end > 0 else audio_chunk.shape[-1]
                    core_audio = audio_chunk[:, trim_start:end_idx]
                    core_len = min(core_audio.shape[-1], total_samples - write_pos)
                    if core_len > 0:
                        final_audio[:, write_pos : write_pos + core_len] = core_audio[:, :core_len]
                        write_pos += core_len
                    if chunk_callback is not None:
                        chunk_callback({
                            "stage": "vae_decode",
                            "chunk": i + 1,
                            "total_chunks": num_steps,
                            "chunk_sec": round(time.perf_counter() - t_ch, 3),
                            "peak": round(float(core_audio.abs().max().item()), 4),
                            "rms": round(float(core_audio.pow(2).mean().sqrt().item()), 4),
                        })
                    del audio_chunk, core_audio
                wav = final_audio[:, :write_pos]
        del latents_bct
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        wav = torch.clamp(wav, -1.0, 1.0)
        return wav, self.SAMPLE_RATE

    @torch.inference_mode()
    def decode_latents_to_waveform(
        self,
        latents: torch.Tensor,
        chunk_size: int = 375,
        overlap: int = 50,
        chunk_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Stage-3 Ephemeral Oobleck Decoder pass in full `fp32` with tiled overlap-discard."""
        vae = self._load_oobleck_bf16(load_encoder=False, load_decoder=True, load_dtype=torch.float32)
        try:
            return self.decode_with_loaded_decoder(
                vae,
                latents,
                chunk_size=chunk_size,
                overlap=overlap,
                chunk_callback=chunk_callback,
            )
        finally:
            del vae
            purge_memory("stage3_oobleck_decoder", device=self.device)

    @staticmethod
    def save_audio(
        waveform: torch.Tensor,
        output_path: str | Path,
        sample_rate: int = SAMPLE_RATE,
        audio_format: str = "wav",
    ) -> str:
        """Save stereo [2, T] waveform to .wav or .flac using soundfile."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        wav_np = waveform.detach().cpu().float().numpy().T  # [T, 2]
        fmt = audio_format.upper()
        subtype = "PCM_24" if fmt in ("WAV", "FLAC") else None
        sf.write(str(out), wav_np, samplerate=sample_rate, format=fmt, subtype=subtype)
        return str(out)
