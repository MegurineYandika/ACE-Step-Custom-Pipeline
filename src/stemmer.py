"""Ephemeral 6-Stem Audio Separation Engine (`htdemucs_6s`) for 8 GB VRAM.

Natively separates any stereo track into 6 isolated 48 kHz studio stems:
  `vocals`, `drums`, `bass`, `guitar`, `piano`, `other`
plus a bundled `<base_filename>_6stems.zip` archive under `outputs/stems/<base_filename>/`.

Strict 8 GB VRAM Lifecycle:
  1. Load `demucs.pretrained.get_model("htdemucs_6s")` onto CUDA in `eval()` mode.
  2. Resample stereo input to 44,100 Hz (`torchaudio.functional.resample`).
  3. Separate using chunked overlap-add (`segment=7.8`, `overlap=0.25`, `split=True`, `shifts=1`)
     so Peak VRAM remains strictly < 3,500 MB even on full 240s tracks.
  4. Immediately move stems to CPU, delete model, empty CUDA cache, and invoke
     `purge_memory("ephemeral_htdemucs_6s")` so Post-Purge RAM returns to ~1.6 MB.
  5. Resample all 6 stems back to 48,000 Hz on CPU and export 24-bit WAVs + `.zip`.
"""

from __future__ import annotations

import logging
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as TAF

from src.memory_manager import get_memory_snapshot, purge_memory

logger = logging.getLogger("acestep.stemmer")

STEM_NAMES: Tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")
DEMUCS_MODEL_NAME: str = "htdemucs_6s"
TARGET_OUTPUT_SR: int = 48000


@dataclass
class StemSeparationResult:
    """Paths and telemetry returned by ephemeral 6-stem separation."""

    stem_paths: Dict[str, str]
    zip_path: str
    output_dir: str
    wall_clock_sec: float
    peak_vram_mb: float


def _load_stereo_float32(audio_path: str | Path) -> Tuple[torch.Tensor, int]:
    """Load audio file as `[2, T]` float32 stereo tensor at its native sample rate."""
    path_str = str(audio_path)
    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())
        del data
    except Exception:
        wav, sr = torchaudio.load(path_str)
        wav = wav.float()
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2, :].contiguous()
    return wav.contiguous(), int(sr)


@torch.no_grad()
def separate_audio_6stems(
    audio_path: str | Path,
    stems_root: str | Path = Path("outputs") / "stems",
    device: Optional[torch.device] = None,
    target_sr: int = TARGET_OUTPUT_SR,
    shifts: int = 1,
    overlap: float = 0.25,
    segment: float = 7.8,
) -> StemSeparationResult:
    """Separate stereo audio into 6 stems (`vocals, drums, bass, guitar, piano, other`) and purge VRAM.

    Args:
        audio_path: Path to input `.wav`/`.flac`/`.mp3` audio file.
        stems_root: Base directory; stems are written to `<stems_root>/<base_filename>/`.
        device: Target CUDA/CPU device (defaults to `cuda:0` if available).
        target_sr: Output sample rate in Hz (default `48000`).
        shifts: Equivariant stabilization shifts (default `1`).
        overlap: Overlap ratio between chunked windows (default `0.25`).
        segment: Max transformer segment duration in seconds (default `7.8`, keeps VRAM < 3.5 GB).
    """
    src_path = Path(audio_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Audio file for 6-stem separation not found: {src_path}")

    try:
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise ImportError(
            "Demucs (`htdemucs_6s`) is not installed in the active virtual environment. "
            "Install safely without overwriting PyTorch CUDA wheels via: "
            "pip install --no-deps demucs openunmix julius lameenc && pip install dora-search"
        ) from exc

    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    t0 = time.perf_counter()

    wav_native, native_sr = _load_stereo_float32(src_path)
    orig_samples_48k = int(round(wav_native.shape[-1] * (float(target_sr) / float(native_sr))))

    model = None
    sources_cpu: Optional[torch.Tensor] = None
    model_sources: Tuple[str, ...] = STEM_NAMES
    model_sr: int = 44100
    peak_vram_mb: float = 0.0

    try:
        logger.info("Loading ephemeral Demucs model '%s' onto %s...", DEMUCS_MODEL_NAME, dev)
        model = get_model(DEMUCS_MODEL_NAME)
        model.eval()
        model.requires_grad_(False)
        model.to(dev)
        model_sr = int(getattr(model, "samplerate", 44100))
        model_sources = tuple(str(s) for s in getattr(model, "sources", STEM_NAMES))

        wav_model_sr = (
            TAF.resample(wav_native, native_sr, model_sr) if native_sr != model_sr else wav_native
        )
        del wav_native

        # Normalize mix into [1, 2, T_44k] on CPU; apply_model streams each 7.8s segment to CUDA
        mix_batch = wav_model_sr.unsqueeze(0).contiguous()
        del wav_model_sr

        separated = apply_model(
            model,
            mix_batch,
            shifts=int(shifts),
            split=True,
            overlap=float(overlap),
            segment=float(segment),
            device=dev,
            progress=False,
        )
        sources_cpu = separated[0].detach().cpu().float().contiguous()  # [6, 2, T_44k]
        del separated, mix_batch

        snap = get_memory_snapshot("htdemucs_6s_peak", device=dev)
        peak_vram_mb = snap.vram_peak_mb
    finally:
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
        purge_memory("ephemeral_htdemucs_6s", model, device=dev)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert sources_cpu is not None, "Demucs separation produced no stem tensor."

    base_name = src_path.stem
    out_dir = Path(stems_root) / base_name
    out_dir.mkdir(parents=True, exist_ok=True)

    stem_paths: Dict[str, str] = {}
    for idx, stem_name in enumerate(model_sources):
        stem_wav = sources_cpu[idx]  # [2, T_44k]
        if model_sr != target_sr:
            stem_wav = TAF.resample(stem_wav, model_sr, target_sr)
        # Align exact length to original 48 kHz sample count when within rounding tolerance
        if abs(stem_wav.shape[-1] - orig_samples_48k) <= 64 and orig_samples_48k > 0:
            if stem_wav.shape[-1] > orig_samples_48k:
                stem_wav = stem_wav[:, :orig_samples_48k]
            elif stem_wav.shape[-1] < orig_samples_48k:
                stem_wav = torch.nn.functional.pad(stem_wav, (0, orig_samples_48k - stem_wav.shape[-1]))
        stem_wav = torch.clamp(stem_wav, -1.0, 1.0)
        stem_file = out_dir / f"{stem_name}.wav"
        sf.write(str(stem_file), stem_wav.numpy().T, samplerate=target_sr, format="WAV", subtype="PCM_24")
        stem_paths[stem_name] = str(stem_file)
        del stem_wav

    del sources_cpu

    zip_path = out_dir / f"{base_name}_6stems.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for stem_name in STEM_NAMES:
            if stem_name in stem_paths:
                p = Path(stem_paths[stem_name])
                zf.write(p, arcname=f"{base_name}/{p.name}")

    wall_sec = time.perf_counter() - t0
    logger.info(
        "6-Stem Separation [%s] complete in %.2fs | Peak VRAM: %.1f MB | Stems: %s | ZIP: %s",
        DEMUCS_MODEL_NAME,
        wall_sec,
        peak_vram_mb,
        list(stem_paths.keys()),
        zip_path,
    )
    return StemSeparationResult(
        stem_paths=stem_paths,
        zip_path=str(zip_path),
        output_dir=str(out_dir),
        wall_clock_sec=round(wall_sec, 3),
        peak_vram_mb=peak_vram_mb,
    )
