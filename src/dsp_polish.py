"""Optional Studio Mix Polish DSP Post-Processor (48 kHz Stereo `torch.float32`).

Deterministic mastering bus shaping chain (default OFF so thesis baseline telemetry
remains 100% uncolored) engineered to thicken rhythm guitars, add upper-mid pick bite,
tame >6.5 kHz broadband fizz, and glue dense rock choruses with a soft-clip peak ceiling:

  1. Sub-Rumble High-Pass:    2nd-order Butterworth HPF @ 32 Hz (Q = 0.7071)
  2. Warm Low-Mid Body:       +1.8 dB Peaking EQ @ 210 Hz (Q = 1.1)
  3. Upper-Mid Pick Bite:     +1.2 dB Peaking EQ @ 2.2 kHz (Q = 1.4)
  4. Fizz Control & Cab Roll: -2.0 dB High-Shelf @ 6.8 kHz (Q = 0.7) + 2nd-order LPF @ 12.5 kHz
  5. Soft-Knee Glue & Limit:  Stereo-linked envelope compressor (thresh=-3.0 dBFS, ratio=2.2:1,
                              attack=12 ms, release=90 ms) + soft-clip peak ceiling @ -0.8 dBFS
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
import torchaudio.functional as TAF
from scipy import signal

logger = logging.getLogger("acestep.dsp_polish")

BUTTERWORTH_Q: float = 1.0 / math.sqrt(2.0)  # 0.70710678...


def _soft_knee_stereo_compressor(
    wav: torch.Tensor,
    sample_rate: int = 48000,
    threshold_db: float = -3.0,
    ratio: float = 2.2,
    attack_ms: float = 12.0,
    release_ms: float = 90.0,
    knee_db: float = 4.0,
) -> torch.Tensor:
    """Vectorized stereo-linked soft-knee envelope compressor (`[2, T]` float32 CPU).

    Uses C-backed 1-pole IIR envelope followers (`scipy.signal.lfilter`) for fast,
    deterministic attack/release tracking across full 240s tracks in ~50 ms.
    """
    if wav.numel() == 0:
        return wav

    # Linked stereo peak detector preserves stereo width and center image
    linked_peak = wav.abs().amax(dim=0).numpy().astype(np.float64, copy=False)

    attack_coeff = math.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * float(sample_rate)))
    release_coeff = math.exp(-1.0 / max(1.0, (release_ms / 1000.0) * float(sample_rate)))

    env_attack = signal.lfilter([1.0 - attack_coeff], [1.0, -attack_coeff], linked_peak)
    env_release = signal.lfilter([1.0 - release_coeff], [1.0, -release_coeff], linked_peak)
    envelope = np.maximum(env_attack, env_release)
    del env_attack, env_release

    level_db = 20.0 * np.log10(np.maximum(envelope, 1e-7))
    half_knee = 0.5 * knee_db
    over_db = level_db - threshold_db
    slope = (1.0 / ratio) - 1.0  # negative gain-reduction slope

    gain_db = np.zeros_like(level_db, dtype=np.float64)
    in_knee = (over_db > -half_knee) & (over_db < half_knee)
    above_knee = over_db >= half_knee

    if np.any(in_knee):
        x = over_db[in_knee] + half_knee
        gain_db[in_knee] = slope * (x * x) / (2.0 * knee_db)
    if np.any(above_knee):
        gain_db[above_knee] = slope * over_db[above_knee]

    gain_lin = np.power(10.0, gain_db / 20.0).astype(np.float32)
    gain_t = torch.from_numpy(gain_lin).unsqueeze(0)
    return wav * gain_t


def _soft_clip_limiter(wav: torch.Tensor, ceiling_db: float = -0.8) -> torch.Tensor:
    """Smooth tanh soft-clip peak limiter capping output strictly at `ceiling_db`."""
    ceiling = float(10.0 ** (ceiling_db / 20.0))  # ~0.91201 for -0.8 dBFS
    knee = 0.85 * ceiling
    headroom = max(1e-6, ceiling - knee)

    abs_x = wav.abs()
    excess = torch.clamp(abs_x - knee, min=0.0)
    compressed = knee + headroom * torch.tanh(excess / headroom)
    out = torch.where(abs_x > knee, torch.sign(wav) * compressed, wav)
    return torch.clamp(out, -ceiling, ceiling)


@torch.inference_mode()
def apply_studio_mix_polish(
    waveform: torch.Tensor,
    sample_rate: int = 48000,
) -> torch.Tensor:
    """Apply deterministic 5-stage Studio Mix Polish mastering chain to `[2, T]` stereo float32 audio.

    Args:
        waveform: Stereo audio tensor `[2, T]` (or `[T]`/`[1, T]`), processed strictly in `torch.float32`.
        sample_rate: Sample rate in Hz (default `48000`).
    Returns:
        Polished stereo `[2, T]` `torch.float32` tensor on CPU, strictly bounded by `-0.8 dBFS`.
    """
    was_1d = waveform.ndim == 1
    wav = waveform.detach().cpu().to(dtype=torch.float32).contiguous()
    if was_1d:
        wav = wav.unsqueeze(0)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)

    sr = int(sample_rate)
    in_peak_db = 20.0 * math.log10(max(float(wav.abs().max().item()), 1e-7))

    # 1. Sub-Rumble High-Pass: 2nd-order Butterworth HPF @ 32 Hz
    wav = TAF.highpass_biquad(wav, sample_rate=sr, cutoff_freq=32.0, Q=BUTTERWORTH_Q)

    # 2. Warm Low-Mid Guitar Body: +1.8 dB peaking EQ @ 210 Hz (Q = 1.1)
    wav = TAF.equalizer_biquad(wav, sample_rate=sr, center_freq=210.0, gain=1.8, Q=1.1)

    # 3. Upper-Mid Pick Bite: +1.2 dB peaking EQ @ 2.2 kHz (Q = 1.4)
    wav = TAF.equalizer_biquad(wav, sample_rate=sr, center_freq=2200.0, gain=1.2, Q=1.4)

    # 4. Fizz Control & Cabinet Roll-Off: -2.0 dB high-shelf @ 6.8 kHz (Q = 0.7) + 2nd-order LPF @ 12.5 kHz
    wav = TAF.treble_biquad(wav, sample_rate=sr, gain=-2.0, central_freq=6800.0, Q=0.7)
    wav = TAF.lowpass_biquad(wav, sample_rate=sr, cutoff_freq=12500.0, Q=BUTTERWORTH_Q)

    # 5. Soft-Knee Glue Compression + Soft-Clip Peak Limiter @ -0.8 dBFS
    wav = _soft_knee_stereo_compressor(
        wav,
        sample_rate=sr,
        threshold_db=-3.0,
        ratio=2.2,
        attack_ms=12.0,
        release_ms=90.0,
        knee_db=4.0,
    )
    wav = _soft_clip_limiter(wav, ceiling_db=-0.8)

    out_peak_db = 20.0 * math.log10(max(float(wav.abs().max().item()), 1e-7))
    logger.info(
        "Studio Mix Polish applied (%d Hz, %d samples) | Peak: %.2f -> %.2f dBFS (ceiling -0.80 dBFS)",
        sr,
        int(wav.shape[-1]),
        in_peak_db,
        out_peak_db,
    )
    return wav.squeeze(0) if was_1d else wav.contiguous()
