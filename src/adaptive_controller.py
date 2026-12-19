"""Zero-VRAM Closed-Loop On-the-Go Adaptive Controller for ACE-Step 1.5.

Operates strictly on CPU scalars and compact Python ring buffers (0.0 MB extra GPU VRAM)
across three real-time inference checkpoints + CLAP negation prompt sanitization:
  - CLAP Negation Sanitizer (`sanitize_clap_positive_prompt`):
      Strips negated vocal phrases (`"no vocals"`, `"no singing"`, `"no speech"`, `"no lyrics"`,
      `"without vocals"`) from positive prompts prior to RoBERTa/CLAP text encoding and routes
      `"vocals, singing, speech, lyrics"` into `negative_prompt` for Stage 2 CFG suppression.
  - Pre-Stage (`resolve_initial_adaptive_plan`):
      Clamps native training horizon `[10.0, 240.0]s`, resolves rhythmic grid conflicts
      (4/4 straight vs syncopated breakbeat/D&B), sets calibrated timbre guidance
      (`guidance_scale=4.3`, `cfg_interval="0.0,0.95"`, `heun`, `24` steps, `teacache_thresh=0.08`),
      enables `lm_best_of_n=2` on `1.7B BF16` (`1` on `4B NF4`), and selects genre-calibrated
      initial `base_rep_penalty` (`1.15` electronic vs `1.12` general).
  - Checkpoint 1 (`OnTheGoLoopDetector` — inside Stage 1A 5Hz-LM token loop):
      Evaluates 20s sliding-window diversity ($U_{100}$), 4-gram repeat rate ($R_4$), and
      cumulative diversity ($U_{\\text{cum}}$) every 50 codes, modulating `current_rep_penalty`
      within `[1.10, 1.24]` and `current_temp_offset` within `[0.0, 0.05]`.
  - Checkpoint 2 (`OnTheGoDenoisingGuard` — inside Stage 2 DiT 4B-XL INT8 trajectory):
      Monitors TeaCache scalar AdaLN drift ($\\delta_i$) on CPU; overrides TeaCache skips on
      true transient surges ($\\delta_i > 1.65 \\bar{\\delta}$, capped at `<= 50%` of trajectory steps
      to avoid Heun predictor-corrector oscillation saturation) and extends `effective_cfg_end`
      to `0.95` when high-drift activity (`delta > 0.035`) exceeds `0.45`.
  - Checkpoint 3 (`PostVAESpectralProbe` / `probe_and_route_post_vae` — post-VAE CPU FFT):
      Analyzes 4 evenly spaced 2.0s Hann-windowed `rfft` slices (`< 20 ms`, 0 MB VRAM) to
      route Stage 3B/3C `mix_polish` and `master_profile` (`clean_air` vs `rock_warmth`),
      routing distorted high-gain guitar/rock spectra (`hf_ratio > 0.065`, `centroid > 2600 Hz`,
      `low_mid_ratio < 1.35`) to `rock_warmth` + `mix_polish=True` regardless of pre-limiter crest.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Native training horizon bounds for ACE-Step 1.5 sliding-window attention stability
ADAPTIVE_MIN_DURATION_SEC: float = 10.0
ADAPTIVE_MAX_DURATION_SEC: float = 240.0

# Safety defaults when `auto_adaptive=True`
ADAPTIVE_DEFAULT_LM_VARIANT: str = "acestep-5Hz-lm-1.7B"
ADAPTIVE_DEFAULT_LM_RENDER_MODE: str = "bf16"
ADAPTIVE_DEFAULT_LM_BEST_OF_N_1_7B: int = 2
ADAPTIVE_DEFAULT_LM_BEST_OF_N_4B: int = 1
ADAPTIVE_DEFAULT_LM_STATIC_CACHE: bool = True

ADAPTIVE_DEFAULT_SOLVER: str = "heun"
ADAPTIVE_DEFAULT_STEPS: int = 32
ADAPTIVE_DEFAULT_REFINE: bool = False
ADAPTIVE_DEFAULT_REFINE_DENOISE: float = 0.0
ADAPTIVE_DEFAULT_GUIDANCE_SCALE: float = 4.3
ADAPTIVE_DEFAULT_TIMESTEP_SHIFT: float = 3.0
ADAPTIVE_DEFAULT_TEACACHE_THRESH: float = 0.08
ADAPTIVE_DEFAULT_CFG_START: float = 0.0
ADAPTIVE_DEFAULT_CFG_END: float = 0.95
ADAPTIVE_DEFAULT_CFG_INTERVAL: str = "0.0,0.95"

RHYTHM_TRANSITION_SUFFIX: str = ", structured progressive transition between rhythmic sections"
CANONICAL_VOCAL_SUPPRESSION_TERMS: Tuple[str, ...] = ("vocals", "singing", "speech", "lyrics")

_NEGATED_VOCAL_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bno\s+vocals?\b",
        r"\bno\s+singing\b",
        r"\bno\s+speech\b",
        r"\bno\s+lyrics?\b",
        r"\bno\s+voice\b",
        r"\bwithout\s+vocals?\b",
        r"\bwithout\s+singing\b",
        r"\bwithout\s+speech\b",
        r"\bwithout\s+lyrics?\b",
        r"\bvocal[- ]free\b",
        r"\bnon[- ]vocal\b",
    )
)

_STRAIGHT_4_4_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bhouse\b",
        r"\btrance\b",
        r"\btechno\b",
        r"\bfour[- ]on[- ]the[- ]floor\b",
        r"\b4[- ]on[- ]the[- ]floor\b",
        r"\beurodance\b",
        r"\bdisco\b",
    )
)

_SYNCOPATED_BREAK_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bd\s*&\s*b\b",
        r"\bdnb\b",
        r"\bdrum\s*(?:&|and|\+)\s*bass\b",
        r"\bbreakbeats?\b",
        r"\bbreakcore\b",
        r"\bjungle\b",
        r"\bamen\s+breaks?\b",
    )
)

_TRANSITION_CUE_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btransition(?:s|ing)?\b",
        r"\bprogressive\s+shift\b",
        r"\bmorph(?:s|ing)?\b",
        r"\btempo\s+(?:shift|change)\b",
        r"\bswitch(?:es|ing)?\s+between\b",
    )
)

_ELECTRONIC_CLUB_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btrance\b",
        r"\bacid\b",
        r"\bd\s*&\s*b\b",
        r"\bdnb\b",
        r"\bdrum\s*(?:&|and|\+)\s*bass\b",
        r"\btechno\b",
        r"\bhouse\b",
        r"\bedm\b",
        r"\bbreakbeats?\b",
        r"\bdubstep\b",
    )
)


def sanitize_clap_positive_prompt(
    prompt_tags: str,
    negative_prompt: str = "",
    force_vocal_suppression: bool = False,
) -> Tuple[str, str]:
    """Strip negated vocal phrases from positive CLAP prompt and route vocal targets to `negative_prompt`.

    Prevents RoBERTa/CLAP text encoders (which under-attend to negation tokens like 'no'/'without')
    from activating positive vocal embeddings when evaluating instrumental tracks.

    Returns:
        `(sanitized_positive_prompt, updated_negative_prompt)`
    """
    raw_pos = (prompt_tags or "").strip()
    stripped_any = False
    cleaned = raw_pos
    for rx in _NEGATED_VOCAL_PATTERNS:
        if rx.search(cleaned):
            stripped_any = True
            cleaned = rx.sub("", cleaned)

    # Normalize punctuation and whitespace left behind by phrase removal
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"(?:^\s*[,;.]+\s*)|(?:\s*[,;]+\s*$)", "", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip(" ,;")

    neg_base = (negative_prompt or "").strip().strip(",")
    if stripped_any or force_vocal_suppression:
        existing_lower = neg_base.lower()
        missing_terms = [t for t in CANONICAL_VOCAL_SUPPRESSION_TERMS if t not in existing_lower]
        if missing_terms:
            addition = ", ".join(missing_terms)
            neg_base = f"{neg_base}, {addition}" if neg_base else addition

    return cleaned, neg_base.strip()


def resolve_initial_adaptive_plan(
    prompt_tags: str,
    duration_seconds: float,
    lm_variant: Optional[str] = None,
    lm_render_mode: Optional[str] = None,
    negative_prompt: str = "",
    instrumental: bool = False,
) -> Dict[str, Any]:
    """Pre-stage adaptive planner: clamps horizon, resolves rhythmic conflicts, sets calibrated defaults.

    Preserves an explicitly requested `lm_variant` (`acestep-5Hz-lm-1.7B` or `acestep-5Hz-lm-4B`)
    for paired ablation runs while enforcing 8 GB VRAM-safe precision (`bf16` + `best_of_n=2` for 1.7B,
    `4bit_nf4` + `best_of_n=1` for 4B) and sanitizing negated vocal terms for CLAP & Stage 2 CFG.
    """
    clean_prompt = (prompt_tags or "").strip()
    clamped_duration = max(
        ADAPTIVE_MIN_DURATION_SEC,
        min(ADAPTIVE_MAX_DURATION_SEC, float(duration_seconds)),
    )
    duration_clamped = abs(clamped_duration - float(duration_seconds)) > 1e-6

    has_straight_grid = any(rx.search(clean_prompt) for rx in _STRAIGHT_4_4_PATTERNS)
    has_syncopated_grid = any(rx.search(clean_prompt) for rx in _SYNCOPATED_BREAK_PATTERNS)
    rhythm_conflict_detected = bool(has_straight_grid and has_syncopated_grid)

    updated_prompt = clean_prompt
    transition_appended = False
    if rhythm_conflict_detected:
        has_transition_cue = any(rx.search(clean_prompt) for rx in _TRANSITION_CUE_PATTERNS)
        if not has_transition_cue:
            base = clean_prompt.rstrip(" ,;")
            updated_prompt = f"{base}{RHYTHM_TRANSITION_SUFFIX}" if base else RHYTHM_TRANSITION_SUFFIX.lstrip(", ")
            transition_appended = True

    clap_sanitized_prompt, updated_negative_prompt = sanitize_clap_positive_prompt(
        updated_prompt,
        negative_prompt=negative_prompt,
        force_vocal_suppression=bool(instrumental),
    )

    is_electronic = any(rx.search(updated_prompt) for rx in _ELECTRONIC_CLUB_PATTERNS)
    base_rep_penalty = 1.15 if is_electronic else 1.12

    req_lm = (lm_variant or "").strip()
    req_lm_low = req_lm.lower()
    if req_lm_low in ("acestep-5hz-lm-4b", "4b"):
        resolved_lm_variant = "acestep-5Hz-lm-4B"
        req_mode_4b = (lm_render_mode or "auto").strip().lower()
        # Default 4B to FP8 W8A16 (~4.4 GB resident, zero PCIe streaming); preserve explicit bf16/4bit_nf4.
        resolved_lm_render_mode = req_mode_4b if req_mode_4b in ("fp8", "bf16", "4bit_nf4") else "fp8"
        resolved_best_of_n = ADAPTIVE_DEFAULT_LM_BEST_OF_N_4B
    elif req_lm_low in ("acestep-5hz-lm-1.7b", "1.7b"):
        resolved_lm_variant = "acestep-5Hz-lm-1.7B"
        req_mode = (lm_render_mode or "auto").strip().lower()
        resolved_lm_render_mode = req_mode if req_mode in ("fp8", "bf16", "4bit_nf4") else ADAPTIVE_DEFAULT_LM_RENDER_MODE
        resolved_best_of_n = ADAPTIVE_DEFAULT_LM_BEST_OF_N_1_7B
    else:
        resolved_lm_variant = ADAPTIVE_DEFAULT_LM_VARIANT
        resolved_lm_render_mode = ADAPTIVE_DEFAULT_LM_RENDER_MODE
        resolved_best_of_n = ADAPTIVE_DEFAULT_LM_BEST_OF_N_1_7B

    return {
        "prompt_tags": updated_prompt,
        "clap_sanitized_prompt": clap_sanitized_prompt,
        "negative_prompt": updated_negative_prompt,
        "duration_seconds": round(clamped_duration, 3),
        "duration_clamped": duration_clamped,
        "rhythm_conflict_detected": rhythm_conflict_detected,
        "transition_cue_appended": transition_appended,
        "is_electronic_club": is_electronic,
        "base_rep_penalty": base_rep_penalty,
        # Stage 1A safety configuration (preserves explicit 1.7B/4B ablation selection)
        "lm_variant": resolved_lm_variant,
        "lm_render_mode": resolved_lm_render_mode,
        "lm_best_of_n": resolved_best_of_n,
        "lm_static_cache": ADAPTIVE_DEFAULT_LM_STATIC_CACHE,
        # Base Stage 2 configuration (calibrated timbre guidance)
        "solver_name": ADAPTIVE_DEFAULT_SOLVER,
        "num_inference_steps": ADAPTIVE_DEFAULT_STEPS,
        "refine": ADAPTIVE_DEFAULT_REFINE,
        "refine_denoise": ADAPTIVE_DEFAULT_REFINE_DENOISE,
        "guidance_scale": ADAPTIVE_DEFAULT_GUIDANCE_SCALE,
        "timestep_shift": ADAPTIVE_DEFAULT_TIMESTEP_SHIFT,
        "teacache_thresh": ADAPTIVE_DEFAULT_TEACACHE_THRESH,
        "cfg_start": ADAPTIVE_DEFAULT_CFG_START,
        "cfg_end": ADAPTIVE_DEFAULT_CFG_END,
        "cfg_interval": ADAPTIVE_DEFAULT_CFG_INTERVAL,
    }


class OnTheGoLoopDetector:
    """Checkpoint 1: Zero-VRAM closed-loop anti-repetition controller for Stage 1A 5Hz-LM decoding."""

    MIN_PENALTY: float = 1.10
    MAX_PENALTY: float = 1.24
    MAX_TEMP_OFFSET: float = 0.05
    WINDOW_SIZE: int = 100
    STRIDE: int = 50

    def __init__(self, base_rep_penalty: float = 1.12, stride: int = STRIDE):
        clamped_base = max(self.MIN_PENALTY, min(self.MAX_PENALTY, round(float(base_rep_penalty), 4)))
        self.base_rep_penalty: float = clamped_base
        self.stride: int = max(1, int(stride))
        self.reset()

    def reset(self) -> None:
        """Reset per-candidate token history & penalty state for isolated Best-of-N scoring."""
        self.codes_history: List[int] = []
        self.current_rep_penalty: float = self.base_rep_penalty
        self.current_temp_offset: float = 0.0
        self._temp_boost_remaining: int = 0
        self.max_rep_penalty: float = self.base_rep_penalty
        self.loop_interventions: int = 0
        self.min_window_diversity: float = 1.0
        self.last_u100: float = 1.0
        self.last_r4: float = 0.0
        self.last_u_cum: float = 1.0

    def clone_fresh(self) -> "OnTheGoLoopDetector":
        """Instantiate an isolated detector with identical base configuration for Best-of-N candidates."""
        return OnTheGoLoopDetector(base_rep_penalty=self.base_rep_penalty, stride=self.stride)

    def copy_from(self, other: "OnTheGoLoopDetector") -> None:
        """Adopt telemetry state solely from the winning Best-of-N candidate."""
        self.codes_history = list(other.codes_history)
        self.current_rep_penalty = float(other.current_rep_penalty)
        self.current_temp_offset = float(other.current_temp_offset)
        self._temp_boost_remaining = int(other._temp_boost_remaining)
        self.max_rep_penalty = float(other.max_rep_penalty)
        self.loop_interventions = int(other.loop_interventions)
        self.min_window_diversity = float(other.min_window_diversity)
        self.last_u100 = float(other.last_u100)
        self.last_r4 = float(other.last_r4)
        self.last_u_cum = float(other.last_u_cum)

    def step(self, token_id: int) -> Tuple[float, float]:
        """Record a sampled 5Hz token ID on CPU and update closed-loop penalty & temperature offset."""
        self.codes_history.append(int(token_id))

        if self._temp_boost_remaining > 0:
            self._temp_boost_remaining -= 1
            if self._temp_boost_remaining == 0:
                self.current_temp_offset = 0.0

        n_codes = len(self.codes_history)
        if n_codes >= self.WINDOW_SIZE and (n_codes % self.stride == 0):
            window = self.codes_history[-self.WINDOW_SIZE :]
            u100 = len(set(window)) / float(self.WINDOW_SIZE)
            grams = [tuple(window[i : i + 4]) for i in range(self.WINDOW_SIZE - 3)]
            gram_counts = Counter(grams)
            repeated_grams = sum(cnt for cnt in gram_counts.values() if cnt > 1)
            r4 = repeated_grams / float(len(grams)) if grams else 0.0
            u_cum = len(set(self.codes_history)) / float(n_codes)

            self.last_u100 = round(u100, 4)
            self.last_r4 = round(r4, 4)
            self.last_u_cum = round(u_cum, 4)
            self.min_window_diversity = min(self.min_window_diversity, round(u100, 4))

            if u100 < 0.60 or r4 > 0.30:
                self.current_rep_penalty = min(
                    self.MAX_PENALTY,
                    round(self.current_rep_penalty + 0.05, 4),
                )
                self.current_temp_offset = self.MAX_TEMP_OFFSET
                self._temp_boost_remaining = 50
                self.loop_interventions += 1
            elif u100 < 0.72 or r4 > 0.18:
                self.current_rep_penalty = min(
                    self.MAX_PENALTY,
                    round(self.current_rep_penalty + 0.03, 4),
                )
                self.loop_interventions += 1
            elif u100 > 0.90 and self.current_rep_penalty > self.base_rep_penalty:
                self.current_rep_penalty = max(
                    self.base_rep_penalty,
                    round(self.current_rep_penalty - 0.01, 4),
                )
                self.current_temp_offset = 0.0
                self._temp_boost_remaining = 0

            self.current_rep_penalty = max(
                self.MIN_PENALTY,
                min(self.MAX_PENALTY, self.current_rep_penalty),
            )
            self.max_rep_penalty = max(self.max_rep_penalty, self.current_rep_penalty)

        return self.current_rep_penalty, self.current_temp_offset

    def get_telemetry(self) -> Dict[str, Any]:
        total_codes = len(self.codes_history)
        diversity_pct = (
            round(100.0 * len(set(self.codes_history)) / float(total_codes), 2)
            if total_codes > 0
            else 0.0
        )
        return {
            "stage1a_initial_rep_penalty": round(float(self.base_rep_penalty), 4),
            "stage1a_final_rep_penalty": round(float(self.current_rep_penalty), 4),
            "stage1a_max_rep_penalty": round(float(self.max_rep_penalty), 4),
            "stage1a_loop_interventions": int(self.loop_interventions),
            "stage1a_min_window_diversity": round(float(self.min_window_diversity), 4),
            "stage1a_code_diversity_pct": diversity_pct,
        }


class OnTheGoDenoisingGuard:
    """Checkpoint 2: Calibrated Stage 2 DiT AdaLN transient surge guard & dynamic CFG cutoff extender.

    Empirical calibrations from 10-run cross-genre telemetry:
      - `SURGE_MULTIPLIER = 1.65` with `MAX_FORCED_FRACTION = 0.50` cap per trajectory so 2nd-order
        Heun predictor-corrector oscillations do not force 22/24 steps and starve TeaCache.
      - `HIGH_DRIFT_THRESH = 0.035` so dense percussive/electronic tracks dynamically extend
        `effective_cfg_end` to `0.95`.
    """

    SURGE_MULTIPLIER: float = 1.65
    MAX_FORCED_FRACTION: float = 0.50
    HIGH_DRIFT_THRESH: float = 0.035
    TRANSIENT_RATIO_THRESH: float = 0.45
    EXTENDED_CFG_END: float = 0.95

    def __init__(
        self,
        base_cfg_end: float = 0.92,
        ema_alpha: float = 0.35,
        expected_total_steps: int = ADAPTIVE_DEFAULT_STEPS,
    ):
        self.base_cfg_end: float = max(0.0, min(1.0, float(base_cfg_end)))
        self.ema_alpha: float = max(0.05, min(0.95, float(ema_alpha)))
        self.expected_total_steps: int = max(2, int(expected_total_steps))
        self.delta_history: List[float] = []
        self._ema_delta: Optional[float] = None
        self.guard_forced_evals: int = 0
        self._forced_step_indices: set[int] = set()
        self.effective_cfg_end: float = self.base_cfg_end

    def _max_allowed_forced_steps(self, total_steps: Optional[int]) -> int:
        tot = int(total_steps) if (total_steps is not None and int(total_steps) > 0) else self.expected_total_steps
        return max(1, int(math.floor(self.MAX_FORCED_FRACTION * float(tot))))

    def observe_drift(
        self,
        delta: float,
        step_idx: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> bool:
        """Inspect scalar AdaLN relative L1 drift; return `True` (`force_evaluate`) on transient surges."""
        d_val = max(0.0, float(delta))
        force_evaluate = False
        max_forced = self._max_allowed_forced_steps(total_steps)

        if self._ema_delta is not None and self._ema_delta > 1e-8:
            if d_val > (self.SURGE_MULTIPLIER * self._ema_delta) and self.guard_forced_evals < max_forced:
                if step_idx is None or int(step_idx) not in self._forced_step_indices:
                    force_evaluate = True
                    self.guard_forced_evals += 1
                    if step_idx is not None:
                        self._forced_step_indices.add(int(step_idx))

        if self._ema_delta is None:
            self._ema_delta = d_val
        else:
            self._ema_delta = (self.ema_alpha * d_val) + ((1.0 - self.ema_alpha) * self._ema_delta)

        self.delta_history.append(d_val)
        high_drift_count = sum(1 for item in self.delta_history if item > self.HIGH_DRIFT_THRESH)
        transient_activity_ratio = high_drift_count / float(len(self.delta_history))
        if transient_activity_ratio > self.TRANSIENT_RATIO_THRESH:
            self.effective_cfg_end = max(self.base_cfg_end, self.EXTENDED_CFG_END)
        else:
            self.effective_cfg_end = self.base_cfg_end

        return force_evaluate

    step = observe_drift

    def reset(self) -> None:
        """Reset per-pass EMA state while preserving cumulative telemetry counters."""
        self._ema_delta = None
        self._forced_step_indices.clear()

    def get_telemetry(self) -> Dict[str, Any]:
        mean_drift = (
            sum(self.delta_history) / float(len(self.delta_history))
            if self.delta_history
            else 0.0
        )
        return {
            "stage2_guard_forced_evals": int(self.guard_forced_evals),
            "stage2_effective_cfg_end": round(float(self.effective_cfg_end), 4),
            "stage2_mean_adaln_drift": round(float(mean_drift), 5),
        }


def _to_mono_float64(waveform_cpu: Any) -> np.ndarray:
    """Convert CPU torch.Tensor or np.ndarray (`[C, N]`, `[N, C]`, or `[N]`) to 1D float64 mono."""
    if hasattr(waveform_cpu, "detach"):
        arr = waveform_cpu.detach().cpu().numpy()
    else:
        arr = np.asarray(waveform_cpu)

    if arr.ndim == 0 or arr.size == 0:
        return np.zeros((0,), dtype=np.float64)
    if arr.ndim == 1:
        return arr.astype(np.float64, copy=False)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return arr.mean(axis=0, dtype=np.float64)
        return arr.mean(axis=1, dtype=np.float64)
    flat = arr.reshape(-1, arr.shape[-1])
    return flat.mean(axis=0, dtype=np.float64)


def probe_and_route_post_vae(waveform_cpu: np.ndarray, sample_rate: int = 48000) -> Dict[str, Any]:
    """Checkpoint 3: Calibrated (< 20 ms, 0 MB VRAM) post-VAE spectral probe for Stage 3B/3C routing."""
    sr = max(1, int(sample_rate))
    mono = _to_mono_float64(waveform_cpu)
    if mono.size < 16:
        return {
            "probe_centroid_hz": 0.0,
            "probe_hf_power_ratio": 0.0,
            "probe_low_mid_ratio": 0.0,
            "probe_crest_db": 0.0,
            "mix_polish": False,
            "master_profile": "clean_air",
            "reason": "low_hf_recovery_bypass_polish",
        }

    target_win = int(round(2.0 * sr))  # 96,000 samples @ 48 kHz
    win_len = min(target_win, int(mono.size))
    max_start = max(0, int(mono.size) - win_len)
    starts = np.linspace(0, max_start, num=4, dtype=int)

    hann = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    avg_power = np.zeros_like(freqs, dtype=np.float64)
    windows_concat: List[np.ndarray] = []

    for s_idx in starts:
        seg = mono[int(s_idx) : int(s_idx) + win_len]
        windows_concat.append(seg)
        spec = np.fft.rfft(seg * hann)
        avg_power += (spec.real * spec.real) + (spec.imag * spec.imag)
    avg_power *= 0.25

    total_power = float(np.sum(avg_power)) + 1e-12
    probe_centroid_hz = float(np.sum(freqs * avg_power) / total_power)
    probe_hf_power_ratio = float(np.sum(avg_power[freqs >= 4000.0]) / total_power)

    low_mid_mask = (freqs >= 150.0) & (freqs <= 450.0)
    presence_mask = (freqs >= 2000.0) & (freqs <= 8000.0)
    low_mid_power = float(np.sum(avg_power[low_mid_mask]))
    presence_power = float(np.sum(avg_power[presence_mask])) + 1e-12
    probe_low_mid_ratio = low_mid_power / presence_power

    sampled_audio = np.concatenate(windows_concat, axis=0)
    peak = float(np.max(np.abs(sampled_audio)))
    rms = float(np.sqrt(np.mean(sampled_audio * sampled_audio)))
    probe_crest_db = float(20.0 * math.log10(max(peak, 1e-12) / (rms + 1e-9)))

    # Empirical Closed-Loop Mastering & Polish Routing Rules:
    # Raw Oobleck VAE waveforms exhibit 15-22 dB crest factors prior to limiter compression,
    # so distorted guitar/rock routing triggers on spectral brightness + low-mid balance directly.
    if probe_hf_power_ratio < 0.032 or probe_centroid_hz < 2250.0:
        mix_polish = False
        master_profile = "clean_air"
        reason = "low_hf_recovery_bypass_polish"
    elif probe_hf_power_ratio > 0.065 and probe_centroid_hz > 2600.0 and probe_low_mid_ratio < 1.35:
        mix_polish = True
        master_profile = "rock_warmth"
        reason = "harsh_highs_tame_with_rock_warmth"
    else:
        mix_polish = False
        master_profile = "clean_air"
        reason = "balanced_spectrum_clean_air"

    return {
        "probe_centroid_hz": round(probe_centroid_hz, 2),
        "probe_hf_power_ratio": round(probe_hf_power_ratio, 5),
        "probe_low_mid_ratio": round(probe_low_mid_ratio, 4),
        "probe_crest_db": round(probe_crest_db, 3),
        "mix_polish": mix_polish,
        "master_profile": master_profile,
        "reason": reason,
    }


class PostVAESpectralProbe:
    """Object-oriented wrapper around `probe_and_route_post_vae` (Checkpoint 3)."""

    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = int(sample_rate)
        self.last_result: Optional[Dict[str, Any]] = None

    def probe(self, waveform_cpu: Any, sample_rate: Optional[int] = None) -> Dict[str, Any]:
        sr = int(sample_rate) if sample_rate is not None else self.sample_rate
        self.last_result = probe_and_route_post_vae(waveform_cpu, sample_rate=sr)
        return self.last_result

    __call__ = probe

    def get_telemetry(self) -> Dict[str, Any]:
        res = self.last_result or {}
        return {
            "stage3_probe_centroid_hz": float(res.get("probe_centroid_hz", 0.0)),
            "stage3_probe_hf_ratio": float(res.get("probe_hf_power_ratio", 0.0)),
            "stage3_selected_mix_polish": bool(res.get("mix_polish", False)),
            "stage3_selected_master_profile": str(res.get("master_profile", "none")),
            "stage3_adaptive_reason": str(res.get("reason", "manual_config")),
        }
