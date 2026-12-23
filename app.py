"""ACE-Step 1.5 (2B Non-Distilled) — Dark-Mode Audio Workstation & Multi-Order ODE Thesis Studio.

Modern dark slate/zinc `gr.Blocks` studio interface over the verified `./src/` backend:
- Top Hardware Telemetry Bar: active GPU/precision/SDPA strip, live Peak VRAM (< 7.2 GB guard),
  Post-Purge System RAM, and manual `Purge VRAM/RAM` button.
- Two-Column Studio Layout (35% Left Control Panel / 65% Right Output Workspace):
  - Left Panel (`gr.Accordion` groups): Style Tags & Structured Lyrics, ODE Solver Selection
    (Order 1 / Order 2 / Order 3 badges + NFE hints), and Sampling & Seed Controls.
  - Right Panel (`gr.Tabs`):
    - Tab 1 — Synthesis & Repaint Studio: large interactive waveform audio player, 4-card KPI
      metric row (Wall-Clock Time, Total NFE, Peak VRAM MB, CLAP Score), and collapsible
      Audio Repaint / Inpainting controls.
    - Tab 2 — Thesis Multi-Order Benchmark Runner: multi-solver Order 1/2/3 selector,
      Equal-Steps & Equal-NFE presets, live streaming (`yield`) comparison dataframe and
      per-solver audio players, and one-click CSV / JSON / Blind MOS Bundle downloads.
"""

from __future__ import annotations

import faulthandler
import hashlib
import html
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    _FAULT_LOG_DIR = ROOT_DIR / "logs"
    _FAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    _FAULT_LOG_FH = open(_FAULT_LOG_DIR / "webui_fault.log", "a", encoding="utf-8")
    faulthandler.enable(file=_FAULT_LOG_FH, all_threads=True)
except Exception:
    faulthandler.enable(all_threads=True)

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
if sys.platform == "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.7")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

import gradio as gr
import pandas as pd

from src.benchmark import THESIS_TELEMETRY_COLUMNS
from src.memory_manager import (
    VRAM_CEILING_GB,
    VRAM_CEILING_MB,
    get_memory_snapshot,
    purge_memory,
)
from src.models.acoustic import AcousticVAEV15
from src.pipeline import (
    ALLOWED_DIT_VARIANTS,
    ALLOWED_LM_VARIANTS,
    ALLOWED_PP_VAE_VARIANTS,
    ALLOWED_VAE_VARIANTS,
    CustomACEStepPipeline,
    DEFAULT_DIT_VARIANT,
    DEFAULT_LM_VARIANT,
    DEFAULT_PP_VAE_VARIANT,
    DEFAULT_VAE_VARIANT,
    REMIX_MODE_SDEDIT,
    REMIX_MODE_STYLE_COVER,
    SUPPORTED_REMIX_MODES,
    SynthesisRequest,
    is_4b_lm_variant,
    is_xl_dit_variant,
    resolve_dit_render_mode,
    resolve_lm_render_mode,
)
from src.stemmer import separate_audio_6stems
from src.scheduler import (
    ORDER_1_SOLVERS,
    ORDER_2_SOLVERS,
    ORDER_3_SOLVERS,
    SOLVER_REGISTRY,
    SUPPORTED_SOLVERS,
    compute_steps_for_nfe_budget,
)
from src.wavefront_batch import WavefrontBatchRunner, WavefrontJobItem

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("acestep.app")

PIPELINE = CustomACEStepPipeline()
BENCHMARK_LOGGER = PIPELINE.benchmark_logger
_BOOT_DIAG = PIPELINE.diagnostics()

DEFAULT_TAGS = (
    "synthwave pop, warm analog synth pads, punchy electronic drums, "
    "clean electric guitar, 118 bpm, wide stereo master"
)
DEFAULT_LYRICS = """[intro]

[verse]
Neon reflections across the midnight rain
Signals in the skyline calling out my name

[chorus]
We are chasing echoes through the silver glow
Holding onto rhythms that we used to know

[bridge]
Static fades beneath the amber light
Every pulse aligns into the night

[outro]
"""

GROUPED_SOLVER_CHOICES: List[Tuple[str, str]] = [
    (SOLVER_REGISTRY[k].display_name, k) for k in SUPPORTED_SOLVERS
]
ALLOWED_DIT_CHOICES: List[Tuple[str, str]] = [
    ("acestep-v15-sft — 2B SFT (Fast, Exact BF16, ~3.0 GB VRAM)", "acestep-v15-sft"),
    ("acestep-v15-base — 2B Base (High Diversity, Exact BF16, ~3.0 GB VRAM)", "acestep-v15-base"),
    ("acestep-v15-xl-sft — 4B XL SFT (Higher Musicality, Lazy Download)", "acestep-v15-xl-sft"),
    ("acestep-v15-xl-base — 4B XL Base (Higher Diversity, Lazy Download)", "acestep-v15-xl-base"),
]
DIT_RENDER_MODE_CHOICES: List[Tuple[str, str]] = [
    ("Auto (Recommended — BF16 for 2B, FP8 W8A16 for 4B XL)", "auto"),
    ("FP8 W8A16 (Recommended — ~4.1 GB VRAM, Highest Fidelity for 4B XL)", "fp8"),
    ("INT8 Weight-Only (Fast, ~4.2 GB VRAM for 4B XL)", "int8"),
    ("Native BF16 (Exact — 2B only on 8 GB VRAM)", "bf16"),
    ("4-bit NF4 Quantized (Lowest VRAM, ~2.8 GB for 4B XL)", "nf4"),
    ("BF16 Block Offload (Exact BF16 via 32 GB RAM, ~2.2 GB VRAM — High Commit RAM)", "bf16_block_offload"),
]
LM_MODEL_CHOICES: List[Tuple[str, str]] = [
    ("acestep-5Hz-lm-0.6B — Fast (~1.2 GB BF16)", "acestep-5Hz-lm-0.6B"),
    ("acestep-5Hz-lm-1.7B — Balanced (~3.4 GB BF16, Lazy Download)", "acestep-5Hz-lm-1.7B"),
    ("acestep-5Hz-lm-4B — Strongest Planning (~4.5 GB FP8 W8A16, Lazy Download)", "acestep-5Hz-lm-4B"),
]
LM_RENDER_MODE_CHOICES: List[Tuple[str, str]] = [
    ("Auto (Recommended — BF16 for 0.6B/1.7B, FP8 W8A16 for 4B)", "auto"),
    ("FP8 W8A16 (Recommended for 4B LM — ~4.5 GB VRAM, Zero PCIe Streaming)", "fp8"),
    ("Native BF16 (0.6B / 1.7B full VRAM; 4B layerwise-streamed)", "bf16"),
    ("4-bit NF4 (Compact fallback for 4B LM, ~3.0 GB VRAM)", "4bit_nf4"),
]
MASTER_PROFILE_CHOICES: List[Tuple[str, str]] = [
    ("None (Raw VAE / Optional Mix Polish Only)", "none"),
    ("rock_warmth — 6-Stem Mastering (Guitar Saturation + Drum/Bass Glue)", "rock_warmth"),
    ("clean_air — 6-Stem Mastering (Transparent Air Shelf + Mid/Side Stereo)", "clean_air"),
]
VAE_VARIANT_CHOICES: List[Tuple[str, str]] = [
    (meta["label"], key) for key, meta in ALLOWED_VAE_VARIANTS.items()
]
PP_VAE_VARIANT_CHOICES: List[Tuple[str, str]] = [
    (label, key) for key, label in ALLOWED_PP_VAE_VARIANTS.items()
]

O1_CHOICES = [(f"{k} (1 NFE/step)", k) for k in ORDER_1_SOLVERS]
O2_CHOICES = [(f"{k} ({SOLVER_REGISTRY[k].nfe_label})", k) for k in ORDER_2_SOLVERS]
O3_CHOICES = [(f"{k} ({SOLVER_REGISTRY[k].nfe_label})", k) for k in ORDER_3_SOLVERS]

BENCHMARK_DISPLAY_COLS: List[str] = [
    "solver_name",
    "solver_order",
    "scheduler_steps",
    "total_nfe",
    "wall_clock_sec",
    "ms_per_nfe",
    "peak_vram_mb",
    "post_purge_ram_mb",
    "clap_score",
    "clap_peak_window_score",
    "clap_music_fused_score",
    "spectral_centroid",
    "dynamic_range_db",
    "execution_mode",
    "budget_mode",
    "instrumental",
    "mix_polish",
]


# ---------------------------------------------------------------------------
# Dark Slate/Zinc Workstation Theme & CSS
# ---------------------------------------------------------------------------
def _build_studio_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.cyan,
        neutral_hue=gr.themes.colors.zinc,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Cascadia Code", "ui-monospace", "monospace"],
        spacing_size=gr.themes.sizes.spacing_sm,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_sm,
    ).set(
        body_background_fill="#09090b",
        body_background_fill_dark="#09090b",
        body_text_color="#e4e4e7",
        body_text_color_dark="#e4e4e7",
        body_text_color_subdued="#a1a1aa",
        body_text_color_subdued_dark="#a1a1aa",
        background_fill_primary="#111216",
        background_fill_primary_dark="#111216",
        background_fill_secondary="#16171d",
        background_fill_secondary_dark="#16171d",
        block_background_fill="#121318",
        block_background_fill_dark="#121318",
        block_border_color="#27272a",
        block_border_color_dark="#27272a",
        block_border_width="1px",
        block_label_background_fill="#181920",
        block_label_background_fill_dark="#181920",
        block_label_text_color="#a1a1aa",
        block_label_text_color_dark="#a1a1aa",
        block_title_text_color="#f4f4f5",
        block_title_text_color_dark="#f4f4f5",
        border_color_primary="#27272a",
        border_color_primary_dark="#27272a",
        border_color_accent="#4f46e5",
        border_color_accent_dark="#6366f1",
        input_background_fill="#0c0d11",
        input_background_fill_dark="#0c0d11",
        input_border_color="#27272a",
        input_border_color_dark="#27272a",
        input_border_color_focus="#6366f1",
        input_border_color_focus_dark="#6366f1",
        button_primary_background_fill="linear-gradient(135deg, #4f46e5 0%, #6366f1 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #4f46e5 0%, #6366f1 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #4338ca 0%, #4f46e5 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #4338ca 0%, #4f46e5 100%)",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#1c1d24",
        button_secondary_background_fill_dark="#1c1d24",
        button_secondary_background_fill_hover="#27272f",
        button_secondary_background_fill_hover_dark="#27272f",
        button_secondary_border_color="#3f3f46",
        button_secondary_border_color_dark="#3f3f46",
        button_secondary_text_color="#e4e4e7",
        button_secondary_text_color_dark="#e4e4e7",
        panel_background_fill="#121318",
        panel_background_fill_dark="#121318",
        panel_border_color="#27272a",
        panel_border_color_dark="#27272a",
        table_even_background_fill="#101116",
        table_even_background_fill_dark="#101116",
        table_odd_background_fill="#15161c",
        table_odd_background_fill_dark="#15161c",
        table_border_color="#27272a",
        table_border_color_dark="#27272a",
        slider_color="#6366f1",
        slider_color_dark="#6366f1",
    )


STUDIO_CSS = """
:root {
  color-scheme: dark;
  --studio-bg: #09090b;
  --studio-surface: #121318;
  --studio-surface-2: #181920;
  --studio-border: #27272a;
  --studio-text: #f4f4f5;
  --studio-muted: #a1a1aa;
  --studio-mono: "JetBrains Mono", "Cascadia Code", ui-monospace, SFMono-Regular, Menlo, monospace;
}

.gradio-container {
  max-width: 1620px !important;
  margin: 0 auto !important;
  padding: 12px 18px 24px 18px !important;
  background: var(--studio-bg) !important;
  color: var(--studio-text) !important;
}

footer {
  display: none !important;
}

/* Top Hardware Telemetry Bar */
.telemetry-bar-row {
  align-items: center !important;
  background: linear-gradient(180deg, #14151b 0%, #101116 100%) !important;
  border: 1px solid #27272a !important;
  border-radius: 10px !important;
  padding: 8px 14px !important;
  margin-bottom: 12px !important;
  gap: 10px !important;
}

.telemetry-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 18px;
  font-family: var(--studio-mono);
  font-size: 12px;
  line-height: 1.3;
}

.telemetry-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.brand-title {
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  font-weight: 700;
  font-size: 15px;
  letter-spacing: -0.01em;
  color: #f4f4f5;
}

.brand-sub {
  font-size: 11px;
  padding: 2px 8px;
  border-radius: 999px;
  background: rgba(99, 102, 241, 0.14);
  border: 1px solid rgba(99, 102, 241, 0.35);
  color: #a5b4fc;
}

.telemetry-pills {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.hw-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  background: #181920;
  border: 1px solid #27272a;
  color: #d4d4d8;
  font-size: 11.5px;
  white-space: nowrap;
}

.hw-pill strong {
  color: #f4f4f5;
  font-weight: 600;
}

.dot-ok {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #10b981;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.65);
}

.dot-warn {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #f59e0b;
  box-shadow: 0 0 8px rgba(245, 158, 11, 0.65);
}

.dot-err {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #ef4444;
  box-shadow: 0 0 8px rgba(239, 68, 68, 0.65);
}

/* Purge button compact styling */
#purge-btn button, button#purge-btn {
  min-height: 34px !important;
  padding: 6px 12px !important;
  font-family: var(--studio-mono) !important;
  font-size: 11.5px !important;
  border-radius: 7px !important;
}

/* Two-column studio spacing */
.studio-columns {
  gap: 14px !important;
  align-items: flex-start !important;
}

.left-rack {
  background: #101116 !important;
  border: 1px solid #27272a !important;
  border-radius: 10px !important;
  padding: 10px !important;
}

.right-workspace {
  background: #101116 !important;
  border: 1px solid #27272a !important;
  border-radius: 10px !important;
  padding: 10px 12px !important;
}

/* Accordions */
.studio-accordion {
  border: 1px solid #27272a !important;
  border-radius: 8px !important;
  background: #14151b !important;
  margin-bottom: 8px !important;
}

/* Order Badges */
.order-legend {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 8px 10px;
  border-radius: 7px;
  background: #0c0d11;
  border: 1px solid #27272a;
  font-family: var(--studio-mono);
  font-size: 11px;
}

.order-row {
  display: flex;
  align-items: center;
  gap: 8px;
  color: #a1a1aa;
}

.ord-badge {
  display: inline-block;
  min-width: 58px;
  text-align: center;
  font-weight: 700;
  font-size: 10.5px;
  padding: 2px 7px;
  border-radius: 4px;
  letter-spacing: 0.03em;
}

.ord-1 {
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: #7dd3fc;
}

.ord-2 {
  background: rgba(16, 185, 129, 0.14);
  border: 1px solid rgba(16, 185, 129, 0.35);
  color: #6ee7b7;
}

.ord-3 {
  background: rgba(245, 158, 11, 0.14);
  border: 1px solid rgba(245, 158, 11, 0.35);
  color: #fcd34d;
}

/* 4-Card KPI Row */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 6px 0 8px 0;
}

@media (max-width: 900px) {
  .kpi-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.kpi-card {
  background: linear-gradient(180deg, #16171f 0%, #121318 100%);
  border: 1px solid #27272a;
  border-radius: 8px;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.kpi-label {
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #a1a1aa;
  font-weight: 600;
}

.kpi-value {
  font-family: var(--studio-mono);
  font-size: 19px;
  font-weight: 700;
  color: #f4f4f5;
  letter-spacing: -0.02em;
}

.kpi-sub {
  font-family: var(--studio-mono);
  font-size: 11px;
  color: #71717a;
}

.kpi-ok { color: #34d399; }
.kpi-warn { color: #fbbf24; }
.kpi-accent { color: #a5b4fc; }

/* Acoustic proxy strip */
.acoustic-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  padding: 8px 12px;
  border-radius: 7px;
  background: #0c0d11;
  border: 1px solid #27272a;
  font-family: var(--studio-mono);
  font-size: 11.5px;
  color: #a1a1aa;
}

.acoustic-strip span strong {
  color: #e4e4e7;
}

.studio-status-box {
  padding: 9px 12px;
  border-radius: 7px;
  background: #14151d;
  border: 1px solid #27272a;
  font-family: var(--studio-mono);
  font-size: 12px;
  color: #d4d4d8;
}

.studio-status-box.err {
  border-color: rgba(239, 68, 68, 0.5);
  background: rgba(127, 29, 29, 0.22);
  color: #fecaca;
}

/* Prominent waveform player */
.studio-waveform-audio {
  border: 1px solid #2e2f3a !important;
  border-radius: 10px !important;
  background: #0d0e13 !important;
}

/* Primary generate button */
#synthesize-btn button, button#synthesize-btn {
  min-height: 44px !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em !important;
  border-radius: 8px !important;
}

/* Compact monospace tables */
.studio-table table {
  font-family: var(--studio-mono) !important;
  font-size: 11.5px !important;
}

/* Dimmed lyrics editor when Instrumental Mode is active (non-destructive) */
.lyrics-disabled textarea,
.lyrics-disabled label {
  opacity: 0.45 !important;
  cursor: not-allowed !important;
}
.lyrics-disabled textarea {
  background: #0c0d12 !important;
}
"""


# ---------------------------------------------------------------------------
# HTML Builders (Hardware Bar, KPI Cards, Solver Badges, Status)
# ---------------------------------------------------------------------------
def _render_hardware_bar(
    peak_vram_override_mb: Optional[float] = None,
    post_purge_ram_override_mb: Optional[float] = None,
    note: Optional[str] = None,
) -> str:
    hw = _BOOT_DIAG["hardware"]
    sdpa = _BOOT_DIAG["sdpa_probe"]
    snap = get_memory_snapshot("ui_bar", device=PIPELINE.device)

    peak_mb = peak_vram_override_mb if peak_vram_override_mb is not None else snap.vram_peak_mb
    ram_mb = post_purge_ram_override_mb if post_purge_ram_override_mb is not None else snap.ram_rss_mb

    gpu_raw = str(hw.get("device_name", "CPU"))
    gpu_short = gpu_raw.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
    vram_total_gb = int(round(float(hw.get("vram_total_mb", 8192)) / 1024.0))
    dtype_label = "BF16" if hw.get("bf16_supported") else "FP32"
    sdpa_label = "SDPA" if sdpa.get("math_fallback_blocked") else "SDPA*"

    ratio = peak_mb / max(1.0, VRAM_CEILING_MB)
    dot_cls = "dot-ok" if ratio < 0.85 else ("dot-warn" if ratio <= 1.0 else "dot-err")
    guard_txt = f"{peak_mb:,.0f} / {VRAM_CEILING_MB:,.0f} MB (&lt; {VRAM_CEILING_GB:.1f} GB)"
    note_html = f'<span class="hw-pill"><strong>{html.escape(note)}</strong></span>' if note else ""

    return (
        '<div class="telemetry-strip">'
        '  <div class="telemetry-brand">'
        '    <span class="brand-title">ACE-Step 1.5 Audio Workstation</span>'
        '    <span class="brand-sub">2B Non-Distilled • Order 1/2/3 ODE Suite</span>'
        '  </div>'
        '  <div class="telemetry-pills">'
        f'    <span class="hw-pill"><span class="dot-ok"></span><strong>{html.escape(gpu_short)} {vram_total_gb}GB • {dtype_label} • {sdpa_label}</strong></span>'
        f'    <span class="hw-pill"><span class="{dot_cls}"></span>Peak VRAM: <strong>{guard_txt}</strong></span>'
        f'    <span class="hw-pill">Post-Purge RAM: <strong>{ram_mb:,.1f} MB</strong></span>'
        f'    {note_html}'
        '  </div>'
        '</div>'
    )


def _render_order_legend() -> str:
    return (
        '<div class="order-legend">'
        '  <div class="order-row"><span class="ord-badge ord-1">ORDER 1</span>'
        '    <span><strong>euler</strong> (1 NFE/step baseline)</span></div>'
        '  <div class="order-row"><span class="ord-badge ord-2">ORDER 2</span>'
        '    <span><strong>ab2, dpmpp_2m</strong> (1 NFE) • <strong>heun, midpoint, ralston</strong> (2 NFE)</span></div>'
        '  <div class="order-row"><span class="ord-badge ord-3">ORDER 3</span>'
        '    <span><strong>ab3</strong> (1 NFE +4 startup) • <strong>rk3</strong> (3 NFE/step)</span></div>'
        '  <div class="order-row"><span class="ord-badge ord-3">HYBRID</span>'
        '    <span><strong>yandika_cross_orde</strong>, <strong>yandika_cross_orde_sde</strong> (PCE 3 NFE → Euler 1 NFE)</span></div>'
        '</div>'
    )


def _render_solver_formula_outputs(solver_key: str) -> Tuple[str, str]:
    """Return `(katex_markdown, raw_latex)` for the selected ODE solver from `SOLVER_REGISTRY`."""
    spec = SOLVER_REGISTRY.get(str(solver_key or "heun").strip().lower()) or SOLVER_REGISTRY["heun"]
    md = (
        f"**{spec.display_name}**  \n"
        f"_{spec.description}_\n\n"
        f"$$\n{spec.latex_formula}\n$$"
    )
    return md, spec.latex_formula


def _render_kpi_cards(
    wall_sec: Optional[float] = None,
    ms_per_nfe: Optional[float] = None,
    total_nfe: Optional[int] = None,
    solver_name: Optional[str] = None,
    solver_order: Optional[int] = None,
    steps: Optional[int] = None,
    peak_vram_mb: Optional[float] = None,
    clap_score: Optional[float] = None,
    clap_peak_window_score: Optional[float] = None,
    clap_music_fused_score: Optional[float] = None,
    post_purge_ram_mb: Optional[float] = None,
    spectral_centroid: Optional[float] = None,
    spectral_rolloff: Optional[float] = None,
    dynamic_range_db: Optional[float] = None,
    high_freq_ratio: Optional[float] = None,
) -> Tuple[str, str]:
    wall_val = f"{wall_sec:.2f}s" if wall_sec is not None else "--"
    wall_sub = f"{ms_per_nfe:.1f} ms/NFE" if ms_per_nfe is not None else "Awaiting synthesis"

    nfe_val = f"{total_nfe}" if total_nfe is not None else "--"
    if solver_name and solver_order is not None and steps is not None:
        nfe_sub = f"O{solver_order} {html.escape(solver_name)} • {steps} steps"
    else:
        nfe_sub = "Order 1 / 2 / 3 ODE"

    if peak_vram_mb is not None:
        vram_val = f"{peak_vram_mb:,.0f} MB"
        pct = (peak_vram_mb / VRAM_CEILING_MB) * 100.0
        vram_cls = "kpi-ok" if peak_vram_mb < VRAM_CEILING_MB else "kpi-warn"
        vram_sub = f"{pct:.1f}% of 7.2 GB ceiling"
    else:
        vram_val = "--"
        vram_cls = ""
        vram_sub = f"Ceiling: {VRAM_CEILING_MB:,.0f} MB"

    if clap_score is not None:
        clap_val = f"{clap_score:.4f}"
        sub_parts: List[str] = []
        if clap_peak_window_score is not None:
            sub_parts.append(f"Peak 10s: {clap_peak_window_score:.4f}")
        if clap_music_fused_score is not None:
            sub_parts.append(f"Music-Fused: {clap_music_fused_score:.4f}")
        clap_sub = " • ".join(sub_parts) if sub_parts else "laion/clap-htsat-unfused"
    else:
        clap_val = "N/A" if wall_sec is not None else "--"
        clap_sub = "CLAP disabled or skipped" if wall_sec is not None else "Post-purge Dual-CLAP alignment"

    kpi_html = (
        '<div class="kpi-grid">'
        '  <div class="kpi-card">'
        '    <div class="kpi-label">Wall-Clock Time</div>'
        f'    <div class="kpi-value kpi-accent">{wall_val}</div>'
        f'    <div class="kpi-sub">{wall_sub}</div>'
        '  </div>'
        '  <div class="kpi-card">'
        '    <div class="kpi-label">Total NFE</div>'
        f'    <div class="kpi-value">{nfe_val}</div>'
        f'    <div class="kpi-sub">{nfe_sub}</div>'
        '  </div>'
        '  <div class="kpi-card">'
        '    <div class="kpi-label">Peak VRAM MB</div>'
        f'    <div class="kpi-value {vram_cls}">{vram_val}</div>'
        f'    <div class="kpi-sub">{vram_sub}</div>'
        '  </div>'
        '  <div class="kpi-card">'
        '    <div class="kpi-label">CLAP Score (10s Mean)</div>'
        f'    <div class="kpi-value">{clap_val}</div>'
        f'    <div class="kpi-sub">{clap_sub}</div>'
        '  </div>'
        '</div>'
    )

    if spectral_centroid is not None:
        dual_clap_spans = ""
        if clap_peak_window_score is not None:
            dual_clap_spans += f'  <span>Peak 10s CLAP: <strong>{clap_peak_window_score:.4f}</strong></span>'
        if clap_music_fused_score is not None:
            dual_clap_spans += f'  <span>Music-Fused CLAP: <strong>{clap_music_fused_score:.4f}</strong></span>'
        acoustic_html = (
            '<div class="acoustic-strip">'
            f'  <span>Post-Purge RAM: <strong>{post_purge_ram_mb or 0.0:.1f} MB</strong></span>'
            f'{dual_clap_spans}'
            f'  <span>Centroid: <strong>{spectral_centroid:.1f} Hz</strong></span>'
            f'  <span>Rolloff (85%): <strong>{spectral_rolloff or 0.0:.1f} Hz</strong></span>'
            f'  <span>Dynamic Range: <strong>{dynamic_range_db or 0.0:.2f} dB</strong></span>'
            f'  <span>HF Energy (&gt;4kHz): <strong>{(high_freq_ratio or 0.0) * 100.0:.1f}%</strong></span>'
            '</div>'
        )
    else:
        acoustic_html = (
            '<div class="acoustic-strip">'
            '  <span>Ready • Configure prompt, lyrics, and ODE solver on the left control rack and click <strong>Synthesize Audio</strong>.</span>'
            '</div>'
        )

    return kpi_html, acoustic_html


def _compact_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=BENCHMARK_DISPLAY_COLS)
    cols = [c for c in BENCHMARK_DISPLAY_COLS if c in df.columns]
    return df[cols].copy()


# ---------------------------------------------------------------------------
# Backend Callbacks (Zero modifications to `./src/` logic)
# ---------------------------------------------------------------------------
def manual_memory_purge() -> Tuple[str, str]:
    PIPELINE.clear_plan_cache()
    before, after = purge_memory("manual_ui_purge", device=PIPELINE.device, reset_peak=True)
    bar_html = _render_hardware_bar(
        peak_vram_override_mb=after.vram_reserved_mb,
        post_purge_ram_override_mb=after.ram_rss_mb,
        note="Purged",
    )
    msg = (
        f'<div class="studio-status-box">'
        f'Purged VRAM Alloc ({before.vram_allocated_mb:.1f} → {after.vram_allocated_mb:.1f} MB) • '
        f'VRAM Reserved ({before.vram_reserved_mb:.1f} → {after.vram_reserved_mb:.1f} MB) • '
        f'RAM ({before.ram_rss_mb:.1f} → {after.ram_rss_mb:.1f} MB) • Peak reset &amp; plan cache cleared.'
        f'</div>'
    )
    return bar_html, msg


def sync_duration_from_reference_audio(reference_audio: Optional[str]) -> Tuple[Any, str]:
    """Auto-match the Duration slider to the uploaded reference audio (capped at 240s ACE-Step 1.5 ceiling)."""
    if not reference_audio or not isinstance(reference_audio, str) or not os.path.exists(reference_audio):
        return gr.update(), '<div class="studio-status-box">Reference audio cleared • Text-to-Music mode active.</div>'
    dur = AcousticVAEV15.get_audio_duration_seconds(reference_audio)
    if dur is None or dur <= 0:
        return (
            gr.update(),
            '<div class="studio-status-box err">Could not read duration from reference audio; set Duration (s) manually.</div>',
        )
    raw_sec = max(10, int(round(dur)))
    max_sec = int(AcousticVAEV15.MAX_DURATION_SECONDS)
    clamped_sec = min(raw_sec, max_sec)
    raw_m, raw_s = divmod(raw_sec, 60)
    fname = html.escape(Path(reference_audio).name)
    if raw_sec > max_sec:
        status = (
            f'<div class="studio-status-box">'
            f'Reference Audio Loaded: <strong>{fname}</strong> ({raw_m}m {raw_s:02d}s / {raw_sec}s) • '
            f'Auto-clamped to <strong>{clamped_sec}s</strong> (ACE-Step 1.5 240s ceiling; trimmed BEFORE Stage 1 VAE encoding).'
            f'</div>'
        )
    else:
        status = (
            f'<div class="studio-status-box">'
            f'Reference Audio Loaded: <strong>{fname}</strong> ({raw_m}m {raw_s:02d}s / {raw_sec}s) • '
            f'Duration auto-matched to <strong>{clamped_sec}s</strong> (you can still trim shorter manually).'
            f'</div>'
        )
    return gr.update(value=clamped_sec), status


def toggle_instrumental_mode(is_instrumental: bool) -> Any:
    """Visually dim/disable Lyrics without clearing drafted text when Instrumental Mode is ON."""
    if is_instrumental:
        return gr.update(
            interactive=False,
            label="Structured Lyrics (Instrumental Mode active — lyrics ignored)",
            placeholder="Instrumental Mode active — lyrics ignored",
            elem_classes=["lyrics-disabled"],
        )
    return gr.update(
        interactive=True,
        label="Structured Lyrics ([intro], [verse], [chorus], [bridge], [outro])",
        placeholder="[intro]\n[verse]\nWrite lyrics here...",
        elem_classes=[],
    )


def run_standalone_6stem_split(
    uploaded_audio: Optional[str],
    master_audio: Optional[str],
    progress=gr.Progress(track_tqdm=False),
) -> Tuple[Any, Any, Any, Any, Any, Any, Any, str, str]:
    """Run ephemeral `htdemucs_6s` 6-stem separation on uploaded audio (or auto-fallback to Master Output)."""
    target_path = (
        uploaded_audio
        if (isinstance(uploaded_audio, str) and uploaded_audio.strip() and os.path.exists(uploaded_audio))
        else (
            master_audio
            if (isinstance(master_audio, str) and master_audio.strip() and os.path.exists(master_audio))
            else None
        )
    )
    if not target_path:
        err = (
            '<div class="studio-status-box err">'
            'No audio available to split. Synthesize a Master Output track first or upload an audio file above.'
            '</div>'
        )
        return (None, None, None, None, None, None, None, err, _render_hardware_bar(note="No Audio"))

    try:
        progress(0.15, desc="Loading htdemucs_6s onto CUDA & separating 6 stems (chunked 7.8s)...")
        res = separate_audio_6stems(
            target_path,
            stems_root=ROOT_DIR / "outputs" / "stems",
            device=PIPELINE.device,
        )
        progress(1.0, desc="6-stem separation complete (VRAM purged).")
        snap = get_memory_snapshot("post_6stem_ui", device=PIPELINE.device)
        bar_html = _render_hardware_bar(
            peak_vram_override_mb=res.peak_vram_mb,
            post_purge_ram_override_mb=snap.ram_rss_mb,
            note="6 Stems Ready",
        )
        status_html = (
            f'<div class="studio-status-box">'
            f'Separated <strong>{html.escape(Path(target_path).name)}</strong> into 6 stems (48 kHz WAV) in '
            f'<strong>{res.wall_clock_sec:.1f}s</strong> • Peak VRAM: <strong>{res.peak_vram_mb:.0f} MB</strong> • '
            f'ZIP: <strong>{html.escape(Path(res.zip_path).name)}</strong>'
            f'</div>'
        )
        return (
            res.stem_paths.get("vocals"),
            res.stem_paths.get("drums"),
            res.stem_paths.get("bass"),
            res.stem_paths.get("guitar"),
            res.stem_paths.get("piano"),
            res.stem_paths.get("other"),
            res.zip_path,
            status_html,
            bar_html,
        )
    except Exception as exc:
        logger.exception("Standalone 6-stem separation failed")
        err = (
            f'<div class="studio-status-box err">'
            f'<strong>{html.escape(type(exc).__name__)}:</strong> {html.escape(str(exc))}'
            f'</div>'
        )
        return (None, None, None, None, None, None, None, err, _render_hardware_bar(note="Stem Error"))


def render_model_render_hint(
    dit_variant: str,
    dit_render_mode: str,
    lm_variant: str,
    lm_render_mode: str,
    use_lm_planner: bool,
) -> str:
    """Render live VRAM/precision advisory banner for the selected DiT + LM model & render mode."""
    total_vram_mb = float(PIPELINE.hardware_info.get("total_vram_mb") or 8192.0)
    root = PIPELINE.checkpoints_root
    dit_dir = root / (dit_variant or DEFAULT_DIT_VARIANT)
    dit_cached = dit_dir.is_dir() and (any(dit_dir.glob("*.safetensors")) or any(dit_dir.glob("*.bin")))
    lm_dir = root / (lm_variant or DEFAULT_LM_VARIANT)
    lm_cached = lm_dir.is_dir() and (any(lm_dir.glob("*.safetensors")) or any(lm_dir.glob("*.bin")))

    try:
        eff_dit = resolve_dit_render_mode(dit_variant, dit_render_mode, total_vram_mb=total_vram_mb)
    except ValueError as exc:
        return f'<div class="studio-status-box err"><strong>VRAM Guard (DiT):</strong> {html.escape(str(exc))}</div>'

    eff_lm = "off"
    if use_lm_planner:
        try:
            eff_lm = resolve_lm_render_mode(lm_variant, lm_render_mode, total_vram_mb=total_vram_mb)
        except ValueError as exc:
            return f'<div class="studio-status-box err"><strong>VRAM Guard (5Hz LM):</strong> {html.escape(str(exc))}</div>'

    if is_xl_dit_variant(dit_variant):
        vram_est = {
            "fp8": "~4.1–4.7 GB VRAM (Recommended FP8 W8A16, Fast & Crisp)",
            "int8": "~4.2–4.8 GB VRAM (Fast)",
            "nf4": "~2.6–3.2 GB VRAM (Compact)",
            "bf16_block_offload": "~1.5–2.5 GB VRAM + ~8 GB Commit RAM (Exact BF16, 3–5× slower)",
            "bf16": "~8.2+ GB VRAM",
        }.get(eff_dit, "~4.5 GB VRAM")
    else:
        vram_est = {
            "bf16": "~3.0–3.7 GB VRAM (Fast, Exact BF16)",
            "fp8": "~2.0 GB VRAM (FP8 W8A16)",
            "int8": "~2.0 GB VRAM",
            "nf4": "~1.4 GB VRAM",
            "bf16_block_offload": "~1.0 GB VRAM + ~3.2 GB RAM",
        }.get(eff_dit, "~3.0 GB VRAM")

    dit_disk = "Cached" if dit_cached else "Lazy Download on Run"
    lm_disk = ("Cached" if lm_cached else "Lazy Download") if use_lm_planner else "Disabled"
    lm_summary = f"{html.escape(lm_variant)} [<code>{eff_lm}</code>, {lm_disk}]" if use_lm_planner else "Disabled (Pure DiT)"
    return (
        f'<div class="studio-status-box">'
        f'<strong>DiT:</strong> {html.escape(dit_variant)} [<code>{eff_dit}</code> • {vram_est} • {dit_disk}]<br/>'
        f'<strong>5Hz LM:</strong> {lm_summary} (bypassed in Cover/Remix mode)'
        f'</div>'
    )


def _render_adaptive_telemetry_md(rec: Optional[Any] = None, adaptive_tel: Optional[Dict[str, Any]] = None) -> str:
    """Format compact Closed-Loop Adaptive Telemetry markdown readout across Checkpoints 1, 2, and 3."""
    if rec is None:
        return (
            "**Closed-Loop Adaptive Telemetry:** `Idle` — 3-checkpoint zero-VRAM controller armed "
            "*(Stage 1A anti-loop penalty servo • Stage 2 AdaLN transient guard • Stage 3 post-VAE spectral router)*."
        )
    tel = adaptive_tel or {}
    if not bool(getattr(rec, "auto_adaptive", tel.get("auto_adaptive", False))):
        return (
            "**Closed-Loop Adaptive Telemetry:** `Disabled (Manual Config)` — "
            f"Stage 1A rep_penalty=`{getattr(rec, 'lm_repetition_penalty', 1.12):.2f}` • "
            f"Stage 2 CFG=`{getattr(rec, 'cfg_interval', '0.0,1.0')}` • "
            f"Stage 3 polish=`{getattr(rec, 'mix_polish', False)}`, master=`{getattr(rec, 'master_profile', 'none')}`."
        )

    rhythm_badge = "Yes (transition cue injected)" if rec.rhythm_conflict_detected else "No"
    max_rep = float(tel.get("stage1a_max_rep_penalty", rec.stage1a_final_rep_penalty))
    mean_drift = float(tel.get("stage2_mean_adaln_drift", 0.0))
    return (
        "**Closed-Loop Adaptive Telemetry (`Active • 0.0 MB Extra VRAM`)**\n"
        f"- **Checkpoint 1 (Stage 1A 5Hz-LM Loop Servo):** rep_penalty `{rec.stage1a_initial_rep_penalty:.2f} -> {rec.stage1a_final_rep_penalty:.2f}` "
        f"(peak `{max_rep:.2f}`, interventions=`{rec.stage1a_loop_interventions}`, min 20s diversity $U_{{100}}$=`{rec.stage1a_min_window_diversity:.2f}`, "
        f"rhythm conflict=`{rhythm_badge}`)\n"
        f"- **Checkpoint 2 (Stage 2 DiT Transient Guard):** forced TeaCache evals=`{rec.stage2_guard_forced_evals}` • "
        f"mean AdaLN drift=`{mean_drift:.4f}` • dynamic CFG cutoff=`0.0 -> {rec.stage2_effective_cfg_end:.2f}`\n"
        f"- **Checkpoint 3 (Stage 3 Post-VAE Spectral Probe):** centroid=`{rec.stage3_probe_centroid_hz:.1f} Hz` • "
        f"HF power (>4 kHz)=`{rec.stage3_probe_hf_ratio * 100.0:.2f}%` -> routed `mix_polish={rec.stage3_selected_mix_polish}`, "
        f"`master_profile={rec.stage3_selected_master_profile}` (`{rec.stage3_adaptive_reason}`)"
    )


def run_single_synthesis(
    dit_variant: str,
    dit_render_mode: str,
    lm_variant: str,
    lm_render_mode: str,
    lm_best_of_n: int,
    refine: bool,
    refine_denoise: float,
    master_profile: str,
    prompt_tags: str,
    lyrics: str,
    instrumental: bool,
    auto_hiragana: bool,
    duration_seconds: float,
    solver_name: str,
    num_inference_steps: int,
    guidance_scale: float,
    timestep_shift: float,
    seed: int,
    cfg_type: str,
    use_lm_planner: bool,
    compute_clap: bool,
    mix_polish: bool,
    separate_stems: bool,
    bpm: Optional[float],
    key_scale: str,
    time_signature: str,
    audio_format: str,
    reference_audio: Optional[str],
    remix_mode: str,
    remix_strength: float,
    repaint_enable: bool,
    src_audio_path: Optional[str],
    repaint_start_sec: float,
    repaint_end_sec: float,
    repaint_injection_ratio: float,
    lm_rep_penalty: float = 1.12,
    teacache_thresh: float = 0.08,
    cfg_start: float = 0.0,
    cfg_end: float = 0.92,
    auto_adaptive: bool = True,
    vae_variant: str = DEFAULT_VAE_VARIANT,
    vae_custom_path: str = "",
    pp_vae_variant: str = DEFAULT_PP_VAE_VARIANT,
    pp_vae_mix: float = 1.0,
    progress=gr.Progress(track_tqdm=False),
) -> Tuple[Any, ...]:
    try:
        ref_path = reference_audio if (isinstance(reference_audio, str) and reference_audio.strip()) else None
        cfg_start_f, cfg_end_f = float(cfg_start), float(cfg_end)
        cfg_interval_str = f"{min(cfg_start_f, cfg_end_f):.2f},{max(cfg_start_f, cfg_end_f):.2f}"
        req = SynthesisRequest(
            dit_variant=dit_variant,
            dit_render_mode=dit_render_mode or "auto",
            lm_variant=lm_variant or DEFAULT_LM_VARIANT,
            lm_render_mode=lm_render_mode or "auto",
            lm_best_of_n=int(lm_best_of_n),
            refine=bool(refine),
            refine_denoise=float(refine_denoise),
            master_profile=(master_profile or "none"),
            prompt_tags=prompt_tags.strip(),
            lyrics=lyrics,
            duration_seconds=float(duration_seconds),
            solver_name=solver_name,
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            timestep_shift=float(timestep_shift),
            seed=int(seed),
            cfg_type=cfg_type,
            use_lm_planner=bool(use_lm_planner),
            compute_clap=bool(compute_clap),
            eval_dual_clap=bool(compute_clap),
            bpm=int(bpm) if bpm and bpm > 0 else None,
            key_scale=key_scale.strip() or None,
            time_signature=time_signature.strip() or None,
            audio_format=audio_format,
            budget_mode="single",
            reference_audio_path=ref_path,
            remix_strength=float(remix_strength),
            remix_mode=remix_mode or REMIX_MODE_STYLE_COVER,
            instrumental=bool(instrumental),
            auto_hiragana=bool(auto_hiragana),
            mix_polish=bool(mix_polish),
            separate_stems=bool(separate_stems),
            repaint_enable=bool(repaint_enable),
            src_audio_path=src_audio_path,
            repaint_start_sec=float(repaint_start_sec),
            repaint_end_sec=float(repaint_end_sec),
            repaint_injection_ratio=float(repaint_injection_ratio),
            lm_repetition_penalty=float(lm_rep_penalty),
            teacache_thresh=float(teacache_thresh),
            cfg_interval=cfg_interval_str,
            auto_adaptive=bool(auto_adaptive),
            vae_variant=(vae_variant or DEFAULT_VAE_VARIANT),
            vae_custom_path=(vae_custom_path.strip() if isinstance(vae_custom_path, str) and vae_custom_path.strip() else None),
            pp_vae_enable=(str(pp_vae_variant or "none").lower() != "none"),
            pp_vae_variant=(pp_vae_variant or DEFAULT_PP_VAE_VARIANT),
            pp_vae_mix=float(pp_vae_mix),
        )
        res = PIPELINE.generate(req, progress_callback=lambda msg, frac: progress(frac, desc=msg))
        rec = res.record
        kpi_html, acoustic_html = _render_kpi_cards(
            wall_sec=rec.wall_clock_sec,
            ms_per_nfe=rec.ms_per_nfe,
            total_nfe=rec.total_nfe,
            solver_name=rec.solver_name,
            solver_order=rec.solver_order,
            steps=rec.scheduler_steps,
            peak_vram_mb=rec.peak_vram_mb,
            clap_score=rec.clap_score,
            clap_peak_window_score=rec.clap_peak_window_score,
            clap_music_fused_score=rec.clap_music_fused_score,
            post_purge_ram_mb=rec.post_purge_ram_mb,
            spectral_centroid=rec.spectral_centroid,
            spectral_rolloff=rec.spectral_rolloff,
            dynamic_range_db=rec.dynamic_range_db,
            high_freq_ratio=rec.high_freq_energy_ratio,
        )
        badges: List[str] = []
        if ref_path and not repaint_enable:
            if remix_mode == REMIX_MODE_SDEDIT:
                badges.append(f"SDEdit ({float(remix_strength):.2f})")
            else:
                badges.append("Style Cover")
        if bool(instrumental):
            badges.append("Instrumental")
        if bool(rec.refine):
            badges.append(f"Refine {rec.refine_denoise:.2f}")
        if int(rec.lm_best_of_n) > 1:
            badges.append(f"Best-of-{int(rec.lm_best_of_n)}")
        if rec.master_profile and rec.master_profile != "none":
            badges.append(f"Master:{rec.master_profile}")
        if bool(rec.auto_adaptive):
            badges.insert(0, "Auto-Adaptive")
        if bool(rec.mix_polish):
            badges.append("Mix Polish")
        if res.stem_result is not None:
            badges.append("6 Stems")
        mode_badge = (" • " + " • ".join(badges)) if badges else ""
        bar_html = _render_hardware_bar(
            peak_vram_override_mb=rec.peak_vram_mb,
            post_purge_ram_override_mb=rec.post_purge_ram_mb,
            note=f"Done • {rec.solver_name}{mode_badge}",
        )
        status_html = (
            f'<div class="studio-status-box">'
            f'Completed [{rec.dit_variant} ({rec.dit_render_mode}){mode_badge}] • O{rec.solver_order} {rec.solver_name} • '
            f'seed={rec.seed} • {rec.duration_seconds:.0f}s @ 48kHz → {html.escape(Path(res.audio_path).name)}'
            f'</div>'
        )
        if res.stem_result is not None:
            sr_out = res.stem_result
            stem_updates = (
                sr_out.stem_paths.get("vocals"),
                sr_out.stem_paths.get("drums"),
                sr_out.stem_paths.get("bass"),
                sr_out.stem_paths.get("guitar"),
                sr_out.stem_paths.get("piano"),
                sr_out.stem_paths.get("other"),
                sr_out.zip_path,
                (
                    f'<div class="studio-status-box">'
                    f'Auto-separated 6 stems (48 kHz WAV) in <strong>{sr_out.wall_clock_sec:.1f}s</strong> • '
                    f'ZIP: <strong>{html.escape(Path(sr_out.zip_path).name)}</strong>'
                    f'</div>'
                ),
            )
        else:
            stem_updates = (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
            )
        adaptive_md = _render_adaptive_telemetry_md(rec, res.adaptive_telemetry)
        return (
            res.audio_path,
            kpi_html,
            acoustic_html,
            adaptive_md,
            status_html,
            bar_html,
            _compact_df(BENCHMARK_LOGGER.load_dataframe()),
            *stem_updates,
        )
    except Exception as exc:
        logger.exception("Single synthesis failed")
        kpi_html, acoustic_html = _render_kpi_cards()
        err_html = (
            f'<div class="studio-status-box err">'
            f'<strong>{html.escape(type(exc).__name__)}:</strong> {html.escape(str(exc))}'
            f'</div>'
        )
        return (
            None,
            kpi_html,
            acoustic_html,
            _render_adaptive_telemetry_md(),
            err_html,
            _render_hardware_bar(note="Error"),
            _compact_df(BENCHMARK_LOGGER.load_dataframe()),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )


def _format_wavefront_live_label(msg: str) -> str:
    """Normalize live Wavefront progress messages into canonical 4-wave UI banners."""
    if msg.startswith("Wave 1/4"):
        return msg if "5Hz-LM" in msg else f"Wave 1/4: 5Hz-LM — {msg}"
    if msg.startswith("Wave 2/4"):
        return msg.replace("Wave 2/4: DiT [", "Wave 2/4: DiT 4B-XL [")
    if msg.startswith("Wave 3/4"):
        return msg if "Oobleck VAE" in msg else f"Wave 3/4: Oobleck VAE — {msg}"
    if msg.startswith("Wave 4/4"):
        if "Demucs + Dual-CLAP" in msg:
            return msg
        tail = msg.split(":", 1)[1].strip() if ":" in msg else msg
        return f"Wave 4/4: Demucs + Dual-CLAP — {tail}"
    return msg


def stream_multi_order_benchmark_ui(
    o1_selected: List[str],
    o2_selected: List[str],
    o3_selected: List[str],
    budget_mode_label: str,
    shared_steps: int,
    target_nfe_budget: int,
    dit_variant: str,
    dit_render_mode: str,
    lm_variant: str,
    lm_render_mode: str,
    lm_best_of_n: int,
    refine: bool,
    refine_denoise: float,
    master_profile: str,
    prompt_tags: str,
    lyrics: str,
    instrumental: bool,
    auto_hiragana: bool,
    duration_seconds: float,
    guidance_scale: float,
    timestep_shift: float,
    seed: int,
    cfg_type: str,
    use_lm_planner: bool,
    compute_clap: bool,
    mix_polish: bool,
    bpm: Optional[float],
    key_scale: str,
    time_signature: str,
    audio_format: str,
    reference_audio: Optional[str],
    remix_mode: str,
    remix_strength: float,
    lm_rep_penalty: float = 1.12,
    teacache_thresh: float = 0.08,
    cfg_start: float = 0.0,
    cfg_end: float = 0.92,
    exec_mode_label: str = "Wavefront Coalesced (1× Model Load/Stage)",
    eval_dual_clap: bool = True,
    resume_batch_id: str = "",
    keep_cache: bool = True,
    progress=gr.Progress(track_tqdm=False),
) -> Generator[List[Any], None, None]:
    """Stream live per-solver benchmark rows, audio players, and telemetry via `yield`."""
    ref_path = reference_audio if (isinstance(reference_audio, str) and reference_audio.strip()) else None
    cfg_start_f, cfg_end_f = float(cfg_start), float(cfg_end)
    cfg_interval_str = f"{min(cfg_start_f, cfg_end_f):.2f},{max(cfg_start_f, cfg_end_f):.2f}"
    selected_solvers = list(o1_selected or []) + list(o2_selected or []) + list(o3_selected or [])
    if not selected_solvers:
        selected_solvers = ["euler", "ab2", "ab3"]

    budget_mode = "equal_nfe" if "NFE" in budget_mode_label else "equal_steps"
    use_wavefront = "Wavefront" in str(exec_mode_label or "")
    dual_clap_active = bool(compute_clap and eval_dual_clap)
    clean_resume_id = (resume_batch_id or "").strip() or None

    total = len(selected_solvers)
    audio_updates: List[Any] = [gr.update(value=None, label=f"Slot {i + 1}", visible=False) for i in range(8)]
    completed_results = []

    csv_file = str(BENCHMARK_LOGGER.csv_path) if BENCHMARK_LOGGER.csv_path.exists() else None
    json_file = str(BENCHMARK_LOGGER.json_path) if BENCHMARK_LOGGER.json_path.exists() else None

    def _build_req_for_solver(solver: str) -> SynthesisRequest:
        steps = (
            compute_steps_for_nfe_budget(solver, int(target_nfe_budget))
            if budget_mode == "equal_nfe"
            else int(shared_steps)
        )
        return SynthesisRequest(
            dit_variant=dit_variant,
            dit_render_mode=dit_render_mode or "auto",
            lm_variant=lm_variant or DEFAULT_LM_VARIANT,
            lm_render_mode=lm_render_mode or "auto",
            lm_best_of_n=int(lm_best_of_n),
            refine=bool(refine),
            refine_denoise=float(refine_denoise),
            master_profile=(master_profile or "none"),
            prompt_tags=prompt_tags.strip(),
            lyrics=lyrics,
            duration_seconds=float(duration_seconds),
            solver_name=solver,
            num_inference_steps=steps,
            guidance_scale=float(guidance_scale),
            timestep_shift=float(timestep_shift),
            seed=int(seed),
            cfg_type=cfg_type,
            use_lm_planner=bool(use_lm_planner),
            compute_clap=bool(compute_clap),
            eval_dual_clap=dual_clap_active,
            bpm=int(bpm) if bpm and bpm > 0 else None,
            key_scale=key_scale.strip() or None,
            time_signature=time_signature.strip() or None,
            audio_format=audio_format,
            budget_mode=budget_mode,
            reference_audio_path=ref_path,
            remix_strength=float(remix_strength),
            remix_mode=remix_mode or REMIX_MODE_STYLE_COVER,
            instrumental=bool(instrumental),
            auto_hiragana=bool(auto_hiragana),
            mix_polish=bool(mix_polish),
            lm_repetition_penalty=float(lm_rep_penalty),
            teacache_thresh=float(teacache_thresh),
            cfg_interval=cfg_interval_str,
            auto_adaptive=False,
        )

    exec_badge = "Wavefront Coalesced (4 Waves)" if use_wavefront else "Sequential Per-Track"
    init_status = (
        f'<div class="studio-status-box">'
        f'Initializing {html.escape(exec_badge)} ({total} solvers • mode=<strong>{budget_mode}</strong> • '
        f'seed={int(seed)} • Dual-CLAP=<strong>{"ON" if dual_clap_active else "OFF"}</strong>'
        f'{f" • resume={html.escape(clean_resume_id)}" if clean_resume_id else ""})...'
        f'</div>'
    )
    yield [
        _compact_df(pd.DataFrame(columns=THESIS_TELEMETRY_COLUMNS)),
        init_status,
        _render_hardware_bar(note=f"Benchmark 0/{total}"),
        csv_file,
        json_file,
        None,
        *audio_updates,
    ]

    try:
        if use_wavefront:
            wf_items = [
                WavefrontJobItem(req=_build_req_for_solver(solver), item_idx=idx, label=f"item_{idx:03d}_{solver}")
                for idx, solver in enumerate(selected_solvers)
            ]
            runner = WavefrontBatchRunner(
                pipeline=PIPELINE,
                cache_root=BENCHMARK_LOGGER.benchmark_dir / "wavefront_cache",
            )
            wave_banner_html = (
                '<div class="studio-status-box">'
                'Executing Stage-Coalesced Pipeline: '
                '<strong>Wave 1/4: 5Hz-LM</strong> &rarr; '
                '<strong>Wave 2/4: DiT 4B-XL</strong> &rarr; '
                '<strong>Wave 3/4: Oobleck VAE</strong> &rarr; '
                '<strong>Wave 4/4: Demucs + Dual-CLAP</strong>'
                '</div>'
            )
            yield [
                _compact_df(pd.DataFrame(columns=THESIS_TELEMETRY_COLUMNS)),
                wave_banner_html,
                _render_hardware_bar(note="Wave 1/4: 5Hz-LM"),
                csv_file,
                json_file,
                None,
                *audio_updates,
            ]

            def _wf_cb(msg: str, frac: float) -> None:
                progress(frac, desc=_format_wavefront_live_label(msg))

            wf_res = runner.run_batch(
                items=wf_items,
                batch_id=clean_resume_id,
                resume=True,
                eval_clap=bool(compute_clap),
                eval_dual_clap=dual_clap_active,
                keep_cache=bool(keep_cache),
                log_to_benchmarks=True,
                progress_callback=_wf_cb,
            )
            completed_results = list(wf_res.results)
            for idx, res in enumerate(completed_results):
                rec = res.record
                if idx < 8:
                    clap_s = f" | CLAP {rec.clap_score:.3f}" if rec.clap_score is not None else ""
                    peak_s = f" (Peak10s {rec.clap_peak_window_score:.3f})" if rec.clap_peak_window_score is not None else ""
                    fused_s = f" | Music {rec.clap_music_fused_score:.3f}" if rec.clap_music_fused_score is not None else ""
                    audio_updates[idx] = gr.update(
                        value=res.audio_path,
                        label=(
                            f"[O{rec.solver_order}] {rec.solver_name} • {rec.scheduler_steps} steps "
                            f"({rec.total_nfe} NFE) • {rec.wall_clock_sec:.1f}s • {rec.peak_vram_mb:.0f} MB"
                            f"{clap_s}{peak_s}{fused_s}"
                        ),
                        visible=True,
                    )

            mos_zip: Optional[Path] = None
            if completed_results:
                _, _, mos_zip = BENCHMARK_LOGGER.export_mos_bundle([r.record for r in completed_results])

            final_df = _compact_df(pd.DataFrame([r.record.to_dict() for r in completed_results]))
            csv_file = str(BENCHMARK_LOGGER.csv_path) if BENCHMARK_LOGGER.csv_path.exists() else None
            json_file = str(BENCHMARK_LOGGER.json_path) if BENCHMARK_LOGGER.json_path.exists() else None
            mos_file = str(mos_zip) if (mos_zip and mos_zip.exists()) else None
            max_vram = max((r.record.peak_vram_mb for r in completed_results), default=0.0)
            last_ram = completed_results[-1].record.post_purge_ram_mb if completed_results else 0.0

            done_status = (
                f'<div class="studio-status-box">'
                f'Wavefront Coalesced Complete [batch=<code>{html.escape(wf_res.batch_id)}</code> • '
                f'{len(completed_results)} solvers • <strong>{wf_res.total_model_loads} model loads</strong> '
                f'(saved ~<strong>{wf_res.estimated_loads_saved}</strong> redundant loads) • '
                f'total={wf_res.total_batch_wall_s:.1f}s '
                f'(W1 {wf_res.wave1_wall_s:.1f}s / W2 {wf_res.wave2_wall_s:.1f}s / '
                f'W3 {wf_res.wave3_wall_s:.1f}s / W4 {wf_res.wave4_wall_s:.1f}s)] • '
                f'MOS Bundle: <strong>{html.escape(mos_zip.name if mos_zip else "N/A")}</strong>'
                f'</div>'
            )
            yield [
                final_df,
                done_status,
                _render_hardware_bar(
                    peak_vram_override_mb=max_vram,
                    post_purge_ram_override_mb=last_ram,
                    note=f"Wavefront Done ({wf_res.total_model_loads} loads)",
                ),
                csv_file,
                json_file,
                mos_file,
                *audio_updates,
            ]
            return

        for idx, solver in enumerate(selected_solvers):
            req = _build_req_for_solver(solver)
            steps = req.num_inference_steps

            def _sub_cb(msg: str, frac: float) -> None:
                overall = (idx + frac) / max(1, total)
                progress(overall, desc=f"[{idx + 1}/{total} {solver} (steps={steps})] {msg}")

            # Keep cached bf16 LM plan & conditioning locked across every solver in the sweep!
            res = PIPELINE.generate(req, progress_callback=_sub_cb, keep_plan_cache=(idx < total - 1))
            completed_results.append(res)
            rec = res.record

            if idx < 8:
                clap_s = f" | CLAP {rec.clap_score:.3f}" if rec.clap_score is not None else ""
                peak_s = f" (Peak10s {rec.clap_peak_window_score:.3f})" if rec.clap_peak_window_score is not None else ""
                fused_s = f" | Music {rec.clap_music_fused_score:.3f}" if rec.clap_music_fused_score is not None else ""
                audio_updates[idx] = gr.update(
                    value=res.audio_path,
                    label=(
                        f"[O{rec.solver_order}] {rec.solver_name} • {rec.scheduler_steps} steps "
                        f"({rec.total_nfe} NFE) • {rec.wall_clock_sec:.1f}s • {rec.peak_vram_mb:.0f} MB"
                        f"{clap_s}{peak_s}{fused_s}"
                    ),
                    visible=True,
                )

            batch_df = _compact_df(pd.DataFrame([r.record.to_dict() for r in completed_results]))
            csv_file = str(BENCHMARK_LOGGER.csv_path) if BENCHMARK_LOGGER.csv_path.exists() else None
            json_file = str(BENCHMARK_LOGGER.json_path) if BENCHMARK_LOGGER.json_path.exists() else None
            step_status = (
                f'<div class="studio-status-box">'
                f'Streaming Benchmark [{idx + 1}/{total}] • Finished <strong>[O{rec.solver_order}] {rec.solver_name}</strong> '
                f'({rec.total_nfe} NFE, {rec.wall_clock_sec:.2f}s, Peak VRAM {rec.peak_vram_mb:.0f} MB)'
                f'</div>'
            )
            yield [
                batch_df,
                step_status,
                _render_hardware_bar(
                    peak_vram_override_mb=rec.peak_vram_mb,
                    post_purge_ram_override_mb=rec.post_purge_ram_mb,
                    note=f"Benchmark {idx + 1}/{total}",
                ),
                csv_file,
                json_file,
                None,
                *audio_updates,
            ]

        mos_zip: Optional[Path] = None
        if completed_results:
            _, _, mos_zip = BENCHMARK_LOGGER.export_mos_bundle([r.record for r in completed_results])

        final_df = _compact_df(pd.DataFrame([r.record.to_dict() for r in completed_results]))
        csv_file = str(BENCHMARK_LOGGER.csv_path) if BENCHMARK_LOGGER.csv_path.exists() else None
        json_file = str(BENCHMARK_LOGGER.json_path) if BENCHMARK_LOGGER.json_path.exists() else None
        mos_file = str(mos_zip) if (mos_zip and mos_zip.exists()) else None
        max_vram = max((r.record.peak_vram_mb for r in completed_results), default=0.0)
        last_ram = completed_results[-1].record.post_purge_ram_mb if completed_results else 0.0

        done_status = (
            f'<div class="studio-status-box">'
            f'Benchmark Complete ({len(completed_results)} solvers • mode=<strong>{budget_mode}</strong> • '
            f'seed={int(seed)} • backbone={html.escape(dit_variant)}) • '
            f'MOS Blind Bundle ready: <strong>{html.escape(mos_zip.name if mos_zip else "N/A")}</strong>'
            f'</div>'
        )
        yield [
            final_df,
            done_status,
            _render_hardware_bar(
                peak_vram_override_mb=max_vram,
                post_purge_ram_override_mb=last_ram,
                note="Benchmark Done",
            ),
            csv_file,
            json_file,
            mos_file,
            *audio_updates,
        ]
    except Exception as exc:
        logger.exception("Streaming multi-order benchmark failed")
        err_status = (
            f'<div class="studio-status-box err">'
            f'<strong>{html.escape(type(exc).__name__)}:</strong> {html.escape(str(exc))}'
            f'</div>'
        )
        partial_df = (
            _compact_df(pd.DataFrame([r.record.to_dict() for r in completed_results]))
            if completed_results
            else _compact_df(pd.DataFrame(columns=THESIS_TELEMETRY_COLUMNS))
        )
        yield [
            partial_df,
            err_status,
            _render_hardware_bar(note="Benchmark Error"),
            csv_file,
            json_file,
            None,
            *audio_updates,
        ]
    finally:
        PIPELINE.clear_plan_cache()


def _apply_theme_and_css_no_deprecation(demo: gr.Blocks) -> gr.Blocks:
    """Apply dark slate/zinc theme & CSS on Gradio 5.x without triggering Gradio 6 constructor warnings."""
    theme = _build_studio_theme()
    demo.theme = theme
    demo.theme_css = theme._get_theme_css()
    demo.stylesheets = theme._stylesheets
    demo.theme_hash = hashlib.sha256(demo.theme_css.encode("utf-8")).hexdigest()
    demo.css = STUDIO_CSS
    return demo


def build_ui() -> gr.Blocks:
    initial_kpi_html, initial_acoustic_html = _render_kpi_cards()

    with gr.Blocks(title="ACE-Step 1.5 — Audio Workstation & Multi-Order ODE Studio") as demo:
        # ===================================================================
        # TOP HARDWARE TELEMETRY BAR
        # ===================================================================
        with gr.Row(elem_classes=["telemetry-bar-row"]):
            with gr.Column(scale=9, min_width=480):
                hw_bar_html = gr.HTML(value=_render_hardware_bar(), padding=False)
            with gr.Column(scale=1, min_width=150):
                purge_btn = gr.Button(
                    "Purge VRAM/RAM",
                    variant="secondary",
                    size="sm",
                    elem_id="purge-btn",
                )

        # ===================================================================
        # TWO-COLUMN STUDIO LAYOUT (35% Control Rack / 65% Output Workspace)
        # ===================================================================
        with gr.Row(elem_classes=["studio-columns"]):
            # ---------------------------------------------------------------
            # LEFT PANEL (35%): Studio Control Rack
            # ---------------------------------------------------------------
            with gr.Column(scale=35, min_width=360, elem_classes=["left-rack"]):
                ctrl_auto_adaptive = gr.Checkbox(
                    label="Auto-Adaptive Closed-Loop Mode (3-Checkpoint Real-Time Controller)",
                    value=True,
                    info=(
                        "0.0 MB VRAM real-time controller: locks native <=240s horizon & 1.7B BF16 LM, "
                        "modulates Stage 1A anti-loop penalty, guards Stage 2 transients, and routes Stage 3 mastering."
                    ),
                )
                with gr.Accordion("Style Tags & Structured Lyrics", open=True, elem_classes=["studio-accordion"]):
                    ctrl_tags = gr.Textbox(
                        label="Style / Genre / Instrument Caption",
                        value=DEFAULT_TAGS,
                        lines=2,
                        placeholder="e.g. synthwave pop, warm analog pads, 118 bpm...",
                    )
                    with gr.Row():
                        ctrl_instrumental = gr.Checkbox(
                            label="Instrumental Mode (No Vocals)",
                            value=False,
                        )
                        ctrl_auto_hiragana = gr.Checkbox(
                            label="Auto-Hiragana (JP)",
                            value=True,
                        )
                    ctrl_lyrics = gr.Textbox(
                        label="Structured Lyrics ([intro], [verse], [chorus], [bridge], [outro])",
                        value=DEFAULT_LYRICS,
                        lines=8,
                        placeholder="[intro]\n[verse]\nWrite lyrics here...",
                    )
                    with gr.Row():
                        ctrl_bpm = gr.Number(label="BPM (0=auto)", value=0, precision=0)
                        ctrl_key = gr.Textbox(label="Key / Scale", value="", placeholder="C minor")
                        ctrl_ts = gr.Textbox(label="Time Sig", value="", placeholder="4")

                with gr.Accordion("Model Selection, Render Mode & ODE Solver", open=True, elem_classes=["studio-accordion"]):
                    gr.HTML(value=_render_order_legend(), padding=False)
                    ctrl_solver = gr.Dropdown(
                        label="Active Flow-Matching ODE Solver",
                        choices=GROUPED_SOLVER_CHOICES,
                        value="heun",
                    )
                    _init_formula_md, _init_formula_raw = _render_solver_formula_outputs("heun")
                    ctrl_solver_formula_md = gr.Markdown(
                        value=_init_formula_md,
                        latex_delimiters=[
                            {"left": "$$", "right": "$$", "display": True},
                            {"left": "$", "right": "$", "display": False},
                        ],
                    )
                    ctrl_solver_latex_raw = gr.Code(
                        label="Raw LaTeX Formula (Copy to Overleaf / Thesis)",
                        value=_init_formula_raw,
                        language=None,
                        interactive=False,
                        lines=2,
                    )
                    ctrl_dit = gr.Dropdown(
                        label="Pemilihan Model DiT (2B & 4B XL Non-Distilled; turbo excluded)",
                        choices=ALLOWED_DIT_CHOICES,
                        value=DEFAULT_DIT_VARIANT,
                    )
                    ctrl_dit_render_mode = gr.Dropdown(
                        label="Cara Render DiT (Precision / Offload Strategy)",
                        choices=DIT_RENDER_MODE_CHOICES,
                        value="auto",
                    )
                    with gr.Row():
                        ctrl_lm_model = gr.Dropdown(
                            label="5Hz LM Planner Model (T2M)",
                            choices=LM_MODEL_CHOICES,
                            value=DEFAULT_LM_VARIANT,
                        )
                        ctrl_lm_render_mode = gr.Dropdown(
                            label="Cara Render 5Hz LM",
                            choices=LM_RENDER_MODE_CHOICES,
                            value="auto",
                        )
                    ctrl_lm_best_of_n = gr.Slider(
                        label="5Hz LM Best-of-N Semantic Reranking (1 = Fast, 2–4 = Higher Musical Coherence)",
                        minimum=1,
                        maximum=4,
                        step=1,
                        value=1,
                    )
                    ctrl_model_hint_html = gr.HTML(
                        value=render_model_render_hint(
                            DEFAULT_DIT_VARIANT,
                            "auto",
                            DEFAULT_LM_VARIANT,
                            "auto",
                            True,
                        ),
                        padding=False,
                    )

                with gr.Accordion("Sampling & Seed Controls", open=True, elem_classes=["studio-accordion"]):
                    with gr.Row():
                        ctrl_steps = gr.Slider(label="Steps", minimum=2, maximum=100, step=1, value=30)
                        ctrl_duration = gr.Slider(label="Duration (s)", minimum=10, maximum=600, step=1, value=30)
                    with gr.Row():
                        ctrl_guidance = gr.Slider(label="Guidance Scale", minimum=1.0, maximum=20.0, step=0.5, value=7.0)
                        ctrl_shift = gr.Slider(label="Timestep Shift", minimum=1.0, maximum=6.0, step=0.1, value=3.0)
                    with gr.Row():
                        lm_rep_penalty_slider = gr.Slider(
                            label="5Hz-LM Repetition Penalty",
                            minimum=1.0,
                            maximum=1.35,
                            step=0.01,
                            value=1.12,
                            info="Penalizes repeated 5Hz audio tokens to prevent long-form looping (1.0 = off, 1.12 = calibrated default).",
                        )
                        teacache_thresh_slider = gr.Slider(
                            label="TeaCache Threshold",
                            minimum=0.0,
                            maximum=0.30,
                            step=0.01,
                            value=0.08,
                            info="Relative AdaLN drift threshold for skipping redundant DiT blocks (0.0 = off, 0.08 = balanced, 0.12 = fast).",
                        )
                    with gr.Row():
                        cfg_interval_start_slider = gr.Slider(
                            label="CFG Interval Start",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=0.0,
                            info="Normalized denoising step start for active CFG (0.0 = from start).",
                        )
                        cfg_interval_end_slider = gr.Slider(
                            label="CFG Interval End",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=0.92,
                            info="Normalized denoising step cutoff for active CFG (0.92 preserves vocal suppression & >4 kHz brightness).",
                        )
                    with gr.Row():
                        ctrl_seed = gr.Number(label="Deterministic Seed", value=42, precision=0)
                        ctrl_cfg_type = gr.Dropdown(label="Guidance Mode", choices=["apg", "cfg"], value="apg")
                        ctrl_format = gr.Radio(label="Format", choices=["wav", "flac"], value="wav")
                    with gr.Row():
                        ctrl_use_lm = gr.Checkbox(label="5Hz LM Planner (Deterministic)", value=True)
                        ctrl_use_clap = gr.Checkbox(label="Ephemeral CLAP Score", value=True)
                    with gr.Row():
                        ctrl_refine = gr.Checkbox(
                            label="Two-Stage Selective Refinement (Polish High-Freq Artifacts)",
                            value=False,
                        )
                        ctrl_refine_denoise = gr.Slider(
                            label="Refine Denoise",
                            minimum=0.05,
                            maximum=0.60,
                            step=0.05,
                            value=0.20,
                        )
                    ctrl_master_profile = gr.Dropdown(
                        label="Stage 3 Stem-Aware Mastering Profile (htdemucs_6s -> CPU DSP)",
                        choices=MASTER_PROFILE_CHOICES,
                        value="none",
                    )
                    with gr.Row():
                        ctrl_vae_variant = gr.Dropdown(
                            label="Stage 3A VAE Decoder",
                            choices=VAE_VARIANT_CHOICES,
                            value=DEFAULT_VAE_VARIANT,
                            info="Drop-in FP32 decoder (ScragVAE lazy-downloads automatically when selected).",
                        )
                        ctrl_vae_custom_path = gr.Textbox(
                            label="Custom VAE Path (Optional)",
                            placeholder="Leave blank, or path to .gguf / .safetensors dir",
                            value="",
                        )
                    with gr.Row():
                        ctrl_pp_vae_variant = gr.Dropdown(
                            label="Stage 3B Post-Process VAE (HOT-Step-PP-VAE)",
                            choices=PP_VAE_VARIANT_CHOICES,
                            value=DEFAULT_PP_VAE_VARIANT,
                            info="Optional audio->encode->decode refiner (0.0 MB purge before mastering).",
                        )
                        ctrl_pp_vae_mix = gr.Slider(
                            label="PP-VAE Dry/Wet Mix",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=1.0,
                        )
                    with gr.Row():
                        ctrl_mix_polish = gr.Checkbox(
                            label="Studio Mix Polish (Guitar Body + Fizz Control)",
                            value=False,
                        )
                        ctrl_separate_stems = gr.Checkbox(
                            label="Separate 6 Stems (htdemucs_6s)",
                            value=False,
                        )

                with gr.Accordion("Remix / Reference Audio (Cover Mode)", open=True, elem_classes=["studio-accordion"]):
                    ctrl_ref_audio = gr.Audio(
                        type="filepath",
                        label="Reference Audio (Optional - Remix / Cover Mode)",
                    )
                    ctrl_remix_mode = gr.Radio(
                        label="Remix Sub-Mode",
                        choices=list(SUPPORTED_REMIX_MODES),
                        value=REMIX_MODE_STYLE_COVER,
                    )
                    ctrl_remix_strength = gr.Slider(
                        minimum=0.10,
                        maximum=1.00,
                        step=0.05,
                        value=0.85,
                        label="SDEdit Strength (used in Timbral SDEdit mode; full N steps preserved)",
                    )

                synth_btn = gr.Button(
                    "Synthesize Audio",
                    variant="primary",
                    elem_id="synthesize-btn",
                )

            # ---------------------------------------------------------------
            # RIGHT PANEL (65%): Studio Output & Benchmark Workspace
            # ---------------------------------------------------------------
            with gr.Column(scale=65, min_width=560, elem_classes=["right-workspace"]):
                with gr.Tabs():
                    # =======================================================
                    # TAB 1: Synthesis & Repaint Studio
                    # =======================================================
                    with gr.Tab("Synthesis & Repaint Studio"):
                        t1_audio_out = gr.Audio(
                            label="Master Output — 48 kHz Stereo Waveform",
                            type="filepath",
                            interactive=False,
                            waveform_options=gr.WaveformOptions(
                                waveform_color="#6366f1",
                                waveform_progress_color="#22d3ee",
                                show_recording_waveform=False,
                            ),
                            elem_classes=["studio-waveform-audio"],
                        )
                        t1_kpi_html = gr.HTML(value=initial_kpi_html, padding=False)
                        t1_acoustic_html = gr.HTML(value=initial_acoustic_html, padding=False)
                        t1_adaptive_md = gr.Markdown(
                            value=_render_adaptive_telemetry_md(),
                        )
                        t1_status_html = gr.HTML(
                            value='<div class="studio-status-box">Idle • Ready for 2B Non-Distilled BF16 synthesis.</div>',
                            padding=False,
                        )

                        with gr.Accordion(
                            "6-Stem Separation Deck (Vocals / Drums / Bass / Guitar / Piano / Other)",
                            open=False,
                            elem_classes=["studio-accordion"],
                        ):
                            t1_stem_input = gr.Audio(
                                label="Standalone Audio to Split (Optional — auto-falls back to Master Output WAV)",
                                type="filepath",
                            )
                            t1_split_btn = gr.Button(
                                "Split Audio into 6 Stems",
                                variant="secondary",
                            )
                            t1_stem_status = gr.HTML(
                                value='<div class="studio-status-box">Ready • Ephemeral htdemucs_6s (chunked 7.8s, &lt; 3.5 GB VRAM -> immediate purge).</div>',
                                padding=False,
                            )
                            with gr.Row():
                                t1_stem_vocals = gr.Audio(label="Vocals", type="filepath", interactive=False)
                                t1_stem_drums = gr.Audio(label="Drums", type="filepath", interactive=False)
                                t1_stem_bass = gr.Audio(label="Bass", type="filepath", interactive=False)
                            with gr.Row():
                                t1_stem_guitar = gr.Audio(label="Guitar", type="filepath", interactive=False)
                                t1_stem_piano = gr.Audio(label="Piano", type="filepath", interactive=False)
                                t1_stem_other = gr.Audio(label="Other", type="filepath", interactive=False)
                            t1_stem_zip = gr.File(label="Download All 6 Stems (.zip)", value=None)

                        with gr.Accordion("Audio Repaint / Inpainting", open=False, elem_classes=["studio-accordion"]):
                            t1_repaint_en = gr.Checkbox(label="Enable Audio Repaint / Inpainting", value=False)
                            t1_src_audio = gr.Audio(
                                label="Source Audio (ephemeral AutoencoderOobleck Encoder pass)",
                                type="filepath",
                            )
                            with gr.Row():
                                t1_rep_start = gr.Number(label="Repaint Start (s)", value=0.0)
                                t1_rep_end = gr.Number(label="Repaint End (s)", value=10.0)
                                t1_rep_ratio = gr.Slider(
                                    label="Injection Ratio",
                                    minimum=0.1,
                                    maximum=1.0,
                                    step=0.05,
                                    value=0.5,
                                )

                        with gr.Accordion(
                            "Session Experiment History (benchmarks/thesis_experiments.csv)",
                            open=False,
                            elem_classes=["studio-accordion"],
                        ):
                            t1_history = gr.Dataframe(
                                value=_compact_df(BENCHMARK_LOGGER.load_dataframe()),
                                interactive=False,
                                row_count=5,
                                elem_classes=["studio-table"],
                            )

                    # =======================================================
                    # TAB 2: Thesis Multi-Order Benchmark Runner
                    # =======================================================
                    with gr.Tab("Thesis Multi-Order Benchmark Runner"):
                        gr.HTML(
                            '<div class="studio-status-box">'
                            '<strong>Confounding-Variable Lock:</strong> Uses the Style Tags, Lyrics, Duration, Guidance, '
                            'Shift, and Seed from the Left Control Rack. LM Planner & conditioning execute <strong>once</strong> '
                            'in <code>bf16</code> and stay locked while streaming each selected ODE solver live.'
                            '</div>',
                            padding=False,
                        )
                        with gr.Row():
                            t2_o1 = gr.CheckboxGroup(
                                label="Order 1 (Baseline)",
                                choices=O1_CHOICES,
                                value=list(ORDER_1_SOLVERS),
                            )
                            t2_o2 = gr.CheckboxGroup(
                                label="Order 2 (RK2 & 2nd-Order Multistep)",
                                choices=O2_CHOICES,
                                value=["ab2", "dpmpp_2m", "heun", "ralston"],
                            )
                            t2_o3 = gr.CheckboxGroup(
                                label="Order 3 (RK3 & 3rd-Order Multistep)",
                                choices=O3_CHOICES,
                                value=list(ORDER_3_SOLVERS),
                            )

                        with gr.Row():
                            t2_budget_mode = gr.Radio(
                                label="Comparison Preset",
                                choices=[
                                    "Equal-Steps (Same N)",
                                    "Equal-NFE Compute Budget (Iso-Compute)",
                                ],
                                value="Equal-NFE Compute Budget (Iso-Compute)",
                                scale=2,
                            )
                            t2_shared_steps = gr.Slider(
                                label="Equal-Steps N",
                                minimum=4,
                                maximum=100,
                                step=1,
                                value=20,
                                scale=1,
                            )
                            t2_nfe_budget = gr.Slider(
                                label="Target NFE Budget",
                                minimum=8,
                                maximum=120,
                                step=2,
                                value=30,
                                scale=1,
                            )

                        with gr.Row():
                            t2_exec_mode = gr.Radio(
                                label="Execution Mode",
                                choices=[
                                    "Wavefront Coalesced (1× Model Load/Stage)",
                                    "Sequential Per-Track",
                                ],
                                value="Wavefront Coalesced (1× Model Load/Stage)",
                                scale=2,
                            )
                            t2_resume_batch_id = gr.Textbox(
                                label="Resume Batch ID (Optional)",
                                value="",
                                placeholder="e.g. wf_20261208_120000",
                                scale=1,
                            )
                        with gr.Row():
                            t2_dual_clap = gr.Checkbox(
                                label="Dual-CLAP Evaluation (htsat-unfused + larger_clap_music)",
                                value=True,
                            )
                            t2_keep_cache = gr.Checkbox(
                                label="Keep Intermediate .pt Cache",
                                value=True,
                            )

                        t2_run_btn = gr.Button(
                            "Run Thesis Multi-Order Benchmark (Live Streaming)",
                            variant="primary",
                        )
                        t2_status_html = gr.HTML(
                            value='<div class="studio-status-box">Ready • Select solvers and preset above to stream benchmark results.</div>',
                            padding=False,
                        )
                        t2_table = gr.Dataframe(
                            label="Live Multi-Order Comparison Metrics",
                            value=_compact_df(BENCHMARK_LOGGER.load_dataframe()),
                            interactive=False,
                            row_count=5,
                            elem_classes=["studio-table"],
                        )

                        with gr.Row():
                            t2_csv_dl = gr.File(
                                label="Download thesis_experiments.csv",
                                value=str(BENCHMARK_LOGGER.csv_path) if BENCHMARK_LOGGER.csv_path.exists() else None,
                            )
                            t2_json_dl = gr.File(
                                label="Download thesis_experiments.json",
                                value=str(BENCHMARK_LOGGER.json_path) if BENCHMARK_LOGGER.json_path.exists() else None,
                            )
                            t2_mos_dl = gr.File(
                                label="Download Anonymized MOS Bundle (.zip)",
                                value=None,
                            )

                        t2_audio_slots: List[gr.Audio] = []
                        with gr.Row():
                            for i in range(4):
                                t2_audio_slots.append(
                                    gr.Audio(
                                        label=f"Solver {i + 1}",
                                        type="filepath",
                                        visible=False,
                                        interactive=False,
                                    )
                                )
                        with gr.Row():
                            for i in range(4, 8):
                                t2_audio_slots.append(
                                    gr.Audio(
                                        label=f"Solver {i + 1}",
                                        type="filepath",
                                        visible=False,
                                        interactive=False,
                                    )
                                )

        # ===================================================================
        # EVENT WIRING
        # ===================================================================
        purge_btn.click(
            fn=manual_memory_purge,
            inputs=[],
            outputs=[hw_bar_html, t1_status_html],
        )

        ctrl_instrumental.change(
            fn=toggle_instrumental_mode,
            inputs=[ctrl_instrumental],
            outputs=[ctrl_lyrics],
        )

        ctrl_ref_audio.change(
            fn=sync_duration_from_reference_audio,
            inputs=[ctrl_ref_audio],
            outputs=[ctrl_duration, t1_status_html],
        )

        t1_split_btn.click(
            fn=run_standalone_6stem_split,
            inputs=[t1_stem_input, t1_audio_out],
            outputs=[
                t1_stem_vocals,
                t1_stem_drums,
                t1_stem_bass,
                t1_stem_guitar,
                t1_stem_piano,
                t1_stem_other,
                t1_stem_zip,
                t1_stem_status,
                hw_bar_html,
            ],
        )

        ctrl_solver.change(
            fn=_render_solver_formula_outputs,
            inputs=[ctrl_solver],
            outputs=[ctrl_solver_formula_md, ctrl_solver_latex_raw],
        )

        for _ctrl in (ctrl_dit, ctrl_dit_render_mode, ctrl_lm_model, ctrl_lm_render_mode, ctrl_use_lm):
            _ctrl.change(
                fn=render_model_render_hint,
                inputs=[ctrl_dit, ctrl_dit_render_mode, ctrl_lm_model, ctrl_lm_render_mode, ctrl_use_lm],
                outputs=[ctrl_model_hint_html],
            )

        synth_btn.click(
            fn=run_single_synthesis,
            inputs=[
                ctrl_dit,
                ctrl_dit_render_mode,
                ctrl_lm_model,
                ctrl_lm_render_mode,
                ctrl_lm_best_of_n,
                ctrl_refine,
                ctrl_refine_denoise,
                ctrl_master_profile,
                ctrl_tags,
                ctrl_lyrics,
                ctrl_instrumental,
                ctrl_auto_hiragana,
                ctrl_duration,
                ctrl_solver,
                ctrl_steps,
                ctrl_guidance,
                ctrl_shift,
                ctrl_seed,
                ctrl_cfg_type,
                ctrl_use_lm,
                ctrl_use_clap,
                ctrl_mix_polish,
                ctrl_separate_stems,
                ctrl_bpm,
                ctrl_key,
                ctrl_ts,
                ctrl_format,
                ctrl_ref_audio,
                ctrl_remix_mode,
                ctrl_remix_strength,
                t1_repaint_en,
                t1_src_audio,
                t1_rep_start,
                t1_rep_end,
                t1_rep_ratio,
                lm_rep_penalty_slider,
                teacache_thresh_slider,
                cfg_interval_start_slider,
                cfg_interval_end_slider,
                ctrl_auto_adaptive,
                ctrl_vae_variant,
                ctrl_vae_custom_path,
                ctrl_pp_vae_variant,
                ctrl_pp_vae_mix,
            ],
            outputs=[
                t1_audio_out,
                t1_kpi_html,
                t1_acoustic_html,
                t1_adaptive_md,
                t1_status_html,
                hw_bar_html,
                t1_history,
                t1_stem_vocals,
                t1_stem_drums,
                t1_stem_bass,
                t1_stem_guitar,
                t1_stem_piano,
                t1_stem_other,
                t1_stem_zip,
                t1_stem_status,
            ],
        )

        t2_run_btn.click(
            fn=stream_multi_order_benchmark_ui,
            inputs=[
                t2_o1,
                t2_o2,
                t2_o3,
                t2_budget_mode,
                t2_shared_steps,
                t2_nfe_budget,
                ctrl_dit,
                ctrl_dit_render_mode,
                ctrl_lm_model,
                ctrl_lm_render_mode,
                ctrl_lm_best_of_n,
                ctrl_refine,
                ctrl_refine_denoise,
                ctrl_master_profile,
                ctrl_tags,
                ctrl_lyrics,
                ctrl_instrumental,
                ctrl_auto_hiragana,
                ctrl_duration,
                ctrl_guidance,
                ctrl_shift,
                ctrl_seed,
                ctrl_cfg_type,
                ctrl_use_lm,
                ctrl_use_clap,
                ctrl_mix_polish,
                ctrl_bpm,
                ctrl_key,
                ctrl_ts,
                ctrl_format,
                ctrl_ref_audio,
                ctrl_remix_mode,
                ctrl_remix_strength,
                lm_rep_penalty_slider,
                teacache_thresh_slider,
                cfg_interval_start_slider,
                cfg_interval_end_slider,
                t2_exec_mode,
                t2_dual_clap,
                t2_resume_batch_id,
                t2_keep_cache,
            ],
            outputs=[
                t2_table,
                t2_status_html,
                hw_bar_html,
                t2_csv_dl,
                t2_json_dl,
                t2_mos_dl,
                *t2_audio_slots,
            ],
        )

    return _apply_theme_and_css_no_deprecation(demo)


def _patch_gradio_large_audio_serving() -> None:
    """Fix Gradio 5.x `h11._util.LocalProtocolError: Too much data for declared Content-Length`.

    Two upstream bugs collide when serving large 240s 48 kHz stereo WAV/FLAC files (~69 MB):
      1. `gradio.brotli_middleware.BrotliMiddleware` can conflict with Starlette `FileResponse` /
         `RangedFileResponse` `Content-Length` headers on `/file=` routes.
      2. `gradio.routes` copies raw `request.headers` into `RangedFileResponse` (carrying over
         stale headers) and `RangedFileResponse.__call__` clamps `end` to `st_size` instead of
         `st_size - 1`, causing an off-by-1 `Content-Length` mismatch on HTTP 206 seeks.
    """
    try:
        from gradio.brotli_middleware import BrotliMiddleware

        if not getattr(BrotliMiddleware, "_acestep_audio_patched", False):
            _orig_excluded = BrotliMiddleware._is_handler_excluded
            _audio_exts = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")

            def _is_handler_excluded_patched(self, scope) -> bool:
                path = str(scope.get("path", "") or "").lower()
                if "/file=" in path or path.endswith(_audio_exts):
                    return True
                return _orig_excluded(self, scope)

            BrotliMiddleware._is_handler_excluded = _is_handler_excluded_patched  # type: ignore[assignment]
            BrotliMiddleware._acestep_audio_patched = True  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("Could not patch Gradio BrotliMiddleware: %s", exc)

    try:
        import stat
        import aiofiles
        from aiofiles.os import stat as aio_stat
        from gradio.ranged_response import RangedFileResponse

        if not getattr(RangedFileResponse, "_acestep_range_patched", False):
            _HOP_OR_REQ_HEADERS = (
                "host",
                "range",
                "accept-encoding",
                "connection",
                "keep-alive",
                "content-length",
                "content-encoding",
                "transfer-encoding",
                "if-range",
                "if-none-match",
                "if-modified-since",
                "sec-fetch-dest",
                "sec-fetch-mode",
                "sec-fetch-site",
                "user-agent",
                "referer",
                "origin",
                "cookie",
                "accept",
                "accept-language",
            )

            def _set_range_headers_clean(self, byte_range) -> None:
                if not self.stat_result:
                    raise ValueError("No stat result to set range headers with")
                for hdr in _HOP_OR_REQ_HEADERS:
                    if hdr in self.headers:
                        del self.headers[hdr]
                total_length = self.stat_result.st_size
                content_length = max(0, len(byte_range))
                self.headers["accept-ranges"] = "bytes"
                self.headers["content-range"] = f"bytes {byte_range.start}-{byte_range.end}/{total_length}"
                self.headers["content-length"] = str(content_length)

            async def _ranged_call_clean(self, scope, receive, send) -> None:  # noqa: ARG002
                if self.stat_result is None:
                    try:
                        stat_result = await aio_stat(self.path)
                        self.stat_result = stat_result
                    except FileNotFoundError as fnfe:
                        raise RuntimeError(f"File at path {self.path} does not exist.") from fnfe
                    else:
                        if not stat.S_ISREG(stat_result.st_mode):
                            raise RuntimeError(f"File at path {self.path} is not a file.")

                file_size = int(self.stat_result.st_size)
                if file_size <= 0:
                    for hdr in _HOP_OR_REQ_HEADERS:
                        if hdr in self.headers:
                            del self.headers[hdr]
                    self.headers["content-length"] = "0"
                    await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                    return

                # Clamp strictly to valid inclusive last byte index (file_size - 1)
                byte_range = self.range.clamp(0, file_size - 1)
                self.set_range_headers(byte_range)

                async with aiofiles.open(self.path, mode="rb") as file:
                    await file.seek(byte_range.start)
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 206,
                            "headers": self.raw_headers,
                        }
                    )
                    if self.send_header_only or not byte_range:
                        await send({"type": "http.response.body", "body": b"", "more_body": False})
                        return

                    remaining_bytes = len(byte_range)
                    while remaining_bytes > 0:
                        to_read = min(self.chunk_size, remaining_bytes)
                        chunk = await file.read(to_read)
                        if not chunk:
                            await send({"type": "http.response.body", "body": b"", "more_body": False})
                            break
                        if len(chunk) > remaining_bytes:
                            chunk = chunk[:remaining_bytes]
                        remaining_bytes -= len(chunk)
                        await send(
                            {
                                "type": "http.response.body",
                                "body": chunk,
                                "more_body": remaining_bytes > 0,
                            }
                        )

            RangedFileResponse.chunk_size = 65536
            RangedFileResponse.set_range_headers = _set_range_headers_clean  # type: ignore[assignment]
            RangedFileResponse.__call__ = _ranged_call_clean  # type: ignore[assignment]
            RangedFileResponse._acestep_range_patched = True  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("Could not patch Gradio RangedFileResponse: %s", exc)


def main() -> None:
    _patch_gradio_large_audio_serving()
    port = int(os.environ.get("ACESTEP_PORT", "7860"))
    host = os.environ.get("ACESTEP_HOST", "127.0.0.1")
    demo = build_ui()
    logger.info("Launching ACE-Step 1.5 Dark-Mode Audio Workstation UI on http://%s:%d", host, port)
    demo.queue().launch(
        server_name=host,
        server_port=port,
        inbrowser=False,
        show_error=True,
        allowed_paths=[str(ROOT_DIR / "outputs"), str(ROOT_DIR / "benchmarks")],
    )


if __name__ == "__main__":
    main()
