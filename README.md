# ACE-Step 1.5 Custom Pipeline (`v1.8-beta`)

A production-hardened, deterministic, low-VRAM **ACE-Step 1.5** music synthesis, remix, stem-separation, and benchmarking pipeline engineered specifically for consumer **8 GB VRAM Windows GPUs** (validated on **NVIDIA GeForce RTX 4060 Laptop 8 GB**, Ada Lovelace `sm_89`, 32 GB DDR5 RAM, Windows 11 WDDM).

> **Hard Memory Contract:** Strictly **≤ 7,200.0 MB (7.2 GB)** peak VRAM across every stage and verified **0.0 MB** post-purge residual VRAM at every stage transition — supporting **Stage 0 `Qwen3-1.7B` dynamic instrumental arrangement**, full **4B-scale Full FP8 W8A16** synthesis (`5Hz-LM-4B` + `DiT 4B-XL`), **360-second** horizons, **locked FP32 VAE decoding**, **drop-in ScragVAE / HOT-Step-CPP-PP-VAE** (Safetensors & GGUF), **6-stem `htdemucs_6s` mastering**, and **Dual-CLAP** evaluation without PCIe VRAM spilling.

For complete architectural deep-dives, root-cause analyses, and per-track benchmark tables, see [`docs/ENGINEERING_FIXES_SUMMARY.md`](docs/ENGINEERING_FIXES_SUMMARY.md).

---

## What's New in `v1.8-beta` (Features & Hotfixes)

### Features
- **Stage 0 Ephemeral `Qwen3-1.7B` Instrumental Structure Planner (`--auto-structure-mode instruct`, default):**
  - Replaces static `[Instrumental]` prompting with a fast (~4–8s) **Stage 0 `Qwen3-1.7B`** BF16 pass (`src/models/structure_planner.py`, `3,876.2 MB` peak → **`0.0 MB` purge** before Stage 1A) that dynamically invents bespoke, non-prefab `[Intro]` → `[Outro]` progressions tailored to genre, mood, BPM, duration, and seed while enforcing strict vocal-free bracket sanitization.
  - Includes CPU Suno v4.5-all calibrated fallback templates (`src/preprocess/instrumental_structure.py`: `punk_pop_rock`, `neo_soul_groove`, `post_rock_progressive`, `symphonic_ballad`) and experimental `lm_two_step` mode.
  - **120s Emo Rock A/B Verification (`yandika_cross_orde`, `seed=2026`):** `instruct` (`Qwen3-1.7B`) outperformed the fallback template on **Primary CLAP (`0.6208` vs `0.5536`, `+0.0672`)**, **Peak-10s CLAP (`0.6588` vs `0.6258`, `+0.0330`)**, and **HF >4 kHz (`1.91%` vs `0.77%`)** at `5,178.1 MB` peak VRAM (`0.0 MB` residual). **180s Pop Punk** verified at `97.9%` LM code diversity (`5,276.2 MB` peak, `0.0 MB` residual).
- **Custom Hybrid Solvers (`yandika_cross_orde` & `yandika_cross_orde_sde`):**
  - Exact **`23 steps = 63 NFE`** iso-NFE schedule (`PCE 3-NFE` for `t > 0.28` → `Euler 1-NFE` for `t ≤ 0.28`, optional `η=0.10` front-loaded SDE) with centralized KaTeX `latex_formula` metadata for all 10 solvers in Gradio & React Studio.
- **Zero-VRAM Live Render Telemetry UI (`frontend/src/components/LiveTelemetryPanel.tsx`):**
  - Real-time SSE (`type: "telemetry"`) stage stepper, live `t vs step` schedule with `g(t)` overlay, `‖v_t‖` & `RMS(x_t)` trajectory sparklines, and per-chunk Stage 3A VAE decode progress bars.

### Hotfixes
- **Hotfix — `eff_seed` `NameError` & `auto_adaptive` Solver Override (`src/pipeline.py`):** Fixed `NameError: name 'eff_seed' is not defined` in `yandika_cross_orde_sde` (`sde_seed=eff_seed + 31337`) and ensured `auto_adaptive=True` never silently overrides explicitly chosen `solver_name` or `num_inference_steps`.
- **Hotfix — Stage 0 Planner Seeding, Tag Truncation & Tokenizer Wiring (`src/models/structure_planner.py`, `src/tokenizer.py`):** Fixed `ImportError` on `set_deterministic_seed`, tightened concise 1–4 word bracketed tag generation (`max_new_tokens=256`) so full `[Intro]..[Outro]` arcs never truncate mid-song, materialized non-persistent RoPE `inv_freq` buffers, and wired `auto_structure` / `auto_structure_mode` into `build_conditioning_plan` & `build_plan_cache_key`.
- **Hotfix — Zero-`mmap` `0xC0000005` Permanent Fix & WDDM TDR Guide (`src/memory_manager.py`, `docs/ENGINEERING_FIXES_SUMMARY.md`):** Replaced `MapViewOfFile` reads on `4.99 GB` shards with `_DirectSafeTensorsReader` and documented `nvlddmkm` Event ID `153` (`GPUID: 100`) mitigation.

---

## Key Capabilities & Engineering Milestones

### 1. Full FP8 W8A16 Inference & 6.0 GB Isolated Stage Budgeting
- **Per-Channel `FP8 E4M3FN` Weight-Only (`W8A16`):** Both **`5Hz-LM-4B`** (`252` FP8 layers + BF16 tied embeddings/head, `4,547.1 MB`, **36/36 layers 100% GPU-resident** with zero PCIe streaming) and **`DiT 4B-XL`** (`352` FP8 layers + BF16 I/O/norm projections, `4,095.3 MB`, `0.99965` cosine similarity vs BF16) run natively in FP8 W8A16 (`src/models/dit_v15.py`, `src/memory_manager.py`).
- **Strict Sequential Stage Isolation:** Wave 1 is decoupled into isolated **Stage 1A (`5Hz-LM`, `6,000 MB` resident / `6,200 MB` StaticCache guard → `0.0 MB` purge)** and **Stage 1B (`Qwen3-Embedding-0.6B` + `V15 ConditioningBundle`, `~2.8 GB` → `0.0 MB` purge)**, eliminating legacy 3.0 GB LM bottlenecks while keeping >2.0 GB safety margin below the 7.2 GB WDDM ceiling.
- **Zero-Peak `mmap` Streaming & Deterministic Teardown:** Every stage streams weights via `init_empty_weights()` + shard-by-shard loading and tears down via `purge_memory()` / `strict_stage_purge()` (hook strip → `meta` move → double `gc.collect()` → CUDA sync → cuBLAS workspace clear → `empty_cache()` + `ipc_collect()`).

### 2. Multi-Stage Synthesis, Acoustic Decoding & Mastering Pipeline
| Stage | Component | Precision / Mode | Typical Peak VRAM | Residual |
| :---: | :--- | :--- | :---: | :---: |
| **0A** | Dynamic Instrumental Structure Planner (`Qwen3-1.7B` -> CPU fallback) | `BF16` (`--auto-structure-mode instruct`) | `3,876.2 MB` | `0.0 MB` |
| **0B** | Japanese Auto-Hiragana (`fugashi`/`unidic-lite`, `pykakasi` fallback) | CPU (tag-preserving) | `0.0 MB` | `0.0 MB` |
| **1A** | `5Hz-LM-4B` (or `1.7B` / `0.6B`) + `StaticCache` + CP1 Loop Guard | `FP8 W8A16` (36/36 GPU) | `5,142.6 MB` | `0.0 MB` |
| **1B** | `Qwen3-Embedding-0.6B` + `V15 ConditioningBundle` (5Hz→25Hz) | `BF16` | `2,854.5 MB` | `0.0 MB` |
| **2** | `DiT 4B-XL` (or `2B`) Flow-Matching ODE (`Heun 32`, `TeaCache`, `CFG Interval`) | `FP8 W8A16` (or `INT8`/`BF16`) | `4,647.2 MB` | `0.0 MB` |
| **3A** | `AutoencoderOobleck` / drop-in **`ScragVAE`** (Safetensors or **GGUF**) | **Locked `FP32`** (15s tiled) | `4,348.6 MB` | `0.0 MB` |
| **3B** | Optional **`HOT-Step-CPP-PP-VAE`** latent-free audio refiner (`f32`/`f16`/`safetensors`) | `FP32` / `FP16` (dry/wet mix) | `< 2,500 MB` | `0.0 MB` |
| **3C** | Optional `Studio Mix Polish` DSP + Ephemeral **`htdemucs_6s`** 6-Stem Mastering (`clean_air` / `rock_warmth`) | `FP32` (`segment=7.8s`) | `619.2 MB` | `0.0 MB` |
| **4** | Ephemeral **Dual-CLAP** (`laion/clap-htsat-unfused` + `laion/larger_clap_music`) + Spectral Proxies | `FP32` | `455.4 MB` | `0.0 MB` |

### 3. Creative Controls, Solvers & Closed-Loop Guardrails
- **10 Flow-Matching ODE Solvers + Single-Source LaTeX UI:** Supports Euler (O1), **Heun (O2, default `32` steps / `63` NFE)**, Midpoint, Ralston, AB2, DPM-Solver++ 2M, RK3, AB3, plus custom hybrid **`yandika_cross_orde`** & **`yandika_cross_orde_sde`** (cosine+linear shifted schedule, **PCE 3-NFE for `t > 0.28` → Euler 1-NFE for `t ≤ 0.28`**, exact **`23 steps = 63 NFE`**, optional `--solver-eta 0.10` front-loaded SDE envelope). All 10 solvers carry centralized `latex_formula` metadata rendered via **KaTeX** (with copy-to-Overleaf button) in both Gradio (`app.py`) and React Studio (`frontend/`).
- **Live Zero-VRAM Render Telemetry UI (React Studio):** Real-time SVG graphs streamed over SSE (`type: "telemetry"`) displaying the active stage stepper, live **`t` vs `step`** schedule with `PCE → Euler` zones & `g(t)` overlay, **`‖v_t‖` & `RMS(x_t)`** trajectory sparklines, and **per-chunk Stage 3A VAE Decode** progress bars (`~0 MB` VRAM overhead).
- **Calibrated Defaults & 3-Checkpoint Adaptive Controller (`src/adaptive_controller.py`):** **`TeaCache`** (`0.08` balanced / `0.12` fast), **`CFG Interval`** (`0.0,0.92`–`0.95`), zero-allocation GPU **`5Hz-LM Repetition Penalty`** (`1.12`), plus *CP1* (`OnTheGoLoopDetector`), *CP2* (`OnTheGoDenoisingGuard`), and *CP3* (`PostVAESpectralProbe`). Explicitly chosen `solver_name` and `num_inference_steps` are always respected even when `auto_adaptive=True`.
- **First-Class Instrumental Mode & Remix / Repaint:**
  - Canonical `[Instrumental]` lyric override + negative vocal-suppression CFG + CLAP negation prompt sanitization.
  - Decoupled Remix/Cover (`Style Cover` full-step vs `Timbral SDEdit` full-step schedule) using the model's learned `silence_latent` (preventing both verbatim cloning and OOD static buzz) and pre-VAE 240s waveform cropping.
- **Stage-Coalesced 4-Wave Wavefront Batching (`src/wavefront_batch.py`):** Coalesces model loads across multi-track benchmark sweeps with atomic disk caching (`benchmarks/wavefront_cache/`) and automatic wave-level resume.

### 4. Windows 11 WDDM Hardening
- **Zero-`mmap` `_DirectSafeTensorsReader` (`0xC0000005` Permanent Fix):** Replaced `MapViewOfFile`-based CPU reads with direct `seek` + `readinto` + `torch.frombuffer` in `src/memory_manager.py`, eliminating native `0xC0000005` crashes on `4.99 GB` `acestep-v15-xl-sft` shards and preventing `pagefile.sys` spikes. GGUF loaders (`src/models/gguf_vae_loader.py`) also materialize owned CPU arrays and fix `GGMLQuantizationType.BF16` reshaping (`u16.shape`).
- **Disk C Pagefile & Silent-Exit Protection:** `trim_windows_working_set()` uses `ucrtbase._heapmin()`, while `run.bat` and `bootstrap.py` redirect `TEMP`, `TMP`, `GRADIO_TEMP_DIR`, and `CUDA_CACHE_PATH` to `.runtime_cache/` on `D:` and enable `-X faulthandler` (`logs/webui_fault.log`).
- **Fused SDPA on Windows:** Restored `CUDNN` + `MEM_EFFICIENT` SDPA kernels (`MATH_FALLBACK=False`) and guarded `expandable_segments:True` to non-Windows platforms.
- **WDDM TDR Troubleshooting (`nvlddmkm` Event ID `153`, `GPUID: 100`):** If the display flickers black and freezes while running `run_web.bat` concurrently with a GPU-accelerated browser, press **`Win + Ctrl + Shift + B`** to reset DWM, disable browser Hardware Acceleration, use the **NVIDIA Studio Driver**, and optionally raise `TdrDelay` / `TdrDdiDelay` to `10` seconds (see [`docs/ENGINEERING_FIXES_SUMMARY.md` §9.4](docs/ENGINEERING_FIXES_SUMMARY.md)).

---

## Empirical Benchmark Summary (5-Genre Paired Suite, `120.0s`, Seeds `301–305`)

Genres: `301` Melodic D&B · `302` Acid Trance · `303` Post-Rock Orchestral · `304` Prog Metal/Djent · `305` Jazz Fusion/Funk (all `Oobleck VAE FP32` + `htdemucs_6s clean_air` + `Dual-CLAP`).

| Configuration | 5Hz-LM Residency & Cache | Stage 1 Time | Stage 2 DiT | Mean Total (RTF) | Max Peak VRAM | Post-Purge Residual | Primary CLAP | Peak-10s CLAP | MusicCLAP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy `4B 4-Bit NF4` + `DiT INT8` | 100% NF4 (logit distortion) | ~`154s` | ~`55s` | ~`230s` (`1.92x`) | `4,748.9 MB` | `0.0 MB` | `0.4120` | — | — |
| **Mean A:** `1.7B BF16 (BoN=2)` + `DiT INT8 (Heun 24)` | 100% BF16 (`StaticCache`) | `105.98s` | `57.83s` | `183.33s` (`1.53x`) | `6,581.07 MB` | `0.0 MB` | `0.5481` | `0.6012` | `0.0076` |
| **Mean B:** `4B BF16 Streamed (BoN=1)` + `DiT INT8 (Heun 24)` | 27.8% BF16 (26/36 PCIe) | `368.43s` | `55.25s` | `444.13s` (`3.70x`) | `6,263.83 MB` | `0.0 MB` | `0.5353` | `0.6255` | `0.0057` |
| **Mean C (Recommended):** **`4B Full FP8 (BoN=1)` + `DiT FP8 (Heun 32)`** | **100% FP8 (`36/36`, `StaticCache`)** | **`170.14s`** | **`68.70s`** | **`259.24s` (`2.16x`)** | **`5,142.55 MB`** | **`0.0 MB` (7/7)** | **`0.6054`** *(5/5 > 0.55)* | **`0.6680`** | **`0.0076`** |
| **Mean D:** `4B Full FP8 (BoN=2)` + `DiT FP8 (Heun 32)` | 100% FP8 (`36/36`, `StaticCache`) | `393.30s` | `77.08s` | `489.12s` (`4.08x`) | `5,147.19 MB` | `0.0 MB` (7/7) | `0.5776` | `0.6430` | `0.0059` |

- **Long-Horizon Verified:** **240s calibrated native run** (`seed=2400`, `rep_penalty=1.12`, `cfg_interval=0.0,0.92`) achieved `96.7%` LM diversity, `CLAP = 0.6213`, and `5,251.17 MB` peak VRAM (`0.0 MB` residual). **360s stress test** (`seed=2026`, `9,000` frames) completed within `5,716.19 MB` peak VRAM (`0.0 MB` residual).
- **Controlled VAE Ablation (Identical FP8 `Heun 32 / NFE 63` Latents, 5 Genres, `120s`):** **`ScragVAE`** (`scragvae` Safetensors / `scragvae_gguf` BF16) boosts `HF >4 kHz` across all 5 genres (`5.86% → 6.79% / 6.62%`), cuts Stage 3A Peak VRAM by **41–49%** (`4,348.6 MB → 2,232.3–2,555.2 MB`), and decodes **17–21% faster** (`5.98–6.31s/track`, `Peak-10s CLAP = 0.6681`). **`HOT-Step-CPP-PP-VAE F32`** (`mix=1.0`) improves Acid Trance (`+0.0232` CLAP) but softens dense guitar mixes.
- **Iso-NFE (`63 NFE`) Hybrid Solver Benchmark (Identical Stage 1 FP8, 5 Genres, `120s`):** **`yandika_cross_orde` (`23 steps / 63 NFE`, Det)** achieved **`Primary CLAP = 0.6064`**, **`Peak-10s = 0.6716`**, **`MusicCLAP = 0.0077`**, and **`HF >4 kHz = 5.97%`** at `4,618.0 MB` peak VRAM (beating `Heun 32 / 63 NFE` across all metrics). **`yandika_cross_orde_sde` (`η=0.10`)** scored **`7.9/10` subjective** vs baseline, delivering noticeably punchier kick/bass on Jazz Fusion (`305`: `CLAP 0.6747 → 0.6809`, `+0.0063`).

---

## Repository Layout

```text
├── cli.py                       # Pure CLI entrypoint (single run & --wavefront-batch)
├── app.py                       # Gradio Studio UI (with LM Rep Penalty, TeaCache, CFG & VAE controls)
├── api/server.py                # FastAPI REST + SSE backend (single-GPU worker queue, Range audio streaming)
├── frontend/                    # React 19 + TypeScript + Vite Studio (ControlRack, AudioWorkspace, LiveTelemetryPanel, StemDeck)
├── src/
│   ├── pipeline.py              # Consolidated 7-stage synthesis orchestrator & SynthesisRequest
│   ├── wavefront_batch.py       # Stage-coalesced 4-wave batch runner with atomic resume cache
│   ├── memory_manager.py        # Zero-mmap _DirectSafeTensorsReader, FP8/BF16 streaming, strict purge, heap trim
│   ├── tokenizer.py             # Stage 1B Qwen3-Embedding + V15 ConditioningBundle + Stage 0/1A structure wiring
│   ├── adaptive_controller.py   # 3-checkpoint zero-VRAM closed-loop controller
│   ├── attention.py             # Fused SDPA backend selection & RoPE helpers
│   ├── dsp_polish.py            # Optional 48 kHz FP32 Studio Mix Polish chain
│   ├── stemmer.py               # Standalone 6-stem htdemucs_6s deck
│   ├── jp_phonetics.py          # Zero-VRAM Japanese Auto-Hiragana pre-processor
│   ├── preprocess/
│   │   └── instrumental_structure.py # Suno v4.5-all calibrated CPU fallback structure blueprints
│   ├── models/
│   │   ├── structure_planner.py # Stage 0 ephemeral Qwen3-1.7B dynamic instrumental structure planner
│   │   ├── lm_planner.py        # 5Hz-LM planner (FP8/BF16/NF4, StaticCache, GPU rep-penalty)
│   │   ├── dit_v15.py           # ACE-Step 1.5 DiT (2B / 4B-XL) + FP8W8A16Linear + TeaCache
│   │   ├── acoustic.py          # AutoencoderOobleck + ScragVAE (Safetensors/GGUF) + tiled FP32 decode
│   │   └── gguf_vae_loader.py   # Windows-safe GGUF tensor loader for ScragVAE & PP-VAE
│   ├── postprocess/
│   │   ├── pp_vae.py            # Stage 3B HOT-Step-CPP-PP-VAE audio refiner (dry/wet mix)
│   │   └── stem_mastering.py    # Ephemeral htdemucs_6s + clean_air / rock_warmth mastering
│   └── eval/metrics.py          # Stage-wise RTF, Peak/Residual VRAM & Dual-CLAP telemetry logger
├── docs/ENGINEERING_FIXES_SUMMARY.md
├── run.bat                      # Launch Gradio Studio (with D: .runtime_cache & faulthandler)
└── run_web.bat                  # Launch FastAPI + React/Vite Studio
```

---

## Quick Start

### 1. Environment Setup
Requires Python `3.10+`, PyTorch with CUDA 12.1+ (`torch==2.5.1+cu121`), and (for the React Studio) Node.js `20+`.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Model checkpoints are automatically lazy-downloaded into `checkpoints/ace-step-1.5/` (git-ignored) on first use, including optional `ScragVAE` (`scragnog/Ace-Step-1.5-ScragVAE`) and `HOT-Step-CPP-PP-VAE` weights when selected.

### 2. Pure CLI Synthesis (Recommended for Benchmarks & Headless Runs)
```powershell
# Production Optimal (4B Full FP8 LM + 4B-XL FP8 DiT, Heun 32, 120s Instrumental)
python cli.py ^
  --prompt "cinematic progressive post-rock with felt piano intro, soaring overdriven guitars, punchy live drums" ^
  --duration 120.0 --seed 303 --instrumental ^
  --lm-variant 4b --lm-precision fp8 --lm-static-cache --lm-best-of-n 1 --lm-rep-penalty 1.12 ^
  --model-variant 4b-xl --dit-precision fp8 --solver heun --steps 32 ^
  --teacache-thresh 0.08 --cfg-interval "0.0,0.92" --guidance-scale 3.8 ^
  --vae-variant default --pp-vae-variant none ^
  --mix-polish --master-profile clean_air --eval-clap

# Drop-in ScragVAE (GGUF) + Stage 3B HOT-Step-CPP-PP-VAE Refiner
python cli.py --prompt "melodic drum and bass, crisp breakbeats, warm reese bass" ^
  --duration 60.0 --seed 301 --instrumental ^
  --vae-variant scragvae_gguf --pp-vae-variant hotstep_pp_vae_f32 --pp-vae-mix 0.35

# Stage-Coalesced Wavefront Batch Sweep
python cli.py --wavefront-batch --eval-clap --eval-dual-clap
```

### 3. Web Interfaces
- **React/Vite + FastAPI Studio:** Double-click `run_web.bat` (builds/serves `frontend/` via `api/server.py` with live SSE stage telemetry, Wavefront Benchmark tab, and 6-Stem Deck).
- **Gradio Studio:** Double-click `run.bat` (launches `app.py` with `.runtime_cache/` on `D:` and crash logging to `logs/webui_fault.log`).

---

## License & Notices
See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Upstream reference repositories in `references/` are intentionally excluded via `.gitignore`.
