# ACE-Step 1.5 Custom Pipeline

A production-hardened, deterministic, low-VRAM **ACE-Step 1.5** music synthesis, remix, stem-separation, and benchmarking pipeline engineered specifically for consumer **8 GB VRAM Windows GPUs** (validated on **NVIDIA GeForce RTX 4060 Laptop 8 GB**, Ada Lovelace `sm_89`, 32 GB DDR5 RAM, Windows 11 WDDM).

> **Hard Memory Contract:** Strictly **≤ 7,200.0 MB (7.2 GB)** peak VRAM across every stage and verified **0.0 MB** post-purge residual VRAM at every stage transition — supporting full **4B-scale Full FP8 W8A16** synthesis (`5Hz-LM-4B` + `DiT 4B-XL`), **360-second** horizons, **locked FP32 VAE decoding**, **drop-in ScragVAE / HOT-Step-CPP-PP-VAE** (Safetensors & GGUF), **6-stem `htdemucs_6s` mastering**, and **Dual-CLAP** evaluation without PCIe VRAM spilling.

For complete architectural deep-dives, root-cause analyses, and per-track benchmark tables, see [`docs/ENGINEERING_FIXES_SUMMARY.md`](docs/ENGINEERING_FIXES_SUMMARY.md).

---

## Key Capabilities & Engineering Milestones

### 1. Full FP8 W8A16 Inference & 6.0 GB Isolated Stage Budgeting
- **Per-Channel `FP8 E4M3FN` Weight-Only (`W8A16`):** Both **`5Hz-LM-4B`** (`252` FP8 layers + BF16 tied embeddings/head, `4,547.1 MB`, **36/36 layers 100% GPU-resident** with zero PCIe streaming) and **`DiT 4B-XL`** (`352` FP8 layers + BF16 I/O/norm projections, `4,095.3 MB`, `0.99965` cosine similarity vs BF16) run natively in FP8 W8A16 (`src/models/dit_v15.py`, `src/memory_manager.py`).
- **Strict Sequential Stage Isolation:** Wave 1 is decoupled into isolated **Stage 1A (`5Hz-LM`, `6,000 MB` resident / `6,200 MB` StaticCache guard → `0.0 MB` purge)** and **Stage 1B (`Qwen3-Embedding-0.6B` + `V15 ConditioningBundle`, `~2.8 GB` → `0.0 MB` purge)**, eliminating legacy 3.0 GB LM bottlenecks while keeping >2.0 GB safety margin below the 7.2 GB WDDM ceiling.
- **Zero-Peak `mmap` Streaming & Deterministic Teardown:** Every stage streams weights via `init_empty_weights()` + shard-by-shard loading and tears down via `purge_memory()` / `strict_stage_purge()` (hook strip → `meta` move → double `gc.collect()` → CUDA sync → cuBLAS workspace clear → `empty_cache()` + `ipc_collect()`).

### 2. Multi-Stage Synthesis, Acoustic Decoding & Mastering Pipeline
| Stage | Component | Precision / Mode | Typical Peak VRAM | Residual |
| :---: | :--- | :--- | :---: | :---: |
| **0** | Japanese Auto-Hiragana (`fugashi`/`unidic-lite`, `pykakasi` fallback) | CPU (tag-preserving) | `0.0 MB` | `0.0 MB` |
| **1A** | `5Hz-LM-4B` (or `1.7B` / `0.6B`) + `StaticCache` + CP1 Loop Guard | `FP8 W8A16` (36/36 GPU) | `5,142.6 MB` | `0.0 MB` |
| **1B** | `Qwen3-Embedding-0.6B` + `V15 ConditioningBundle` (5Hz→25Hz) | `BF16` | `2,854.5 MB` | `0.0 MB` |
| **2** | `DiT 4B-XL` (or `2B`) Flow-Matching ODE (`Heun 32`, `TeaCache`, `CFG Interval`) | `FP8 W8A16` (or `INT8`/`BF16`) | `4,647.2 MB` | `0.0 MB` |
| **3A** | `AutoencoderOobleck` / drop-in **`ScragVAE`** (Safetensors or **GGUF**) | **Locked `FP32`** (15s tiled) | `4,348.6 MB` | `0.0 MB` |
| **3B** | Optional **`HOT-Step-CPP-PP-VAE`** latent-free audio refiner (`f32`/`f16`/`safetensors`) | `FP32` / `FP16` (dry/wet mix) | `< 2,500 MB` | `0.0 MB` |
| **3C** | Optional `Studio Mix Polish` DSP + Ephemeral **`htdemucs_6s`** 6-Stem Mastering (`clean_air` / `rock_warmth`) | `FP32` (`segment=7.8s`) | `619.2 MB` | `0.0 MB` |
| **4** | Ephemeral **Dual-CLAP** (`laion/clap-htsat-unfused` + `laion/larger_clap_music`) + Spectral Proxies | `FP32` | `455.4 MB` | `0.0 MB` |

### 3. Creative Controls, Solvers & Closed-Loop Guardrails
- **Multi-Order ODE Solvers & Calibration:** Supports Euler (O1), **Heun (O2, default `32` steps / `63` NFE)**, Midpoint, RK4, Adams-Bashforth, and DPM-Solver++, paired with **`TeaCache`** (`0.08` balanced / `0.12` fast), **`CFG Interval`** (`0.0,0.92`–`0.95` to preserve vocal suppression and >4 kHz brightness), and zero-allocation GPU **`5Hz-LM Repetition Penalty`** (`1.12`).
- **3-Checkpoint Zero-VRAM Adaptive Controller (`src/adaptive_controller.py`):**
  - *CP1 (`OnTheGoLoopDetector`):* Detects and recovers from autoregressive token loops during Stage 1A.
  - *CP2 (`OnTheGoDenoisingGuard`):* Guards transient stability and step budgets during Stage 2.
  - *CP3 (`PostVAESpectralProbe`):* CPU FFT spectral telemetry (rolloff 85%, >4 kHz energy, dynamic range).
- **First-Class Instrumental Mode & Remix / Repaint:**
  - Canonical `[Instrumental]` lyric override + negative vocal-suppression CFG + CLAP negation prompt sanitization.
  - Decoupled Remix/Cover (`Style Cover` full-step vs `Timbral SDEdit` full-step schedule) using the model's learned `silence_latent` (preventing both verbatim cloning and OOD static buzz) and pre-VAE 240s waveform cropping.
- **Stage-Coalesced 4-Wave Wavefront Batching (`src/wavefront_batch.py`):** Coalesces model loads across multi-track benchmark sweeps with atomic disk caching (`benchmarks/wavefront_cache/`) and automatic wave-level resume.

### 4. Windows 11 WDDM Hardening
- **Windows `0xC0000005` Access Violation Fix:** All `safetensors` and `gguf` loaders materialize tensors into owned CPU heap memory (`.contiguous().clone()` / `.copy()`) strictly inside active file contexts, followed by per-shard `gc.collect()` + `torch.cuda.empty_cache()`.
- **Disk C Pagefile & Silent-Exit Protection:** `trim_windows_working_set()` uses `ucrtbase._heapmin()` (replacing aggressive `EmptyWorkingSet` calls that spiked `pagefile.sys`), while `run.bat` and `bootstrap.py` redirect `TEMP`, `TMP`, `GRADIO_TEMP_DIR`, and `CUDA_CACHE_PATH` to `.runtime_cache/` on the workspace drive (`D:`) and enable `-X faulthandler` (`logs/webui_fault.log`).
- **Fused SDPA on Windows:** Restored `CUDNN` + `MEM_EFFICIENT` SDPA kernels (`MATH_FALLBACK=False`) and guarded `expandable_segments:True` to non-Windows platforms.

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

---

## Repository Layout

```text
├── cli.py                       # Pure CLI entrypoint (single run & --wavefront-batch)
├── app.py                       # Gradio Studio UI (with LM Rep Penalty, TeaCache, CFG & VAE controls)
├── api/server.py                # FastAPI REST + SSE backend (single-GPU worker queue, Range audio streaming)
├── frontend/                    # React 19 + TypeScript + Vite Studio (ControlRack, AudioWorkspace, WavefrontTab, StemDeck)
├── src/
│   ├── pipeline.py              # Consolidated 7-stage synthesis orchestrator & SynthesisRequest
│   ├── wavefront_batch.py       # Stage-coalesced 4-wave batch runner with atomic resume cache
│   ├── memory_manager.py        # Zero-peak mmap/FP8/BF16 streaming, strict purge, Windows heap trim
│   ├── tokenizer.py             # Stage 1B Qwen3-Embedding + V15 ConditioningBundle
│   ├── adaptive_controller.py   # 3-checkpoint zero-VRAM closed-loop controller
│   ├── attention.py             # Fused SDPA backend selection & RoPE helpers
│   ├── dsp_polish.py            # Optional 48 kHz FP32 Studio Mix Polish chain
│   ├── stemmer.py               # Standalone 6-stem htdemucs_6s deck
│   ├── jp_phonetics.py          # Zero-VRAM Japanese Auto-Hiragana pre-processor
│   ├── models/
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
