"""Evaluate all 20 already-rendered VAE ablation WAVs (Spectral Proxies + Coalesced Dual-CLAP)."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as TAF
from transformers import ClapModel, ClapProcessor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark import compute_acoustic_proxies
from src.memory_manager import reset_stage_peak_vram, strict_stage_purge

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("acestep.vae_eval")

CACHE_DIR = ROOT / "benchmarks" / "wavefront_cache" / "wf_fp8_full_120s_5run"
BASELINE_JSON = ROOT / "outputs" / "wf_fp8_full_120s_5run" / "benchmark_summary.json"
OUT_ROOT = ROOT / "outputs" / "wf_fp8_vae_ablation_120s"

GENRES = [
    (0, "Melodic D&B", 301),
    (1, "Acid Trance", 302),
    (2, "Post-Rock Orch", 303),
    (3, "Prog Metal/Djent", 304),
    (4, "Jazz Fusion/Funk", 305),
]

# Measured directly from task-1769 execution log (exact same run that generated these 20 WAVs)
MEASURED_STATS = {
    "scragvae": {
        "label": "ScragVAE (Safetensors, FP32 tiled)",
        "s3a_times": {0: 7.12, 1: 6.58, 2: 5.97, 3: 5.94, 4: 5.96},
        "s3b_times": {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
        "s3a_peak_vram_mb": 2232.34,
        "s3b_peak_vram_mb": 0.0,
        "raw_suffix": "raw.wav",
    },
    "scragvae_gguf": {
        "label": "ScragVAE (GGUF BF16 -> FP32 tiled)",
        "s3a_times": {0: 6.02, 1: 5.97, 2: 5.97, 3: 5.99, 4: 5.94},
        "s3b_times": {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
        "s3a_peak_vram_mb": 2555.20,
        "s3b_peak_vram_mb": 0.0,
        "raw_suffix": "raw.wav",
    },
    "default_pp_vae_f32": {
        "label": "Default Oobleck + HOT-Step-PP-VAE F32",
        "s3a_times": {0: 7.88, 1: 7.74, 2: 7.45, 3: 7.46, 4: 7.46},
        "s3b_times": {0: 11.47, 1: 11.55, 2: 11.58, 3: 11.59, 4: 11.57},
        "s3a_peak_vram_mb": 4348.60,
        "s3b_peak_vram_mb": 3293.16,
        "raw_suffix": "pp.wav",
    },
    "scragvae_pp_vae_f32": {
        "label": "ScragVAE + HOT-Step-PP-VAE F32",
        "s3a_times": {0: 7.12, 1: 6.58, 2: 5.97, 3: 5.94, 4: 5.96},
        "s3b_times": {0: 11.55, 1: 11.57, 2: 11.60, 3: 11.61, 4: 11.59},
        "s3a_peak_vram_mb": 2232.34,
        "s3b_peak_vram_mb": 3293.16,
        "raw_suffix": "pp.wav",
    },
}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base_data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))

    # Load prompts from baseline cache
    meta_by_idx: Dict[int, Dict[str, Any]] = {}
    for idx, genre, seed in GENRES:
        fj = json.loads((CACHE_DIR / f"item_{idx:03d}_final.json").read_text(encoding="utf-8"))
        exp = fj["experiment_record"]
        meta_by_idx[idx] = {
            "genre": genre,
            "seed": seed,
            "clap_sanitized_prompt": exp["clap_sanitized_prompt"],
            "baseline_primary_clap": exp["clap_score"],
            "baseline_peak10s_clap": exp["clap_peak_window_score"],
            "baseline_music_clap": exp["clap_music_fused_score"],
            "baseline_rolloff": exp["spectral_rolloff"],
            "baseline_hf_pct": round(exp["high_freq_energy_ratio"] * 100.0, 2),
        }

    jobs: List[Dict[str, Any]] = []
    for cfg_key, st in MEASURED_STATS.items():
        for idx, genre, seed in GENRES:
            raw_wav = (
                CACHE_DIR / f"item_{idx:03d}_stage3a_raw.wav"
                if cfg_key == "default_pp_vae_f32" and not (OUT_ROOT / cfg_key / f"item_{idx:03d}_seed{seed}_{st['raw_suffix']}").exists()
                else OUT_ROOT / cfg_key / f"item_{idx:03d}_seed{seed}_{st['raw_suffix']}"
            )
            m_stem = st["raw_suffix"].replace(".wav", "")
            m_tag = "_pp_master_clean_air.wav" if m_stem == "pp" else "_master_clean_air.wav"
            master_wav = OUT_ROOT / cfg_key / "mastered" / f"item_{idx:03d}_seed{seed}{m_tag}"
            assert master_wav.is_file(), f"Missing {master_wav}"
            raw_px = compute_acoustic_proxies(raw_wav)
            m_px = compute_acoustic_proxies(master_wav)
            jobs.append({
                "config_key": cfg_key,
                "config_label": st["label"],
                "item_idx": f"{idx:03d}",
                "genre": genre,
                "seed": seed,
                "pre_master_wav_path": str(raw_wav),
                "master_wav_path": str(master_wav),
                "clap_sanitized_prompt": meta_by_idx[idx]["clap_sanitized_prompt"],
                "s3a_time_sec": st["s3a_times"][idx],
                "s3b_time_sec": st["s3b_times"][idx],
                "s3a_peak_vram_mb": st["s3a_peak_vram_mb"],
                "s3b_peak_vram_mb": st["s3b_peak_vram_mb"],
                "raw_rolloff_85_hz": round(float(raw_px["spectral_rolloff"]), 2),
                "raw_centroid_hz": round(float(raw_px["spectral_centroid"]), 2),
                "raw_hf_gt_4khz_pct": round(float(raw_px["high_freq_energy_ratio"]) * 100.0, 2),
                "raw_dynamic_range_db": round(float(raw_px["dynamic_range_db"]), 2),
                "rolloff_85_hz": round(float(m_px["spectral_rolloff"]), 2),
                "centroid_hz": round(float(m_px["spectral_centroid"]), 2),
                "hf_gt_4khz_pct": round(float(m_px["high_freq_energy_ratio"]) * 100.0, 2),
                "dynamic_range_db": round(float(m_px["dynamic_range_db"]), 2),
            })
    logger.info("Computed raw + mastered CPU spectral proxies for %d tracks.", len(jobs))

    # Coalesced Primary CLAP (exact parity with Mean C via src.benchmark helpers)
    from src.benchmark import (
        CLAP_MODEL_ID,
        CLAP_SAFETENSORS_REVISION,
        LARGER_CLAP_MUSIC_MODEL_ID,
        LARGER_CLAP_MUSIC_REVISION,
        load_clap_model_pair,
        score_clap_windows_with_loaded,
    )

    reset_stage_peak_vram(device)
    logger.info("Loading Primary CLAP (%s @ %s)...", CLAP_MODEL_ID, CLAP_SAFETENSORS_REVISION)
    model, proc, dev, clap_dtype = load_clap_model_pair(
        model_id=CLAP_MODEL_ID,
        revision=CLAP_SAFETENSORS_REVISION,
        device=device,
        allow_download=True,
        enable_fusion=False,
    )
    try:
        with torch.inference_mode():
            for j in jobs:
                mean_s, peak_s, _ = score_clap_windows_with_loaded(
                    model=model,
                    processor=proc,
                    prompt_text=j["clap_sanitized_prompt"],
                    wav_path=j["master_wav_path"],
                    device=dev,
                    clap_dtype=clap_dtype,
                    fuse_global_and_windows=False,
                )
                j["primary_clap"] = round(float(mean_s or 0.0), 5)
                j["peak_10s_clap"] = round(float(peak_s or 0.0), 5)
    finally:
        del model, proc
        v1 = strict_stage_purge("wave4_primary_clap_coalesced", device=device)

    # Coalesced Secondary MusicCLAP (exact parity with Mean C)
    reset_stage_peak_vram(device)
    logger.info("Loading Secondary MusicCLAP (%s @ %s)...", LARGER_CLAP_MUSIC_MODEL_ID, LARGER_CLAP_MUSIC_REVISION)
    model2, proc2, dev2, clap_dtype2 = load_clap_model_pair(
        model_id=LARGER_CLAP_MUSIC_MODEL_ID,
        revision=LARGER_CLAP_MUSIC_REVISION,
        device=device,
        allow_download=True,
        enable_fusion=True,
    )
    try:
        with torch.inference_mode():
            for j in jobs:
                _, _, fused_s = score_clap_windows_with_loaded(
                    model=model2,
                    processor=proc2,
                    prompt_text=j["clap_sanitized_prompt"],
                    wav_path=j["master_wav_path"],
                    device=dev2,
                    clap_dtype=clap_dtype2,
                    fuse_global_and_windows=True,
                )
                j["music_clap_fused"] = round(float(fused_s or 0.0), 5)
    finally:
        del model2, proc2
        v2 = strict_stage_purge("wave4_music_clap_coalesced", device=device)

    def _m(vals: List[float]) -> float:
        return round(sum(vals) / max(1, len(vals)), 4)

    summary_configs: Dict[str, Dict[str, Any]] = {
        "default_oobleck_baseline": {
            "label": "Mean C Baseline: Default Oobleck (FP32 tiled)",
            "primary_clap": base_data["mean_c_4b_full_fp8"]["primary_clap"],
            "peak_10s_clap": base_data["mean_c_4b_full_fp8"]["peak_10s_clap"],
            "music_clap_fused": base_data["mean_c_4b_full_fp8"]["music_clap_fused"],
            "rolloff_85_hz": base_data["mean_c_4b_full_fp8"]["rolloff_85_hz"],
            "hf_gt_4khz_pct": base_data["mean_c_4b_full_fp8"]["hf_gt_4khz_pct"],
            "s3a_time_sec": base_data["mean_c_4b_full_fp8"]["s3_vae_time_sec"],
            "s3b_time_sec": 0.0,
            "s3a_peak_vram_mb": 4348.60,
            "s3b_peak_vram_mb": 0.0,
        }
    }

    for cfg_key, st in MEASURED_STATS.items():
        grp = [j for j in jobs if j["config_key"] == cfg_key]
        summary_configs[cfg_key] = {
            "label": st["label"],
            "primary_clap": _m([j["primary_clap"] for j in grp]),
            "peak_10s_clap": _m([j["peak_10s_clap"] for j in grp]),
            "music_clap_fused": _m([j["music_clap_fused"] for j in grp]),
            "rolloff_85_hz": round(_m([j["rolloff_85_hz"] for j in grp]), 1),
            "centroid_hz": round(_m([j["centroid_hz"] for j in grp]), 1),
            "hf_gt_4khz_pct": round(_m([j["hf_gt_4khz_pct"] for j in grp]), 2),
            "dynamic_range_db": round(_m([j["dynamic_range_db"] for j in grp]), 2),
            "raw_rolloff_85_hz": round(_m([j["raw_rolloff_85_hz"] for j in grp]), 1),
            "raw_hf_gt_4khz_pct": round(_m([j["raw_hf_gt_4khz_pct"] for j in grp]), 2),
            "s3a_time_sec": round(_m([j["s3a_time_sec"] for j in grp]), 2),
            "s3b_time_sec": round(_m([j["s3b_time_sec"] for j in grp]), 2),
            "s3a_peak_vram_mb": st["s3a_peak_vram_mb"],
            "s3b_peak_vram_mb": st["s3b_peak_vram_mb"],
        }

    out = {
        "batch_id": "wf_fp8_vae_ablation_120s",
        "latent_source_batch": "wf_fp8_full_120s_5run",
        "config": {
            "duration_seconds": 120.0,
            "lm_variant": "acestep-5Hz-lm-4B",
            "lm_precision": "fp8",
            "dit_variant": "acestep-v15-xl-sft",
            "dit_precision": "fp8",
            "solver": "heun",
            "steps": 32,
            "total_nfe": 63,
            "seeds": [301, 302, 303, 304, 305],
            "pp_vae_mix": 1.0,
            "master_profile": "clean_air",
        },
        "eval_vram": {
            "primary_clap_peak_mb": round(v1.peak_vram_mb, 2),
            "primary_clap_residual_mb": round(v1.post_purge_vram_mb, 2),
            "music_clap_peak_mb": round(v2.peak_vram_mb, 2),
            "music_clap_residual_mb": round(v2.post_purge_vram_mb, 2),
        },
        "eval_elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary_means": summary_configs,
        "items": jobs,
    }
    sp = OUT_ROOT / "benchmark_summary.json"
    sp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 5-GENRE 120s VAE ABLATION SUMMARY (Exact FP8 Heun 32 / NFE 63 Parity) ===")
    for k, v in summary_configs.items():
        print(
            f"  {k:26s} | CLAP={v['primary_clap']:.4f} | Peak10s={v['peak_10s_clap']:.4f} "
            f"| MusicCLAP={v['music_clap_fused']:.4f} | Rolloff={v['rolloff_85_hz']}Hz "
            f"| HF>4k={v['hf_gt_4khz_pct']}% | S3A={v['s3a_time_sec']}s | S3B={v['s3b_time_sec']}s "
            f"| PeakA={v['s3a_peak_vram_mb']}MB | PeakB={v['s3b_peak_vram_mb']}MB"
        )
    print("\n=== PER-TRACK BREAKDOWN ===")
    for cfg_key in MEASURED_STATS:
        print(f"\n[{cfg_key}]")
        for j in [x for x in jobs if x["config_key"] == cfg_key]:
            b = meta_by_idx[int(j["item_idx"])]
            d_clap = j["primary_clap"] - b["baseline_primary_clap"]
            print(
                f"  {j['item_idx']} {j['genre']:16s} ({j['seed']}) | "
                f"CLAP={j['primary_clap']:.4f} ({d_clap:+.4f}) | Peak10s={j['peak_10s_clap']:.4f} | "
                f"MusicCLAP={j['music_clap_fused']:.4f} | Rolloff={j['rolloff_85_hz']:.1f}Hz | "
                f"HF>4k={j['hf_gt_4khz_pct']:.2f}% | DR={j['dynamic_range_db']:.1f}dB"
            )
    print(f"\nSaved: {sp}")


if __name__ == "__main__":
    main()
