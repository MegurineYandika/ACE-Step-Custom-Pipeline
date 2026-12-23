"""Head-to-Head Iso-NFE (63 NFE) 5-Genre 120s Benchmark: Yandika Cross-Orde vs Heun 32.

Reuses the exact cached Stage 1 payloads (`item_000_stage1.pt` .. `item_004_stage1.pt`)
from `wf_fp8_full_120s_5run` (`5Hz-LM-4B FP8`, `120.0s`, seeds `301-305`) so Stage 1
semantic/prosodic plans are 100% identical to `Mean C` (`Heun 32 / 63 NFE`).

Tests two custom hybrid solvers at EXACT 63 NFE (`23` steps, `shift=3.0`, `teacache=0.0`):
  1. `yandika_cross_orde`     (Deterministic PCE 3-NFE -> Euler 1-NFE, 23 steps = 63 NFE)
  2. `yandika_cross_orde_sde` (Stochastic PCE+g(t) -> Euler, eta=0.10, 23 steps = 63 NFE)

Uses identical downstream chain to `Mean C`:
  - Stage 2: Coalesced `DiT 4B-XL FP8` (1x load across all 10 runs -> 0.0 MB purge)
  - Stage 3A: Coalesced `Default Oobleck VAE` locked FP32 tiled (1x load -> 0.0 MB purge)
  - Stage 3C: Coalesced `htdemucs_6s` `clean_air` mastering (1x load -> 0.0 MB purge)
  - Stage 4: CPU spectral proxies + coalesced safetensors Dual-CLAP (0.0 MB purge each)
"""

from __future__ import annotations

import copy
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
if sys.platform == "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.7")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.benchmark import (
    CLAP_MODEL_ID,
    CLAP_SAFETENSORS_REVISION,
    LARGER_CLAP_MUSIC_MODEL_ID,
    LARGER_CLAP_MUSIC_REVISION,
    compute_acoustic_proxies,
    load_clap_model_pair,
    score_clap_windows_with_loaded,
)
from src.memory_manager import StageVRAMRecord, reset_stage_peak_vram, strict_stage_purge
from src.models.acoustic import AcousticVAEV15
from src.pipeline import CustomACEStepPipeline, SynthesisRequest
from src.postprocess.stem_mastering import separate_and_master_stage3_coalesced
from src.scheduler import compute_steps_for_nfe_budget

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("acestep.yandika_bench")

CACHE_DIR = ROOT / "benchmarks" / "wavefront_cache" / "wf_fp8_full_120s_5run"
BASELINE_JSON = ROOT / "outputs" / "wf_fp8_full_120s_5run" / "benchmark_summary.json"
OUT_ROOT = ROOT / "outputs" / "wf_fp8_yandika_solver_120s"
VAE_DEFAULT_DIR = ROOT / "checkpoints" / "ace-step-1.5" / "vae"

GENRES = [
    (0, "Melodic D&B", 301),
    (1, "Acid Trance", 302),
    (2, "Post-Rock Orch", 303),
    (3, "Prog Metal/Djent", 304),
    (4, "Jazz Fusion/Funk", 305),
]

TARGET_NFE = 63
SOLVER_CONFIGS = [
    ("yandika_cross_orde", "Yandika Cross-Orde (Det, 23s / 63 NFE)", 0.0),
    ("yandika_cross_orde_sde", "Yandika Cross-Orde SDE (eta=0.10, 23s / 63 NFE)", 0.10),
]
VRAM_CEILING_MB = 7200.0


def _rec_purge(purges: List[Dict[str, Any]], stage: str, vram: StageVRAMRecord) -> None:
    row = {
        "stage": stage,
        "peak_vram_mb": round(vram.peak_vram_mb, 2),
        "post_purge_residual_mb": round(vram.post_purge_vram_mb, 2),
        "post_purge_reserved_mb": round(vram.post_purge_reserved_mb, 2),
    }
    purges.append(row)
    logger.info("PURGE [%s] | peak=%.2f MB | residual=%.2f MB", stage, row["peak_vram_mb"], row["post_purge_residual_mb"])
    if vram.peak_vram_mb > VRAM_CEILING_MB:
        raise RuntimeError(f"VRAM ceiling exceeded in {stage}: {vram.peak_vram_mb:.2f} > {VRAM_CEILING_MB}")
    if vram.post_purge_vram_mb > 5.0:
        raise RuntimeError(f"Residual VRAM leak in {stage}: {vram.post_purge_vram_mb:.2f} MB")


def main() -> None:
    t_all = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    purges: List[Dict[str, Any]] = []

    base_data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    pipe = CustomACEStepPipeline(checkpoints_root=ROOT / "checkpoints" / "ace-step-1.5")
    device = pipe.device

    # Load cached Stage 1 payloads and baseline metadata
    stage1_by_idx: Dict[int, Dict[str, Any]] = {}
    meta_by_idx: Dict[int, Dict[str, Any]] = {}
    for idx, genre, seed in GENRES:
        stage1_by_idx[idx] = torch.load(str(CACHE_DIR / f"item_{idx:03d}_stage1.pt"), map_location="cpu", weights_only=False)
        fj = json.loads((CACHE_DIR / f"item_{idx:03d}_final.json").read_text(encoding="utf-8"))
        exp = fj["experiment_record"]
        meta_by_idx[idx] = {
            "genre": genre,
            "seed": seed,
            "prompt_tags": exp["prompt_tags"],
            "clap_sanitized_prompt": exp["clap_sanitized_prompt"],
            "guidance_scale": float(exp.get("guidance_scale", 4.3)),
            "cfg_interval": str(exp.get("cfg_interval", "0.0,0.95")),
            "baseline_primary_clap": float(exp["clap_score"]),
            "baseline_peak10s_clap": float(exp["clap_peak_window_score"]),
            "baseline_music_clap": float(exp["clap_music_fused_score"]),
            "baseline_rolloff": float(exp["spectral_rolloff"]),
            "baseline_hf_pct": round(float(exp["high_freq_energy_ratio"]) * 100.0, 2),
            "baseline_s2_time": float(base_data["items"][idx]["s2_dit_time_sec"]),
        }

    # ------------------------------------------------------------------
    # Wave 2: Single coalesced DiT 4B-XL FP8 load across all 10 runs
    # ------------------------------------------------------------------
    steps_matched = compute_steps_for_nfe_budget("yandika_cross_orde", TARGET_NFE, shift=3.0)
    logger.info("Iso-NFE target=%d -> steps=%d for yandika_cross_orde*", TARGET_NFE, steps_matched)

    reset_stage_peak_vram(device)
    dit_ctx = pipe.load_stage2_group("acestep-v15-xl-sft", dit_render_mode="fp8", allow_download=False)
    jobs: List[Dict[str, Any]] = []
    latents_store: Dict[str, torch.Tensor] = {}

    try:
        for solver_name, solver_label, eta in SOLVER_CONFIGS:
            for idx, genre, seed in GENRES:
                meta = meta_by_idx[idx]
                s1 = stage1_by_idx[idx]
                # Clone only the tiny resolved_request dict so cached Stage 1 tensors stay shared on CPU
                s1_view = dict(s1)
                res_req = copy.deepcopy(s1.get("resolved_request", {}))
                res_req["solver_name"] = solver_name
                res_req["solver_eta"] = float(eta)
                res_req["num_inference_steps"] = int(steps_matched)
                res_req["teacache_thresh"] = 0.0  # Clean PCE evaluation without sub-step cache skew
                res_req["cfg_interval"] = meta["cfg_interval"]
                res_req["guidance_scale"] = meta["guidance_scale"]
                res_req["timestep_shift"] = 3.0
                res_req["refine"] = False
                res_req["auto_adaptive"] = False
                s1_view["resolved_request"] = res_req

                req = SynthesisRequest(
                    prompt_tags=meta["prompt_tags"],
                    duration_seconds=120.0,
                    solver_name=solver_name,
                    solver_eta=float(eta),
                    num_inference_steps=int(steps_matched),
                    guidance_scale=meta["guidance_scale"],
                    timestep_shift=3.0,
                    seed=seed,
                    dit_variant="acestep-v15-xl-sft",
                    dit_render_mode="fp8",
                    cfg_interval=meta["cfg_interval"],
                    teacache_thresh=0.0,
                    refine=False,
                    instrumental=True,
                    auto_adaptive=False,
                )

                s2_out = pipe.run_stage2_item(dit_ctx, req, s1_view, denoising_guard=None)
                job_key = f"{solver_name}__i{idx:03d}"
                latents_store[job_key] = s2_out["denoised_latents"].detach().cpu()

                jobs.append({
                    "job_key": job_key,
                    "solver_name": solver_name,
                    "solver_label": solver_label,
                    "solver_eta": float(eta),
                    "item_idx": f"{idx:03d}",
                    "genre": genre,
                    "seed": seed,
                    "steps": int(s2_out["scheduler_steps"]),
                    "total_nfe": int(s2_out["total_nfe"]),
                    "s2_dit_time_sec": round(float(s2_out["stage2_time_sec"]), 4),
                    "s2_peak_vram_mb": round(float(s2_out["stage2_peak_vram_mb"]), 2),
                    "clap_sanitized_prompt": meta["clap_sanitized_prompt"],
                })
                logger.info(
                    "[%s] item %03d (%s, seed=%d) | steps=%d NFE=%d | S2=%.2fs | Peak=%.1f MB",
                    solver_name,
                    idx,
                    genre,
                    seed,
                    s2_out["scheduler_steps"],
                    s2_out["total_nfe"],
                    s2_out["stage2_time_sec"],
                    s2_out["stage2_peak_vram_mb"],
                )
                del s2_out
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        pipe.unload_stage2_group(dit_ctx)
        del dit_ctx
        v_s2 = strict_stage_purge("wave2_yandika_dit_fp8", device=device)
        _rec_purge(purges, "wave2_yandika_dit_fp8", v_s2)

    # Free Stage 1 payloads before VAE
    stage1_by_idx.clear()
    gc.collect()

    # ------------------------------------------------------------------
    # Wave 3: Single coalesced Default Oobleck VAE FP32 decode (1:1 parity with Mean C)
    # ------------------------------------------------------------------
    reset_stage_peak_vram(device)
    vae_helper = AcousticVAEV15(vae_checkpoint_dir=VAE_DEFAULT_DIR, device=device, dtype=torch.float32)
    vae = vae_helper._load_oobleck_bf16(load_encoder=False, load_decoder=True, load_dtype=torch.float32)
    vae.eval()
    try:
        for j in jobs:
            t0 = time.perf_counter()
            out_dir = OUT_ROOT / j["solver_name"]
            out_dir.mkdir(parents=True, exist_ok=True)
            wav_cpu, sr = vae_helper.decode_with_loaded_decoder(
                vae,
                latents_store[j["job_key"]],
                chunk_size=375,
                overlap=50,
            )
            raw_path = out_dir / f"item_{j['item_idx']}_seed{j['seed']}_raw.wav"
            sf.write(str(raw_path), wav_cpu.clamp(-1.0, 1.0).transpose(0, 1).numpy(), sr, subtype="PCM_24")
            del wav_cpu
            j["raw_wav_path"] = str(raw_path)
            j["s3_vae_time_sec"] = round(time.perf_counter() - t0, 4)
    finally:
        del vae, vae_helper
        v_s3a = strict_stage_purge("wave3_default_oobleck_fp32", device=device)
        _rec_purge(purges, "wave3_default_oobleck_fp32", v_s3a)

    latents_store.clear()
    gc.collect()

    # ------------------------------------------------------------------
    # Wave 4A: Single coalesced htdemucs_6s clean_air mastering across all 10 tracks
    # ------------------------------------------------------------------
    demucs_specs = []
    for j in jobs:
        m_dir = OUT_ROOT / j["solver_name"] / "mastered"
        m_dir.mkdir(parents=True, exist_ok=True)
        demucs_specs.append({
            "input_wav_path": j["raw_wav_path"],
            "output_dir": str(m_dir),
            "master_profile": "clean_air",
            "save_stems": False,
            "skip_stems": False,
        })

    m_results, _, v_dm = separate_and_master_stage3_coalesced(demucs_specs, device=device)
    if v_dm is not None:
        _rec_purge(purges, "wave4_htdemucs_6s_clean_air", v_dm)

    for j, mr in zip(jobs, m_results):
        m_path = Path(j["raw_wav_path"]).parent / "mastered" / f"item_{j['item_idx']}_seed{j['seed']}_master_clean_air.wav"
        if not m_path.is_file():
            # Fallback to StemMasteringResult path attribute
            m_path = Path(getattr(mr, "mastered_wav_path", getattr(mr, "final_wav_path", str(m_path))))
        j["master_wav_path"] = str(m_path)
        j["s3_demucs_time_sec"] = round(float(mr.elapsed_sec), 4)
        px = compute_acoustic_proxies(j["master_wav_path"])
        j["rolloff_85_hz"] = round(float(px["spectral_rolloff"]), 2)
        j["centroid_hz"] = round(float(px["spectral_centroid"]), 2)
        j["hf_gt_4khz_pct"] = round(float(px["high_freq_energy_ratio"]) * 100.0, 2)
        j["dynamic_range_db"] = round(float(px["dynamic_range_db"]), 2)

    # ------------------------------------------------------------------
    # Wave 4B: Coalesced Safetensors Dual-CLAP (1:1 parity with Mean C)
    # ------------------------------------------------------------------
    reset_stage_peak_vram(device)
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
        v_c1 = strict_stage_purge("wave4_primary_clap", device=device)
        _rec_purge(purges, "wave4_primary_clap", v_c1)

    reset_stage_peak_vram(device)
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
        v_c2 = strict_stage_purge("wave4_music_clap", device=device)
        _rec_purge(purges, "wave4_music_clap", v_c2)

    def _m(vals: List[float]) -> float:
        return round(sum(vals) / max(1, len(vals)), 4)

    summary_means: Dict[str, Dict[str, Any]] = {
        "heun_32_baseline": {
            "label": "Mean C Baseline: Heun RK2 (32 steps / 63 NFE, TeaCache=0.08)",
            "steps": 32,
            "total_nfe": 63,
            "s2_dit_time_sec": base_data["mean_c_4b_full_fp8"]["s2_dit_time_sec"],
            "primary_clap": base_data["mean_c_4b_full_fp8"]["primary_clap"],
            "peak_10s_clap": base_data["mean_c_4b_full_fp8"]["peak_10s_clap"],
            "music_clap_fused": base_data["mean_c_4b_full_fp8"]["music_clap_fused"],
            "rolloff_85_hz": base_data["mean_c_4b_full_fp8"]["rolloff_85_hz"],
            "hf_gt_4khz_pct": base_data["mean_c_4b_full_fp8"]["hf_gt_4khz_pct"],
            "s2_peak_vram_mb": 4647.2,
        }
    }

    for solver_name, solver_label, _ in SOLVER_CONFIGS:
        grp = [j for j in jobs if j["solver_name"] == solver_name]
        summary_means[solver_name] = {
            "label": solver_label,
            "steps": grp[0]["steps"],
            "total_nfe": grp[0]["total_nfe"],
            "s2_dit_time_sec": round(_m([j["s2_dit_time_sec"] for j in grp]), 2),
            "primary_clap": _m([j["primary_clap"] for j in grp]),
            "peak_10s_clap": _m([j["peak_10s_clap"] for j in grp]),
            "music_clap_fused": _m([j["music_clap_fused"] for j in grp]),
            "rolloff_85_hz": round(_m([j["rolloff_85_hz"] for j in grp]), 1),
            "centroid_hz": round(_m([j["centroid_hz"] for j in grp]), 1),
            "hf_gt_4khz_pct": round(_m([j["hf_gt_4khz_pct"] for j in grp]), 2),
            "dynamic_range_db": round(_m([j["dynamic_range_db"] for j in grp]), 2),
            "s2_peak_vram_mb": round(max(j["s2_peak_vram_mb"] for j in grp), 2),
        }

    global_peak = round(max(p["peak_vram_mb"] for p in purges), 2)
    max_res = round(max(p["post_purge_residual_mb"] for p in purges), 2)
    out = {
        "batch_id": "wf_fp8_yandika_solver_120s",
        "stage1_source_batch": "wf_fp8_full_120s_5run",
        "config": {
            "duration_seconds": 120.0,
            "lm_variant": "acestep-5Hz-lm-4B",
            "lm_precision": "fp8",
            "dit_variant": "acestep-v15-xl-sft",
            "dit_precision": "fp8",
            "target_nfe": TARGET_NFE,
            "yandika_steps": steps_matched,
            "teacache_thresh": 0.0,
            "vae_variant": "default",
            "master_profile": "clean_air",
            "seeds": [301, 302, 303, 304, 305],
        },
        "guardrails": {
            "vram_ceiling_mb": VRAM_CEILING_MB,
            "global_peak_vram_mb": global_peak,
            "max_post_purge_residual_mb": max_res,
            "all_within_7200mb_ceiling": global_peak <= VRAM_CEILING_MB,
            "all_zero_mb_residual": max_res == 0.0,
            "purges": purges,
        },
        "total_wall_clock_s": round(time.perf_counter() - t_all, 2),
        "summary_means": summary_means,
        "items": jobs,
    }
    sp = OUT_ROOT / "benchmark_summary.json"
    sp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ISO-NFE (63 NFE) 5-GENRE 120s SOLVER BENCHMARK SUMMARY ===")
    for k, v in summary_means.items():
        print(
            f"  {k:24s} | steps={v['steps']:2d} NFE={v['total_nfe']:2d} | S2={v['s2_dit_time_sec']:6.2f}s "
            f"| PeakS2={v['s2_peak_vram_mb']:6.1f}MB | CLAP={v['primary_clap']:.4f} "
            f"| Peak10s={v['peak_10s_clap']:.4f} | MusicCLAP={v['music_clap_fused']:.4f} "
            f"| Rolloff={v['rolloff_85_hz']}Hz | HF>4k={v['hf_gt_4khz_pct']}%"
        )
    print("\n=== PER-TRACK BREAKDOWN ===")
    for solver_name, _, _ in SOLVER_CONFIGS:
        print(f"\n[{solver_name}]")
        for j in [x for x in jobs if x["solver_name"] == solver_name]:
            b = meta_by_idx[int(j["item_idx"])]
            d_clap = j["primary_clap"] - b["baseline_primary_clap"]
            print(
                f"  {j['item_idx']} {j['genre']:16s} ({j['seed']}) | S2={j['s2_dit_time_sec']:5.2f}s | "
                f"CLAP={j['primary_clap']:.4f} ({d_clap:+.4f}) | Peak10s={j['peak_10s_clap']:.4f} | "
                f"MusicCLAP={j['music_clap_fused']:.4f} | Rolloff={j['rolloff_85_hz']:.1f}Hz | "
                f"HF>4k={j['hf_gt_4khz_pct']:.2f}% | DR={j['dynamic_range_db']:.1f}dB"
            )
    print(f"\nSaved: {sp}")


if __name__ == "__main__":
    main()
