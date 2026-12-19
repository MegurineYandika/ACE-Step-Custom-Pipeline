"""Controlled 5-Genre 120s VAE Ablation (Exact FP8 LM + DiT Heun 32 / NFE 63 Parity).

Reuses the exact Stage 2 denoised latents (`[1, 3000, 64]`, `bf16`) cached by
`wf_fp8_full_120s_5run` (5Hz-LM-4B FP8 + DiT 4B-XL FP8, Heun 32 steps / 63 NFE,
seeds 301-305, 120.0s each) so every VAE variant is evaluated under bit-for-bit
identical latent inputs against the `Mean C` baseline (`default` Oobleck FP32).

Configurations tested across all 5 genres (20 tracks total):
  1. scragvae               : Stage 3A ScragVAE (Safetensors, FP32 tiled)
  2. scragvae_gguf          : Stage 3A ScragVAE (GGUF BF16 -> FP32 tiled)
  3. default_pp_vae_f32     : Stage 3A Default Oobleck (cached raw) + Stage 3B HOT-Step-PP-VAE F32 (mix=1.0)
  4. scragvae_pp_vae_f32    : Stage 3A ScragVAE (Safetensors) + Stage 3B HOT-Step-PP-VAE F32 (mix=1.0)

Strict memory contract:
  - Peak VRAM <= 7,200.0 MB at every stage
  - Post-purge residual VRAM == 0.0 MB after every model unload
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.benchmark import compute_acoustic_proxies, sanitize_prompt_text
from src.eval.metrics import evaluate_clap_ephemeral, evaluate_larger_clap_music
from src.memory_manager import (
    StageVRAMRecord,
    reset_stage_peak_vram,
    strict_stage_purge,
)
from src.models.acoustic import AcousticVAEV15
from src.postprocess.pp_vae import PostProcessVAERefiner
from src.postprocess.stem_mastering import separate_and_master_stage3_coalesced

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("acestep.vae_ablation")

CACHE_DIR = ROOT / "benchmarks" / "wavefront_cache" / "wf_fp8_full_120s_5run"
BASELINE_JSON = ROOT / "outputs" / "wf_fp8_full_120s_5run" / "benchmark_summary.json"
OUT_ROOT = ROOT / "outputs" / "wf_fp8_vae_ablation_120s"
CKPT_ROOT = ROOT / "checkpoints" / "ace-step-1.5"
SCRAG_DIR = CKPT_ROOT / "vae_scrag"
SCRAG_GGUF = SCRAG_DIR / "scragvae-BF16.gguf"
PP_VAE_F32 = CKPT_ROOT / "pp_vae" / "pp-vae-F32.gguf"

GENRES = [
    (0, "Melodic D&B", 301),
    (1, "Acid Trance", 302),
    (2, "Post-Rock Orch", 303),
    (3, "Prog Metal/Djent", 304),
    (4, "Jazz Fusion/Funk", 305),
]

VRAM_CEILING_MB = 7200.0
CHUNK_SIZE = 375
OVERLAP = 50


def _load_prompts_and_baseline() -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    base_data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    meta_by_idx: Dict[int, Dict[str, Any]] = {}
    for idx, genre, seed in GENRES:
        fj = json.loads((CACHE_DIR / f"item_{idx:03d}_final.json").read_text(encoding="utf-8"))
        exp = fj["experiment_record"]
        meta_by_idx[idx] = {
            "genre": genre,
            "seed": seed,
            "prompt_tags": exp["prompt_tags"],
            "clap_sanitized_prompt": exp["clap_sanitized_prompt"],
            "baseline_primary_clap": exp["clap_score"],
            "baseline_peak10s_clap": exp["clap_peak_window_score"],
            "baseline_music_clap": exp["clap_music_fused_score"],
            "baseline_rolloff": exp["spectral_rolloff"],
            "baseline_centroid": exp["spectral_centroid"],
            "baseline_hf_ratio": exp["high_freq_energy_ratio"],
            "baseline_dr_db": exp["dynamic_range_db"],
        }
    return meta_by_idx, base_data


def _record_purge(purges: List[Dict[str, Any]], stage: str, vram: StageVRAMRecord) -> None:
    entry = {
        "stage": stage,
        "post_purge_residual_mb": round(vram.post_purge_vram_mb, 2),
        "post_purge_reserved_mb": round(vram.post_purge_reserved_mb, 2),
        "peak_vram_mb": round(vram.peak_vram_mb, 2),
    }
    purges.append(entry)
    logger.info(
        "PURGE [%s] | peak=%.2f MB | residual=%.2f MB",
        stage,
        entry["peak_vram_mb"],
        entry["post_purge_residual_mb"],
    )
    if vram.peak_vram_mb > VRAM_CEILING_MB:
        raise RuntimeError(f"VRAM ceiling breached in {stage}: {vram.peak_vram_mb:.2f} > {VRAM_CEILING_MB}")
    if vram.post_purge_vram_mb > 5.0:
        raise RuntimeError(f"Residual VRAM leak in {stage}: {vram.post_purge_vram_mb:.2f} MB")


def _decode_stage3a_coalesced(
    vae_path: Path,
    label: str,
    latents_by_idx: Dict[int, torch.Tensor],
    out_dir: Path,
    device: torch.device,
    purges: List[Dict[str, Any]],
) -> Tuple[Dict[int, Path], Dict[int, float], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    reset_stage_peak_vram(device)
    helper = AcousticVAEV15(vae_checkpoint_dir=vae_path, device=device, dtype=torch.float32)
    vae = helper._load_oobleck_bf16(load_encoder=False, load_decoder=True, load_dtype=torch.float32)
    vae.eval()

    wav_paths: Dict[int, Path] = {}
    times: Dict[int, float] = {}
    try:
        for idx, genre, seed in GENRES:
            t0 = time.perf_counter()
            wav_cpu, sr = helper.decode_with_loaded_decoder(
                vae,
                latents_by_idx[idx],
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP,
            )
            dst = out_dir / f"item_{idx:03d}_seed{seed}_raw.wav"
            wav_np = wav_cpu.clamp(-1.0, 1.0).transpose(0, 1).numpy()
            sf.write(str(dst), wav_np, sr, subtype="PCM_24")
            del wav_cpu, wav_np
            dt = round(time.perf_counter() - t0, 4)
            wav_paths[idx] = dst
            times[idx] = dt
            logger.info("[%s] Decoded item %03d (%s, seed=%d) in %.2fs -> %s", label, idx, genre, seed, dt, dst.name)
    finally:
        del vae, helper
        vram = strict_stage_purge(f"stage3a_{label}", device=device)
        _record_purge(purges, f"stage3a_{label}", vram)
    return wav_paths, times, round(vram.peak_vram_mb, 2)


def _run_stage3b_pp_vae(
    source_raw_paths: Dict[int, Path],
    label: str,
    out_dir: Path,
    device: torch.device,
    purges: List[Dict[str, Any]],
    mix: float = 1.0,
) -> Tuple[Dict[int, Path], Dict[int, float], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    refiner = PostProcessVAERefiner(
        checkpoint_path=PP_VAE_F32,
        device=device,
        dtype=torch.float32,
        chunk_seconds=15.0,
        overlap_seconds=1.0,
    )
    out_paths: Dict[int, Path] = {}
    times: Dict[int, float] = {}
    peak_max = 0.0

    for idx, genre, seed in GENRES:
        src = source_raw_paths[idx]
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        wav_cpu = torch.from_numpy(data.T).contiguous()
        del data

        res = refiner.refine_waveform(
            waveform_48k=wav_cpu,
            sample_rate=sr,
            mix=mix,
            variant_label="hotstep_pp_vae_f32",
        )
        del wav_cpu
        if res.vram is not None:
            peak_max = max(peak_max, res.vram.peak_vram_mb)
            _record_purge(purges, f"stage3b_{label}_i{idx:03d}", res.vram)

        dst = out_dir / f"item_{idx:03d}_seed{seed}_pp.wav"
        wav_np = res.waveform.clamp(-1.0, 1.0).transpose(0, 1).numpy()
        sf.write(str(dst), wav_np, sr, subtype="PCM_24")
        del wav_np, res.waveform
        out_paths[idx] = dst
        times[idx] = round(res.elapsed_sec, 4)
        logger.info("[%s] PP-VAE F32 item %03d (%s, seed=%d) in %.2fs", label, idx, genre, seed, res.elapsed_sec)

    del refiner
    gc.collect()
    return out_paths, times, round(peak_max, 2)


def _eval_clap_coalesced(
    jobs: List[Dict[str, Any]],
    device: torch.device,
    purges: List[Dict[str, Any]],
) -> None:
    """Load Primary CLAP once and MusicCLAP once across all 20 mastered tracks."""
    from transformers import ClapModel, ClapProcessor
    import torchaudio.functional as TAF
    import numpy as np

    # 1. Primary CLAP: laion/clap-htsat-unfused (10s sliding mean + peak window)
    reset_stage_peak_vram(device)
    model_id = "laion/clap-htsat-unfused"
    logger.info("Loading coalesced Primary CLAP (%s) for %d tracks...", model_id, len(jobs))
    proc = ClapProcessor.from_pretrained(model_id)
    model = ClapModel.from_pretrained(model_id).to(device).eval()
    target_sr = 48000
    win_samples = 10 * target_sr
    try:
        with torch.inference_mode():
            for job in jobs:
                wav_data, sr = sf.read(str(job["master_wav_path"]), dtype="float32", always_2d=True)
                mono = torch.from_numpy(wav_data.mean(axis=1))
                if sr != target_sr:
                    mono = TAF.resample(mono, sr, target_sr)
                audio_np = mono.numpy()
                total_len = len(audio_np)
                if total_len <= win_samples:
                    chunks = [audio_np]
                else:
                    stride = win_samples
                    chunks = [audio_np[s : s + win_samples] for s in range(0, total_len - win_samples + 1, stride)]
                    if (total_len - win_samples) % stride != 0:
                        chunks.append(audio_np[-win_samples:])

                txt_inputs = proc(text=[job["clap_sanitized_prompt"]], return_tensors="pt", padding=True).to(device)
                txt_feat = model.get_text_features(**txt_inputs)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)

                scores: List[float] = []
                for ch in chunks:
                    aud_inputs = proc(audios=ch, sampling_rate=target_sr, return_tensors="pt").to(device)
                    aud_feat = model.get_audio_features(**aud_inputs)
                    aud_feat = aud_feat / aud_feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    sim = float((txt_feat @ aud_feat.T).squeeze().item())
                    scores.append(sim)

                job["primary_clap"] = round(float(np.mean(scores)), 5)
                job["peak_10s_clap"] = round(float(np.max(scores)), 5)
    finally:
        del model, proc
        vram = strict_stage_purge("wave4_primary_clap_coalesced", device=device)
        _record_purge(purges, "wave4_primary_clap_coalesced", vram)

    # 2. Secondary MusicCLAP: laion/larger_clap_music (enable_fusion=True)
    reset_stage_peak_vram(device)
    model_id2 = "laion/larger_clap_music"
    logger.info("Loading coalesced MusicCLAP (%s) for %d tracks...", model_id2, len(jobs))
    proc2 = ClapProcessor.from_pretrained(model_id2)
    model2 = ClapModel.from_pretrained(model_id2).to(device).eval()
    try:
        with torch.inference_mode():
            for job in jobs:
                wav_data, sr = sf.read(str(job["master_wav_path"]), dtype="float32", always_2d=True)
                mono = torch.from_numpy(wav_data.mean(axis=1))
                if sr != target_sr:
                    mono = TAF.resample(mono, sr, target_sr)
                audio_np = mono.numpy()
                txt_inputs = proc2(text=[job["clap_sanitized_prompt"]], return_tensors="pt", padding=True).to(device)
                aud_inputs = proc2(audios=audio_np, sampling_rate=target_sr, return_tensors="pt").to(device)
                txt_feat = model2.get_text_features(**txt_inputs)
                aud_feat = model2.get_audio_features(**aud_inputs)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                aud_feat = aud_feat / aud_feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                job["music_clap_fused"] = round(float((txt_feat @ aud_feat.T).squeeze().item()), 5)
    finally:
        del model2, proc2
        vram2 = strict_stage_purge("wave4_music_clap_coalesced", device=device)
        _record_purge(purges, "wave4_music_clap_coalesced", vram2)


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    purges: List[Dict[str, Any]] = []

    meta_by_idx, base_data = _load_prompts_and_baseline()

    # Load exact cached Stage 2 FP8 latents onto CPU
    latents_by_idx: Dict[int, torch.Tensor] = {}
    for idx, _, _ in GENRES:
        pt = torch.load(str(CACHE_DIR / f"item_{idx:03d}_stage2.pt"), map_location="cpu", weights_only=False)
        latents_by_idx[idx] = pt["denoised_latents"].detach().cpu()
        logger.info("Loaded Stage 2 latent item %03d | shape=%s dtype=%s", idx, tuple(latents_by_idx[idx].shape), latents_by_idx[idx].dtype)

    # 1. Stage 3A: ScragVAE (Safetensors, FP32 tiled)
    scrag_raw, scrag_times, scrag_peak = _decode_stage3a_coalesced(
        vae_path=SCRAG_DIR,
        label="scragvae",
        latents_by_idx=latents_by_idx,
        out_dir=OUT_ROOT / "scragvae",
        device=device,
        purges=purges,
    )

    # 2. Stage 3A: ScragVAE (GGUF BF16 -> FP32 tiled)
    scrag_gguf_raw, scrag_gguf_times, scrag_gguf_peak = _decode_stage3a_coalesced(
        vae_path=SCRAG_GGUF,
        label="scragvae_gguf",
        latents_by_idx=latents_by_idx,
        out_dir=OUT_ROOT / "scragvae_gguf",
        device=device,
        purges=purges,
    )

    # Reuse exact baseline raw WAVs for `default_pp_vae_f32`
    default_raw = {idx: CACHE_DIR / f"item_{idx:03d}_stage3a_raw.wav" for idx, _, _ in GENRES}

    # 3. Stage 3B: Default Oobleck + HOT-Step-PP-VAE F32 (mix=1.0)
    def_pp_wavs, def_pp_times, def_pp_peak = _run_stage3b_pp_vae(
        source_raw_paths=default_raw,
        label="default_pp_vae_f32",
        out_dir=OUT_ROOT / "default_pp_vae_f32",
        device=device,
        purges=purges,
        mix=1.0,
    )

    # 4. Stage 3B: ScragVAE (Safetensors) + HOT-Step-PP-VAE F32 (mix=1.0)
    scrag_pp_wavs, scrag_pp_times, scrag_pp_peak = _run_stage3b_pp_vae(
        source_raw_paths=scrag_raw,
        label="scragvae_pp_vae_f32",
        out_dir=OUT_ROOT / "scragvae_pp_vae_f32",
        device=device,
        purges=purges,
        mix=1.0,
    )

    # Free latents before mastering
    latents_by_idx.clear()
    gc.collect()

    # Build 20-track mastering + evaluation manifest
    configs = [
        ("scragvae", "ScragVAE (Safetensors, FP32 tiled)", scrag_raw, scrag_times, scrag_peak, {i: 0.0 for i, _, _ in GENRES}, 0.0),
        ("scragvae_gguf", "ScragVAE (GGUF BF16 -> FP32 tiled)", scrag_gguf_raw, scrag_gguf_times, scrag_gguf_peak, {i: 0.0 for i, _, _ in GENRES}, 0.0),
        ("default_pp_vae_f32", "Default Oobleck + HOT-Step-PP-VAE F32", def_pp_wavs, {i: 0.0 for i, _, _ in GENRES}, 4348.6, def_pp_times, def_pp_peak),
        ("scragvae_pp_vae_f32", "ScragVAE + HOT-Step-PP-VAE F32", scrag_pp_wavs, scrag_times, scrag_peak, scrag_pp_times, scrag_pp_peak),
    ]

    all_jobs: List[Dict[str, Any]] = []
    demucs_specs: List[Dict[str, Any]] = []
    for cfg_key, cfg_label, src_map, s3a_t, s3a_pk, s3b_t, s3b_pk in configs:
        m_dir = OUT_ROOT / cfg_key / "mastered"
        m_dir.mkdir(parents=True, exist_ok=True)
        for idx, genre, seed in GENRES:
            all_jobs.append({
                "config_key": cfg_key,
                "config_label": cfg_label,
                "item_idx": f"{idx:03d}",
                "genre": genre,
                "seed": seed,
                "pre_master_wav_path": str(src_map[idx]),
                "s3a_time_sec": s3a_t[idx],
                "s3a_peak_vram_mb": s3a_pk,
                "s3b_time_sec": s3b_t[idx],
                "s3b_peak_vram_mb": s3b_pk,
                "clap_sanitized_prompt": meta_by_idx[idx]["clap_sanitized_prompt"],
                "prompt_tags": meta_by_idx[idx]["prompt_tags"],
            })
            demucs_specs.append({
                "input_wav_path": str(src_map[idx]),
                "output_dir": str(m_dir),
                "master_profile": "clean_air",
                "save_stems": False,
                "skip_stems": False,
            })

    # Stage 3C: Single coalesced htdemucs_6s load for all 20 tracks
    logger.info("Running coalesced htdemucs_6s clean_air mastering across %d tracks...", len(demucs_specs))
    m_results, _, dm_vram = separate_and_master_stage3_coalesced(demucs_specs, device=device)
    if dm_vram is not None:
        _record_purge(purges, "wave4_coalesced_htdemucs_6s_20tracks", dm_vram)

    for job, mr in zip(all_jobs, m_results):
        job["master_wav_path"] = str(mr.output_wav_path)
        job["s3c_demucs_time_sec"] = round(float(mr.elapsed_sec), 4)
        # Raw (pre-master) spectral proxies
        raw_px = compute_acoustic_proxies(job["pre_master_wav_path"])
        job["raw_rolloff_85_hz"] = round(float(raw_px["spectral_rolloff"]), 2)
        job["raw_centroid_hz"] = round(float(raw_px["spectral_centroid"]), 2)
        job["raw_hf_gt_4khz_pct"] = round(float(raw_px["high_freq_energy_ratio"]) * 100.0, 2)
        job["raw_dynamic_range_db"] = round(float(raw_px["dynamic_range_db"]), 2)
        # Mastered spectral proxies (1:1 parity with Mean C)
        px = compute_acoustic_proxies(job["master_wav_path"])
        job["rolloff_85_hz"] = round(float(px["spectral_rolloff"]), 2)
        job["centroid_hz"] = round(float(px["spectral_centroid"]), 2)
        job["hf_gt_4khz_pct"] = round(float(px["high_freq_energy_ratio"]) * 100.0, 2)
        job["dynamic_range_db"] = round(float(px["dynamic_range_db"]), 2)

    # Stage 4: Coalesced Dual-CLAP across all 20 tracks
    _eval_clap_coalesced(all_jobs, device=device, purges=purges)

    # Aggregate means per config
    def _mean(vals: List[float]) -> float:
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
            "s3a_peak_vram_mb": 4348.6,
            "s3b_peak_vram_mb": 0.0,
        }
    }

    for cfg_key, cfg_label, *_ in configs:
        grp = [j for j in all_jobs if j["config_key"] == cfg_key]
        summary_configs[cfg_key] = {
            "label": cfg_label,
            "primary_clap": _mean([j["primary_clap"] for j in grp]),
            "peak_10s_clap": _mean([j["peak_10s_clap"] for j in grp]),
            "music_clap_fused": _mean([j["music_clap_fused"] for j in grp]),
            "rolloff_85_hz": round(_mean([j["rolloff_85_hz"] for j in grp]), 1),
            "centroid_hz": round(_mean([j["centroid_hz"] for j in grp]), 1),
            "hf_gt_4khz_pct": round(_mean([j["hf_gt_4khz_pct"] for j in grp]), 2),
            "dynamic_range_db": round(_mean([j["dynamic_range_db"] for j in grp]), 2),
            "raw_rolloff_85_hz": round(_mean([j["raw_rolloff_85_hz"] for j in grp]), 1),
            "raw_hf_gt_4khz_pct": round(_mean([j["raw_hf_gt_4khz_pct"] for j in grp]), 2),
            "s3a_time_sec": round(_mean([j["s3a_time_sec"] for j in grp]), 2),
            "s3b_time_sec": round(_mean([j["s3b_time_sec"] for j in grp]), 2),
            "s3c_demucs_time_sec": round(_mean([j["s3c_demucs_time_sec"] for j in grp]), 2),
            "s3a_peak_vram_mb": grp[0]["s3a_peak_vram_mb"],
            "s3b_peak_vram_mb": grp[0]["s3b_peak_vram_mb"],
        }

    global_peak = round(max(p["peak_vram_mb"] for p in purges), 2)
    max_res = round(max(p["post_purge_residual_mb"] for p in purges), 2)
    total_wall = round(time.perf_counter() - t_all, 2)

    out_json = {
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
        "guardrails": {
            "vram_ceiling_mb": VRAM_CEILING_MB,
            "global_peak_vram_mb": global_peak,
            "max_post_purge_residual_mb": max_res,
            "all_within_7200mb_ceiling": global_peak <= VRAM_CEILING_MB,
            "all_zero_mb_residual": max_res == 0.0,
            "purges": purges,
        },
        "total_wall_clock_s": total_wall,
        "summary_means": summary_configs,
        "items": all_jobs,
    }
    summary_path = OUT_ROOT / "benchmark_summary.json"
    summary_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("DONE in %.2fs | Global Peak: %.2f MB | Max Residual: %.2f MB | Saved: %s", total_wall, global_peak, max_res, summary_path)

    print("\n=== VAE ABLATION SUMMARY (5-Genre Mean, 120s, Identical FP8 Heun 32 / NFE 63 Latents) ===")
    for k, v in summary_configs.items():
        print(
            f"  {k:26s} | CLAP={v['primary_clap']:.4f} | Peak10s={v['peak_10s_clap']:.4f} "
            f"| MusicCLAP={v['music_clap_fused']:.4f} | Rolloff={v['rolloff_85_hz']}Hz "
            f"| HF>4k={v['hf_gt_4khz_pct']}% | S3A={v['s3a_time_sec']}s | S3B={v['s3b_time_sec']}s "
            f"| PeakA={v['s3a_peak_vram_mb']}MB | PeakB={v['s3b_peak_vram_mb']}MB"
        )


if __name__ == "__main__":
    main()
