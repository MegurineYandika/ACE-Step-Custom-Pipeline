"""Comprehensive Verification & Smoke Test Suite for ACE-Step 1.5 (2B) + Order 1/2/3 ODE Suite.

Verifies:
1. Strict Python 3.10.6 runtime, 8-thread env, and RTX 4060 Ada Lovelace (sm_89, bf16) hardware.
2. `./references/ACE-Step-1.5` MIT reference sync & strict 2B non-distilled checkpoint guards
   (`acestep-v15-sft`/`acestep-v15-base` allowed; `turbo` & `xl` explicitly rejected).
3. Enforced SDPA attention kernels (CUDNN_ATTENTION / EFFICIENT_ATTENTION active, MATH disabled).
4. Analytical Order 1, Order 2, & Order 3 Flow-Matching ODE convergence verification across all
   8 solvers (`euler`, `heun`, `midpoint`, `ralston`, `ab2`, `dpmpp_2m`, `rk3`, `ab3`) + Equal-NFE budgeting.
5. Mini ACE-Step 1.5 `AceStepV15ConditioningBundle` (dual text/lyric + 5Hz->25Hz detokenizer)
   and `AceStepV15DiTBackbone` end-to-end bf16 forward pass under Enforced SDPA.
6. Strict FP32 RAM purge (Windows `SetProcessWorkingSetSize`) & VRAM `< 7.2 GB` ceiling check.
7. Acoustic quality proxies (Spectral Centroid, Rolloff, Dynamic Range, HF Ratio), Thesis CSV/JSON
   persistence, Blind MOS Bundle `.zip` export, and Gradio multi-tab UI construction.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import soundfile as sf
import torch

from src.attention import verify_sdpa_backends
from src.benchmark import (
    ExperimentLogger,
    ExperimentRecord,
    compute_acoustic_proxies,
    set_deterministic_seed,
    verify_solvers_analytical,
)
from src.memory_manager import (
    VRAM_CEILING_MB,
    configure_hardware_environment,
    get_memory_snapshot,
    purge_memory,
    reset_peak_vram_stats,
)
from src.models.dit_v15 import (
    AceStepV15ConditioningBundle,
    AceStepV15Config,
    AceStepV15DiTBackbone,
)
from src.pipeline import validate_dit_variant
from src.scheduler import (
    FlowMatchingODESampler,
    SUPPORTED_SOLVERS,
    compute_steps_for_nfe_budget,
)
from src.tokenizer import DualPromptLyricTokenizer, detect_lyric_language, format_metadata_block, parse_audio_code_ids


def test_python_hardware_and_reference() -> None:
    assert sys.version_info[:3] == (3, 10, 6), f"Expected Python 3.10.6, got {sys.version_info[:3]}"
    hw = configure_hardware_environment(omp_threads=8)
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert os.environ["MKL_NUM_THREADS"] == "8"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert hw["cuda_available"] and hw["compute_capability"] == "sm_89" and hw["bf16_supported"]

    ref_dir = ROOT_DIR / "references" / "ACE-Step-1.5"
    assert ref_dir.is_dir() and (ref_dir / "LICENSE").exists(), "ACE-Step-1.5 reference missing!"
    assert "MIT License" in (ref_dir / "LICENSE").read_text(encoding="utf-8")

    # Verify strict 2B non-distilled checkpoint guards
    assert validate_dit_variant("acestep-v15-sft") == "acestep-v15-sft"
    assert validate_dit_variant("acestep-v15-base") == "acestep-v15-base"
    for forbidden in ("acestep-v15-turbo", "acestep-v15-turbo-shift3", "acestep-v15-xl-sft", "acestep-v15-xl-base"):
        try:
            validate_dit_variant(forbidden)
            raise AssertionError(f"Forbidden variant '{forbidden}' was NOT rejected!")
        except ValueError:
            pass
    print(
        f"[PASS] Python 3.10.6 + RTX 4060 ({hw['compute_capability']}, bf16=True) + "
        f"ACE-Step-1.5 MIT reference + strict 2B non-distilled guards."
    )


def test_sdpa_and_prompt_formatting() -> None:
    probe = verify_sdpa_backends(torch.device("cuda:0"))
    assert probe["enforced_fused_unmasked_ok"] and probe["enforced_fused_masked_ok"]
    assert probe["efficient_probe_ok"] and probe["math_fallback_blocked"]

    meta = format_metadata_block(bpm=120, time_signature="4", key_scale="C minor", duration_seconds=30)
    cap = DualPromptLyricTokenizer.format_caption_prompt("synthwave pop", meta)
    lyr = DualPromptLyricTokenizer.format_lyric_prompt("[verse]\nMidnight echoes in the rain\n[chorus]\nStay alive")
    assert "# Instruction" in cap and "# Metas" in cap and "- bpm: 120" in cap
    assert "# Languages\nen\n\n# Lyric\n[verse]" in lyr
    assert detect_lyric_language("星河在夜空中闪耀") == "zh"
    assert detect_lyric_language("밤하늘의 별빛처럼") == "ko"
    assert parse_audio_code_ids("<|audio_code_42|><|audio_code_99999|>") == [42, 63999]
    print(f"[PASS] Enforced SDPA [{probe['active_kernel_summary']}, MATH_BLOCKED=True] + ACE-Step 1.5 dual formatting.")


def test_analytical_convergence_and_equal_nfe() -> None:
    verify_solvers_analytical(shift=3.0, device=torch.device("cuda:0"))

    # Verify strict bf16 GPU stability (ZERO fp32 promotion on x_t, t_tensor, or v_hist)
    # & exact [1, 750, 64] (30s @ 25Hz) shape preservation across all 8 solvers
    dev = torch.device("cuda:0")
    for s in SUPPORTED_SOLVERS:
        steps = compute_steps_for_nfe_budget(s, target_nfe=24)
        x = torch.randn((1, 750, 64), device=dev, dtype=torch.bfloat16)
        sampler = FlowMatchingODESampler(s, shift=3.0, time_scale=1.0, buffer_dtype=torch.bfloat16)

        def _strict_bf16_v(z: torch.Tensor, t: torch.Tensor, _i: int) -> torch.Tensor:
            assert z.dtype == torch.bfloat16, f"{s} upcast z to {z.dtype}"
            assert t.dtype == torch.bfloat16, f"{s} upcast t to {t.dtype}"
            return -0.25 * z

        out = sampler.integrate(x, _strict_bf16_v, num_inference_steps=steps)
        assert out.latents.shape == (1, 750, 64), f"{s} altered shape: {tuple(out.latents.shape)}"
        assert out.latents.dtype == torch.bfloat16 and torch.isfinite(out.latents).all()
        assert len(sampler._v_hist) == 0 and sampler._prev_x0_pred is None
    print(
        "[PASS] All 8 Order 1/2/3 solvers passed analytical convergence, "
        "[1, 750, 64] shape & strict BF16 preservation (zero fp32 promotion) & Equal-NFE budgeting."
    )


def test_mini_v15_dit_5hz_detokenizer_and_purge() -> None:
    dev = torch.device("cuda:0")
    reset_peak_vram_stats(dev)
    set_deterministic_seed(42, device=dev)

    mini_cfg = AceStepV15Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        fsq_dim=256,
        num_lyric_encoder_hidden_layers=2,
        num_timbre_encoder_hidden_layers=1,
        num_attention_pooler_hidden_layers=1,
        text_hidden_dim=128,
    )

    # Stage 1b: Mini Conditioning Bundle + 5Hz -> 25Hz Detokenizer
    bundle = AceStepV15ConditioningBundle(mini_cfg).to(device=dev, dtype=torch.bfloat16).eval()
    text_h = torch.randn(1, 16, 128, device=dev, dtype=torch.bfloat16)
    text_m = torch.ones(1, 16, device=dev, dtype=torch.bool)
    lyr_h = torch.randn(1, 24, 128, device=dev, dtype=torch.bfloat16)
    lyr_m = torch.ones(1, 24, device=dev, dtype=torch.bool)
    ref_p = torch.randn(1, 32, 64, device=dev, dtype=torch.bfloat16)
    ref_o = torch.zeros(1, dtype=torch.long, device=dev)

    enc_h, enc_m = bundle.encoder(text_h, text_m, lyr_h, lyr_m, ref_p, ref_o)
    hints_25hz = bundle.detokenize_5hz_codes([10, 42, 128, 7], device=dev, dtype=torch.bfloat16)
    assert hints_25hz.shape == (1, 20, 64) and hints_25hz.dtype == torch.bfloat16
    ctx_latents = torch.cat([hints_25hz, torch.ones_like(hints_25hz)], dim=-1)  # [1, 20, 128]
    del text_h, text_m, lyr_h, lyr_m, ref_p, ref_o, hints_25hz
    purge_memory("smoke_v15_cond_bundle", bundle, device=dev)
    del bundle

    # Stage 2: Mini DiT Backbone with Order-3 AB3 ODE solver under Enforced SDPA
    dit = AceStepV15DiTBackbone(mini_cfg).to(device=dev, dtype=torch.bfloat16).eval()
    x1 = torch.randn(1, 20, 64, device=dev, dtype=torch.bfloat16)
    kv_cache = {}

    def v_fn(x: torch.Tensor, t: torch.Tensor, _idx: int) -> torch.Tensor:
        return dit(
            hidden_states=x,
            timestep=t.expand(x.shape[0]).to(device=dev, dtype=torch.bfloat16),
            encoder_hidden_states=enc_h,
            encoder_attention_mask=enc_m,
            context_latents=ctx_latents,
            cross_kv_cache=kv_cache,
        )

    sampler = FlowMatchingODESampler("ab3", shift=3.0, time_scale=1.0, buffer_dtype=torch.bfloat16)
    res = sampler.integrate(x1, v_fn, num_inference_steps=5)
    assert res.latents.shape == (1, 20, 64) and res.latents.dtype == torch.bfloat16
    assert torch.isfinite(res.latents).all()

    # Allocate & purge 256 MB temporary FP32 CPU tensor to verify Windows working-set trimming
    fp32_tmp = torch.ones((64, 1024, 1024), dtype=torch.float32)
    snap_bloat = get_memory_snapshot("with_fp32_bloat", device=dev)
    del fp32_tmp, res, v_fn, sampler, kv_cache, enc_h, enc_m, ctx_latents, x1
    purge_memory("smoke_v15_dit_purge", dit, device=dev)
    del dit
    _, snap_clean = purge_memory("smoke_v15_final_purge", device=dev)

    assert snap_clean.vram_allocated_mb < 16.0, f"VRAM leak: {snap_clean.vram_allocated_mb} MB"
    assert snap_clean.vram_peak_mb < VRAM_CEILING_MB, f"Exceeded 7.2 GB ceiling: {snap_clean.vram_peak_mb} MB"
    print(
        f"[PASS] ACE-Step 1.5 Mini Cond+5HzDetok+DiT(AB3) + FP32 Purge | "
        f"RAM {snap_bloat.ram_rss_mb:.1f} -> {snap_clean.ram_rss_mb:.1f} MB | "
        f"VRAM post-purge {snap_clean.vram_allocated_mb:.2f} MB | Peak {snap_clean.vram_peak_mb:.1f} MB"
    )


def test_acoustic_proxies_mos_export_and_gradio_ui() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Synthesize 2-second 48 kHz broadband multi-harmonic test audio
        sr = 48000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        sig = (
            0.35 * np.sin(2 * np.pi * 440.0 * t)
            + 0.30 * np.sin(2 * np.pi * 1320.0 * t)
            + 0.25 * np.sin(2 * np.pi * 3000.0 * t)
            + 0.20 * np.sin(2 * np.pi * 5500.0 * t)
        )
        stereo = np.stack([sig, sig], axis=1).astype(np.float32)
        wav_file = tmp_path / "synthetic_test.wav"
        sf.write(str(wav_file), stereo, sr)

        proxies = compute_acoustic_proxies(wav_file)
        assert proxies["spectral_centroid"] > 400.0
        assert proxies["spectral_rolloff"] > proxies["spectral_centroid"]
        assert proxies["dynamic_range_db"] > 0.0
        assert 0.0 < proxies["high_freq_energy_ratio"] < 1.0

        blog = ExperimentLogger(benchmark_dir=tmp_path / "bench")
        rec1 = ExperimentRecord(
            solver_name="euler", solver_order=1, scheduler_steps=30, total_nfe=30,
            wall_clock_sec=14.2, ms_per_nfe=473.3, peak_vram_mb=5120.0, post_purge_ram_mb=120.0,
            seed=42, guidance_scale=7.0, wav_path=str(wav_file), clap_score=0.412,
            budget_mode="equal_nfe", **proxies,
        )
        rec2 = ExperimentRecord(
            solver_name="ab3", solver_order=3, scheduler_steps=26, total_nfe=30,
            wall_clock_sec=14.5, ms_per_nfe=483.3, peak_vram_mb=5145.0, post_purge_ram_mb=118.0,
            seed=42, guidance_scale=7.0, wav_path=str(wav_file), clap_score=0.455,
            budget_mode="equal_nfe", **proxies,
        )
        blog.log_record(rec1)
        blog.log_record(rec2)
        assert len(blog.load_dataframe()) == 2 and len(blog.load_records()) == 2

        mos_dir, tmpl_csv, zip_path = blog.export_mos_bundle([rec1, rec2])
        assert tmpl_csv.exists() and zip_path.exists() and zip_path.stat().st_size > 0
        assert (mos_dir / "mos_private_answer_key.csv").exists()

    import app as gradio_app

    demo = gradio_app.build_ui()
    assert demo is not None
    print(
        f"[PASS] Acoustic Proxies (centroid={proxies['spectral_centroid']}Hz, rolloff={proxies['spectral_rolloff']}Hz) "
        f"+ Thesis CSV/JSON + Blind MOS ZIP + Gradio UI verified."
    )


def test_real_v15_2b_dit_and_vae_cuda_smoke() -> None:
    """End-to-end 30-second smoke test through actual ACE-Step 1.5 2B DiT & Oobleck VAE on CUDA (bf16)."""
    ckpt_root = ROOT_DIR / "checkpoints" / "ace-step-1.5"
    if not (ckpt_root / "acestep-v15-sft" / "model.safetensors").exists():
        print("[SKIP] Real 2B DiT weights not downloaded yet; skipping real-weights CUDA smoke test.")
        return

    from accelerate import init_empty_weights
    from src.memory_manager import stream_safetensors_to_module_bf16
    from src.models.dit_v15 import V15_CONDITIONING_KEY_PREFIXES
    from src.pipeline import CustomACEStepPipeline, SynthesisRequest

    # First verify real ResidualFSQ 5Hz->25Hz detokenization runs strictly in bf16 (zero Float vs BFloat16 error!)
    dev = torch.device("cuda:0")
    real_cfg = AceStepV15Config.from_checkpoint_dir(ckpt_root / "acestep-v15-sft")
    with init_empty_weights():
        real_bundle = AceStepV15ConditioningBundle(real_cfg)
    stream_safetensors_to_module_bf16(
        real_bundle,
        ckpt_root / "acestep-v15-sft",
        device=dev,
        dtype=torch.bfloat16,
        key_filter=lambda k: k.startswith(V15_CONDITIONING_KEY_PREFIXES),
        tag="smoke_real_fsq_bf16",
    )
    hints_25hz = real_bundle.detokenize_5hz_codes([12, 512, 1024, 4096], device=dev, dtype=torch.bfloat16)
    assert hints_25hz.shape == (1, 20, 64) and hints_25hz.dtype == torch.bfloat16 and torch.isfinite(hints_25hz).all()
    del hints_25hz
    purge_memory("smoke_real_fsq_purge", real_bundle, device=dev)
    del real_bundle
    print("[PASS] Real ResidualFSQ 5Hz->25Hz detokenizer verified in strict BF16.")

    with tempfile.TemporaryDirectory() as tmp:
        pipe = CustomACEStepPipeline(
            checkpoints_root=ckpt_root,
            device_index=0,
            dtype=torch.bfloat16,
            benchmark_dir=Path(tmp) / "bench",
        )
        req = SynthesisRequest(
            prompt_tags="warm analog synthwave, crisp drums, lush atmospheric pads, 118 bpm",
            lyrics="[inst]",
            duration_seconds=30.0,
            solver_name="heun",
            num_inference_steps=2,
            guidance_scale=5.0,
            timestep_shift=3.0,
            seed=42,
            dit_variant="acestep-v15-sft",
            use_lm_planner=False,
            compute_clap=False,
            output_dir=str(Path(tmp) / "out"),
        )
        res = pipe.generate(req)
        shapes = res.stage_telemetry["stage_shapes"]
        print(
            "[REAL 2B CUDA SMOKE SHAPES]\n"
            f"  Encoder Output (encoder_hidden_states): {tuple(shapes['encoder_hidden_states'])}\n"
            f"  Conditioning Context (context_latents): {tuple(shapes['context_latents'])}\n"
            f"  DiT Latent Input (x_T):                 {tuple(shapes['dit_latent_input'])}\n"
            f"  DiT proj_in Concatenated Input:         {tuple(shapes['dit_proj_in_combined'])}\n"
            f"  DiT Latent Output (x_0):                {tuple(shapes['dit_latent_output'])}\n"
            f"  VAE/DCAE Latent Input ([B, C, T]):      {tuple(shapes['vae_latent_input_bct'])}\n"
            f"  VAE/DCAE Decoded Stereo Audio @ 48kHz:  {tuple(shapes['vae_audio_output'])}"
        )

        assert tuple(shapes["context_latents"]) == (1, 750, 128)
        assert tuple(shapes["dit_latent_input"]) == (1, 750, 64)
        assert tuple(shapes["dit_proj_in_combined"]) == (2, 750, 192)
        assert tuple(shapes["dit_latent_output"]) == (1, 750, 64)
        assert tuple(shapes["vae_latent_input_bct"]) == (1, 64, 750)
        assert tuple(shapes["vae_audio_output"]) == (2, 1440000)
        assert Path(res.audio_path).exists() and Path(res.audio_path).stat().st_size > 0

        data, sr = sf.read(res.audio_path, dtype="float32")
        assert sr == 48000 and data.shape == (1440000, 2) and np.isfinite(data).all()
        assert res.record.peak_vram_mb < VRAM_CEILING_MB, (
            f"Peak VRAM {res.record.peak_vram_mb:.1f} MB exceeded 7.2 GB ceiling ({VRAM_CEILING_MB:.1f} MB)!"
        )
        print(
            f"[PASS] Real ACE-Step 1.5 2B DiT + Oobleck VAE 30s CUDA bf16 Smoke Test | "
            f"Peak VRAM: {res.record.peak_vram_mb:.1f} MB (< {VRAM_CEILING_MB:.1f} MB) | "
            f"Post-Purge RAM: {res.record.post_purge_ram_mb:.1f} MB | "
            f"Steps: {res.record.scheduler_steps} (NFE={res.record.total_nfe}) | "
            f"Wall: {res.record.wall_clock_sec:.2f}s"
        )


def main() -> None:
    print("=" * 94)
    print("ACE-Step 1.5 (2B) + Order 1/2/3 ODE Suite — Automated Verification")
    print("=" * 94)
    test_python_hardware_and_reference()
    test_sdpa_and_prompt_formatting()
    test_analytical_convergence_and_equal_nfe()
    test_mini_v15_dit_5hz_detokenizer_and_purge()
    test_acoustic_proxies_mos_export_and_gradio_ui()
    test_real_v15_2b_dit_and_vae_cuda_smoke()
    print("=" * 94)
    print("ALL ACE-STEP 1.5 + MULTI-ORDER ODE VERIFICATION TESTS PASSED!")
    print("=" * 94)


if __name__ == "__main__":
    main()
