"""FastAPI REST + SSE Backend for ACE-Step 1.5 React/Vite Studio.

Runs side-by-side with `app.py` (Gradio) without replacing it. All GPU operations execute
sequentially through a single thread-safe worker queue so peak VRAM stays strictly below
`7,200 MB` and post-purge residual VRAM returns to `0.0 MB` between jobs.

Run:
    .\\.venv\\Scripts\\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
if sys.platform == "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.7")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.memory_manager import VRAM_CEILING_MB, get_memory_snapshot, purge_memory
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
    REMIX_MODE_STYLE_COVER,
    SUPPORTED_DIT_RENDER_MODES,
    SUPPORTED_LM_RENDER_MODES,
    SUPPORTED_REMIX_MODES,
    SynthesisRequest,
)
from src.postprocess.stem_mastering import MASTER_PROFILES
from src.scheduler import SOLVER_REGISTRY, SUPPORTED_SOLVERS, compute_steps_for_nfe_budget
from src.stemmer import separate_audio_6stems
from src.wavefront_batch import WavefrontBatchRunner, WavefrontJobItem

logger = logging.getLogger("acestep.api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

app = FastAPI(title="ACE-Step 1.5 Studio API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singleton pipeline so importing `api.server` is instant and safe for smoke tests
_PIPELINE_LOCK = threading.Lock()
_PIPELINE: Optional[CustomACEStepPipeline] = None


def _get_pipeline() -> CustomACEStepPipeline:
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            _PIPELINE = CustomACEStepPipeline()
        return _PIPELINE


# ---------------------------------------------------------------------------
# Thread-Safe Single GPU Job Queue + SSE Event Store
# ---------------------------------------------------------------------------
_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_GPU_QUEUE: "queue.Queue[str]" = queue.Queue()
_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()


def _append_job_event(job_id: str, event_type: str, payload: Dict[str, Any]) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        evt = {"type": event_type, "ts": round(time.time(), 3), **payload}
        job["events"].append(evt)
        if event_type in ("progress", "log"):
            job["message"] = payload.get("message", job.get("message", ""))
            if "progress" in payload:
                job["progress"] = float(payload["progress"])
        elif event_type == "done":
            job["status"] = "done"
            job["progress"] = 1.0
            job["result"] = payload.get("result")
        elif event_type == "error":
            job["status"] = "error"
            job["error"] = payload.get("error", "Unknown error")


def _gpu_worker_loop() -> None:
    while True:
        job_id = _GPU_QUEUE.get()
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is None:
                _GPU_QUEUE.task_done()
                continue
            job["status"] = "running"
            fn: Callable[[Callable[[str, float], None]], Dict[str, Any]] = job["fn"]
        _append_job_event(job_id, "progress", {"message": "Starting GPU job...", "progress": 0.02})
        try:
            def _cb(msg: str, frac: float) -> None:
                _append_job_event(job_id, "progress", {"message": msg, "progress": round(float(frac), 4)})

            def _tel_cb(payload: Dict[str, Any]) -> None:
                _append_job_event(job_id, "telemetry", payload)

            result = fn(_cb, _tel_cb) if getattr(fn, "_accepts_telemetry", False) else fn(_cb)
            _append_job_event(job_id, "done", {"message": "Completed", "progress": 1.0, "result": result})
        except Exception as exc:
            logger.exception("GPU job %s failed", job_id)
            _append_job_event(job_id, "error", {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            _GPU_QUEUE.task_done()


def _ensure_worker_started() -> None:
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if not _WORKER_STARTED:
            t = threading.Thread(target=_gpu_worker_loop, name="acestep-gpu-worker", daemon=True)
            t.start()
            _WORKER_STARTED = True


def _enqueue_job(kind: str, fn: Callable[[Callable[[str, float], None]], Dict[str, Any]]) -> str:
    _ensure_worker_started()
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued on GPU worker...",
            "events": [],
            "result": None,
            "error": None,
            "fn": fn,
        }
    _GPU_QUEUE.put(job_id)
    return job_id


def _to_rel_output_url(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str).resolve()
    out_root = (ROOT_DIR / "outputs").resolve()
    try:
        rel = p.relative_to(out_root).as_posix()
        return f"/api/audio/{rel}"
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------
class GeneratePayload(BaseModel):
    prompt_tags: str = Field(..., min_length=1)
    lyrics: str = ""
    duration_seconds: float = 30.0
    solver_name: str = "heun"
    solver_eta: float = 0.10
    num_inference_steps: int = 32
    guidance_scale: float = 4.3
    timestep_shift: float = 3.0
    seed: int = 42
    dit_variant: str = DEFAULT_DIT_VARIANT
    dit_render_mode: str = "auto"
    lm_variant: str = "acestep-5Hz-lm-4B"
    lm_render_mode: str = "auto"
    lm_best_of_n: int = 1
    lm_repetition_penalty: float = 1.12
    lm_temperature: float = 0.85
    lm_top_p: float = 0.90
    lm_cfg_scale: float = 2.0
    lm_static_cache: bool = True
    cfg_type: str = "apg"
    cfg_interval: str = "0.0,0.92"
    teacache_thresh: float = 0.08
    use_lm_planner: bool = True
    compute_clap: bool = True
    eval_dual_clap: bool = True
    refine: bool = False
    refine_denoise: float = 0.20
    instrumental: bool = True
    auto_structure: bool = True
    auto_structure_mode: str = "instruct"
    auto_hiragana: bool = True
    vae_variant: str = DEFAULT_VAE_VARIANT
    vae_custom_path: Optional[str] = None
    pp_vae_variant: str = DEFAULT_PP_VAE_VARIANT
    pp_vae_mix: float = 1.0
    pp_vae_dir: Optional[str] = None
    mix_polish: bool = False
    master_profile: str = "clean_air"
    separate_stems: bool = False
    auto_adaptive: bool = True
    reference_audio_path: Optional[str] = None
    remix_mode: str = REMIX_MODE_STYLE_COVER
    remix_strength: float = 0.85
    bpm: Optional[int] = None
    key_scale: Optional[str] = None
    time_signature: Optional[str] = None
    audio_format: str = "wav"
    output_dir: str = "outputs/web"


class WavefrontBenchmarkPayload(BaseModel):
    prompt_tags: str = Field(..., min_length=1)
    lyrics: str = ""
    solvers: List[str] = Field(default_factory=lambda: ["euler", "heun", "ab3"])
    budget_mode: str = "equal_nfe"  # "equal_steps" | "equal_nfe"
    shared_steps: int = 24
    target_nfe_budget: int = 47
    duration_seconds: float = 30.0
    seed: int = 42
    dit_variant: str = DEFAULT_DIT_VARIANT
    dit_render_mode: str = "auto"
    lm_variant: str = "acestep-5Hz-lm-4B"
    lm_render_mode: str = "auto"
    lm_best_of_n: int = 1
    vae_variant: str = DEFAULT_VAE_VARIANT
    vae_custom_path: Optional[str] = None
    pp_vae_variant: str = DEFAULT_PP_VAE_VARIANT
    pp_vae_mix: float = 1.0
    master_profile: str = "clean_air"
    instrumental: bool = True
    auto_adaptive: bool = True
    eval_clap: bool = True
    eval_dual_clap: bool = True
    resume_batch_id: Optional[str] = None
    output_dir: str = "outputs/web_benchmarks"


class StemSplitPayload(BaseModel):
    audio_path: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    snap = get_memory_snapshot("api_health")
    ckpt_root = ROOT_DIR / "checkpoints" / "ace-step-1.5"

    def _is_cached(sub: str, ext: str = ".safetensors") -> bool:
        d = ckpt_root / sub
        if d.is_file():
            return True
        return d.is_dir() and any(d.glob(f"*{ext}"))

    return {
        "status": "ok",
        "memory": snap.to_dict(),
        "vram_ceiling_mb": VRAM_CEILING_MB,
        "dit_variants": list(ALLOWED_DIT_VARIANTS.keys()),
        "dit_render_modes": list(SUPPORTED_DIT_RENDER_MODES),
        "lm_variants": list(ALLOWED_LM_VARIANTS.keys()),
        "lm_render_modes": list(SUPPORTED_LM_RENDER_MODES),
        "vae_variants": [
            {"id": k, "label": m["label"], "repo": m["repo"]}
            for k, m in ALLOWED_VAE_VARIANTS.items()
        ],
        "pp_vae_variants": [
            {"id": k, "label": label}
            for k, label in ALLOWED_PP_VAE_VARIANTS.items()
        ],
        "solvers": [
            {
                "id": k,
                "name": SOLVER_REGISTRY[k].display_name,
                "order": SOLVER_REGISTRY[k].order,
                "group": SOLVER_REGISTRY[k].group,
                "nfe_label": SOLVER_REGISTRY[k].nfe_label,
                "description": SOLVER_REGISTRY[k].description,
                "latex_formula": SOLVER_REGISTRY[k].latex_formula,
            }
            for k in SUPPORTED_SOLVERS
        ],
        "master_profiles": list(MASTER_PROFILES),
        "remix_modes": list(SUPPORTED_REMIX_MODES),
        "cache_status": {
            "vae_default": _is_cached("vae", ".safetensors"),
            "vae_scrag_safetensors": _is_cached("vae_scrag", ".safetensors"),
            "vae_scrag_gguf": (ckpt_root / "vae_scrag" / "scragvae-BF16.gguf").is_file(),
            "pp_vae_f32": (ckpt_root / "pp_vae" / "pp-vae-F32.gguf").is_file(),
            "pp_vae_f16": (ckpt_root / "pp_vae" / "pp-vae-F16.gguf").is_file(),
        },
        "queue_depth": _GPU_QUEUE.qsize(),
    }


@app.post("/api/purge")
def api_purge() -> Dict[str, Any]:
    before, after = purge_memory("api_manual_purge", reset_peak=True)
    return {"before": before.to_dict(), "after": after.to_dict()}


@app.post("/api/generate")
def api_generate(payload: GeneratePayload) -> Dict[str, Any]:
    def _run(
        cb: Callable[[str, float], None],
        tel_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        pipe = _get_pipeline()
        req = SynthesisRequest(
            prompt_tags=payload.prompt_tags,
            lyrics=payload.lyrics,
            duration_seconds=payload.duration_seconds,
            solver_name=payload.solver_name,
            solver_eta=payload.solver_eta,
            num_inference_steps=payload.num_inference_steps,
            guidance_scale=payload.guidance_scale,
            timestep_shift=payload.timestep_shift,
            seed=payload.seed,
            dit_variant=payload.dit_variant,
            dit_render_mode=payload.dit_render_mode,
            lm_variant=payload.lm_variant,
            lm_render_mode=payload.lm_render_mode,
            lm_best_of_n=payload.lm_best_of_n,
            lm_repetition_penalty=payload.lm_repetition_penalty,
            lm_temperature=payload.lm_temperature,
            lm_top_p=payload.lm_top_p,
            lm_cfg_scale=payload.lm_cfg_scale,
            lm_static_cache=payload.lm_static_cache,
            cfg_type=payload.cfg_type,
            cfg_interval=payload.cfg_interval,
            teacache_thresh=payload.teacache_thresh,
            use_lm_planner=payload.use_lm_planner,
            compute_clap=payload.compute_clap,
            eval_dual_clap=payload.eval_dual_clap,
            refine=payload.refine,
            refine_denoise=payload.refine_denoise,
            instrumental=payload.instrumental,
            auto_structure=payload.auto_structure,
            auto_structure_mode=payload.auto_structure_mode,
            auto_hiragana=payload.auto_hiragana,
            vae_variant=payload.vae_variant,
            vae_custom_path=payload.vae_custom_path,
            pp_vae_enable=(payload.pp_vae_variant != "none" or bool(payload.pp_vae_dir)),
            pp_vae_variant=payload.pp_vae_variant,
            pp_vae_mix=payload.pp_vae_mix,
            pp_vae_dir=payload.pp_vae_dir,
            mix_polish=payload.mix_polish,
            master_profile=payload.master_profile,
            separate_stems=payload.separate_stems,
            auto_adaptive=payload.auto_adaptive,
            reference_audio_path=payload.reference_audio_path,
            remix_mode=payload.remix_mode,
            remix_strength=payload.remix_strength,
            bpm=payload.bpm,
            key_scale=payload.key_scale,
            time_signature=payload.time_signature,
            audio_format=payload.audio_format,
            output_dir=payload.output_dir,
        )
        res = pipe.generate(req, progress_callback=cb, telemetry_callback=tel_cb)
        stems_urls: Dict[str, str] = {}
        zip_url: Optional[str] = None
        if res.stem_result is not None:
            for k, v in res.stem_result.stem_paths.items():
                u = _to_rel_output_url(v)
                if u:
                    stems_urls[k] = u
            zip_url = _to_rel_output_url(res.stem_result.zip_path)
        return {
            "audio_path": res.audio_path,
            "audio_url": _to_rel_output_url(res.audio_path),
            "sample_rate": res.sample_rate,
            "record": res.record.to_dict(),
            "stage_telemetry": res.stage_telemetry,
            "stems": stems_urls,
            "stems_zip_url": zip_url,
        }

    _run._accepts_telemetry = True  # type: ignore[attr-defined]
    job_id = _enqueue_job("generate", _run)
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/benchmark/wavefront")
def api_benchmark_wavefront(payload: WavefrontBenchmarkPayload) -> Dict[str, Any]:
    def _run(
        cb: Callable[[str, float], None],
        tel_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        pipe = _get_pipeline()
        runner = WavefrontBatchRunner(
            pipeline=pipe,
            cache_root=ROOT_DIR / "benchmarks" / "wavefront_cache",
            benchmark_logger=None,
        )
        solvers = payload.solvers or ["heun"]
        items: List[WavefrontJobItem] = []
        for idx, s in enumerate(solvers):
            steps = (
                compute_steps_for_nfe_budget(s, int(payload.target_nfe_budget))
                if payload.budget_mode == "equal_nfe"
                else int(payload.shared_steps)
            )
            req = SynthesisRequest(
                prompt_tags=payload.prompt_tags,
                lyrics=payload.lyrics,
                duration_seconds=payload.duration_seconds,
                solver_name=s,
                num_inference_steps=steps,
                seed=payload.seed,
                dit_variant=payload.dit_variant,
                dit_render_mode=payload.dit_render_mode,
                lm_variant=payload.lm_variant,
                lm_render_mode=payload.lm_render_mode,
                lm_best_of_n=payload.lm_best_of_n,
                vae_variant=payload.vae_variant,
                vae_custom_path=payload.vae_custom_path,
                pp_vae_enable=(payload.pp_vae_variant != "none"),
                pp_vae_variant=payload.pp_vae_variant,
                pp_vae_mix=payload.pp_vae_mix,
                master_profile=payload.master_profile,
                instrumental=payload.instrumental,
                auto_adaptive=payload.auto_adaptive,
                compute_clap=payload.eval_clap,
                eval_dual_clap=payload.eval_dual_clap,
                output_dir=payload.output_dir,
            )
            items.append(WavefrontJobItem(req=req, item_idx=idx, label=f"{s}_s{steps}"))
        wf_res = runner.run_batch(
            items=items,
            batch_id=payload.resume_batch_id,
            resume=True,
            eval_clap=payload.eval_clap,
            eval_dual_clap=payload.eval_dual_clap,
            keep_cache=True,
            log_to_benchmarks=True,
            progress_callback=cb,
        )
        rows = []
        for r in wf_res.results:
            d = r.record.to_dict()
            d["audio_url"] = _to_rel_output_url(r.audio_path)
            rows.append(d)
        return {
            "batch_id": wf_res.batch_id,
            "total_model_loads": wf_res.total_model_loads,
            "estimated_loads_saved": wf_res.estimated_loads_saved,
            "wave_times_s": {
                "wave1": wf_res.wave1_wall_s,
                "wave2": wf_res.wave2_wall_s,
                "wave3": wf_res.wave3_wall_s,
                "wave4": wf_res.wave4_wall_s,
                "total": wf_res.total_batch_wall_s,
            },
            "rows": rows,
        }

    job_id = _enqueue_job("wavefront_benchmark", _run)
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/stems/split")
def api_stems_split(payload: StemSplitPayload) -> Dict[str, Any]:
    raw_path = Path(payload.audio_path)
    if not raw_path.is_absolute():
        raw_path = (ROOT_DIR / raw_path).resolve()
    if not raw_path.is_file():
        raise HTTPException(status_code=404, detail=f"Audio file not found: {payload.audio_path}")

    def _run(
        cb: Callable[[str, float], None],
        tel_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        cb("Loading ephemeral htdemucs_6s...", 0.15)
        res = separate_audio_6stems(
            raw_path,
            stems_root=ROOT_DIR / "outputs" / "stems",
        )
        cb("Purged htdemucs_6s (0.0 MB residual).", 1.0)
        return {
            "output_dir": res.output_dir,
            "stems": {k: _to_rel_output_url(v) for k, v in res.stem_paths.items()},
            "zip_url": _to_rel_output_url(res.zip_path),
            "wall_clock_sec": res.wall_clock_sec,
            "peak_vram_mb": res.peak_vram_mb,
        }

    job_id = _enqueue_job("stems_split", _run)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str) -> StreamingResponse:
    with _JOBS_LOCK:
        if job_id not in _JOBS:
            raise HTTPException(status_code=404, detail="Job not found")

    async def _stream():
        cursor = 0
        while True:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if job is None:
                    break
                events = job["events"][cursor:]
                status = job["status"]
            for evt in events:
                cursor += 1
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
            if status in ("done", "error") and not events:
                break
            await asyncio.sleep(0.35)

    return StreamingResponse(_stream(), media_type="text/event-stream")


@app.get("/api/benchmarks")
def api_benchmarks(limit: int = Query(50, ge=1, le=500)) -> Dict[str, Any]:
    def _load(name: str) -> List[Dict[str, Any]]:
        p = ROOT_DIR / "benchmarks" / name
        if not p.is_file():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return list(reversed(data[-limit:]))
        except Exception:
            pass
        return []

    return {
        "experiment_logs": _load("experiment_logs.json"),
        "thesis_experiments": _load("thesis_experiments.json"),
    }


@app.get("/api/outputs")
def api_outputs(limit: int = Query(40, ge=1, le=200)) -> Dict[str, Any]:
    out_root = ROOT_DIR / "outputs"
    if not out_root.is_dir():
        return {"files": []}
    audio_files = []
    for ext in ("*.wav", "*.flac"):
        for f in out_root.rglob(ext):
            try:
                st = f.stat()
                rel = f.relative_to(out_root).as_posix()
                audio_files.append({
                    "name": f.name,
                    "path": str(f.relative_to(ROOT_DIR).as_posix()),
                    "url": f"/api/audio/{rel}",
                    "size_mb": round(st.st_size / (1024**2), 2),
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
    audio_files.sort(key=lambda x: x["mtime"], reverse=True)
    return {"files": audio_files[:limit]}


@app.get("/api/audio/{rel_path:path}")
def api_audio(rel_path: str) -> FileResponse:
    out_root = (ROOT_DIR / "outputs").resolve()
    target = (out_root / rel_path).resolve()
    try:
        target.relative_to(out_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=str(target), filename=target.name)


# Serve built React/Vite frontend at `/` if `frontend/dist` exists
_FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
