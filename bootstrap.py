"""Automated Bootstrap & Environment Provisioner for ACE-Step 1.5 Custom Pipeline.

Handles:
1. Strict Python 3.10.6 verification.
2. Isolated virtual environment creation/reuse at `./.venv`.
3. Dependency installation (PyTorch CUDA 12.1 + requirements.txt incl. scipy & vector-quantize-pytorch).
4. Reference repository sync (`https://github.com/ace-step/ACE-Step-1.5.git` -> `./references/ACE-Step-1.5`).
5. Optional analytical solver convergence check & smoke test before launching `./app.py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe" if os.name == "nt" else VENV_DIR / "bin" / "python"
REF_REPO_URL = "https://github.com/ace-step/ACE-Step-1.5.git"
REF_REPO_DIR = ROOT_DIR / "references" / "ACE-Step-1.5"
REQUIRED_PYTHON = (3, 10, 6)


def _run(cmd: list[str], cwd: Path = ROOT_DIR) -> None:
    print(f"[bootstrap] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def verify_python_version(python_exe: Path) -> str:
    out = subprocess.check_output([str(python_exe), "--version"], text=True).strip()
    parts = out.replace("Python", "").strip().split(".")
    ver = tuple(int(p) for p in parts[:3])
    if ver != REQUIRED_PYTHON:
        raise RuntimeError(f"Expected strictly Python 3.10.6, but found {out} at {python_exe}")
    print(f"[bootstrap] Verified {out} ({python_exe})", flush=True)
    return out


def ensure_venv() -> Path:
    if not VENV_PYTHON.exists():
        verify_python_version(Path(sys.executable))
        print(f"[bootstrap] Creating virtual environment at {VENV_DIR} ...", flush=True)
        _run([sys.executable, "-m", "venv", str(VENV_DIR)])
    verify_python_version(VENV_PYTHON)
    return VENV_PYTHON


def ensure_dependencies(venv_python: Path, force_reinstall: bool = False) -> None:
    if not force_reinstall:
        check = subprocess.run(
            [
                str(venv_python),
                "-c",
                "import torch, gradio, psutil, safetensors, accelerate, transformers, diffusers, "
                "einops, numpy, pandas, scipy, vector_quantize_pytorch, soundfile",
            ],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0:
            print("[bootstrap] Core ACE-Step 1.5 & evaluation dependencies already installed in ./.venv.", flush=True)
            return

    _run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    _run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "torch",
            "torchaudio",
            "torchvision",
            "--index-url",
            "https://download.pytorch.org/whl/cu121",
        ]
    )
    _run([str(venv_python), "-m", "pip", "install", "-r", str(ROOT_DIR / "requirements.txt")])


def ensure_reference_repo() -> None:
    if not REF_REPO_DIR.exists():
        REF_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--depth", "1", REF_REPO_URL, str(REF_REPO_DIR)])
    else:
        print(f"[bootstrap] ACE-Step 1.5 reference repo present at {REF_REPO_DIR}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap and launch ACE-Step 1.5 Custom Pipeline")
    parser.add_argument("--skip-launch", action="store_true", help="Provision environment without starting app.py")
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke_test.py before launching")
    parser.add_argument("--verify-solvers", action="store_true", help="Run Order 1/2/3 analytical convergence check")
    parser.add_argument("--reinstall", action="store_true", help="Force reinstall Python dependencies")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    if sys.platform == "win32":
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,garbage_collection_threshold:0.7"
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONFAULTHANDLER"] = "1"

    venv_python = ensure_venv()
    ensure_reference_repo()
    ensure_dependencies(venv_python, force_reinstall=args.reinstall)

    if args.verify_solvers:
        _run([str(venv_python), "-m", "src.benchmark", "--verify-solvers"])

    if args.smoke_test:
        _run([str(venv_python), str(ROOT_DIR / "smoke_test.py")])

    if not args.skip_launch:
        print("[bootstrap] Launching ACE-Step 1.5 Multi-Order ODE Gradio UI ...", flush=True)
        _run([str(venv_python), "-X", "faulthandler", str(ROOT_DIR / "app.py")])


if __name__ == "__main__":
    main()
