@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.7
set TOKENIZERS_PARALLELISM=false
set PYTHONFAULTHANDLER=1
set HF_HUB_DISABLE_XET=1

set "RUNTIME_CACHE=%~dp0.runtime_cache"
if not exist "%RUNTIME_CACHE%\temp" mkdir "%RUNTIME_CACHE%\temp"
if not exist "%RUNTIME_CACHE%\cuda_cache" mkdir "%RUNTIME_CACHE%\cuda_cache"
set "TEMP=%RUNTIME_CACHE%\temp"
set "TMP=%RUNTIME_CACHE%\temp"
set "CUDA_CACHE_PATH=%RUNTIME_CACHE%\cuda_cache"

set "PY310=%~dp0.venv\Scripts\python.exe"
if not exist "%PY310%" (
    echo [ERROR] .venv not found at %PY310%. Run run.bat first to provision environment.
    pause
    exit /b 1
)

echo [run_web.bat] Starting ACE-Step 1.5 FastAPI + React Studio on http://127.0.0.1:8000 ...
"%PY310%" -X faulthandler -m uvicorn api.server:app --host 127.0.0.1 --port 8000
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] API server exited with code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

endlocal
