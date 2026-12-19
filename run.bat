@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM ACE-Step Custom Pipeline — One-Click Windows Launcher
REM Target: AMD Ryzen 7 7435HS (8C/16T) | RTX 4060 Mobile 8GB (sm_89) | 32GB RAM
REM ===========================================================================

cd /d "%~dp0"

set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
REM Windows WDDM does NOT support expandable_segments; cap split size to keep WDDM commit charge low
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.7
set TOKENIZERS_PARALLELISM=false
set PYTHONFAULTHANDLER=1
set HF_HUB_DISABLE_XET=1

REM Redirect Temp, Gradio Temp, and NVIDIA CUDA JIT caches off Disk C: onto the workspace drive (D:)
set "RUNTIME_CACHE=%~dp0.runtime_cache"
if not exist "%RUNTIME_CACHE%\temp" mkdir "%RUNTIME_CACHE%\temp"
if not exist "%RUNTIME_CACHE%\gradio" mkdir "%RUNTIME_CACHE%\gradio"
if not exist "%RUNTIME_CACHE%\cuda_cache" mkdir "%RUNTIME_CACHE%\cuda_cache"
if not exist "%~dp0logs" mkdir "%~dp0logs"
set "TEMP=%RUNTIME_CACHE%\temp"
set "TMP=%RUNTIME_CACHE%\temp"
set "GRADIO_TEMP_DIR=%RUNTIME_CACHE%\gradio"
set "CUDA_CACHE_PATH=%RUNTIME_CACHE%\cuda_cache"

set "PY310="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY310=%~dp0.venv\Scripts\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" (
    set "PY310=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
) else (
    for /f "delims=" %%i in ('where python 2^>nul') do (
        if not defined PY310 set "PY310=%%i"
    )
)

if not defined PY310 (
    echo [ERROR] Python 3.10.6 not found. Please install Python 3.10.6 and retry.
    pause
    exit /b 1
)

echo [run.bat] Using Python: %PY310%
echo [run.bat] Temp/Gradio/CUDA cache redirected to: %RUNTIME_CACHE%
"%PY310%" -X faulthandler bootstrap.py %*
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Bootstrap or Web UI exited unexpectedly with code %EXIT_CODE%.
    echo [HINT] Check logs\webui_fault.log. If Disk C: spiked red, move Windows Pagefile from C: to D:.
    pause
    exit /b %EXIT_CODE%
)

endlocal
