@echo off
cd /d "%~dp0"

set "HF_HOME=%~dp0hf_cache"
set "HF_DATASETS_CACHE=%~dp0hf_cache\datasets"
set "TORCH_HOME=%~dp0hf_cache\torch"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "GRADIO_TEMP_DIR=%~dp0.tmp\gradio"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "PYTHONUNBUFFERED=1"
set "IRODORI_OUTPUT_DIR=outputs"

if not exist "%~dp0hf_cache\datasets" mkdir "%~dp0hf_cache\datasets"
if not exist "%~dp0hf_cache\torch" mkdir "%~dp0hf_cache\torch"
if not exist "%~dp0.tmp\gradio" mkdir "%~dp0.tmp\gradio"

echo ===================================================
echo [Irodori-TTS] Launching Enhanced Plus WebUI (v0.5.1)...
echo - Model Cache: %HF_HOME%
echo - Temp Dir   : %TEMP%
echo - Output Dir : %IRODORI_OUTPUT_DIR%
echo - WebUI URL  : http://127.0.0.1:7860/?__theme=dark
echo ===================================================

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe was not found.
    echo Please run: uv sync --frozen --extra cu128
    pause
    exit /b 1
)

"%~dp0.venv\Scripts\python.exe" gradio_app_enhance.py --server-port 7860 %*
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" echo [ERROR] Enhanced Plus WebUI exited with error code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
