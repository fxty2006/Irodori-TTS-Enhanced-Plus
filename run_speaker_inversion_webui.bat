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

if not exist "%~dp0hf_cache" mkdir "%~dp0hf_cache"
if not exist "%~dp0.tmp\gradio" mkdir "%~dp0.tmp\gradio"

echo ========================================================
echo  Irodori-TTS Speaker Inversion Studio WebUI
echo  Port: 7861 / Cache: %HF_HOME%
echo  URL : http://127.0.0.1:7861
echo ========================================================

if exist "%~dp0.venv\Scripts\python.exe" goto :run_venv

where uv >nul 2>&1
if not errorlevel 1 goto :run_uv

echo [ERROR] Neither .venv\Scripts\python.exe nor uv was found.
echo Please check README_speaker_inversion.md for environment setup.
pause
exit /b 1

:run_venv
"%~dp0.venv\Scripts\python.exe" gradio_app_speaker_inversion.py --server-port 7861 %*
set "EXIT_CODE=%errorlevel%"
goto :done

:run_uv
uv run --no-sync python gradio_app_speaker_inversion.py --server-port 7861 %*
set "EXIT_CODE=%errorlevel%"
goto :done

:done
if not "%EXIT_CODE%"=="0" echo [ERROR] Speaker Inversion WebUI exited with error code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
