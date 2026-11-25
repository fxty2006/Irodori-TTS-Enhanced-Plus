@echo off
cd /d "%~dp0"

echo ===================================================
echo [Irodori-TTS] Launching Enhanced Plus WebUI (v0.5.0)...
echo - Model Cache: %~dp0hf_cache
echo - Output Dir : outputs
echo - WebUI URL  : http://127.0.0.1:7860/?__theme=dark
echo ===================================================

set HF_HOME=%~dp0hf_cache
set IRODORI_OUTPUT_DIR=outputs

.venv\Scripts\python.exe gradio_app_enhance.py --server-port 7860
pause
