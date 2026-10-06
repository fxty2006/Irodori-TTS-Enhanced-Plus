@echo off
cd /d "%~dp0"

echo ===================================================
echo [Irodori-TTS] Launching Official v4 WebUI...
echo - Model Cache: %~dp0hf_cache
echo - WebUI URL  : http://127.0.0.1:7860
echo ===================================================

set HF_HOME=%~dp0hf_cache

.venv\Scripts\python.exe gradio_app.py --server-port 7860
pause
