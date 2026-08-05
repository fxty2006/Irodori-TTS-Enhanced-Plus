@echo off
cd /d %~dp0
set IRODORI_CHECKPOINT=D:\ComfyUI\models\checkpoints\irodori_tts\irodori_tts_500m_v3.safetensors
start http://127.0.0.1:7860
.venv\Scripts\python.exe gradio_app.py
pause
