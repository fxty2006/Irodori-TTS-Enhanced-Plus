@echo off
cd /d %~dp0
set IRODORI_CHECKPOINT=D:\ComfyUI\models\checkpoints\irodori_tts\irodori_tts_600m_v3_voicedesign.safetensors
start http://127.0.0.1:7860
.venv\Scripts\python.exe gradio_app_voicedesign.py
pause
