@echo off
chcp 932 > nul
cd /d "D:\Irodori-TTS"
set GEMINI_API_KEY=
set GEMINI_MODEL=gemini-3.5-flash
set IRODORI_OUTPUT_DIR=gradio_outputs
.venv\Scripts\python.exe gradio_app_enhance.py
pause

