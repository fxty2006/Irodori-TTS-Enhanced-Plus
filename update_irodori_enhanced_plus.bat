@echo off
cd /d "%~dp0"

echo ===================================================
echo [Irodori-TTS] Updater (Enhanced Plus)
echo - Keep data intact: hf_cache\, models\, outputs\,
echo   data\, irodori_config.json, speaker_inversion_config.json
echo ===================================================
echo.
echo Please close any running WebUI windows (port 7860 / 7861)
echo before continuing.
pause

if not exist "%~dp0.git" (
    echo [ERROR] .git folder was not found in "%~dp0".
    echo Update aborted.
    pause
    exit /b 1
)

where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] git was not found on PATH.
    echo Please install Git and reopen this window.
    pause
    exit /b 1
)

where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] uv was not found on PATH.
    echo Please install uv and reopen this window.
    pause
    exit /b 1
)

echo.
echo [1/3] Checking tracked files for local edits...
git diff --quiet
if errorlevel 1 goto :dirty_repo
git diff --cached --quiet
if errorlevel 1 goto :dirty_repo

echo [2/3] Pulling latest commits (fast-forward only)...
git pull --ff-only
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] git pull --ff-only failed with exit code %EXIT_CODE%.
    echo Please check your network, branch, or local commits.
    pause
    exit /b %EXIT_CODE%
)

echo [3/3] Syncing Python environment with uv...
set "UV_PY_OPT="
if exist "%~dp0.venv\pyvenv.cfg" (
    findstr /r /c:"^version_info = 3\.10\." "%~dp0.venv\pyvenv.cfg" >nul 2>&1
    if not errorlevel 1 set "UV_PY_OPT=--python 3.10"
)

if defined UV_PY_OPT (
    echo [INFO] Detected Python 3.10 .venv. Keeping Python 3.10.
    uv sync --frozen --python 3.10 --extra cu128
) else (
    uv sync --frozen --extra cu128
)
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] uv sync failed with exit code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

echo.
echo ===================================================
echo [DONE] Update completed successfully.
git log -n 1 --oneline --decorate
echo You can now launch the WebUI with run_irodori_enhanced_plus_webui.bat.
echo ===================================================
pause
exit /b 0

:dirty_repo
echo [ERROR] Uncommitted changes were found in tracked files.
echo Update aborted to protect your local edits.
echo Please check with: git status
pause
exit /b 1
