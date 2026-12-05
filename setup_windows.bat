@echo off
REM One-time setup: Python 3.10 venv + frontend packages.
cd /d "%~dp0"
if not exist .venv (
  py -3.10 -m venv .venv || (echo Python 3.10 not found. Install from python.org & exit /b 1)
)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
where ffmpeg >nul 2>nul || echo WARNING: FFmpeg not on PATH. Install with: winget install Gyan.FFmpeg
cd frontend && npm install && npm run build
echo Setup complete. Start with run_backend.bat
