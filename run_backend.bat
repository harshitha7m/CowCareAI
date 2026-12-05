@echo off
REM Starts the API + built dashboard on http://127.0.0.1:8000
cd /d "%~dp0"
.venv\Scripts\python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
