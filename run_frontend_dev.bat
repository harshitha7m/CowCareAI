@echo off
REM Hot-reload dashboard on http://localhost:5173 (needs run_backend.bat running)
cd /d "%~dp0frontend"
npm run dev
