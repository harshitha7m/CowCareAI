@echo off
REM Rebuild manifests, caches and all models (CPU). Steps skip work whose cache is up to date.
cd /d "%~dp0"
set PY=.venv\Scripts\python
%PY% -m backend.preprocessing.build_audio_manifests || exit /b 1
%PY% -m backend.preprocessing.build_cbvd_manifest || exit /b 1
%PY% -m backend.training.extract_audio_features || exit /b 1
%PY% -m backend.training.train_audio call_type || exit /b 1
%PY% -m backend.training.train_audio stress || exit /b 1
%PY% -m backend.training.extract_behavior_features || exit /b 1
%PY% -m backend.training.train_behavior || exit /b 1
%PY% -m backend.training.eval_detector || exit /b 1
echo All models trained. Reports in outputs\reports
