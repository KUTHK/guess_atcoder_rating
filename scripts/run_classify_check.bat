@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -m src.classify_colors --config configs/color_classification.yaml --check-only --latest-prepared %*
exit /b %errorlevel%
