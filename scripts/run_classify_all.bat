@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -m src.classify_colors --config configs/color_classification.yaml --models all --latest-prepared %*
exit /b %errorlevel%
