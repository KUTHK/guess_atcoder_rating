@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -m src.short512_study --config configs/short512_study.yaml --prepare-only %*
exit /b %errorlevel%
