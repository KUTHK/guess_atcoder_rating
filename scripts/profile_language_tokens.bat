@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -m src.language_size_study --config configs/language_size_study.yaml --profile-only %*
exit /b %errorlevel%
