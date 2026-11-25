@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
rem Optional data root argument (same as run_all_25ep.bat)
if "%~1"=="" (
  %PYTHON% -m src.halfday --config configs/halfday.yaml --dry-run
) else (
  %PYTHON% -m src.halfday --config configs/halfday.yaml --dry-run --data-dir "%~1"
)
exit /b %errorlevel%
