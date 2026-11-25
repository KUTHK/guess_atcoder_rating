@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
set "REFERENCE=outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037"
if not exist "%REFERENCE%\run_info.json" (
  echo ERROR: C++ 20000 study reference not found: %REFERENCE%\run_info.json
  echo Please check your study_cpp_n20000_L256__codebert_raw run directory.
  exit /b 2
)
"%PYTHON%" -m src.classify_colors --config configs\color_classification.yaml --run-dir "%REFERENCE%" --check-only
exit /b %errorlevel%
