@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" "tools\plots\plot_train_color_counts.py" --source "." %*
if errorlevel 1 (
  echo [ERROR] Chart generation failed.
  exit /b 1
)
echo [OK] Charts saved to figures\plots_train_color_counts
endlocal
