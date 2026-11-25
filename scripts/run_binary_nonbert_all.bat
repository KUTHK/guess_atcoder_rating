@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -m src.binary_nonbert --methods logistic random_forest mlp kmeans %*
exit /b %errorlevel%
