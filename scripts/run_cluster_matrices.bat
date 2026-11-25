@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

rem Default: latest outputs\clustering run with assignments.csv.
rem Optional first argument: existing outputs\clustering\<run-id> path.
if "%~1"=="" (
    %PYTHON% -m src.cluster_matrix
) else (
    %PYTHON% -m src.cluster_matrix --run-dir "%~1"
)
if errorlevel 1 goto fail

echo Done. Confusion heatmap images are inside the selected clustering run folders.
exit /b 0

:fail
echo Unable to plot matrices. Check that clustering outputs contain assignments.csv.
exit /b 1
