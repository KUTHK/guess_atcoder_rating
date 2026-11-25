@echo off
setlocal
cd /d "%~dp0.."

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

rem Optional argument: run_all_25ep.bat "D:\path\to\data"
rem Otherwise uses data_dir in configs\halfday.yaml
set "CONTEST_FILE="
if exist "configs\contests_100.txt" set "CONTEST_FILE=--contest-file configs\contests_100.txt"

if "%~1"=="" (
  echo [1/2] Preparing/reusing manifest and user split...
  %PYTHON% -m src.prepare_100 --config configs/halfday.yaml %CONTEST_FILE%
) else (
  echo [1/2] Using source directory: %~1
  %PYTHON% -m src.prepare_100 --config configs/halfday.yaml %CONTEST_FILE% --data-dir "%~1"
)
if errorlevel 1 goto failed

if "%~1"=="" (
  echo [2/2] Training/evaluating with the selected common dataset...
  %PYTHON% -m src.halfday --config configs/halfday.yaml
) else (
  echo [2/2] Training/evaluating with source directory: %~1
  %PYTHON% -m src.halfday --config configs/halfday.yaml --data-dir "%~1"
)
if errorlevel 1 goto failed

echo.
echo DONE: See outputs\halfday_comparison*.csv
exit /b 0

:failed
echo.
echo FAILED. Existing manifests, splits and completed runs remain saved.
exit /b 1
