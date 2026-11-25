@echo off
setlocal
rem The project root is one directory above this BAT.
rem Do NOT pass "%~dp0.." as --source: its trailing backslash can make
rem Python receive a literal trailing double quote on Windows.
pushd "%~dp0.."
if errorlevel 1 (
    echo [ERROR] Cannot open the project directory.
    exit /b 1
)

if not exist "tools\plots\plot_cpp20000_8color_four_models.py" (
    echo [ERROR] tools\plots\plot_cpp20000_8color_four_models.py was not found.
    popd
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

"%PYTHON%" "tools\plots\plot_cpp20000_8color_four_models.py" --source "." %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] Plot generation failed. Read the message above.
) else (
    echo.
    echo Plot generation finished.
)
popd
endlocal & exit /b %RC%
