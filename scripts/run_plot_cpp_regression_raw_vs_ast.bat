@echo off
setlocal EnableExtensions
cd /d "%~dp0.."

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

if exist "outputs\raw_cpp_sizes_regression" (
    "%PYTHON%" "tools\plots\plot_cpp_regression_raw_vs_ast.py" --source "." %*
) else (
    if exist "analysis_results.zip" (
        "%PYTHON%" "tools\plots\plot_cpp_regression_raw_vs_ast.py" --source "analysis_results.zip" %*
    ) else (
        echo ERROR: Neither outputs\raw_cpp_sizes_regression nor analysis_results.zip was found.
        echo Run: python plot_cpp_regression_raw_vs_ast.py --source "C:\path\analysis_results.zip"
        exit /b 1
    )
)
if errorlevel 1 (
    echo [ERROR] Regression graph generation failed.
    exit /b 1
)
echo [OK] Plots generated under figures\plots_cpp_regression_raw_ast_separate\raw and \ast
endlocal
