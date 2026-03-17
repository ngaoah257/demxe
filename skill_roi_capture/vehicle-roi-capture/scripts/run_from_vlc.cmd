@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE=%SCRIPT_DIR%..\..\.venv\Scripts\python.exe"
set "APP_SCRIPT=%SCRIPT_DIR%traffic_counter.py"

if not exist "%PYTHON_EXE%" (
    echo Khong tim thay Python environment tai "%PYTHON_EXE%"
    exit /b 1
)

"%PYTHON_EXE%" "%APP_SCRIPT%" %*