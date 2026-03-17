@echo off
setlocal

set "ROOT_DIR=%~dp0"
set "APP_SCRIPT=%ROOT_DIR%skill_roi_capture\vehicle-roi-capture\scripts\traffic_counter.py"
set "PYTHON_EXE=%ROOT_DIR%.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=%ROOT_DIR%skill_roi_capture\.venv\Scripts\python.exe"
)

if not exist "%PYTHON_EXE%" (
    echo Khong tim thay Python environment trong .venv hoac skill_roi_capture\.venv
    exit /b 1
)

if not exist "%APP_SCRIPT%" (
    echo Khong tim thay script tai "%APP_SCRIPT%"
    exit /b 1
)

"%PYTHON_EXE%" "%APP_SCRIPT%" %*