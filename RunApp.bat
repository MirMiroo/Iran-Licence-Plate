@echo off
REM Iranian Plate Detection System

set "APP_DIR=%~dp0"
set "PYTHON=%APP_DIR%venv\Scripts\python.exe"
set "MAIN=%APP_DIR%main.py"

if not exist "%PYTHON%" (
    echo ERROR: venv\Scripts\python.exe not found.
    echo run setup.bat first.
    pause
    exit /b 1
)

if not exist "%MAIN%" (
    echo ERROR: main.py not found.
    pause
    exit /b 1
)

cd /d "%APP_DIR%"
"%PYTHON%" "%MAIN%"
echo.
echo Program closed. Press any key to exit.
pause >nul
