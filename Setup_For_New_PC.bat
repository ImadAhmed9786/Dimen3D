@echo off
title DIMEN3D - First-Time Setup
echo ============================================
echo   DIMEN3D First-Time Setup (Windows)
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.12 is not installed or not in PATH.
    echo Download Python 3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

cd /d "%~dp0backend"
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
) else (
    echo [1/3] Virtual environment already exists.
)

echo [2/3] Installing DIMEN3D backend dependencies (OpenCASCADE, OpenCV, RapidOCR)...
.venv\Scripts\python.exe -m pip install -r requirements.txt

echo [3/3] Creating Desktop and Start Menu shortcuts...
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_desktop_shortcut.ps1" -AlsoDesktopAndStartMenu

echo.
echo Setup complete! Double-click "DIMEN3D" on your Desktop to launch.
pause
