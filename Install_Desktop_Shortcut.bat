@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_desktop_shortcut.ps1" -AlsoDesktopAndStartMenu
echo.
echo DIMEN3D Desktop and Start Menu shortcuts created! You can now launch DIMEN3D from your Desktop.
pause
