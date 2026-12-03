@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" -Stage smoke %*
set "taskExit=%errorlevel%"
echo.
pause
exit /b %taskExit%
