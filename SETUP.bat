@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
set "taskExit=%errorlevel%"
echo.
pause
exit /b %taskExit%
