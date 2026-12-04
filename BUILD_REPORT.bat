@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" -Stage report %*
set "taskExit=%errorlevel%"
echo.
if not "%taskExit%"=="0" echo Report draft step stopped. Existing training results were retained.
pause
exit /b %taskExit%
