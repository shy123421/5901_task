@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run SETUP.bat first to create the isolated project environment.
    pause
    exit /b 1
)
echo First run downloads DIV2K HR images and the two test sets. Several GB of disk and network data are needed.
echo Use scripts\run.ps1 -Stage all without -Download when data are already available.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run.ps1" -Stage all -Download -Robustness %*
set "taskExit=%errorlevel%"
echo.
if "%taskExit%"=="130" echo Checkpoint saved. Run the same command to continue.
pause
exit /b %taskExit%
