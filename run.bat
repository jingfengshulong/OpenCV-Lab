@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || (
    echo Cannot open the project folder. Extract the ZIP to a local writable folder.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto fail
)
if not exist ".venv\lab-ready-v1" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
    type nul >".venv\lab-ready-v1"
)
echo OpenCV Lab  http://127.0.0.1:8765/  (Ctrl+C to stop)
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Startup failed. Check Python, dependencies and port 8765.
pause
exit /b 1
