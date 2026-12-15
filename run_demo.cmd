@echo off
setlocal
cd /d "%~dp0"
set "PYEXE=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist ".venv\Scripts\python.exe" set "PYEXE=.venv\Scripts\python.exe"
"%PYEXE%" -m scripts.demo --port 0 --open
if errorlevel 1 (
    echo Demo failed. See demo\README.md for setup and checkpoint paths.
    pause
    exit /b 1
)
endlocal
