@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Run install.bat first.
    pause
    exit /b 1
)
venv\Scripts\python.exe -c "import PySide6.QtWidgets, psutil" 2>nul
if errorlevel 1 (
    venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
venv\Scripts\python.exe desktop.py
if errorlevel 1 pause
