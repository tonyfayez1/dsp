@echo off
cd /d "%~dp0"
title Smart Room Sound Monitor

python --version >nul 2>&1
if %errorlevel%==0 (
    set PY_CMD=python
) else (
    py --version >nul 2>&1
    if %errorlevel%==0 (
        set PY_CMD=py
    ) else (
        echo [ERROR] Python is not installed on this PC.
        echo Please install Python 3.9+ from https://www.python.org/downloads/
        pause
        exit /b 1
    )
)

if exist requirements.txt (
    findstr /r /v "^# ^$" requirements.txt >nul 2>&1
    if %errorlevel%==0 (
        echo Installing required libraries...
        %PY_CMD% -m pip install -r requirements.txt
    )
)

echo Launching Smart Room Sound Monitor...
%PY_CMD% main_monitor.py
if %errorlevel% neq 0 pause