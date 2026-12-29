@echo off
setlocal
set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

if exist "%APP_DIR%.venv\Scripts\pythonw.exe" (
    start "" "%APP_DIR%.venv\Scripts\pythonw.exe" "%APP_DIR%main.py"
) else if exist "%APP_DIR%.venv\Scripts\python.exe" (
    start "" "%APP_DIR%.venv\Scripts\python.exe" "%APP_DIR%main.py"
) else (
    echo [HandGes] Virtual environment not found at "%APP_DIR%.venv".
    echo Run: uv venv --python 3.11 .venv ^&^& uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)
endlocal
