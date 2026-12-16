@echo off
cd /d "%~dp0"
python -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>nul
if errorlevel 1 (
    echo Python 3.12 or newer is needed. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH", then run setup.bat again.
    pause
    exit /b 1
)
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. Check your internet connection and the message above.
    pause
    exit /b 1
)
call run.bat
