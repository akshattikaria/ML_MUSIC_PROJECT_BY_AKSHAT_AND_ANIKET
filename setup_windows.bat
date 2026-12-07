@echo off
setlocal
cd /d "%~dp0"
title MusicMap setup
echo.
echo === MusicMap setup (first time only, takes 3-10 minutes) ===
echo.

where py >nul 2>nul
if errorlevel 1 goto :nopython

set "PYVER="
py -3.12 -c "import sys" >nul 2>nul && set "PYVER=3.12"
if not defined PYVER py -3.13 -c "import sys" >nul 2>nul && set "PYVER=3.13"
if not defined PYVER goto :nopython
echo Using Python %PYVER%.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2] in [(3, 12), (3, 13)] else 1)" >nul 2>nul
    if errorlevel 1 (
        echo Removing an old environment built with an unsupported Python version...
        rmdir /s /q ".venv"
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment in .venv ...
    py -%PYVER% -m venv .venv
    if errorlevel 1 goto :fail
)

echo Installing packages ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo Checking the installation ...
".venv\Scripts\musicmap.exe" predict --track-id 704
if errorlevel 1 goto :fail

echo.
echo === Setup complete. Double-click run_app.bat to start MusicMap. ===
pause
exit /b 0

:nopython
echo Python 3.12 was not found.
echo Install it with this command in PowerShell:   py install 3.12
echo or download "Windows installer (64-bit)" for Python 3.12 from https://www.python.org/downloads/
echo Then run setup_windows.bat again.
pause
exit /b 1

:fail
echo.
echo Setup failed. Scroll up to the first red error message and send a screenshot of it.
pause
exit /b 1
