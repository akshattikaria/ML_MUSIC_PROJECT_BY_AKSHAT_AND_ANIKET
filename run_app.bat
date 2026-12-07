@echo off
cd /d "%~dp0"
title MusicMap app
if not exist ".venv\Scripts\musicmap.exe" (
    echo MusicMap is not installed yet. Double-click setup_windows.bat first.
    pause
    exit /b 1
)
echo Starting MusicMap. Your browser will open at http://localhost:8501
echo Keep this window open while you use the app. Close it or press Ctrl+C to stop.
echo.
".venv\Scripts\musicmap.exe" app
pause
