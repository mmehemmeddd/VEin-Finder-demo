@echo off
title Vein Finder Web App (Damar Askarlayici) - by Mahammad
cd /d "%~dp0"

echo ==========================================================
echo   Vein Finder Web App (Damar Askarlayici) acilir...
echo   Muellif: by Mahammad
echo ==========================================================
echo.

if exist "%LOCALAPPDATA%\Programs\Python\Python315\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python315\python.exe" web_app.py
) else (
    python web_app.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Xeta bas verdi.
    pause
)
