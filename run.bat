@echo off
title Vein Finder (Damar Askarlayici) - 15-20 cm Prototype
cd /d "%~dp0"

echo ==========================================================
echo   Vein Finder (Damar Askarlayici) ishe salinir...
echo ==========================================================
echo.

if exist "%LOCALAPPDATA%\Programs\Python\Python315\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python315\python.exe" main.py
) else (
    python main.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Xeta bas verdi. Zehmet olmasa telebleri yoxlayin.
    pause
)
