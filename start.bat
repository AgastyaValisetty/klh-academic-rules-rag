@echo off
title KLH Academic Rules Assistant Launcher
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
if errorlevel 1 (
    echo.
    echo Startup encountered an error. Press any key to close...
    pause >nul
)
