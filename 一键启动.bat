@echo off
cd /d "%~dp0"
chcp 65001 >nul
title J200 Exp2 SIL-Handover RealFlight - Start (.207 :8175)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime.ps1" -Action start -AircraftId 7
if errorlevel 1 pause
