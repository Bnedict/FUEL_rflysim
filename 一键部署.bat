@echo off
cd /d "%~dp0"
chcp 65001 >nul
title J200 Exp2 SIL-Handover RealFlight - Deploy
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime.ps1" -Action deploy -AircraftId 7
if errorlevel 1 pause
