@echo off
setlocal
title QMT Windows NTP Sync Setup (Tencent Cloud + Aliyun)

set "SRC_PS=%~dp0setup_win_ntp_sync.ps1"
if not exist "%SRC_PS%" (
    echo [ERROR] Missing script: %SRC_PS%
    pause
    exit /b 1
)

:: Stage local copy in TEMP so UAC elevation works even if double-clicked from \\tsclient\ UNC share
set "STAGE_PS=%TEMP%\qmt_setup_win_ntp_sync.ps1"
copy /Y "%SRC_PS%" "%STAGE_PS%" >nul

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Requesting Administrator privileges for W32Time & Scheduled Task setup...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','%STAGE_PS%'"
    exit /b 0
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%STAGE_PS%"
set "RC=%errorlevel%"
echo.
if %RC% equ 0 (
    echo [OK] Finished with exit code 0. Please verify stripchart offset above is under 0.5s.
) else (
    echo [WARN] Finished with exit code %RC%. Please inspect errors above.
)
echo.
pause
exit /b %RC%
