@echo off
setlocal
echo ============================================================
echo   mrGenSfM — Native Windows GPU Setup (Zero WSL / nvcc)
echo ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" %*
if errorlevel 1 (
    echo.
    echo [ERROR] Setup failed. See log output above.
    pause
    exit /b 1
)
pause
