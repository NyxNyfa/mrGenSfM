@echo off
setlocal
echo ============================================================
echo   mrGenSfM — Developer WSL2 Linux Engine Setup Helper
echo ============================================================
echo [Dev] For regular Windows users, run setup_windows.bat instead.
echo [Dev] This script bootstraps the Linux engine inside WSL2 Ubuntu for cross-OS testing.
echo.

for /f "delims=" %%i in ('wsl wslpath -u "%~dp0."') do set "WSL_PLUGIN_DIR=%%i"
if "%WSL_PLUGIN_DIR%"=="" (
    echo [ERROR] WSL2 is not available or could not convert plugin path.
    pause
    exit /b 1
)

echo [Dev] Running setup_linux.sh inside WSL2 at: %WSL_PLUGIN_DIR%
wsl bash -lc "cd '%WSL_PLUGIN_DIR%' && sed -i 's/\r$//' setup_linux.sh && chmod +x setup_linux.sh && bash setup_linux.sh"
if errorlevel 1 (
    echo.
    echo [ERROR] WSL2 Linux setup failed. See output above.
    pause
    exit /b 1
)
echo.
echo [DONE] WSL2 Linux developer environment is ready!
pause
