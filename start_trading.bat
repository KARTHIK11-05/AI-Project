@echo off
rem Trading System v2 (D93): starts the system if it is not running, then opens the dashboard.
rem A second copy exits at once on the single-instance lock (D82), so the page still opens.
rem Stop the system with Ctrl+C here or the dashboard's Shutdown before turning the PC off (D92).
cd /d "%~dp0"
title Trading System v2
set "PORT="
for /f "usebackq delims=" %%p in (`.venv\Scripts\python.exe -c "import config; print(config.DASHBOARD_PORT)"`) do set "PORT=%%p"
if not defined PORT (
  echo Could not read the dashboard port from config.py.
  pause
  exit /b 1
)
set "URL=http://localhost:%PORT%"
rem Open the page once the dashboard answers (at most about two minutes).
start "" /min "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%' | Out-Null; break } catch { Start-Sleep 1 } }; Start-Process '%URL%'"
".venv\Scripts\python.exe" -m ops.system_controller
set "CODE=%errorlevel%"
if "%CODE%"=="1" (
  echo The system is already running in another window; the dashboard opens in your browser.
  timeout /t 5 >nul
  exit /b 0
)
echo.
echo The trading system has stopped (exit code %CODE%).
pause
