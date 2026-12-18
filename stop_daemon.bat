@echo off
REM ============================================================
REM   Selection Workbench - Stop the daemon and the service
REM   Pure ASCII on purpose - see launcher .bat for why.
REM ============================================================
setlocal
cd /d "%~dp0"

echo [STOP] Stopping the daemon window...
taskkill /FI "WINDOWTITLE eq Selection Workbench - daemon*" /T /F >nul 2>&1
ping -n 3 127.0.0.1 >nul

echo [STOP] Stopping anything still serving on port 8848...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8848" ^| findstr "LISTENING"') do (
  taskkill /PID %%p /T /F >nul 2>&1
)

echo [OK] Stopped.
ping -n 3 127.0.0.1 >nul
exit /b 0
