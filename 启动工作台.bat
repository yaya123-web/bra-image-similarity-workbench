@echo off
REM ============================================================
REM   Selection Workbench - Launcher (one click)
REM
REM   IMPORTANT: this file must stay pure ASCII.
REM   cmd.exe re-reads a batch file by byte offset after chcp, so any
REM   multi-byte (Chinese) text corrupts every following line and the
REM   script dies with "not recognized as an internal or external
REM   command". All Chinese user-facing text lives in the Python code.
REM
REM   What it does:
REM     1. if the service already answers on port 8848, just open it
REM     2. otherwise start the daemon window (keepalive.cmd, minimised)
REM        which runs the service and restarts it if it ever stops
REM     3. wait for the port, then open the page
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Selection Workbench - Launcher
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv\Scripts\python.exe not found.
  pause
  exit /b 1
)

if not exist "active_index.txt" echo image_index_dinov3> active_index.txt

netstat -ano | findstr ":8848" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
  echo [INFO] Service is already running.
  goto OPEN
)

echo [START] Starting the daemon window (minimised)...
start "Selection Workbench - daemon" /min "%~dp0keepalive.cmd"
echo         The daemon restarts the service automatically if it stops.
echo.

set /a n=0
:WAIT
ping -n 2 127.0.0.1 >nul
netstat -ano | findstr ":8848" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto OPEN
set /a n+=1
if %n% LSS 40 goto WAIT

echo [WARN] Service did not come up within 40s.
echo        Open the minimised window titled
echo        "Selection Workbench - daemon" to see the error message.
echo.
pause
exit /b 1

:OPEN
echo [READY] http://127.0.0.1:8848/
start "" http://127.0.0.1:8848/
echo.
ping -n 3 127.0.0.1 >nul
exit /b 0
