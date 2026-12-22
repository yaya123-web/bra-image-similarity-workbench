@echo off
REM ============================================================
REM   Selection Workbench - Start the service (no browser)
REM   Pure ASCII on purpose - see launcher .bat for why.
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Selection Workbench - Start service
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
  echo [INFO] Service is already running: http://127.0.0.1:8848/
  goto DONE
)

echo [START] Starting the daemon window (minimised)...
start "Selection Workbench - daemon" /min "%~dp0keepalive.cmd"

set /a n=0
:WAIT
ping -n 2 127.0.0.1 >nul
netstat -ano | findstr ":8848" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto READY
set /a n+=1
if %n% LSS 40 goto WAIT

echo [WARN] Service did not come up within 40s.
echo        Open the minimised "Selection Workbench - daemon" window.
pause
exit /b 1

:READY
echo [READY] Service is running: http://127.0.0.1:8848/
echo         A minimised daemon window keeps it running.

:DONE
echo.
ping -n 3 127.0.0.1 >nul
exit /b 0
