@echo off
REM ============================================================
REM   Selection Workbench - keep the service running
REM
REM   Pure ASCII on purpose: cmd.exe re-reads a batch file by byte
REM   offset, so multi-byte text corrupts the following lines.
REM
REM   This window is the daemon. Keep it open (minimise it if you
REM   like). The service runs as its child and is started again
REM   whenever it stops, so a crash does not take the workbench down.
REM   Closing this window stops the service.
REM ============================================================
cd /d "%~dp0"

if exist "active_index.txt" set /p WB_INDEX=<active_index.txt
if "%WB_INDEX%"=="" set "WB_INDEX=image_index_dinov3"
title Selection Workbench - daemon

:loop
echo.
echo ============================================================
echo   [%date% %time%] starting service   index=%WB_INDEX%
echo ============================================================
REM 同时写一份日志：窗口被关掉/进程被杀时，只有文件能留下证据。
echo. >> "server_service.log"
echo ========== [%date% %time%] service start ========== >> "server_service.log"
".venv\Scripts\python.exe" server.py >> "server_service.log" 2>&1
set "RC=%errorlevel%"
echo.
echo [%date% %time%] service stopped (rc=%RC%), restarting in 5 seconds
echo [%date% %time%] service stopped (rc=%RC%) >> "server_service.log"
echo   (close this window to stop the daemon)
ping -n 6 127.0.0.1 >nul
goto loop
