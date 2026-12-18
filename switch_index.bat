@echo off
REM ============================================================
REM   Selection Workbench - switch image index
REM   Pure ASCII on purpose - see launcher .bat for why.
REM
REM   Usage:
REM     switch_index.bat v3       DINOv3 ViT-L 1024-dim index
REM     switch_index.bat metric   DINOv2 projected 256-dim index
REM     switch_index.bat back     DINOv2 base 768-dim index (default)
REM     switch_index.bat status   show current state
REM ============================================================
setlocal
cd /d "%~dp0"

if /i "%1"=="metric" goto METRIC
if /i "%1"=="v3" goto V3
if /i "%1"=="back" goto BACK
if /i "%1"=="status" goto STATUS
goto HELP

:V3
echo Switching to DINOv3 index (ViT-L, 1024-dim)...
call :RESTART "image_index_dinov3"
echo Done. Refresh the page. Current index: DINOv3
goto END

:METRIC
echo Switching to projected index (DINOv2, 256-dim)...
call :RESTART "image_index_metric"
echo Done. Refresh the page. Current index: projected
goto END

:BACK
echo Switching back to base index (DINOv2, 768-dim)...
call :RESTART "image_index"
echo Done. Refresh the page. Current index: base
goto END

:STATUS
echo === index status ===
if exist "image_index\meta.json" type image_index\meta.json | findstr /C:"version" /C:"dim"
echo.
if exist "image_index_metric\meta.json" type image_index_metric\meta.json | findstr /C:"version" /C:"dim" /C:"threshold_same"
echo.
if exist "image_index_dinov3\meta.json" type image_index_dinov3\meta.json | findstr /C:"version" /C:"dim"
echo.
echo === active index ===
if exist "active_index.txt" type active_index.txt
echo.
echo === service ===
netstat -ano | findstr ":8848" | findstr "LISTENING"
goto END

:RESTART
REM %1 = index directory name. The service is started by the daemon
REM window, so the index is kept in a file rather than in an
REM environment variable, and the daemon has to be restarted too.
echo %~1> active_index.txt
call "%~dp0stop_daemon.bat" >nul 2>&1
ping -n 3 127.0.0.1 >nul
start "Selection Workbench - daemon" /min "%~dp0keepalive.cmd"
set /a n=0
:SW
ping -n 2 127.0.0.1 >nul
netstat -ano | findstr ":8848" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 exit /b
set /a n+=1
if %n% LSS 40 goto SW
echo [WARN] Service did not come up - open the daemon window to see why
exit /b 0

:HELP
echo Usage:
echo   switch_index.bat v3       - switch to DINOv3 index
echo   switch_index.bat metric   - switch to projected index
echo   switch_index.bat back     - switch back to base index
echo   switch_index.bat status   - show current state

:END
echo.
