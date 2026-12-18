@echo off
REM ============================================================
REM   Selection Workbench - Auto-start on boot (registry Run key)
REM   Pure ASCII on purpose - see launcher .bat for why.
REM
REM   Usage:
REM     autostart.bat            enable auto-start
REM     autostart.bat off        disable auto-start
REM     autostart.bat status     show status
REM ============================================================
setlocal
cd /d "%~dp0"

set "TASKNAME=SelectionWorkbench"
set "KEY=HKCU\Software\Microsoft\Windows\CurrentVersion\Run"
set "CMDLINE=cmd.exe /c start \"Selection Workbench - daemon\" /min \"%~dp0keepalive.cmd\""

if /i "%1"=="off" goto OFF
if /i "%1"=="status" goto STATUS

reg query "%KEY%" /v "%TASKNAME%" >nul 2>&1
if not errorlevel 1 goto ALREADY

reg add "%KEY%" /v "%TASKNAME%" /t REG_SZ /d "%CMDLINE%" /f >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Failed to write registry key.
  pause
  exit /b 1
)
echo [OK] Auto-start on boot is now enabled.
echo      Run the launcher to start the service right now.
goto DONE

:ALREADY
echo [OK] Auto-start on boot is already enabled.
echo      To disable it, run this file with the argument: off
goto DONE

:OFF
reg delete "%KEY%" /v "%TASKNAME%" /f >nul 2>&1
if errorlevel 1 (
  echo [INFO] Auto-start was not enabled.
) else (
  echo [OK] Auto-start on boot has been disabled.
)
goto DONE

:STATUS
reg query "%KEY%" /v "%TASKNAME%" >nul 2>&1
if errorlevel 1 (
  echo Auto-start on boot: NOT enabled
) else (
  echo Auto-start on boot: ENABLED
  reg query "%KEY%" /v "%TASKNAME%"
)
echo.
echo Service status:
netstat -ano | findstr ":8848" | findstr "LISTENING"
if errorlevel 1 echo   (not running)
goto DONE

:DONE
echo.
pause
