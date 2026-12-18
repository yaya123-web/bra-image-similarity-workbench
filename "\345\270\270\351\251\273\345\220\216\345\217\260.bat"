@echo off
REM ============================================================
REM   Selection Workbench - Run the daemon in this window
REM   Pure ASCII on purpose - see launcher .bat for why.
REM
REM   Same daemon as the minimised one, but visible: useful when
REM   you want to watch the service log. Closing this window stops
REM   the service.
REM ============================================================
setlocal
cd /d "%~dp0"

if not exist "active_index.txt" echo image_index_dinov3> active_index.txt

call keepalive.cmd
