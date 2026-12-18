@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1

if not exist "config.yaml" (
  copy /y "config.yaml.example" "config.yaml" >nul
  echo Created config.yaml. Fill in the read-only username and password, then run this file again.
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -m pip install --index-url https://pypi.org/simple -r requirements-inspect.txt
if errorlevel 1 exit /b 1

".venv\Scripts\python.exe" inspect_schema.py
