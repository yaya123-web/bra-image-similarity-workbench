@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

echo ============================================================
echo   天猫文胸选品工作台
echo ============================================================

if not exist "config.yaml" (
  echo [错误] 找不到 config.yaml
  echo        请把 config.yaml.example 复制为 config.yaml，然后填写 MySQL 账号密码。
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 首次运行，创建虚拟环境……
  python -m venv .venv
  if errorlevel 1 (
    echo [错误] 创建虚拟环境失败。请确认已安装 Python 3.10+ 并加入 PATH。
    pause
    exit /b 1
  )
  echo [2/3] 安装依赖……
  ".venv\Scripts\python.exe" -m pip install --index-url https://pypi.org/simple -r requirements.txt
  if errorlevel 1 (
    echo [警告] 依赖安装失败，可稍后手动执行：
    echo        .venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
    pause
  )
) else (
  echo [1/3] 虚拟环境已存在
)

echo [3/3] 启动服务……
start "" http://127.0.0.1:8848/
".venv\Scripts\python.exe" server.py

echo.
echo 服务已停止
pause
