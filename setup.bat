@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  if exist "C:\anaconda\python.exe" (
    "C:\anaconda\python.exe" -m venv .venv
  ) else (
    py -3.11 -m venv .venv
  )
  if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements-windows.lock.txt
if errorlevel 1 goto fail
"%PY%" download_model.py
if errorlevel 1 goto fail
if not exist ".env" copy ".env.example" ".env"
echo Setup complete.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.11 and the network connection.
pause
exit /b 1
