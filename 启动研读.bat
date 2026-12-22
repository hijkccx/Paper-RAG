@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
if not exist "models\multilingual-e5-small\model.safetensors" (
  ".venv\Scripts\python.exe" download_model.py
  if errorlevel 1 goto failure
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if not errorlevel 1 exit /b 0
:failure
echo Startup failed. See README.md.
pause
exit /b 1
