@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" native_app.py
) else if exist "dist\TradutorNativo\TradutorNativo.exe" (
  start "" "dist\TradutorNativo\TradutorNativo.exe"
)
