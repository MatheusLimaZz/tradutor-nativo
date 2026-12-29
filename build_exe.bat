@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================
echo   Gerando TradutorNativo (Pasta Portavel --onedir)
echo ==================================================
".venv\Scripts\pyinstaller.exe" ^
  --noconfirm --clean --onedir --windowed ^
  --name "TradutorNativo" ^
  --icon "assets\app_icon.ico" ^
  --add-data "assets;assets" ^
  --exclude-module onnxruntime ^
  --exclude-module numpy ^
  --exclude-module networkx ^
  --exclude-module pymupdf_layout ^
  --exclude-module pymupdf4llm ^
  --exclude-module tkinter ^
  --exclude-module flask ^
  --exclude-module webview ^
  --hidden-import keyring.backends.Windows ^
  native_app.py

if errorlevel 1 (
  echo.
  echo ERRO: Falha ao gerar pacote portavel. Verifique se o TradutorNativo.exe esta fechado.
  if "%1" neq "--no-pause" pause
  exit /b 1
)

if exist "build" rmdir /s /q "build"
if exist "TradutorNativo.spec" del /f /q "TradutorNativo.spec"

if exist "dist\TradutorNativo\TradutorNativo.exe" (
  echo.
  echo Pacote portavel gerado com sucesso em: dist\TradutorNativo\TradutorNativo.exe
) else (
  echo.
  echo Falha ao gerar pacote portavel.
)
if "%1" neq "--no-pause" pause
