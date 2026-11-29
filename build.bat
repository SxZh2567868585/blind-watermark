@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 检查依赖...
python -m pip install -r requirements.txt
if errorlevel 1 goto :error
echo [2/2] 开始打包（单文件，windowed）...
python -m PyInstaller --clean --noconfirm build.spec
if errorlevel 1 goto :error
echo.
echo 打包完成：dist\盲水印工具.exe
pause
exit /b 0

:error
echo.
echo 打包失败，请检查上方日志。
pause
exit /b 1
