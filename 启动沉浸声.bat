@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" app_entry.py --portable
    exit /b 0
)
if exist "dist\ImmersiveAudio.exe" (
    start "" "dist\ImmersiveAudio.exe" --portable
    exit /b 0
)
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw app_entry.py --portable
    exit /b 0
)
python app_entry.py --portable
