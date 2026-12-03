@echo off
rem Blind listening test launcher (double-click me)
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python

echo Starting blind test server (browser will open automatically)...
echo.
echo If the browser page keeps loading forever:
echo   1. Local firewall or antivirus software may be blocking loopback
echo      (127.0.0.1 / localhost) connections.
echo      Try adding your Python executable to the trust/exclusion list.
echo   2. Watch THIS window:
echo      - lines like [received request] while page loads = server OK,
echo        browser side or proxy is filtering loopback traffic
echo      - no lines at all = connection blocked before reaching server
echo.
echo Python: %PY%
echo.
"%PY%" tools\blindtest.py
echo.
echo Server stopped.
pause
