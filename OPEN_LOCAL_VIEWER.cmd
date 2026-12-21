@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" goto no_environment
if not exist "frontend\dist\index.html" goto no_frontend
".venv\Scripts\python.exe" -m scripts.open_real_viewer
if errorlevel 1 pause
goto finished
:no_environment
echo Project environment missing. Run scripts\setup.ps1 from PowerShell.
goto wait_for_user
:no_frontend
echo Viewer build missing. Run npm --prefix frontend ci
echo Then run npm --prefix frontend run build
:wait_for_user
pause
:finished
endlocal
