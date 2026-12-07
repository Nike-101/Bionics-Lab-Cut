@echo off
rem Bionics Lab Cut - local dashboard. Double-click to start; your browser opens at http://127.0.0.1:8765
rem Close this window to stop the app.
title Bionics Lab Cut
set PY=%USERPROFILE%\gems_motion_venv\Scripts\python.exe
if not exist "%PY%" set PY=py
cd /d "%~dp0"
"%PY%" app.py
pause
