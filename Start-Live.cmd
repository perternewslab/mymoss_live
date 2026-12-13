@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m server.live_gateway --open
if errorlevel 1 pause
