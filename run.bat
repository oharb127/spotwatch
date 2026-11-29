@echo off
cd /d "%~dp0"
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m uvicorn server:app --host 0.0.0.0 --port 8000
pause
