@echo off
cd /d "%~dp0"
set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist cert.pem %PY% make_cert.py
%PY% -m uvicorn server:app --host 0.0.0.0 --port 8443 --ssl-keyfile key.pem --ssl-certfile cert.pem
pause
