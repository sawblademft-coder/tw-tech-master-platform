@echo off
cd /d "%~dp0backend"
"c:\Users\USER\Desktop\Antigravity\tw-backtest-platform\backend\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8012
