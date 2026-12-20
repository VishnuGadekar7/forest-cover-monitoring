@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
uvicorn app.main:app --port 8000 --timeout-keep-alive 600
pause
