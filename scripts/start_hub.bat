@echo off
chcp 65001 >nul
set "PYW=C:\Users\AA\AppData\Local\Programs\Python\Python312\pythonw.exe"
set "SERVER=%~dp0voice_hub_server.py"
start "" "%PYW%" "%SERVER%"
timeout /t 1 /nobreak >nul
start "" "http://127.0.0.1:18765"
