@echo off
chcp 65001 >nul
set "BASE=D:\Gemini\voice-hub"
set "PYW=%BASE%\.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=C:\Users\AA\AppData\Local\Programs\Python\Python312\pythonw.exe"
set "TMP=%BASE%\.cache\tmp"
set "TEMP=%BASE%\.cache\tmp"
set "HF_HOME=%BASE%\models\hf"
set "HUGGINGFACE_HUB_CACHE=%BASE%\models\hf\hub"
set "TORCH_HOME=%BASE%\models\torch"
set "SERVER=%BASE%\scripts\voice_hub_server.py"
start "" "%PYW%" "%SERVER%"
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:18765"
