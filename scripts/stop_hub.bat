@echo off
chcp 65001 >nul
set "PIDFILE=%~dp0..\server.pid"
if exist "%PIDFILE%" (
  set /p SPID=<"%PIDFILE%"
  taskkill /PID %SPID% /F >nul 2>&1
  del /f /q "%PIDFILE%" >nul 2>&1
)
set "WPIDFILE=%~dp0..\worker.pid"
if exist "%WPIDFILE%" (
  set /p WPID=<"%WPIDFILE%"
  taskkill /PID %WPID% /F >nul 2>&1
  del /f /q "%WPIDFILE%" >nul 2>&1
)
echo Antigravity Voice Hub stopped.
