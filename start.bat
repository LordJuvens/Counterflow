@echo off
title Counterflow
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY (
  echo Python 3.10+ not found. Install it from python.org and tick "Add to PATH".
  pause
  exit /b 1
)
echo Starting Counterflow with %PY% ...
%PY% run.py %*
if errorlevel 1 pause
