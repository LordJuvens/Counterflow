@echo off
setlocal
title Counterflow - build
cd /d "%~dp0"
echo.
echo  Counterflow - building Counterflow.exe and shortcuts
echo  ----------------------------------------------------
echo  One-time step. Takes a few minutes the first time.
echo.

tasklist /FI "IMAGENAME eq Counterflow.exe" 2>nul | find /I "Counterflow.exe" >nul
if not errorlevel 1 (
  echo  Counterflow is running. Close it ^(Stop button or close the window^) and run this again.
  pause
  exit /b 1
)

set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY (
  echo  Python 3.10+ not found. Install it from python.org ^(tick "Add to PATH"^) and run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo  [1/4] Creating a private Python environment in .venv ...
  %PY% -m venv .venv
  if errorlevel 1 ( echo  Could not create .venv & pause & exit /b 1 )
) else (
  echo  [1/4] Using existing .venv
)

echo  [2/4] Installing build tools ^(PyInstaller, pywebview^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install pyinstaller pywebview --quiet
if errorlevel 1 ( echo  pip install failed - check your internet connection. & pause & exit /b 1 )

echo  [3/4] Building Counterflow.exe ...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --onefile --windowed --name Counterflow ^
  --icon "%~dp0ui\icon.ico" ^
  --add-data "%~dp0ui\index.html;ui" ^
  --collect-submodules counterflow ^
  --collect-all webview ^
  --distpath "%~dp0build\dist" --workpath "%~dp0build\work" --specpath "%~dp0build" ^
  "%~dp0run.py"
if errorlevel 1 ( echo. & echo  Build failed - see the messages above. & pause & exit /b 1 )
copy /Y "build\dist\Counterflow.exe" "Counterflow.exe" >nul
if errorlevel 1 ( echo  Could not copy Counterflow.exe into this folder. & pause & exit /b 1 )

echo  [4/4] Creating shortcuts on your Desktop and in the Start menu ...
set "CF_EXE=%~dp0Counterflow.exe"
set "CF_DIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { $s = $ws.CreateShortcut((Join-Path $d 'Counterflow.lnk')); $s.TargetPath = $env:CF_EXE; $s.WorkingDirectory = $env:CF_DIR.TrimEnd('\'); $s.IconLocation = $env:CF_EXE + ',0'; $s.Description = 'Counterflow paper-trading agent'; $s.Save() }"

echo.
echo  Done. Start Counterflow from the "Counterflow" shortcut on your Desktop.
echo  Your data stays in this folder ^(data\^), next to Counterflow.exe.
echo.
choice /C YN /N /M " Start it now? [Y/N] "
if errorlevel 2 exit /b 0
start "" "%~dp0Counterflow.exe"
