@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto check
for %%V in (3.12 3.13 3.11 3.10) do (
  py -%%V -c "import sys" >nul 2>&1 && (
    py -%%V -m venv .venv || goto failed
    goto check
  )
)
python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)" || goto missing
python -m venv .venv || goto failed
:check
".venv\Scripts\python.exe" -c "import flask, cv2, numpy; assert hasattr(cv2,'CascadeClassifier')" >nul 2>&1 && goto run
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
:run
".venv\Scripts\python.exe" app.py || goto failed
exit /b 0
:missing
echo Install Python 3.12 x64 from python.org with Add Python to PATH checked.
:failed
echo Setup or startup failed. See README.md and the message above.
pause
exit /b 1
