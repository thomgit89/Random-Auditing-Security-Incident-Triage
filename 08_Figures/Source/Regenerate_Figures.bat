@echo off
setlocal
cd /d "%~dp0"
echo Redrawing all figures from the plot_data folder. No experiment is run.
set "PY="
where py >nul 2>nul && set "PY=py -3.12"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython
if not exist ".venv\Scripts\python.exe" (
  echo Creating a local Python environment, first run only...
  %PY% -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt || goto failed
".venv\Scripts\python.exe" diagrams.py || goto failed
".venv\Scripts\python.exe" charts.py || goto failed
echo.
echo Done. The PDF and PNG files are in the "out" folder.
start "" "%~dp0out"
pause
exit /b 0
:nopython
echo Python was not found. Install Python 3.12 from python.org, then run this file again.
pause
exit /b 1
:failed
echo.
echo A step failed. The message above gives the reason.
pause
exit /b 1
