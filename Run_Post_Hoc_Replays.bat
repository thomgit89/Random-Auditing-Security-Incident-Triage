@echo off
setlocal
cd /d "%~dp0"
echo Post hoc replay: historical planning estimate 12-48 hours.
echo Progress, elapsed time and ETA will be displayed after trajectories begin.
if not exist "data\GUIDE_Train.csv" (
  echo Place the authentic GUIDE_Train.csv in the data folder.
  if not exist data mkdir data
  pause
  exit /b 2
)
where py >nul 2>nul || goto nopython
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "03_Analysis_Code\Post_Hoc_Replays\requirements-windows-py312-lock.txt" || goto failed
".venv\Scripts\python.exe" Verify_Package.py || goto failed
".venv\Scripts\python.exe" "03_Analysis_Code\Post_Hoc_Replays\run_revision.py" || goto failed
echo Complete. See generated\post_hoc_replays\STATUS.txt.
pause
exit /b 0
:nopython
echo Python 3.12 and the Python launcher are required.
pause
exit /b 1
:failed
echo An error occurred. Existing checkpoints are preserved. See generated\post_hoc_replays\logs.
pause
exit /b 1
