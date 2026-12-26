@echo off
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
echo Starting NFL Quantitative Desk at http://127.0.0.1:8765 ...
start "" "http://127.0.0.1:8765"
uv run nfl-pred serve --port 8765
pause
