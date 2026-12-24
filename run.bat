@echo off
setlocal
cd /d "%~dp0"
title HeartWise V2 - local classroom demo
if not exist ".venv\Scripts\python.exe" goto missing
echo HeartWise starts on http://127.0.0.1:8501
echo Keep this window open during the demo. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false
if errorlevel 1 goto error
exit /b 0
:missing
echo Run setup.bat once to prepare Streamlit.
:error
echo For the portable offline demo, double-click HeartWise.html.
pause
exit /b 1
