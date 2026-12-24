@echo off
setlocal
cd /d "%~dp0"
title HeartWise V2 setup
echo Preparing a local Python 3.12 environment for HeartWise V2...
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv
if errorlevel 1 goto python_error
:install
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys,struct;sys.exit(0 if sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 goto python_error
if /i "%~1"=="offline" goto offline
"%PY%" -m pip install --only-binary=:all: --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto install_error
goto check
:offline
if not exist "wheelhouse\*.whl" goto wheels_error
"%PY%" -m pip install --no-index --find-links=wheelhouse --only-binary=:all: --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto install_error
:check
"%PY%" -m pip check
if errorlevel 1 goto install_error
echo Ready. Double-click run.bat whenever you want to use Streamlit.
pause
exit /b 0
:python_error
echo Install 64-bit Python 3.12 with the py launcher. Use a fresh extraction if needed.
goto failed
:wheels_error
echo Missing offline wheelhouse. See README.md for download steps.
goto failed
:install_error
echo Dependency setup failed. See the error above and README.md.
:failed
echo You can always open HeartWise.html without installing Python.
pause
exit /b 1
