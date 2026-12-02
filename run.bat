@echo off
title Ghalib Medical Launcher
echo ==================================================
echo            Launching Ghalib Medical 
echo ==================================================
echo.

:: Change directory to where this batch file is located
cd /d "%~dp0"

:: Check if virtual environment exists
if not exist "venv\Scripts\activate.bat" goto NO_VENV

echo [1/3] Activating virtual environment...
call "venv\Scripts\activate.bat"
goto INSTALL_DEPS

:NO_VENV
echo [WARNING] Virtual environment (venv) was not found in this folder.
echo Attempting to run with system-wide Python...
echo.

:INSTALL_DEPS
echo [2/3] Checking and installing required packages...
echo (This ensures all portal and QR libraries are fully ready)
echo.
python -m pip install qrcode[pil] deep-translator reportlab streamlit streamlit-audiorecorder groq python-dotenv pandas pydub faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12 altair pypdf pymupdf --quiet
echo.

echo [3/3] Starting Streamlit server...
echo.
python -m streamlit run app.py

echo.
echo --------------------------------------------------
echo Streamlit server has stopped.
echo --------------------------------------------------
pause