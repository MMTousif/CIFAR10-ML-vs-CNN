@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo CIFAR-10 ML vs CNN - Streamlit Launcher
echo ==========================================

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    py -3.11 -m venv venv
    if errorlevel 1 (
        echo Could not create Python 3.11 environment.
        echo Install Python 3.11 (64-bit), then run this file again.
        pause
        exit /b 1
    )
)

echo [2/3] Installing/checking requirements...
call "venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed. Check internet and Python version.
    pause
    exit /b 1
)

echo [3/3] Checking trained model files...
python check_models.py
if errorlevel 1 (
    pause
    exit /b 1
)

echo Starting Streamlit...
streamlit run app.py
pause
