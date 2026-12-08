@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found.
    echo First run setup_and_run_windows.bat
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"
python check_models.py
if errorlevel 1 (
    pause
    exit /b 1
)
streamlit run app.py
pause
