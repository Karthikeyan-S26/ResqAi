@echo off
REM ==========================================
REM RAPID-100 Emergency Triage System
REM Windows Quick Start Script
REM ==========================================

echo.
echo ========================================
echo   RAPID-100 Emergency Triage System
echo ========================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found! Please install Python 3.8+
    pause
    exit /b 1
)

echo [1/4] Setting up environment...
if not exist "venv" (
    python -m venv venv
)

echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/4] Installing dependencies...
pip install flask flask-cors scikit-learn joblib numpy pandas werkzeug --quiet

echo [4/4] Checking for training data...
if not exist "models\category_classifier.joblib" (
    echo Training models (first-time setup)...
    python generate_dataset.py
    python train_model.py
)

echo.
echo ========================================
echo   Starting RAPID-100 Server
echo ========================================
echo.
echo   Dashboard: http://localhost:5000
echo   Press Ctrl+C to stop
echo.
echo ========================================
echo.

python app.py
