@echo off
REM AI Hallucination Detection - Quick Start Script

echo.
echo ============================================
echo  AI Hallucination Detection - Full Stack
echo ============================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

REM Check if Node.js is installed
node --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js is not installed or not in PATH
    echo Please install Node.js from https://nodejs.org/
    pause
    exit /b 1
)

echo Python and Node.js found!
echo.

REM Start Backend
echo [1/2] Starting Backend Server...
cd backend
echo Installing Python dependencies...
pip install -q -r requirements.txt
echo.
echo Backend starting on http://127.0.0.1:8000...
echo Press Ctrl+C to stop the backend
start cmd /k "uvicorn main:app --reload"
timeout /t 3

REM Start Frontend
echo.
echo [2/2] Starting Frontend Server...
cd ..\frontend
echo Installing Node dependencies...
call npm install --silent 2>nul
echo.
echo Frontend starting on http://localhost:3000...
echo Press Ctrl+C to stop the frontend
call npm start

pause
