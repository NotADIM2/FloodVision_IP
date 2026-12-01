@echo off
cd /d "%~dp0"
echo Starting FloodVision...
"%~dp0venv\Scripts\python.exe" -m streamlit run app.py
pause
