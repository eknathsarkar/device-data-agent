@echo off
rem Runs Device Data Agent on this PC (nothing leaves the computer). First start installs the packages.
setlocal
title Device Data Agent
cd /d "%~dp0"
where git >nul 2>nul && git pull --ff-only
where python >nul 2>nul || (echo Python was not found. Install Python 3.11+ or Anaconda first. & pause & exit /b 1)
python -c "import streamlit, plotly, scipy, openpyxl, xlrd, anthropic" >nul 2>nul || python -m pip install -r requirements.txt
python -m pip show originpro >nul 2>nul || python -m pip install -q originpro
echo.
echo   Device Data Agent opens in your browser at http://localhost:8501
echo   Keep this window open while you work; close it to stop the app.
echo.
python -m streamlit run app.py --server.address localhost
pause
endlocal
