@echo off
rem Publishes your local changes: runs the tests, commits everything and pushes to GitHub.
rem The hosted app (device-data-agent.streamlit.app) redeploys itself from GitHub within a minute or two.
setlocal
title Publish Device Data Agent update
cd /d "%~dp0"
echo.
echo   1/3  Running the tests ...
python tests\test_extraction.py || (echo   Tests failed: nothing was published. & pause & exit /b 1)
python tests\test_app.py || (echo   App test failed: nothing was published. & pause & exit /b 1)
python tests\test_llm.py || (echo   AI layer test failed: nothing was published. & pause & exit /b 1)
python tests\test_app_ai.py || (echo   AI button test failed: nothing was published. & pause & exit /b 1)
set /p MSG="  2/3  Describe the change (one line): "
if "%MSG%"=="" set "MSG=Update"
git add -A
git commit -m "%MSG%"
echo   3/3  Pushing to GitHub ...
git push
echo.
echo   Done. The app updates at https://device-data-agent.streamlit.app in a minute or two.
pause
endlocal
