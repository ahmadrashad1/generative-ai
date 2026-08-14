@echo off
REM Launch Streamlit web application for semantic product search
echo Setting PYTHONPATH...
set PYTHONPATH=%CD%
echo.
echo Launching Semantic Product Search Web Application...
echo.
echo The app will open in your browser at http://localhost:8502
echo.
streamlit run web_app/app.py
pause

