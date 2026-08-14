@echo off
REM Launch Streamlit UI for Multimodal RAG System
echo Setting PYTHONPATH...
set PYTHONPATH=%CD%
echo Launching Streamlit UI...
streamlit run src/ui/app.py
pause

