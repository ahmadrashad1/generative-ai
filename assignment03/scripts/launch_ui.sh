#!/bin/bash
# Launch Streamlit UI for Multimodal RAG System
export PYTHONPATH=$(pwd)
echo "Launching Streamlit UI..."
streamlit run src/ui/app.py

