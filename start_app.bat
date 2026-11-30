@echo off
echo Starting ISL Gloss-to-English Translator...
cd /d d:\ISL_gloss_to_English
python -m streamlit run ui/app.py --server.port 8502
pause
