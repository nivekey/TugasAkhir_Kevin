@echo off
echo ========================================================
echo   Menjalankan Dashboard Analitik RS Maranatha...
echo ========================================================
cd /d "%~dp0"
call .venv\Scripts\activate.bat
cd dashboard
streamlit run app.py
pause

