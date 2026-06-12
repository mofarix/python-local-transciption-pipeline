@echo off
setlocal

cd /d "%~dp0"

echo führe stremalit aus mit app_v3.3.py  ...

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

streamlit run app_v3.3.py

pause