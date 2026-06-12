@echo off
setlocal

cd /d "%~dp0"

echo fuehre batch run aus mit batch_v3.3.py  ...

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

python batch_v3.3.py

pause