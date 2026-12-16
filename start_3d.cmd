@echo off
cd /d "%~dp0"
python detector.py --camera astra
if errorlevel 1 pause
