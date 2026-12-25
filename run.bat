@echo off
title EVSE Guard AI - Transformer Cyberattack Detection
set "PY=C:\Users\user\AppData\Roaming\uv\python\cpython-3.15-windows-x86_64-none\python.exe"
if exist "%PY%" (
    "%PY%" "%~dp0run.py"
) else (
    python "%~dp0run.py"
)
pause
