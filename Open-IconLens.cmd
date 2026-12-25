@echo off
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=3
".venv\Scripts\python.exe" scripts\run.py studio_server
if errorlevel 1 pause
