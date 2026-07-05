@echo off
rem One-click local preview of the LightParseAdapter demo (v2.0, four tabs + BYOC).
rem First run: creates .venv_demo, installs requirements, regenerates cached
rem outputs if missing, trains the LogReg probe model (~1-2 min), then starts
rem the app and opens the browser at http://127.0.0.1:7862 (or next free port).

cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 run_local_demo.py --auto-port
) else (
    python run_local_demo.py --auto-port
)

echo.
echo Demo stopped. Press any key to close.
pause >nul
