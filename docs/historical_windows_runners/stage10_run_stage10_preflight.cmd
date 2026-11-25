@echo off
setlocal EnableExtensions
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (echo [ERROR] Activate naoki_5090 in Anaconda Prompt. & exit /b 1)
echo [TESTS] Stage 10 unit tests...
python tests\test_stage10.py
if errorlevel 1 exit /b 1
echo [DATA] Verify frozen Mpox snapshot; plan all weekday origins and weekly totals...
python codes\15_stage10_preflight.py --prepared-dir data\Mpox\prepared\World_2022 --output-dir results\stage10_preflight
if errorlevel 1 exit /b 1
echo [WEEKLY] Run complete-week statistical sensitivity, CPU...
python codes\16_stage10_weekly.py --weeks-csv results\stage10_preflight\complete_weeks.csv --output-dir results\stage10_weekly
if errorlevel 1 exit /b 1
echo.
echo [OK] Stage 10 preflight and weekly sensitivity completed.
echo Upload results\stage10_preflight\audit.json and results\stage10_weekly\weekly_metrics.csv
