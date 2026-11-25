@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist "results\stage10_preflight\audit.json" (
  echo [STOPPED] First run run_stage10_preflight.cmd.
  exit /b 2
)
echo [FULL] Preserving Stage 8 weekly-spaced calibration in 7 weekday cohorts.
echo [FULL] Statistical and GPU stages may require substantial computation.
python codes\17_stage10_weekday_runner.py --prepared-dir data\Mpox\prepared\World_2022 --preflight-dir results\stage10_preflight --output-root C:\Naoki_runs\mpox_world_2022\stage10_weekdays
if errorlevel 1 exit /b 1
python codes\18_stage10_weekday_report.py --prepared-dir data\Mpox\prepared\World_2022 --preflight-dir results\stage10_preflight --output-root C:\Naoki_runs\mpox_world_2022\stage10_weekdays --output-dir C:\Naoki_runs\mpox_world_2022\stage10_report
if errorlevel 1 exit /b 1
echo.
echo [COMPLETE] Report: C:\Naoki_runs\mpox_world_2022\stage10_report
