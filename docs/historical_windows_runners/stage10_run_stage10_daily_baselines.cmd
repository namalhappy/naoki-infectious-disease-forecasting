@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist "results\stage10_preflight\audit.json" (
  echo [STOPPED] First run run_stage10_preflight.cmd.
  exit /b 2
)
echo [BASELINE] Running the 7 weekday cohorts WITHOUT GPU models...
python codes\17_stage10_weekday_runner.py --prepared-dir data\Mpox\prepared\World_2022 --preflight-dir results\stage10_preflight --output-root C:\Naoki_runs\mpox_world_2022\stage10_weekdays --stages baseline
if errorlevel 1 exit /b 1
echo [OK] Daily baseline forecasts complete for all seven weekdays.
