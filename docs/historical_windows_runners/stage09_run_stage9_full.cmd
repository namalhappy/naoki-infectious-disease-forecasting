@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PREP=%CD%\data\Mpox\prepared\World_2022"
set "ADAPTER=%PREP%\mhlw_adapter"
set "OUT=C:\Naoki_runs\mpox_world_2022"
if not exist "%ADAPTER%\newly_confirmed_cases_daily.csv" (
  echo [STOPPED] Run run_stage9_preflight.cmd and review QC before full training.
  exit /b 2
)
python -c "import json,sys; d=json.load(open(r'%PREP%\qc.json')); sys.exit(0 if d['status']=='READY' else 2)"
if errorlevel 1 (
  echo [STOPPED] Mpox QC is not READY.
  exit /b 2
)
if not exist "%OUT%\baselines\forecasts.csv" (
  echo [Stage 1] Mpox naive baselines
  python codes\02_run_baselines.py --source mhlw --data-dir "%ADAPTER%" --start 2022-05-01 --end 2022-12-31 --output-dir "%OUT%\baselines"
  if errorlevel 1 exit /b 1
) else (echo [SKIP] Existing baselines detected. Ensure they come from the same snapshot.)
if not exist "%OUT%\statistical\run_config.json" (
  echo [Stage 2] Mpox statistical models
  python codes\03_run_statistical.py --source mhlw --data-dir "%ADAPTER%" --start 2022-05-01 --end 2022-12-31 --baseline-forecasts "%OUT%\baselines\forecasts.csv" --output-dir "%OUT%\statistical"
  if errorlevel 1 exit /b 1
) else (echo [SKIP] Existing statistical outputs detected. Check run_config.json status.)
python -c "import json,sys; d=json.load(open(r'%OUT%\statistical\run_config.json')); sys.exit(0 if d['analysis_status']=='COMPLETE' and d['failure_count']==0 else 2)"
if errorlevel 1 (
  echo [STOPPED] Statistical experiment is incomplete. Inspect failures.csv before selector.
  exit /b 2
)
echo [Stage 3] Mpox neural networks; safe resume uses the EXACT same configuration
python codes\04_run_neural.py --source mhlw --data-dir "%ADAPTER%" --start 2022-05-01 --end 2022-12-31 --seeds 42 123 2026 7 314 --epochs 200 --device cuda --baseline-forecasts "%OUT%\baselines\forecasts.csv" --output-dir "%OUT%\neural_5090" --resume
if errorlevel 1 exit /b 1
python -c "import json,sys; d=json.load(open(r'%OUT%\neural_5090\run_config.json')); sys.exit(0 if d['status']=='COMPLETE' and d['training_fits_complete']==d['expected_training_fits'] else 2)"
if errorlevel 1 (
  echo [STOPPED] Neural experiment incomplete. Inspect training errors.
  exit /b 2
)
if not exist "%OUT%\stage8_frozen\manifest.json" (
  echo [Stage 8 FROZEN] Conservative selector on Mpox
  python codes\11_conservative_selector.py --year 2022 --baseline "%OUT%\baselines\forecasts.csv" --statistical "%OUT%\statistical\forecasts.csv" --neural "%OUT%\neural_5090\forecasts.csv" --output-dir "%OUT%\stage8_frozen"
  if errorlevel 1 exit /b 1
) else (echo [SKIP] Existing Stage 8 frozen selector results detected.)
echo [Stage 9] Matched report and independent-disease audit
python codes\14_stage9_report.py --prepared-dir "%PREP%" --stage8-dir "%OUT%\stage8_frozen" --output-dir "%OUT%\report"
if errorlevel 1 exit /b 1
echo.
echo [COMPLETE] Results: %OUT%\report
