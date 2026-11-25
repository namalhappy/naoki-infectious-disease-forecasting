@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist "C:\Naoki_runs\2020\baselines\forecasts.csv" goto :needinputs
if not exist "C:\Naoki_runs\2020\statistical\forecasts.csv" goto :needinputs
if not exist "C:\Naoki_runs\2020\neural_5090\forecasts.csv" goto :needinputs
if not exist "C:\Naoki_runs\2021\baselines\forecasts.csv" goto :needinputs
if not exist "C:\Naoki_runs\2021\statistical\forecasts.csv" goto :needinputs
if not exist "C:\Naoki_runs\2021\neural_5090\forecasts.csv" goto :needinputs
if not exist "results\baselines\forecasts.csv" goto :needinputs
if not exist "results\statistical_quick\forecasts.csv" goto :needinputs
if not exist "results\neural_full\forecasts.csv" goto :needinputs

echo [Stage8] Auditing implementation with synthetic data...
python tests\test_stage8.py || goto :fail

if exist "C:\Naoki_runs\2020\stage8_conservative\manifest.json" (
  echo [Stage8] Existing completed 2020 output found. Skipping 2020.
) else (
  echo [Stage8] 2020...
  python codes\11_conservative_selector.py --year 2020 --baseline C:\Naoki_runs\2020\baselines\forecasts.csv --statistical C:\Naoki_runs\2020\statistical\forecasts.csv --neural C:\Naoki_runs\2020\neural_5090\forecasts.csv --output-dir C:\Naoki_runs\2020\stage8_conservative || goto :fail
)

if exist "C:\Naoki_runs\2021\stage8_conservative\manifest.json" (
  echo [Stage8] Existing completed 2021 output found. Skipping 2021.
) else (
  echo [Stage8] 2021...
  python codes\11_conservative_selector.py --year 2021 --baseline C:\Naoki_runs\2021\baselines\forecasts.csv --statistical C:\Naoki_runs\2021\statistical\forecasts.csv --neural C:\Naoki_runs\2021\neural_5090\forecasts.csv --output-dir C:\Naoki_runs\2021\stage8_conservative || goto :fail
)

if exist "C:\Naoki_runs\2022\stage8_conservative\manifest.json" (
  echo [Stage8] Existing completed 2022 output found. Skipping 2022.
) else (
  echo [Stage8] 2022...
  python codes\11_conservative_selector.py --year 2022 --baseline results\baselines\forecasts.csv --statistical results\statistical_quick\forecasts.csv --neural results\neural_full\forecasts.csv --output-dir C:\Naoki_runs\2022\stage8_conservative || goto :fail
)

if exist "C:\Naoki_runs\stage8_comparison\audit.json" (
  echo [Stage8] Comparison already exists; not overwriting.
  goto :success
)

echo [Stage8] Comparing strategies on matched origins...
if exist "C:\Naoki_runs\2020\stage7_adaptive\adaptive_forecasts.csv" if exist "C:\Naoki_runs\2021\stage7_adaptive\adaptive_forecasts.csv" if exist "C:\Naoki_runs\2022\stage7_adaptive\adaptive_forecasts.csv" (
  python codes\12_compare_stage8.py --input 2020=C:\Naoki_runs\2020\stage8_conservative --input 2021=C:\Naoki_runs\2021\stage8_conservative --input 2022=C:\Naoki_runs\2022\stage8_conservative --stage7 2020=C:\Naoki_runs\2020\stage7_adaptive\adaptive_forecasts.csv --stage7 2021=C:\Naoki_runs\2021\stage7_adaptive\adaptive_forecasts.csv --stage7 2022=C:\Naoki_runs\2022\stage7_adaptive\adaptive_forecasts.csv --output-dir C:\Naoki_runs\stage8_comparison || goto :fail
) else (
  echo [Stage8] Some Stage7 forecasts are missing. Comparing Stage8 against five fixed controls only.
  python codes\12_compare_stage8.py --input 2020=C:\Naoki_runs\2020\stage8_conservative --input 2021=C:\Naoki_runs\2021\stage8_conservative --input 2022=C:\Naoki_runs\2022\stage8_conservative --output-dir C:\Naoki_runs\stage8_comparison || goto :fail
)

:success
echo [Stage8] Finished. See C:\Naoki_runs\stage8_comparison
popd
exit /b 0

:needinputs
echo [Stage8] A forecast CSV is missing. Check README_STAGE8.md and update paths as needed.
popd
exit /b 1

:fail
echo [Stage8] Stopped after an error. Completed outputs were preserved; review the traceback.
popd
exit /b 1
