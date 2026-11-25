@echo off
setlocal
python codes\19_stage11_weekly_regimes.py --weeks-csv results\stage10_preflight\complete_weeks.csv --output-dir results\stage11_final_regimes
if errorlevel 1 (
  echo Stage 11 failed. Inspect the output above.
  exit /b 1
)
echo Stage 11 completed successfully.
endlocal
