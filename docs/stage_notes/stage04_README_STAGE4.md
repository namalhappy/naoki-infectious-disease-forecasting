# Naoki — Stage 4: Robustness Analysis

**This stage does not retrain or modify predictions.** It checks forecast alignment and produces exploratory paired-origin uncertainty estimates.

## Run from your existing `Naoki` root (CMD)

```
conda activate naoki_forecasting
python -m pip install matplotlib
python codes\06_analyse_robustness.py --neural results\neural_full\forecasts.csv --baselines results\baselines\forecasts.csv --statistical results\statistical_quick\forecasts.csv --out results\robustness
```

If you do not have a baseline or statistical `forecasts.csv`, omit that argument. Neural-only analyses will still execute.

## Outputs

- `results/robustness/neural_seed_pooled_metrics.csv`: neural model metrics over complete test-origin/seed combinations.
- `results/robustness/paired_origin_comparisons.csv`: RNN (120 days) paired with all other 120-day architectures, each shorter RNN history, and any provided baseline/statistical models at identical origins.
- `results/robustness/neural_rmse_5day.png` and `neural_rmse_7day.png`: observed results by history length.

## Statistical interpretation

- Each comparison is matched by **forecast origin**, **target date**, and **actual cases**. Any mismatch raises an error.
- Random seeds are averaged as within-origin losses; five seeds are **not independent test observations**.
- Bootstrap intervals resample **entire forecast origins**. With only 15 origins and trends overlapping in time, these intervals are illustrative and may be too narrow; do not interpret them as strong hypothesis tests.
- Positive `improvement_pct` means RNN's RMSE is lower than that comparator. If the 95% interval spans zero, evidence of improvement is weak under this bootstrap.
- Comparing many models, histories, and horizons after inspecting the test set is **exploratory** and not independent validation.
- This script does not create any formal trained model checkpoint or perform model selection.

## Recommended next scientific experiment

Use previously untested outbreak periods (e.g., 2021) with predeclared evaluation windows, and match origins across baseline, statistical, and neural models. Include larger-than-15 origin samples where feasible. Keep tuning and final evaluation periods separate.
