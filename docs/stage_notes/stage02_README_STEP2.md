# Naoki | Stage 2: ARIMA/SARIMA data-scarcity benchmark

**Place the files in your existing `Naoki/` project**, preserving the current
`codes/common.py` and `codes/02_run_baselines.py` from Stage 1. This archive
only adds the Stage 2 statistical script, new requirements, and this guide.

## 1. Prerequisites (Anaconda Prompt / CMD)

```bat
cd "C:\Users\namal\My Drive\JAMSTEC\Colabs\Hoshino\Naoki"
conda activate naoki_forecasting
python -m pip install -r requirements_stage2.txt
python -c "import statsmodels; print(statsmodels.__version__)"
```

This step runs entirely on the CPU, so CUDA/PyTorch is not required.

## 2. Quick smoke test

```bat
python codes\03_run_statistical.py --max-origins 2 --output-dir results\statistical_smoke
```

This intentionally uses only two forecast origins. The resulting metrics must
**not** be included in the scientific study.

## 3. Full experiment (15 common rolling origins)

```bat
python codes\03_run_statistical.py --source mhlw --start 2022-03-01 --end 2022-10-23 --output-dir results\statistical_quick
```

It evaluates ARIMA and SARIMA at history lengths 30/60/90/120 days, horizons
1/3/5/7/14 days, and origins every 7 days. Model orders are selected anew by
AICc *only on the training history* at each origin. Both models are forecast
14 days into the future once per origin and history; metrics are then computed
only on the future observations. Only training-window statistics are used to scale each fit for numerical stability; forecasts are inverted to case counts. No future-data scaling or splitting occurs.

To modify grid size: add `--search extended`. The extended search may be
significantly slower, and should be run only after validating the quick grid.

## 4. Output files

- `results/statistical_quick/metrics.csv` - per-model metrics for all 20 history/horizon combinations
- `results/statistical_quick/forecasts.csv` - each forecast with date, actual, predicted, and selected orders
- `results/statistical_quick/vs_baselines.csv` - paired RMSE improvement versus EACH predefined Stage 1 baseline (no post-hoc winner selection)
- `results/statistical_quick/candidate_fits.csv` - each fitted candidate, convergence, AICc and diagnostics
- `results/statistical_quick/failures.csv` - combinations that have no acceptable model
- `results/statistical_quick/run_config.json` - complete run settings and completeness status

**Critical QA:** `run_config.json` must show `analysis_status=COMPLETE`, and
`metrics.csv` must show `complete=True` and `n_origins=15` for all rows.
If convergence failures occur, do not compare numbers from unequal test sets.

## 5. Scientific limitations

- These are *restricted* AICc candidate grids with `d=1` (seasonal period `s=7`; `D` is 0 or 1
  depending on candidate), rather than exhaustive hyperparameter tuning. They provide a
  reproducible starting benchmark, not proof that one entire model family wins.
- In-sample AICc selection may not produce optimal short-horizon forecasts.
  Later experiments can use strictly nested rolling validation for order search.
- Model outputs are not artificially clipped at zero. Negative predictions are
  flagged as unphysical for counts, which must be discussed or addressed with a
  prespecified constrained/count-aware alternative.
- There are only 15 forecast origins in this chosen date window. More outbreak
  phases and reporting regimes are needed for strong generalization claims.

## 6. Send back

Upload `metrics.csv`, `vs_baselines.csv`, and `run_config.json` from the FULL
run, along with `failures.csv` if it contains entries. Also paste your
`nvidia-smi` output so the next stage can use the appropriate CUDA environment.
