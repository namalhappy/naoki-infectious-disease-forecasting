# Naoki Stage 10 — Mpox weekday-robust backtesting and weekly sensitivity

## Purpose

Address two weaknesses of Stage 9: (a) all forecast origins were Sundays, and (b) strong day-of-week administrative reporting patterns confound daily outbreak forecasting. The code **does not change or tune the predeclared Stage 8 selection rule** or neural hyperparameters. Stage 10 is retrospective exploratory sensitivity analysis on the same already-examined Mpox surveillance snapshot. **It is not another independent holdout.**

## Required existing project

Extract this ZIP directly into `E:\JAMSTEC\Colabs\Hoshino\Naoki`, merging its `codes/` and `tests/` folders. Keep earlier Stage 1–3, 8, and 9 scripts as they are. In particular, this package expects:

- `codes/02_run_baselines.py`
- `codes/03_run_statistical.py`
- `codes/04_run_neural.py`
- `codes/11_conservative_selector.py` and `codes/stage8_common.py`
- `data/Mpox/prepared/World_2022/qc.json`, `mpox_daily.csv`, `mhlw_adapter/newly_confirmed_cases_daily.csv`
- `naoki_5090` Conda environment with pandas, NumPy, statsmodels, and CUDA-enabled PyTorch.

No fresh data download occurs. We check the previously archived raw/adapter SHA-256 values before analyses. If raw files have been moved, the adapter checksum is still mandatory, and the audit will disclose provenance limitations.

## 1 — Start with non-GPU preflight and weekly sensitivity

```cmd
conda activate naoki_5090
cd /d E:\JAMSTEC\Colabs\Hoshino\Naoki
run_stage10_preflight.cmd
```

This runs synthetic tests, verifies the frozen snapshot, writes seven weekday origin cohorts to `results/stage10_preflight/origin_plan.csv`, and writes complete Monday–Sunday weekly totals to `results/stage10_preflight/complete_weeks.csv`. On the validated 245-day Stage 9 series, the expected plan contains **112 distinct origins: 16 per weekday**, and **34 complete weeks**; **two partial weeks** are discarded. It then performs a separate **weekly-total** forecasting experiment (CPU) and writes `results/stage10_weekly/weekly_metrics.csv`. You can inspect its results before beginning GPU work.

The weekly-total experiment uses common forecast origins, training histories of 8, 12, 16 and 20 **complete weeks**, and 1-, 2-, and 3-**week** horizons. It compares the previous week's total, the mean of the last four weekly totals, and a constrained training-only AICc-selected ARIMA model. No neural model is trained on this ~34-week sample. Do not compare weekly-total RMSE directly to daily-case RMSE because the prediction target has different units and temporal resolution. The weekly models are **new sensitivity baselines**, not the unchanged Stage 8 candidate models.

**First files to share:** `results/stage10_preflight/audit.json`, `results/stage10_preflight/weekday_reporting.csv`, `results/stage10_weekly/weekly_metrics.csv`, and `results/stage10_weekly/audit.json`.

## 2 — Cheap daily baseline across weekdays (optional)

```cmd
run_stage10_daily_baselines.cmd
```

This creates seven separate cohort folders under `C:\Naoki_runs\mpox_world_2022\stage10_weekdays`, each using the original baseline script at a different weekday origin. It does not use the GPU. If baseline files are already present, it checks that their forecast-origin dates match the frozen plan before skipping them.

## 3 — Full seven-weekday sensitivity after reviewing preflight

```cmd
run_stage10_daily_full.cmd
```

The runner repeats **unchanged** statistical, 5-seed neural and frozen Stage 8 selection for seven 7-day-spaced cohorts. It keeps `--step 7` in each cohort and shifts the initial data slice by offset `0 ... 6` days. **This is deliberate:** the Stage 8 `lookback=8` parameter means eight *weekly* decisions as in Stage 9. Running a single model with `--step 1` would change this to eight *daily* decisions and would therefore test a different selection policy. Shifting the start by up to six days does slightly change the earliest available training history; this is documented.

Each cohort has 16 origins, so the full seven-cohort neural experiment contains **8,960 fits** (7 cohorts × 16 origins × 4 histories × 4 architectures × 5 seeds). Each cohort has its own folder, and the neural script uses `--resume` with identical configurations to handle interruptions. On another PyTorch/CUDA version, do not resume a partially completed cohort with incompatible software. Avoid editing or overwriting Stage 9 original outputs; the Stage 10 results are isolated.

Typical cohort folders:

```
C:\Naoki_runs\mpox_world_2022\stage10_weekdays\
    offset_0_sunday\baseline\
    offset_0_sunday\statistical\
    offset_0_sunday\neural\
    offset_0_sunday\selector\
    offset_1_monday\...
    ...
    offset_6_saturday\...
```

The runner can be restricted to a single offset for an incremental real-data test:

```cmd
python codes\17_stage10_weekday_runner.py --offsets 1
```

Preview its commands without training:

```cmd
python codes\17_stage10_weekday_runner.py --dry-run
```

After all seven cohorts are complete, the batch invokes `codes/18_stage10_weekday_report.py`. It enforces exact matched origin/target pairs across the 6 strategies, dataset truth, preserved input hashes, full weekday coverage, and strict historical eligibility of selection scores. It produces:

- `stage10_report/pooled_strategy_metrics.csv`
- `stage10_report/weekday_strategy_metrics.csv`
- `stage10_report/matched_forecasts.csv`
- `stage10_report/decision_counts.csv`
- `stage10_report/audit.json`

**Second files to share after full run:** `C:\Naoki_runs\mpox_world_2022\stage10_report\pooled_strategy_metrics.csv`, `weekday_strategy_metrics.csv`, `audit.json`.

## Scientific interpretation and limits

1. All seven daily weekday cohorts together test if the Sunday-only ranking was misleading. **Multiple neighboring forecast targets and horizon-wise comparisons are not independent.** Do not compute naïve p-values from the number of rows. Compare RMSE, MAE and severe underprediction by weekday and horizon; leave strong inferential claims for an external prospective archive and block-aware uncertainty analyses.
2. The weekly-total study tests whether model rankings depend on administrative daily reporting, **but it is a different prediction problem**. Only full nonoverlapping weeks are used; weekly forecast origins do not use any observations from the target week.
3. Daily Stage 8 model selection remains anchored to seasonal naive using its frozen five-model pool, thresholds, calendar cadence, and nonnegative clipping. All target dates in candidate calibration must be strictly earlier than forecast origins. This respects time ordering but retrospective source revisions still prevent a genuine real-time operational claim.
4. **No hyperparameter or candidate selection from Stage 10 results should be described as externally validated on the same Mpox data.** Country-level replication and/or a real-time-vintage dataset remain future requirements.
