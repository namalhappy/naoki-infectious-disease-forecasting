# Naoki — outbreak forecasting, clean experimental rebuild

## Project layout

    Naoki/
      codes/
        00_check_environment.py
        01_audit_data.py
        02_run_baselines.py
        common.py
      data/
        COVID-19/     <-- PUT THE ORIGINAL CSV FILES HERE (not included)
      results/       <-- generated QC reports and test predictions
      models/        <-- future PyTorch model checkpoints
      requirements_stage1.txt

## Windows CMD: step 0

```bat
cd /d "C:\path\to\Naoki"
conda create -n naoki_forecasting python=3.11 -y
conda activate naoki_forecasting
python -m pip install -r requirements_stage1.txt
python codes\00_check_environment.py
```

Stage 1 does not require PyTorch or CUDA. GPU model setup is a separate step.

## Step 1: inspect data before any training

```bat
python codes\01_audit_data.py
```

Outputs: `results/audit/csv_inventory.csv`, `mhlw_summary.json`, `jhu_summary.json`, `jp_summary.json` (or source error files). Examine missing/negative/deduplicated dates before modeling.

## Step 2: compare transparent baselines

```bat
python codes\02_run_baselines.py --source mhlw --start 2022-03-01 --end 2022-10-23
```

Outputs: `results/baselines/forecasts.csv`, `results/baselines/metrics.csv`.

If the chosen time period contains negative revisions, missing days, or missing values, **the experiment intentionally stops**. Do not interpolate with future observations or silently clip data to force the benchmark to run. Review the QC report and agree upon a documented causal data-cleaning policy first.

## Evaluation contract

- Observations are daily incident confirmed cases, not cumulative cases.
- All candidate history lengths (30,60,90,120 d) are assessed on the **same** weekly-spaced forecast origin dates.
- For any origin t and horizon h, predictions use data **on or before t only**; target is t+h.
- No random splitting, global min/max normalization, or future-looking interpolation.
- Horizon-specific metrics are measured on out-of-sample targets only.
- The persistence, weekly seasonal-naive and trailing-7-day mean forecasts are *starting controls*. SARIMA and deep learning benchmarks follow after this step.
- This is an initial retrospective comparison of historical outbreak regimes; do not label it an operational deployment test.

## Data provenance

The original legacy code loaded:
- `newly_confirmed_cases_daily.csv` (MHLW, `Date` and `ALL`)
- `time_series_covid19_confirmed_global.csv` (JHU, Japan cumulative series)
- `JP.csv` (Google COVID-19 Open Data)

The loaders check that these sources contain the expected columns. Do not combine them as if they were the same surveillance system without source-to-source reconciliation.

## Please return

Upload `results/audit/csv_inventory.csv` and `results/baselines/metrics.csv` after they run, along with any error text. Next stage: corrected ARIMA/SARIMA and GPU training pipeline.
