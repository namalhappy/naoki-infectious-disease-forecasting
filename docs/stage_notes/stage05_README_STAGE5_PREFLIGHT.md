# Naoki Stage 5: preflight for additional historical periods

This package adds `codes/07_preflight_periods.py` to the current Naoki project without modifying any existing scripts.

In Anaconda Prompt / CMD, run from your existing `Naoki` root:

```cmd
conda activate naoki_forecasting
python codes\07_preflight_periods.py
```

The script checks the Japanese MHLW daily-case series for three periods: 2020-04-01 through 2020-12-31, 2021-01-01 through 2021-12-31, and the existing 2022 reference period. It checks missing dates, duplicate dates, non-finite values, negative cases, and the number of forecast origins that could be evaluated with the existing 120-day maximum history and 14-day maximum horizon.

It writes `results/stage5_preflight/period_qc.csv` and **does not change original data**. A nonzero return code means at least one proposed window fails QC; inspect and discuss the reason rather than blindly processing bad data.

These windows test generalization across different **time periods for the same pathogen and country**, not across independent pathogens. For genuinely early-outbreak prediction, we must subsequently redesign origin scheduling: the current common-origin protocol first evaluates forecasts after 120 observed days and uses 30-day rolling history from later periods. That does not itself simulate the first 30 days of an outbreak.

The older `failures.csv` contains Windows file replacement errors in a Google Drive-synced folder, not evidence of neural model divergence. For large new runs, keep results on a nonsynced local SSD directory, e.g., `C:\Naoki_runs\neural_2020`, then copy finished outputs to `Naoki/results`.
