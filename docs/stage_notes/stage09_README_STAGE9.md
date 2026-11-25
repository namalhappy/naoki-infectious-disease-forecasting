# Naoki Stage 9 — Frozen external Mpox validation

## Research question

Does the **unchanged Stage 8 conservative selector** improve accuracy or reduce severe underprediction on a different pathogen (2022 mpox), relative to its **five predeclared fixed candidates**? Negative results are scientifically valuable. **Do not tune the selector, forecast histories, case-count transformations, or sample period after reading Mpox test results and then call the same Mpox data an independent holdout.**

### Frozen choices

- **Primary series:** OWID's WHO-derived *unsmoothed daily reported new confirmed cases*, `location=World`, `date=2022-05-01..2022-12-31`. Do not use seven-day smoothed values as ground truth. World is an aggregate reporting process, not an independent national surveillance system.
- **History windows:** 30, 60, 90, 120 days. **Forecast horizons:** 1, 3, 5, 7, 14 days. **Origin spacing:** 7 days. Use the same common-origin evaluation protocol as Stages 1–3.
- **Models:** unchanged Naoki scripts: persistence, seasonal naive, seven-day moving mean, AICc-selected ARIMA and SARIMA, RNN/LSTM/StackedLSTM/Seq2Seq. Neural seeds `42 123 2026 7 314`, 200 epochs, 7-day input, 64 hidden units, fixed original hyperparameters. Do not change settings in response to Mpox results.
- **Stage 8 candidate list:** `persistence`, `seasonal_naive_7`, `mean_last_7`, `SARIMA_h60`, and five-seed-ensemble `RNN_h60`. The Stage 8 implementation in `codes/11_conservative_selector.py` must be **unchanged**. Frozen risk and switching thresholds are checked by Stage 9's reporting script.
- **Main comparison:** Stage 8 vs seasonal naive, using exactly the **same post-warmup forecast origins**. Report comparisons with every other fixed candidate separately, and RMSE/MAE, severe-underprediction count, switching count, and interval coverage. Negative predictions are uniformly zero-clipped for *all five Stage 8 candidates* as in the existing Stage 8 implementation.

## Source / important caveats

The OWID mpox GitHub CSV is WHO-derived and includes `location`, `date`, `new_cases`, and `total_cases`. Its repository states that the legacy CSV no longer powers the current OWID Mpox Explorer, although it continues to be updated. The current OWID ETL dataset is recommended for future updates. The initial Stage 9 adapter deliberately uses the verified schema of the legacy CSV, but archives the **exact downloaded bytes** and SHA-256 checksum. The raw CSV and publication date/revision limitations must be disclosed. The source is **retrospective**, not a historically preserved 2022 real-time forecast vintage; record revisions may encode information that became available later. We therefore assess retrospective forecasting under limited histories, **not prospective surveillance skill**.

- Repository: https://github.com/owid/monkeypox
- Source CSV: https://raw.githubusercontent.com/owid/monkeypox/main/owid-monkeypox-data.csv
- Current alternative ETL: https://catalog.ourworldindata.org/explorers/who/latest/monkeypox/monkeypox.csv
- Data and methodology: https://ourworldindata.org/mpox

Never interpret dates missing from the source as **zero cases**. Weekly revisions or irregular reporting may make the source unsuitable for raw daily forecasting. If QC fails, **stop and share the QC report**, rather than fixing dates, filling zeros, smoothing, or changing the period opportunistically. A revised choice requires a new, explicitly documented protocol and no retroactive claim of untouched validation. Long runs are prohibited until QC is READY.

## Environment and installation

Requires the **existing** `naoki_5090` Conda environment and the existing Naoki scripts in `codes/`:
`02_run_baselines.py`, `03_run_statistical.py`, `04_run_neural.py`, `11_conservative_selector.py`, `stage8_common.py`.

Extract this Stage 9 ZIP into `E:\JAMSTEC\Colabs\Hoshino\Naoki`, preserving the prior code. It adds two new Python scripts and two CMD launchers, plus synthetic tests; it does **not** replace earlier files.

In Anaconda Prompt:

```cmd
conda activate naoki_5090
cd /d E:\JAMSTEC\Colabs\Hoshino\Naoki
python tests\test_stage9.py
run_stage9_preflight.cmd
```

If download fails, manually download the exact source CSV URL above using a browser, save it at `data\Mpox\raw\owid_monkeypox_snapshot.csv`, then run:

```cmd
python codes\13_prepare_mpox.py --input-csv data\Mpox\raw\owid_monkeypox_snapshot.csv --location World --start 2022-05-01 --end 2022-12-31 --output-dir data\Mpox\prepared\World_2022
```

**STOP and inspect `data\Mpox\prepared\World_2022\qc.json` and `qc_daily.csv`.** The QC checks missing calendar days, NA values, negative revisions, duplicates, non-integer counts, and sample sufficiency. It preserves the source file and creates:

```text
Naoki/
  codes/13_prepare_mpox.py
  codes/14_stage9_report.py
  data/Mpox/raw/owid_monkeypox_snapshot.csv
  data/Mpox/prepared/World_2022/
    qc.json
    qc_daily.csv
    mpox_daily.csv
    mhlw_adapter/newly_confirmed_cases_daily.csv
```

**`mhlw_adapter` is only a schema adapter** for the legacy `--source mhlw` loader, not an assertion that these data come from Japan's Ministry of Health. Results must be labeled **mpox World 2022** in every figure or table.

## Full run — only after passing QC

```cmd
run_stage9_full.cmd
```

The batch executes: existing Stage 1 baselines → existing Stage 2 ARIMA/SARIMA → existing Stage 3 five-seed neural forecasts on CUDA → **unaltered** Stage 8 selector → Stage 9 matched report. Outputs are stored under `C:\Naoki_runs\mpox_world_2022`. It stops if statistical or neural evaluation is incomplete. `--resume` is used for the neural fit. The batch reuses existing outputs; do not replace an input CSV silently and then reuse older results. For a new data snapshot, create a **new output directory** and keep the old one intact. GPU training may be substantial. First perform the short unit test and dataset preflight.

To resume *only the neural stage*, after baselines and statistical models are complete:

```cmd
python codes\04_run_neural.py --source mhlw --data-dir data\Mpox\prepared\World_2022\mhlw_adapter --start 2022-05-01 --end 2022-12-31 --seeds 42 123 2026 7 314 --epochs 200 --device cuda --baseline-forecasts C:\Naoki_runs\mpox_world_2022\baselines\forecasts.csv --output-dir C:\Naoki_runs\mpox_world_2022\neural_5090 --resume
```

You must retain the identical RTX 5090 PyTorch/CUDA environment to resume, or the original version check will correctly refuse.

## Stage 9 outputs to upload

**First:** `data\Mpox\prepared\World_2022\qc.json`. If QC is BLOCKED, send `qc_daily.csv` too, and **do not start GPU training**.

After the full run, upload:

1. `C:\Naoki_runs\mpox_world_2022\report\matched_strategy_metrics.csv`
2. `...\report\paired_rmse_comparisons.csv`
3. `...\report\audit.json`
4. `...\stage8_frozen\decisions.csv` and `manifest.json`
5. `...\statistical\run_config.json` and `...\neural_5090\run_config.json`

**Limitations:** This is an external-*disease* validation, not verified real-time replication. No model selection is tuned on Mpox results; differences in source reporting, missingness, retrospectively revised records, World aggregation, and few post-warmup origins limit the conclusions. Block-bootstrap intervals are exploratory and are not a formal significance claim.
