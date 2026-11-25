# Reproducibility and evidence levels

## Level A: Figures, tables and exploratory uncertainty (works from this archive)

From repository root, after installing `requirements.txt`:

```bash
python scripts/reproduce_paper.py
```

This rebuilds Figures 1–9 and Supplementary Tables S1–S10 from preserved CSV-level measurements in `paper/analysis/inputs/` and `paper/analysis/figure_inputs/`. No training or network download is needed. CSV inputs represent the *archived observed outputs*, not newly generated results.

## Level B: Synthetic implementation tests (works from this archive)

```bash
python scripts/run_tests.py
```

Stage 7–10 synthetic tests exercise temporal eligibility, dataset schema, candidate completeness, and matching. They do not substitute for an independent code or surveillance-data audit.

## Level C: Full refitting (requires omitted original files and compatible environment)

Run source audit, baseline, statistical, and neural stages in order:

```bash
python codes/01_audit_data.py
python codes/02_run_baselines.py --source mhlw --start 2022-03-01 --end 2022-10-23 --output-dir results/runs/2022/baselines
python codes/03_run_statistical.py --source mhlw --start 2022-03-01 --end 2022-10-23 --baseline-forecasts results/runs/2022/baselines/forecasts.csv --output-dir results/runs/2022/statistical
python codes/04_run_neural.py --source mhlw --start 2022-03-01 --end 2022-10-23 --seeds 42 123 2026 7 314 --epochs 200 --device auto --baseline-forecasts results/runs/2022/baselines/forecasts.csv --output-dir results/runs/2022/neural --resume
```

The above starts from the original MHLW file at `data/COVID-19/newly_confirmed_cases_daily.csv`. Without the exact source file, a new retrieval may not match the manuscript. For the 2020 and 2021 date ranges, consult `docs/PROTOCOL.md`. Reproducing the Mpox full model training requires the exact archived OWID raw source and `codes/13_prepare_mpox.py`; do not silently substitute a newer revised snapshot.

These scripts were developed sequentially; they are not a single version-pinned, end-to-end fully automated public pipeline. Some stage runners in `docs/historical_windows_runners` have local Windows paths and are included for provenance only. PyTorch/CUDA version may affect bitwise reproducibility, even with identical seeds.

## Claims and limits

- Retrospective, exploratorily examined COVID-19 and Mpox records; no prospective or independent pre-registered external holdout.
- Forecasts are daily *reported cases* and weekly *reported totals*, not infections by onset.
- Five model seeds are not five independent forecast-origin replicates.
- Moving-block bootstrap intervals are exploratory and not multiplicity-adjusted.
- Weekly and daily RMSE are different outcome units.
- Stage 8 model choice was informed by earlier stages. Do not claim operational superiority.

See `docs/MISSING_FOR_FULL_REPRODUCTION.md` for exact files needed to certify a full retraining release.

## Level B2: Recompute weekly Mpox analysis using the archived 245-day case series

```bash
python scripts/reproduce_weekly_from_archive.py
```

This reconstructs the original Stage 9 MHLW-schema adapter **byte-for-byte** (with Windows CRLF line endings) from the published 245-day processed Mpox series. The adapter SHA-256 matches the original recorded `69191d0b3bb27028f773ca1e4bc6684ace2391b3565b26ced4121fd2f702f78d`. It then recalculates the Stage 10 weekday preflight and Stage 11 phase-spanning weekly forecast results using current installed statsmodels, checking final RMSE/MAE against the archived values within numerical tolerance. This is the **processed-series** reproducibility level: it does not recreate the original full WHO/OWID source-download bytes or prove what was reported in real time in 2022.
