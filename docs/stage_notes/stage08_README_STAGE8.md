# Naoki Stage 8 — Conservative evidence-gated forecasting

**Workstation:** Windows, existing `naoki_5090` environment, `E:\JAMSTEC\Colabs\Hoshino\Naoki`.

This package is an **analysis/replay** of completed forecast CSVs. It does **not** retrain a single model, use extra GPU time, install new packages, or alter Stage 1–7 results.

## What is being tested?

Our earlier Stage 7 selector could switch among 27 model/history configurations based on as few as three matured forecast errors. Stage 8 tests a deliberately **conservative** alternative using a fixed, smaller shortlist and explicit safeguards.

**Five predeclared candidates:**

1. `persistence` — Stage 1
2. `seasonal_naive_7` — Stage 1, **default safety anchor**
3. `mean_last_7` — Stage 1
4. `SARIMA_h60` — Stage 2, 60-day training window
5. `RNN_h60` — Stage 3, 60-day training window, **mean of all five trained seeds**

The 60-day history is a fixed compromise between 30 and 120 days; it must not be described as a tested optimal choice. Stage 8 has five candidates, **not** all 27. All model configurations and gates apply unchanged to 2020, 2021, and 2022.

### Fixed decision rule

At forecast origin `t`, and separately for each prediction horizon:

1. Use only previous forecast errors with `target_date < t` (strict: target observation on the same day is **not** eligible).
2. Use up to the eight latest **common** eligible forecast origins for all five candidates; require **five** matured observations before switching.
3. Score each candidate using `sqrt(mean(weight * error²)) + 0.25 * p90(|error|)`, where underprediction has a squared-error penalty multiplier of **1.5**.
4. A challenger must beat the seasonal-naive anchor's score by **at least 15%**, with its 90th-percentile absolute error no more than **110%** of the anchor's, based on these previous forecasts only.
5. Forecast-change guard: relative to the available persistence forecast, a non-naive candidate prediction must be between **one third and three times** the persistence forecast when persistence is at least 25 cases. This gate constrains large changes and may miss genuine outbreak accelerations; measure this tradeoff.
6. To switch between eligible non-anchor models, require another **10%** improvement over the current incumbent and a **two-origin cooldown**. A safety fallback to the naive anchor is not blocked by cooldown.
7. Clip **every candidate** forecast to at least zero before scoring or selecting. Save both raw and clipped values. Previous Stage 7 forecasts were not clipped; the reported comparison includes this policy difference.
8. Produce exploratory rolling-error bands using past selected-model errors; **no formal coverage guarantee** is claimed.

**Critical integrity condition:** Nothing in the selector uses contemporaneous or future *observed* target values. The held-out labels are loaded for retrospective scoring **only after** each decision is made. Forecasts at the same origin were generated in earlier completed experiments with training-only input histories.

The thresholds are engineering hypotheses, **not validated optimal values**. Do not repeatedly tune them on 2020–2022 and then treat those years as a holdout.

## Installation

1. Extract this ZIP **into** `E:\JAMSTEC\Colabs\Hoshino\Naoki`.
2. Do not replace existing files. It creates `codes/stage8_common.py`, `codes/11_conservative_selector.py`, `codes/12_compare_stage8.py` and `tests/test_stage8.py`.
3. From **Anaconda Prompt**:

```cmd
conda activate naoki_5090
cd /d E:\JAMSTEC\Colabs\Hoshino\Naoki
python tests\test_stage8.py
```

No GPU training or new dependencies are necessary (Pandas and NumPy are already installed).

## Fastest option: run all three years with one CMD command

If **all forecast CSVs** are at the default paths below, after activating `naoki_5090` run:

```cmd
run_stage8_all.cmd
```

The batch script checks prerequisites, performs the synthetic unit test, runs 2020/2021/2022 sequentially, and compares the results against Stage 7 if those files are present. Completed results with a `manifest.json` are skipped on re-runs; a partially written output folder will cause a safe refusal rather than silent overwriting. If any paths differ, use the individual commands below (or edit the batch script).

## Run Stage 8 for 2020 and 2021

```cmd
python codes\11_conservative_selector.py --year 2020 --baseline C:\Naoki_runs\2020\baselines\forecasts.csv --statistical C:\Naoki_runs\2020\statistical\forecasts.csv --neural C:\Naoki_runs\2020\neural_5090\forecasts.csv --output-dir C:\Naoki_runs\2020\stage8_conservative
```

```cmd
python codes\11_conservative_selector.py --year 2021 --baseline C:\Naoki_runs\2021\baselines\forecasts.csv --statistical C:\Naoki_runs\2021\statistical\forecasts.csv --neural C:\Naoki_runs\2021\neural_5090\forecasts.csv --output-dir C:\Naoki_runs\2021\stage8_conservative
```

These commands require **existing** Stage 1, Stage 2, and full five-seed Stage 3 `forecasts.csv`. They will refuse to overwrite nonempty Stage 8 output directories.

## Run Stage 8 for 2022

If your 2022 files were copied into the new Naoki project under `results/`, use:

```cmd
python codes\11_conservative_selector.py --year 2022 --baseline results\baselines\forecasts.csv --statistical results\statistical_quick\forecasts.csv --neural results\neural_full\forecasts.csv --output-dir C:\Naoki_runs\2022\stage8_conservative
```

Otherwise substitute the **actual** paths to the three completed 2022 forecast files. Do **not** use `metrics.csv` in place of `forecasts.csv`.

## Matched comparison against Stage 7

Once all three years are complete, run this (one line in CMD):

```cmd
python codes\12_compare_stage8.py --input 2020=C:\Naoki_runs\2020\stage8_conservative --input 2021=C:\Naoki_runs\2021\stage8_conservative --input 2022=C:\Naoki_runs\2022\stage8_conservative --stage7 2020=C:\Naoki_runs\2020\stage7_adaptive\adaptive_forecasts.csv --stage7 2021=C:\Naoki_runs\2021\stage7_adaptive\adaptive_forecasts.csv --stage7 2022=C:\Naoki_runs\2022\stage7_adaptive\adaptive_forecasts.csv --output-dir C:\Naoki_runs\stage8_comparison
```

The comparison script uses **only forecast origins after both strategies have enough matured history**, and measures all strategies on exactly the same targets. It also compares with persistence, seasonal naive, the seven-day mean, SARIMA-60 and RNN-60. Relative skill is computed **within each year and horizon**, not from a pooled absolute RMSE.

If Stage 7 outputs are absent, omit all three `--stage7 YEAR=...` arguments; Stage 8 will still compare with all five fixed models.

## Outputs to upload

For **each year**, from `stage8_conservative/`:

- `decisions.csv` — selected candidates, decision reasons, predictions, errors, and interval diagnostics
- `candidate_trace.csv` — all candidate scores and latest actually observed target date used at each decision
- `strategy_metrics.csv` — all-origin and post-warmup comparisons
- `audit.json` — completeness, switches, counts
- `manifest.json` — frozen settings and SHA-256 checksums of the three input CSV files

From `C:\Naoki_runs\stage8_comparison/`:

- `matched_strategy_metrics.csv`
- `audit.json`

Do not send the large `fixed_forecasts.csv` unless an issue appears; it contains source forecast predictions used for comparison.

## What Stage 8 cannot establish yet

- **No new independent validation** has been run. The 2020, 2021, and 2022 Japanese COVID-19 periods were already inspected and influenced the scientific design. This is exploratory retrospective testing, not a prospective result.
- **No new pathogen** was studied; external Mpox datasets need provenance, data validation, and a matched forecasting protocol. We should run an unchanged Stage 8 policy on an independently prepared pathogen or national-surveillance dataset before claiming generality.
- Restricting jumps may reduce catastrophic error **or** prevent correct predictions of rapid growth. Both effects must be reported.
- The simple empirical uncertainty bands are **not formally calibrated prediction intervals**.
- These experiments use matched forecast origins from retrospective rolling windows. They do not establish general thresholds for detecting pathogen emergence.

## Implementation/test status

The scripts were checked using a synthetic daily-case fixture, with validation of candidate completeness, exact target matching, and strictly prior (`target_date < origin_date`) target information. The matched comparison was also smoke-tested with synthetic Stage 7-format results. The new policy has **not yet been executed against your original Stage 1/2 forecast files**, which are not in the uploaded dataset set.
