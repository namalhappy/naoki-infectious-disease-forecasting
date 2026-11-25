# Naoki Stage 7 — Online adaptive selection and observation-onset study

**Designed for your existing `Naoki/` project on the RTX 5090.** Extract this archive into `E:\JAMSTEC\Colabs\Hoshino\Naoki` (merge `codes/` only; do not replace existing scripts/data/results).

## Scientific objectives

1. **Stage 7A (no GPU training):** Simulate online model selection from already completed predictions. At origin `t`, choose a forecasting configuration based solely on historical forecast errors for targets **already observed by `t`**. Compare against persistence, seasonal naive, 7-day mean, fixed SARIMA-90, and fixed RNN-120 when those candidates are present.
2. **Stage 7B (GPU training):** Use the first 30/60/90/120 daily observations after a declared *surveillance-record start* to make genuine sequential forecasts. **These are different calendar origins**, so forecast differences cannot be attributed to sample size alone. Do not call this proven pathogen-emergence timing.
3. **Stage 7C (no training):** Produce a cross-year descriptive report of adaptive skill without pooling case-count RMSE across years.

**Out of scope until data are available:** independent Mpox benchmarking, prospective transfer, genuine confirmatory hold-out, and guaranteed prediction intervals. Existing 2020–2022 data already informed the choice of candidate set. Therefore findings are exploratory even though the Stage 7A selection rule never uses future target values.

## Requirements

Use the existing `naoki_5090` Conda environment. The new scripts reuse your installed NumPy, Pandas, Statsmodels, and PyTorch; no additional packages are required.

```cmd
conda activate naoki_5090
cd /d E:\JAMSTEC\Colabs\Hoshino\Naoki
```

## A. Prequential online selection, 2020 and 2021

Use the actual Stage 1, Stage 2, and Stage 3 forecast CSVs; **metrics-only files are not enough**.

**2020:**

```cmd
python codes\08_adaptive_selection.py --year 2020 --baseline C:\Naoki_runs\2020\baselines\forecasts.csv --statistical C:\Naoki_runs\2020\statistical\forecasts.csv --neural C:\Naoki_runs\2020\neural_5090\forecasts.csv --output-dir C:\Naoki_runs\2020\stage7_adaptive
```

**2021:**

```cmd
python codes\08_adaptive_selection.py --year 2021 --baseline C:\Naoki_runs\2021\baselines\forecasts.csv --statistical C:\Naoki_runs\2021\statistical\forecasts.csv --neural C:\Naoki_runs\2021\neural_5090\forecasts.csv --output-dir C:\Naoki_runs\2021\stage7_adaptive
```

If `--statistical` or `--baseline` files are not on the new workstation, **copy the existing `forecasts.csv` files from the old workstation**. Re-running 03 or 02 is possible, but avoid a path substitution using `metrics.csv`.

For 2022, substitute your existing 2022 baseline, statistical, and five-seed neural `forecasts.csv` paths with `--year 2022`. The 2022 neural directory may still be `results\neural_full`, not `neural_5090`.

### Stage 7A outputs

- `adaptive_forecasts.csv` — prediction, chosen candidate, as-of data counts, interval bounds, underprediction indicators
- `selection_trace.csv` — every candidate's historical error score and **latest target date used** (auditable for leakage)
- `strategy_metrics.csv` — MAE, RMSE, bias, underprediction rate, and empirical interval coverage, separately for *all origins* and *after warmup*, using identical targets for comparator strategies
- `audit.json` — completeness checks and parameters

**Selection details:** A model is eligible when it has at least three matured past forecasts for the same horizon. The selector uses MAE on the latest eight such origins; otherwise it uses persistence. Neural seed forecasts are **averaged**, not used as five extra test cases. Empirical prediction bands use recent *previously selected* model absolute errors; calibration is delayed until target observations become available. They are descriptive, not guaranteed conformal intervals under epidemic nonstationarity.

**Optional non-negative-clipped sensitivity run** (separate folder): append `--clip-zero` and change `--output-dir` to e.g. `stage7_adaptive_clipped`.

## B. True limited-observation study (GPU)

First do a small CPU/GPU smoke test with a **separate** output directory:

```cmd
python codes\09_run_onset.py --episode-start 2020-01-16 --end 2020-06-30 --prefixes 30 60 --max-prefixes 1 --models RNN --seeds 42 --epochs 3 --device cuda --output-dir C:\Naoki_runs\onset_smoke_5090
```

Then run the full model family:

```cmd
python codes\09_run_onset.py --episode-start 2020-01-16 --end 2020-06-30 --prefixes 30 60 90 120 --models RNN LSTM StackedLSTM Seq2Seq --seeds 42 123 2026 7 314 --epochs 200 --device cuda --output-dir C:\Naoki_runs\onset_2020_5090 --resume
```

`--resume` accepts an identical experimental configuration; it does not merge incompatible CUDA/PyTorch runs. This experiment has four specified forecast origins (after 30, 60, 90, and 120 observed days). At each origin it fits 3 simple baselines, 2 statistical methods, and the 4 neural architectures with 5 seeds. It saves `forecasts.csv`, `onset_summary.csv`, `run_config.json` and diagnostic/failure files.

**Critical interpretation:** 2020-01-16 is the first available date in the supplied Japanese MHLW CSV. This is an *observation-record start*, not proof of pathogen emergence. Four prefix-specific observations are not four independent outbreaks. To make a generalized claim about onset learning, we will need carefully defined additional episodes/regions or independent pathogens.

## C. Compare completed Stage 7A runs across years

```cmd
python codes\10_stage7_crossyear.py --inputs C:\Naoki_runs\2020\stage7_adaptive C:\Naoki_runs\2021\stage7_adaptive --output-dir C:\Naoki_runs\stage7_comparison
```

After you have also run 2022 Stage 7A, append its output folder after the `--inputs` flag.

## Send back

Upload `adaptive_forecasts.csv`, `strategy_metrics.csv`, `audit.json` for 2020 and 2021, plus `onset_summary.csv` and `run_config.json` from the onset experiment. If any command errors, send the complete console traceback. We will evaluate whether online model selection really beats fixed baselines **without hindsight**.
