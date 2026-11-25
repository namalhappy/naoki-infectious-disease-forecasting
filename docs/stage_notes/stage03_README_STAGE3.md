# Naoki Stage 3: RNN, LSTM, Stacked LSTM, Seq2Seq

This package adds `codes/04_run_neural.py`. Extract it into your existing `Naoki` directory, preserving the existing `codes/common.py` and `codes/02_run_baselines.py` from Stage 1. No datasets or prior files are overwritten.

## GPU installation (Windows, existing naoki_forecasting environment)

1. `conda activate naoki_forecasting`
2. `nvidia-smi` (confirm NVIDIA GPU driver)
3. Install the **official PyTorch CUDA build** for Windows/Python 3.11 and your driver, using the selector at https://pytorch.org/get-started/locally/ . Choose the CUDA 13.0 build if your NVIDIA driver supports it; otherwise choose a compatible supported CUDA wheel. Do not use a CPU-only wheel for GPU training. We need torch only; torchvision/torchaudio are unnecessary.
4. `python codes\\05_check_gpu.py`

If a CUDA build cannot be installed yet, you can smoke-test with an existing CPU-only PyTorch installation (`--device cpu`). The script warns when GPU acceleration is unavailable.

## Run a fast correctness smoke test

`python codes\\04_run_neural.py --models RNN LSTM StackedLSTM Seq2Seq --histories 30 60 --seeds 42 --epochs 5 --max-origins 2 --device auto --output-dir results\\neural_smoke`

This smoke test is for installation/logic only and is **not** a research result.

## Pilot: one initialization seed, all origins

`python codes\\04_run_neural.py --models RNN LSTM StackedLSTM Seq2Seq --histories 30 60 90 120 --seeds 42 --epochs 200 --device auto --output-dir results\\neural_pilot`

## Complete planned multi-seed evaluation

`python codes\\04_run_neural.py --models RNN LSTM StackedLSTM Seq2Seq --histories 30 60 90 120 --seeds 42 123 2026 7 314 --epochs 200 --device auto --output-dir results\\neural_full`

Use `--resume` **only** with exactly the same arguments and output folder if an evaluation is interrupted. Different epochs or seeds require a new folder.

## Dataset, forecast, and leakage protocol

- Japan MHLW `newly_confirmed_cases_daily.csv`, March 1–October 23, 2022; 15 origin dates (every 7 days), exactly as Stage 1 and Stage 2.
- Histories of 30/60/90/120 daily observations; a 7-day input window; direct 14-output heads for RNN/LSTM/Stacked LSTM and an autoregressive encoder-decoder for Seq2Seq.
- Predictions for horizons 1, 3, 5, 7, 14 use steps from the same 14-day predictive vector.
- In-window training targets after the forecast origin are never used. Each training example's target-mask uses only labels inside the available history.
- Per-origin, training-only mean/std normalization.
- Hyperparameters fixed in advance and 200 training epochs; no test-based early stopping or model selection.
- Raw predictions are retained, even if negative, for fair comparison with Stage 2. Non-negative postprocessing must be applied consistently to *all* models in a separate analysis.
- Important: this initial study is **univariate Japan COVID-19**. It does not reproduce the original manuscript's 3D-1D infection/recovery/death experiment or its Mpox results. Those require a separate second phase.
- Overlapping rolling test windows and repeated random seeds are **not** independent experimental units. Avoid unadjusted p-values based on the total seed-pooled forecast rows.

## Outputs

`results/neural_pilot/forecasts.csv`: one observed vs predicted comparison per origin, model, history, horizon, and seed.

`metrics.csv`: pooled metrics (for descriptive comparison only).

`metrics_by_seed.csv`: per-seed metrics for variability analysis.

`training_log.csv`: last-batch loss, window count, number of parameters, normalization and runtime.

`failures.csv`: errors, if any.

`run_config.json`: full settings and completeness.

## Please upload after the pilot

`run_config.json`, `metrics.csv`, `metrics_by_seed.csv`, and `training_log.csv` plus `failures.csv` if present.
