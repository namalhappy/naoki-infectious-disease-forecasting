# Naoki Stage 11 — Final weekly regime evaluation

## Purpose
Finish the narrowly targeted weekly Mpox sensitivity experiment. Stage 10's weekly analysis covered 12 origins during the declining phase (Sep–Dec 2022). Stage 11 fixes the previously examined 8-week ARIMA specification and expands backtesting to all 24 weekly forecast origins available after eight complete history weeks and with three future weeks observed. A new simple, **trend-aware** baseline is also tested.

## Run from the Naoki project root (Windows CMD)

```bat
conda activate naoki_5090
cd /d E:\JAMSTEC\Colabs\Hoshino\Naoki
python codes\19_stage11_weekly_regimes.py --weeks-csv results\stage10_preflight\complete_weeks.csv --output-dir results\stage11_final_regimes
```

The script reads existing `complete_weeks.csv` from Stage 10 and writes:

- `weekly_regime_forecasts.csv`: every origin, target, model, training window and horizon
- `weekly_regime_metrics.csv`: fixed 8-week history, retrospectively described growth/turning/decline strata
- `weekly_overall_metrics.csv`: fixed 8-week history over 24 common origins
- `weekly_matched_history_sensitivity.csv`: comparison of 8 versus 12 weeks over common subset of 20 origins
- `audit.json`: inputs, candidate models, phase labeling, checks and limitations

## Frozen methods

- Weekly target: nonoverlapping Monday–Sunday sum of reported new cases; partial calendar weeks excluded.
- Prediction origins: weekly; train only on preceding complete weeks.
- Primary history: **8 weeks**, evaluated at all 24 eligible common forecast origins.
- Horizons: 1, 2, 3 weeks ahead; *individual* target-week totals rather than cumulative multiweek totals.
- Models: persistence; mean of last 4 observed weeks; local linear trend (latest observation plus h times change between last-two and previous-two averages, divided by 2); ARIMA orders p,d,q in {0,1}, fit on the training window only, with converged candidate selected by AICc.
- Nonnegative clipping applies to all model forecasts.
- Secondary matched-history sensitivity: 8 vs 12 weeks using the same 20 origins. Never compare RMSE of unequal origin sets as a causal effect of history length.
- Growth/turning/decline labels use the **retrospectively observed** global peak (week ending 2022-08-14), with turning point ±2 weekly origin dates. Labels are strictly for descriptive stratification and are not passed to any forecasting model.

## Scientific cautions

1. The 8-week ARIMA configuration was examined in Stage 10, so this is exploratory retrospective work, not an untouched confirmatory holdout.
2. Five growth and five turning origins are insufficient to support universal claims about forecasting during these phases.
3. Some 2- or 3-week target dates cross phase boundaries; the phase label describes the *forecast issuance date*.
4. WHO/OWID cases are retrospectively revised and may not represent what was available to forecasters on the historical issue dates.
5. Daily and weekly RMSE units differ; do not directly compare them.
6. Original manuscript figures and claims must be revised if they describe the new experiments as 3D multivariate or truly novel-pathogen predictions.

## Verification performed here

The script was run on the user's uploaded `qc_daily.csv`, aggregated into 34 complete Monday–Sunday weeks. All result CSVs and the audit are included in the package under `results/` for comparison. Re-running with the identical archived dataset should reproduce them to numerical tolerance for a compatible statsmodels version.
