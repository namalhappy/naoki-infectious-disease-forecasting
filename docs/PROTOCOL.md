# Frozen experimental configurations and scopes

| Source | Evaluation interval | Forecast origins | Histories | Horizons | Notes |
|---|---|---:|---|---|---|
| Japan COVID-19 2020 | 2020-04-01 to 2020-12-31 | 21 | 30/60/90/120 days | 1/3/5/7/14 days | Weekly-spaced origins; separate period |
| Japan COVID-19 2021 | 2021-01-01 to 2021-12-31 | 34 | 30/60/90/120 days | 1/3/5/7/14 days | Weekly-spaced origins; separate period |
| Japan COVID-19 2022 | 2022-03-01 to 2022-10-23 | 15 | 30/60/90/120 days | 1/3/5/7/14 days | Weekly-spaced origins; separate period |
| Global Mpox 2022 daily | 2022-05-01 to 2022-12-31 | 16 original, 77 post-warmup matched all-weekday origins | 30/60/90/120 days | 1/3/5/7/14 days | Retrospective reporting, 7 offset cohorts |
| Global Mpox 2022 weekly | 34 complete Mon–Sun weeks | 24 common origins after 8 weeks | 8 weeks main, 8/12 matched sensitivity | 1/2/3 weeks | Different target; phase strata retrospective |

Neural: RNN, LSTM, Stacked LSTM, autoregressive Seq2Seq; 64 hidden, 7-day input, 200 epochs, batch size 16, Adam learning rate 0.001, weight decay 0.001, seeds 42/123/2026/7/314. Original published 2022 CUDA 13.0, 2020–21 CUDA 13.2. See preserved run_config files.

Statistics: small candidate ARIMA/SARIMA orders selected using training-only AICc, only converged fits. Preserved implementations in `codes/03_run_statistical.py`, `codes/16_stage10_weekly.py`, and `codes/19_stage11_weekly_regimes.py`.

Selector: preliminary recent-error 27-candidate `codes/08_adaptive_selection.py`; conservative 5-candidate `codes/11_conservative_selector.py` with strict matured-target cutoff, cooldown and safety fallback. The latter's 2022 Mpox evaluation is NOT untouched pre-registration.
