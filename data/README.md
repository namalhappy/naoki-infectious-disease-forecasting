# Data provenance and excluded raw inputs

## Original-source data NOT included

- `data/COVID-19/newly_confirmed_cases_daily.csv` (original historical Japan MHLW daily cases; column names `Date`, `ALL`). Obtain and preserve the original file used for the manuscript. Keep dates and values unchanged; report its SHA-256.
- `data/Mpox/raw/owid_monkeypox_snapshot.csv` (full archived WHO-derived OWID snapshot). Original source recorded as `https://raw.githubusercontent.com/owid/monkeypox/main/owid-monkeypox-data.csv`; **DO NOT expect downloading HEAD today to reproduce the exact November 2026 version**. The archived raw SHA-256 is stored in `provenance/mpox_world_2022_qc.json`. Ask the authors for the historical snapshot if needed.
- Some baseline/statistical **forecast-level** CSVs used in the adaptive-selection work are still only present on the authors' workstations. The published metrics, traces, matched forecasts and source scripts are included here, but not every raw fitting output is available in this package.

## Published processed observations and forecasts

`processed/mpox_world_2022_daily_reported_cases.csv` contains the processed daily case counts used for the reporting and weekly experiments. It is a **retrospectively revised** series, *not* a real-time historical vintage. The SHA-256 value of the original downloaded archive is documented separately. `paper/analysis/inputs/` and `results/published/` provide archived forecast-level and summary outputs used for the manuscript.

## How to add source files locally

1. Place `newly_confirmed_cases_daily.csv` under `data/COVID-19/`.
2. Place the exact OWID snapshot under `data/Mpox/raw/`.
3. Run `python scripts/check_repository.py` and inspect the source-file hash report.
4. Do **not** push additional raw data publicly until redistribution rights and privacy are checked.
