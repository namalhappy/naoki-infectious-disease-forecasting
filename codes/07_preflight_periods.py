"""Naoki Stage 5: inspect independent temporal validation periods before rerunning models.

Run from Naoki root: python codes/07_preflight_periods.py
Uses the existing codes/common.py and never modifies input data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from common import get_infection_series

DEFAULT_PERIODS = [
    ('japan_2020', '2020-04-01', '2020-12-31'),
    ('japan_2021', '2021-01-01', '2021-12-31'),
    ('japan_2022_reference', '2022-03-01', '2022-10-23'),
]


def check_period(s: pd.Series, name: str, start: str, end: str,
                 max_history: int, max_horizon: int, step: int) -> dict:
    desired = pd.date_range(start, end, freq='D')
    portion = s.loc[start:end].sort_index()
    unique_dates = pd.DatetimeIndex(portion.index.unique())
    missing_dates = desired.difference(unique_dates)
    duplicate_entries = int(portion.index.duplicated(keep=False).sum())
    values = pd.to_numeric(portion, errors='coerce').to_numpy(dtype=float)
    invalid = ~np.isfinite(values)
    negative = np.isfinite(values) & (values < 0)
    n_origins = len(range(max_history - 1, len(desired) - max_horizon, step))
    first_origin = (desired[max_history - 1].date().isoformat()
                    if len(desired) >= max_history + max_horizon else '')
    last_origin = ''
    if n_origins > 0:
        last_idx = max_history - 1 + (n_origins - 1) * step
        last_origin = desired[last_idx].date().isoformat()
    ready = (len(portion) == len(desired)
             and len(missing_dates) == 0
             and duplicate_entries == 0
             and int(invalid.sum()) == 0
             and int(negative.sum()) == 0
             and n_origins > 0)
    return {
        'period': name, 'start': start, 'end': end,
        'calendar_days': len(desired), 'observed_rows': len(portion),
        'missing_dates': len(missing_dates),
        'first_missing_date': str(missing_dates[0].date()) if len(missing_dates) else '',
        'duplicate_date_rows': duplicate_entries,
        'nonfinite_or_missing_values': int(invalid.sum()),
        'negative_case_values': int(negative.sum()),
        'n_forecast_origins_if_clean': n_origins,
        'first_forecast_origin_if_clean': first_origin,
        'last_forecast_origin_if_clean': last_origin,
        'ready_for_current_pipeline': ready,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='mhlw', choices=['mhlw', 'jhu', 'jp'])
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--output', type=Path,
                        default=Path('results') / 'stage5_preflight' / 'period_qc.csv')
    parser.add_argument('--max-history', type=int, default=120)
    parser.add_argument('--max-horizon', type=int, default=14)
    parser.add_argument('--step', type=int, default=7)
    args = parser.parse_args()
    if min(args.max_history, args.max_horizon, args.step) < 1:
        parser.error('All history, horizon, and step settings must be positive integers')
    series = get_infection_series(args.source, args.data_dir)
    rows = [check_period(series, name, start, end,
                         args.max_history, args.max_horizon, args.step)
            for name, start, end in DEFAULT_PERIODS]
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    columns = ['period', 'calendar_days', 'missing_dates', 'duplicate_date_rows',
               'nonfinite_or_missing_values', 'negative_case_values',
               'n_forecast_origins_if_clean', 'ready_for_current_pipeline']
    print(result[columns].to_string(index=False))
    print(f'\nSaved: {args.output}')
    if not result.ready_for_current_pipeline.all():
        print('WARNING: Some windows need a documented data-quality decision before training.')
        print('Do not silently interpolate, clip, or repair case-count data.')
        sys.exit(2)
    print('All candidate windows pass preliminary coverage and nonnegativity checks.')


if __name__ == '__main__':
    main()
