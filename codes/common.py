"""Shared, deliberately strict data loading for reproducible outbreak experiments.

No future-looking interpolation, normalization, or random split is performed here.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'COVID-19'
RESULTS_DIR = ROOT / 'results'


def get_infection_series(source='mhlw', data_dir=None):
    """Return one daily series of Japan *new* confirmed COVID-19 cases.

    source=mhlw: MHLW daily new cases, column ALL (recommended initial source).
    source=jhu:  Johns Hopkins Japan cumulative global series, differenced to daily.
    source=jp:   Google COVID-19 Open Data new_confirmed for JP.

    Negative revisions and missing observations are retained for QA rather than
    silently interpolated, clipped, or replaced using future data.
    """
    d = Path(data_dir) if data_dir is not None else DATA_DIR
    if source == 'mhlw':
        p = d / 'newly_confirmed_cases_daily.csv'
        df = pd.read_csv(p)
        required = {'Date', 'ALL'}
        if not required.issubset(df.columns):
            raise ValueError(f'{p.name} requires columns {sorted(required)}; found {df.columns.tolist()}')
        dates = pd.to_datetime(df['Date'], errors='raise')
        values = pd.to_numeric(df['ALL'], errors='coerce')
        x = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates), name='new_confirmed')
    elif source == 'jhu':
        p = d / 'time_series_covid19_confirmed_global.csv'
        df = pd.read_csv(p)
        col = 'Country/Region'
        if col not in df:
            raise ValueError(f'{p.name} has no {col!r} column')
        df = df.loc[df[col].eq('Japan')]
        if df.empty:
            raise ValueError(f'No Japan row in {p.name}')
        datecols = []
        for c in df.columns:
            try:
                pd.to_datetime(c, format='%m/%d/%y', errors='raise')
                datecols.append(c)
            except (ValueError, TypeError):
                continue
        if not datecols:
            raise ValueError(f'No M/D/YY date columns in {p.name}')
        if len(df) > 1:
            print(f'[INFO] Summing {len(df)} Japan rows in JHU cumulative data')
        raw = df[datecols].apply(pd.to_numeric, errors='coerce')
        counts = raw.sum(axis=0, min_count=1)
        counts.index = pd.to_datetime(counts.index, format='%m/%d/%y')
        x = counts.sort_index().diff().rename('new_confirmed')
        x = x.iloc[1:]  # first cumulative observation has no prior day
    elif source == 'jp':
        p = d / 'JP.csv'
        df = pd.read_csv(p)
        if not {'date','new_confirmed'}.issubset(df):
            raise ValueError(f'{p.name} needs date and new_confirmed columns')
        dates = pd.to_datetime(df['date'], errors='raise')
        x = pd.Series(pd.to_numeric(df['new_confirmed'],errors='coerce').to_numpy(dtype=float),
                      index=pd.DatetimeIndex(dates), name='new_confirmed')
    else:
        raise ValueError('source must be one of: mhlw, jhu, jp')
    if not p.exists():
        raise FileNotFoundError(p)
    x = x.sort_index()
    if x.index.has_duplicates:
        dupes = x.index[x.index.duplicated()].unique().strftime('%Y-%m-%d').tolist()
        raise ValueError(f'Duplicate dates in {p.name}: {dupes[:10]}')
    if x.index.isna().any():
        raise ValueError(f'Unparseable dates in {p.name}')
    return x.astype(float)


def clean_eval_slice(series, start=None, end=None):
    """Require complete, nonnegative daily counts for a valid initial benchmark.

    Data repair belongs to a documented QC step, not inside benchmark code.
    """
    s = series.loc[start:end].copy().sort_index()
    if s.empty:
        raise ValueError(f'No data in requested period {start} to {end}')
    missing_dates = pd.date_range(s.index.min(), s.index.max(), freq='D').difference(s.index)
    if len(missing_dates):
        raise ValueError(f'{len(missing_dates)} missing calendar dates, first: {missing_dates[:5].tolist()}')
    invalid = s.isna() | ~np.isfinite(s) | (s < 0)
    if invalid.any():
        bad = s[invalid]
        examples = ', '.join(f'{t.date()}: {v}' for t,v in bad.iloc[:8].items())
        raise ValueError(f'{len(bad)} missing/negative/nonfinite observations in evaluation period. ' 
                         f'Examples: {examples}. Do not interpolate using future values.')
    return s
