"""Shared loading/validation for Naoki Stage 8. No model refitting.

Stage 1/2/3 forecast schemas are read directly. Rows from neural random
seeds are averaged; seeds are *not* independent evaluation origins.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['origin_date', 'target_date', 'horizon_days']
POOL = ('persistence', 'seasonal_naive_7', 'mean_last_7', 'SARIMA_h60', 'RNN_h60')
ANCHOR = 'seasonal_naive_7'


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            d.update(chunk)
    return d.hexdigest()


def load_source(path: Path, kind: str, n_seeds: int = 5) -> pd.DataFrame:
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{kind} forecast file missing: {path}')
    f=pd.read_csv(path)
    required=set(KEY + ['model','history_days','actual','predicted'])
    if kind=='neural': required.add('seed')
    missing=required-set(f.columns)
    if missing:
        raise ValueError(f'{path} missing columns: {sorted(missing)}')
    for col in ['origin_date','target_date']:
        f[col]=pd.to_datetime(f[col],errors='raise').dt.normalize()
    for col in ['actual','predicted','history_days','horizon_days']:
        f[col]=pd.to_numeric(f[col],errors='raise')
    if not np.isfinite(f[['actual','predicted','history_days','horizon_days']].to_numpy(float)).all():
        raise ValueError(f'{kind}: non-finite values')
    if (f.actual<0).any(): raise ValueError(f'{kind}: negative actual counts')
    if not ((f.target_date-f.origin_date).dt.days == f.horizon_days).all():
        raise ValueError(f'{kind}: inconsistent dates and horizon')
    if (f.horizon_days<=0).any(): raise ValueError('Horizon must be positive')
    f['history_days']=f.history_days.astype(int)
    f['horizon_days']=f.horizon_days.astype(int)
    if kind=='neural':
        keys=['model','history_days','seed']+KEY
        if f.duplicated(keys).any(): raise ValueError('Duplicate neural prediction keys')
        groups=f.groupby(['model','history_days']+KEY,dropna=False)
        seed_counts=groups.seed.nunique()
        if not seed_counts.eq(n_seeds).all():
            raise ValueError(f'Neural seed count not consistently {n_seeds}')
        if (groups.actual.max()-groups.actual.min()>1e-6).any():
            raise ValueError('Different actual targets across neural seeds')
        f=(groups.agg(actual=('actual','first'),predicted=('predicted','mean'))
             .reset_index())
        f['candidate']=f.model+'_h'+f.history_days.astype(str)
    elif kind=='baseline':
        if not f.model.isin(['persistence','seasonal_naive_7','mean_last_7']).all():
            raise ValueError('Unexpected baseline model name')
        if f.duplicated(['model','history_days']+KEY).any():
            raise ValueError('Duplicate baseline keys')
        spread=f.groupby(['model']+KEY).predicted.agg(lambda x:x.max()-x.min())
        if (spread>1e-6).any(): raise ValueError('Baseline differs by history')
        f=f.sort_values('history_days').drop_duplicates(['model']+KEY)
        f['candidate']=f.model
    elif kind=='statistical':
        if not f.model.isin(['ARIMA','SARIMA']).all():
            raise ValueError('Unexpected statistical model name')
        if f.duplicated(['model','history_days']+KEY).any():
            raise ValueError('Duplicate statistical forecast keys')
        f['candidate']=f.model+'_h'+f.history_days.astype(str)
    else:
        raise ValueError(f'Unknown kind {kind}')
    return f[['candidate']+KEY+['actual','predicted']].copy()


def load_pool(baseline: Path, statistical: Path, neural: Path, *, n_seeds: int=5, year: int|None=None)->pd.DataFrame:
    parts=[load_source(baseline,'baseline',n_seeds),
           load_source(statistical,'statistical',n_seeds),
           load_source(neural,'neural',n_seeds)]
    f=pd.concat(parts,ignore_index=True)
    if f.duplicated(['candidate']+KEY).any():
        raise ValueError('Duplicate candidates across input files')
    f=f[f.candidate.isin(POOL)].copy()
    actual_set=set(f.candidate.unique())
    if actual_set!=set(POOL): raise ValueError(f'Candidate pool incomplete: missing {sorted(set(POOL)-actual_set)}')
    if year is not None and not (f.origin_date.dt.year==year).all():
        raise ValueError(f'Forecast origins not all in {year}')
    disagreement=f.groupby(KEY).actual.agg(['min','max'])
    if (disagreement['max']-disagreement['min']>1e-6).any():
        raise ValueError('Actual case counts disagree across sources')
    counts=f.groupby(KEY).candidate.nunique()
    if not counts.eq(len(POOL)).all():
        raise ValueError(f'Incomplete candidate pool at {(counts!=len(POOL)).sum()} origin/horizon pairs')
    f['predicted_raw']=f.predicted.astype(float)
    f['predicted']=f.predicted.clip(lower=0)
    f['error']=f.predicted-f.actual
    return f.sort_values(['horizon_days','origin_date','candidate']).reset_index(drop=True)


def metrics(f: pd.DataFrame, by=('year','horizon_days','evaluation_subset','strategy')) -> pd.DataFrame:
    rows=[]
    for keys,g in f.groupby(list(by),dropna=False):
        keys=keys if isinstance(keys,tuple) else (keys,)
        error=(g.predicted-g.actual).to_numpy(float)
        y=g.actual.to_numpy(float)
        denom=np.sum((y-y.mean())**2)
        row=dict(zip(by,keys))
        row.update(n_origins=int(len(g)),RMSE=float(np.sqrt(np.mean(error**2))),
                   MAE=float(np.abs(error).mean()),
                   bias_pred_minus_actual=float(error.mean()),
                   underprediction_rate=float((error<0).mean()),
                   mean_underprediction_count=float(np.maximum(-error,0).mean()),
                   severe_underprediction_rate=float(np.mean((y>=10)&(error < -0.5*y))),
                   p95_absolute_error=float(np.quantile(np.abs(error),0.95)),
                   R2=float(1-np.sum(error**2)/denom) if denom>0 else None)
        if 'interval_low' in g.columns:
            valid=g.interval_low.notna() & g.interval_high.notna()
            row['n_interval']=int(valid.sum())
            row['interval_coverage']=(float(((g.loc[valid].actual>=g.loc[valid].interval_low)&
                                             (g.loc[valid].actual<=g.loc[valid].interval_high)).mean())
                                      if valid.any() else None)
            row['mean_interval_width']=(float((g.loc[valid].interval_high-g.loc[valid].interval_low).mean())
                                        if valid.any() else None)
        rows.append(row)
    return pd.DataFrame(rows)
