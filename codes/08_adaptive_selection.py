"""Naoki Stage 7A: strictly prequential adaptive model selection.

Only completed forecast CSVs are used; no GPU training. The selector for
forecast origin t may use historical errors ONLY when target_date <= t.
Candidate choice uses recent matured MAE; selection strategy is fixed in code.
Neural seeds are averaged into one deployable ensemble prediction; seed
replications are never counted as independent evaluation origins.

Run from Naoki root, e.g.:
  python codes/08_adaptive_selection.py --year 2021 \
    --baseline C:/Naoki_runs/2021/baselines/forecasts.csv \
    --statistical C:/Naoki_runs/2021/statistical/forecasts.csv \
    --neural C:/Naoki_runs/2021/neural_5090/forecasts.csv \
    --output-dir C:/Naoki_runs/2021/stage7_adaptive

Important limitations: model family/hyperparameter grid comes from earlier
exploratory analysis. This is an online retrospective study, NOT a held-out
confirmation or guaranteed-valid prediction interval under epidemic drift.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['origin_date', 'target_date', 'horizon_days']
REQ = KEY + ['model', 'history_days', 'actual', 'predicted']
BASE_MODELS = ['persistence', 'seasonal_naive_7', 'mean_last_7']


def read_forecasts(path: Path, kind: str, expected_seeds: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Missing {kind} forecasts: {path}')
    df = pd.read_csv(path)
    missing = set(REQ).difference(df.columns)
    if missing:
        raise ValueError(f'{kind} missing columns {sorted(missing)}')
    for c in ('origin_date','target_date'):
        df[c] = pd.to_datetime(df[c], errors='raise').dt.normalize()
    df['history_days'] = pd.to_numeric(df.history_days, errors='raise').astype(int)
    df['horizon_days'] = pd.to_numeric(df.horizon_days, errors='raise').astype(int)
    for c in ('predicted','actual'):
        df[c] = pd.to_numeric(df[c], errors='raise').astype(float)
    if df[['actual','predicted']].isna().any().any() or not np.isfinite(df[['actual','predicted']].to_numpy()).all():
        raise ValueError(f'{kind}: invalid/missing predictions or targets')
    if (df.actual < 0).any():
        raise ValueError(f'{kind}: negative actual cases; investigate source revisions')
    if (df.target_date <= df.origin_date).any():
        raise ValueError(f'{kind}: forecast target not after origin')
    if not ((df.target_date - df.origin_date).dt.days == df.horizon_days).all():
        raise ValueError(f'{kind}: target/origin/horizon mismatch')
    if kind == 'neural':
        if 'seed' not in df:
            raise ValueError('Neural CSV requires seed column')
        if df.duplicated(['model','history_days','seed'] + KEY).any():
            raise ValueError('Duplicate neural forecast key')
        nseed = df.groupby(['model','history_days'] + KEY)['seed'].nunique()
        if not (nseed == expected_seeds).all():
            raise ValueError(f'Neural forecasts missing some of {expected_seeds} seeds')
        df = df.groupby(['model','history_days'] + KEY, as_index=False).agg(
            actual=('actual','first'), predicted=('predicted','mean'),
            seed_sd=('predicted','std'), seed_min=('predicted','min'), seed_max=('predicted','max'))
        df['candidate'] = df.model + '_h' + df.history_days.astype(str)
    elif kind == 'baseline':
        if not df.model.isin(BASE_MODELS).all():
            raise ValueError('Unexpected Stage 1 baseline type')
        if df.duplicated(['model','history_days'] + KEY).any():
            raise ValueError('Duplicate baseline forecast key')
        # Stage 1 predictions should be identical across history sizes.
        for _, g in df.groupby(['model'] + KEY):
            if (g.predicted.max()-g.predicted.min()) > 1e-7:
                raise ValueError('Baseline changed across training histories')
        df = (df.sort_values('history_days')
              .drop_duplicates(['model'] + KEY, keep='first').copy())
        df['candidate'] = df.model
        df['seed_sd'] = np.nan
    else:
        if not df.model.isin(['ARIMA','SARIMA']).all():
            raise ValueError('Unexpected Stage 2 statistical model')
        if df.duplicated(['model','history_days'] + KEY).any():
            raise ValueError('Duplicate statistical forecast key')
        df['candidate'] = df.model + '_h' + df.history_days.astype(str)
        df['seed_sd'] = np.nan
    if df.duplicated(['candidate'] + KEY).any():
        raise ValueError('Duplicate candidate forecast key')
    return df[['candidate', 'model', 'history_days'] + KEY +
              ['actual','predicted','seed_sd']].copy()


def summarize(frame: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in frame.groupby(group, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        err = g.predicted.to_numpy(float) - g.actual.to_numpy(float)
        a = g.actual.to_numpy(float)
        den = np.sum((a-a.mean())**2)
        row = dict(zip(group,keys))
        row.update(n_origins=int(len(g)), MAE=float(np.abs(err).mean()),
                   RMSE=float(np.sqrt(np.mean(err**2))),
                   bias_pred_minus_actual=float(np.mean(err)),
                   underprediction_rate=float(np.mean(err<0)),
                   mean_underprediction_count=float(np.maximum(-err,0).mean()),
                   R2=float(1-np.sum(err**2)/den) if den>0 else float('nan'))
        if 'interval_low' in g.columns:
            valid=g.interval_low.notna() & g.interval_high.notna()
            row['n_interval']=int(valid.sum())
            row['empirical_interval_coverage'] = float(np.mean(
                (g.loc[valid].actual >= g.loc[valid].interval_low) &
                (g.loc[valid].actual <= g.loc[valid].interval_high))) if valid.any() else float('nan')
            row['mean_interval_width'] = float((g.loc[valid].interval_high - g.loc[valid].interval_low).mean()) if valid.any() else float('nan')
        rows.append(row)
    return pd.DataFrame(rows)


def interval_quantile(abs_errors: np.ndarray, alpha: float) -> float:
    """Conservative empirical order statistic, no distributional guarantee."""
    x=np.sort(np.asarray(abs_errors, float))
    k=int(np.ceil((len(x)+1)*(1-alpha)))
    return float(x[min(len(x)-1, max(0, k-1))])


def analyze(candidates: pd.DataFrame, *, year: int, lookback: int = 8,
            min_calibration: int = 3, alpha: float = .1,
            clip_zero: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    if not (0 < alpha < 1) or min_calibration < 1 or lookback < min_calibration:
        raise ValueError('Require 0<alpha<1 and lookback >= min_calibration >= 1')
    frame=candidates.copy()
    frame['year']=frame.origin_date.dt.year
    if not frame.year.eq(year).all():
        raise ValueError(f'All origin dates must belong to requested year {year}')
    # Strict alignment: all candidates MUST be supplied for all common origin/horizon pairs.
    if frame.duplicated(['candidate']+KEY).any():
        raise ValueError('Duplicated candidates after concatenation')
    pairs=frame[KEY+['actual']].drop_duplicates(KEY)
    disagreements=frame.groupby(KEY)['actual'].agg(['min','max'])
    if (disagreements['max']-disagreements['min']>1e-6).any():
        raise ValueError('Target mismatch between forecast sources')
    n_candidate=frame.candidate.nunique()
    counts=frame.groupby(KEY).candidate.nunique()
    if not counts.eq(n_candidate).all():
        bad=counts[counts!=n_candidate]
        raise ValueError(f'Candidates incomplete at {len(bad)} origin/horizon pairs; examine CSVs')
    if 'persistence' not in set(frame.candidate):
        raise ValueError('Persistence candidate required for cold-start fallback')
    frame['predicted_raw']=frame.predicted
    if clip_zero:
        frame['predicted']=frame.predicted.clip(lower=0)
    frame=frame.sort_values(['horizon_days','origin_date','candidate']).reset_index(drop=True)
    output=[]
    traces=[]
    candidate_names=sorted(frame.candidate.unique())
    for h, horizon_data in frame.groupby('horizon_days',sort=True):
        origins=sorted(horizon_data.origin_date.unique())
        history={name:[] for name in candidate_names}
        previous_adaptive=[]  # Each entry includes its true target date.
        for origin in origins:
            avail=horizon_data.loc[horizon_data.origin_date.eq(origin)].copy()
            assert len(avail)==n_candidate
            scores=[]
            for name in candidate_names:
                prior=history[name]
                matured=[r for r in prior if r['target_date']<=origin]
                recent=matured[-lookback:]
                score=(float(np.mean([abs(r['error']) for r in recent]))
                       if len(recent)>=min_calibration else float('nan'))
                scores.append((name,score,len(recent),max([r['target_date'] for r in recent],default=pd.NaT)))
            qualified=[v for v in scores if np.isfinite(v[1])]
            if qualified:
                selected=sorted(qualified, key=lambda s:(s[1],s[0]))[0][0]
                status='past_error_selection'
            else:
                selected='persistence'
                status='cold_start_fallback'
            chosen=avail.loc[avail.candidate.eq(selected)].iloc[0]
            matured_adaptive=[r for r in previous_adaptive if r['target_date']<=origin]
            recent_err=matured_adaptive[-lookback:]
            width=(interval_quantile([abs(r['error']) for r in recent_err],alpha)
                   if len(recent_err)>=min_calibration else float('nan'))
            predicted=float(chosen.predicted)
            actual=float(chosen.actual)
            target_date=chosen.target_date
            lo=max(0, predicted-width) if np.isfinite(width) else np.nan
            hi=predicted+width if np.isfinite(width) else np.nan
            row={'year':year,'origin_date':origin,'target_date':target_date,
                 'horizon_days':int(h),'candidate':selected,'selection_status':status,
                 'n_calibration_origins':next(v[2] for v in scores if v[0]==selected),
                 'n_adaptive_interval_calibration':len(recent_err),
                 'predicted':predicted,'predicted_raw':float(chosen.predicted_raw),
                 'actual':actual,'error':predicted-actual,'interval_low':lo,
                 'interval_high':hi,'interval_halfwidth':width,
                 'negative_prediction':bool(predicted<0)}
            output.append(row)
            previous_adaptive.append({'target_date':target_date,'error':predicted-actual})
            for name,score,n,last_target in scores:
                traces.append({'year':year,'origin_date':origin,'horizon_days':int(h),
                               'candidate':name,'prior_MAE':score,'prior_n':n,
                               'latest_used_target_date':last_target,'selected':name==selected})
            for _, obs in avail.iterrows():
                history[obs.candidate].append({'target_date':obs.target_date,
                                                'error':float(obs.predicted-obs.actual)})
    selections=pd.DataFrame(output).sort_values(['horizon_days','origin_date']).reset_index(drop=True)
    trace=pd.DataFrame(traces)
    safe=trace.dropna(subset=['latest_used_target_date'])
    if not (safe.latest_used_target_date <= safe.origin_date).all():
        raise AssertionError('Temporal leakage in the selector')
    # Compare on exactly the same origin/horizon pairs. Fixed controls are
    # descriptive only; some were chosen after earlier exploratory test use.
    control_names=['persistence','seasonal_naive_7','mean_last_7',
                   'ARIMA_h30','SARIMA_h90','RNN_h120']
    controls=frame[frame.candidate.isin(control_names)].copy()
    controls['strategy']=controls.candidate
    controls['selection_status']='fixed_comparator'
    controls=controls.merge(selections[KEY+['selection_status']].rename(
        columns={'selection_status':'adaptive_selection_status'}),on=KEY,validate='many_to_one')
    adaptive=selections.copy()
    adaptive['strategy']='adaptive_recent_MAE'
    adaptive['adaptive_selection_status']=adaptive.selection_status
    combined=pd.concat([adaptive,controls],ignore_index=True)
    combined['evaluation_subset']='all_origins'
    post=combined[combined.adaptive_selection_status.eq('past_error_selection')].copy()
    post['evaluation_subset']='after_warmup'
    metrics=summarize(pd.concat([combined,post],ignore_index=True),
                      ['year','horizon_days','evaluation_subset','strategy'])
    integrity={'year':year,'n_origins':int(frame.origin_date.nunique()),
               'n_horizons':int(frame.horizon_days.nunique()),
               'n_candidates':n_candidate,'expected_candidate_records':int(len(frame)),
               'adaptive_records':int(len(selections)),
               'n_adaptive_selections':int(sum(selections.selection_status=='past_error_selection')),
               'n_cold_starts':int(sum(selections.selection_status=='cold_start_fallback')),
               'n_pred_intervals':int(selections.interval_low.notna().sum()),
               'zero_clipped':clip_zero,'alpha':alpha,'lookback':lookback,
               'min_calibration':min_calibration,
               'selection_rule':'past known-target MAE, most recent matured forecast origins; no same-origin outcomes',
               'interval_warning':'retrospective rolling absolute error band; not guaranteed coverage under nonstationarity',
               'neural_prediction':'mean across training random seeds (one ensemble per origin)'}
    return selections, trace, metrics, integrity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--year',required=True,type=int)
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--statistical',required=True,type=Path)
    p.add_argument('--neural',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--expected-seeds',type=int,default=5)
    p.add_argument('--lookback',type=int,default=8)
    p.add_argument('--min-calibration',type=int,default=3)
    p.add_argument('--alpha',type=float,default=.1)
    p.add_argument('--clip-zero',action='store_true',help='Sensitivity run only; use a separate output folder')
    a=p.parse_args()
    pieces=[read_forecasts(a.baseline,'baseline',a.expected_seeds),
            read_forecasts(a.statistical,'statistical',a.expected_seeds),
            read_forecasts(a.neural,'neural',a.expected_seeds)]
    data=pd.concat(pieces,ignore_index=True)
    selections,trace,metrics,integrity=analyze(data,year=a.year,
        lookback=a.lookback,min_calibration=a.min_calibration,
        alpha=a.alpha,clip_zero=a.clip_zero)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    selections.to_csv(a.output_dir/'adaptive_forecasts.csv',index=False)
    trace.to_csv(a.output_dir/'selection_trace.csv',index=False)
    metrics.to_csv(a.output_dir/'strategy_metrics.csv',index=False)
    (a.output_dir/'audit.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
    print(json.dumps(integrity,indent=2))
    shown=metrics[(metrics.horizon_days==5)&(metrics.evaluation_subset=='after_warmup')]
    print('\nFive-day strategy metrics AFTER adaptation warmup (same origins):')
    print(shown[['strategy','n_origins','RMSE','MAE','underprediction_rate']].to_string(index=False))
    print('Saved to',a.output_dir.resolve())

if __name__=='__main__':
    main()
