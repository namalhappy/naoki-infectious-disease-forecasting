"""Step 02: leakage-safe, same-origin rolling evaluation of simple baselines.

All training histories end at each forecast origin. Forecast targets are strictly
future observations. No global normalization or interpolation is performed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import DATA_DIR, RESULTS_DIR, get_infection_series, clean_eval_slice


def predict(train, horizon, model):
    """Forecast counts h days beyond the last observed training day."""
    a = np.asarray(train, dtype=float)
    if model == 'persistence':
        return float(a[-1])
    if model == 'seasonal_naive_7':
        # Last observed case count on the same weekday as forecast date
        return float(a[((horizon - 1) % 7) - 7])
    if model == 'mean_last_7':
        return float(a[-7:].mean())
    raise ValueError(f'Unsupported baseline {model}')


def evaluate(series, histories=(30,60,90,120), horizons=(1,3,5,7,14), step=7):
    histories = sorted(set(histories))
    horizons = sorted(set(horizons))
    if min(histories) < 7 or min(horizons) < 1 or step < 1:
        raise ValueError('histories must be >=7, horizons and step must be >=1')
    longest = max(histories)
    furthest = max(horizons)
    if len(series) < longest + furthest + 1:
        raise ValueError(f'Need >= {longest + furthest + 1} consecutive days, got {len(series)}')
    # Fixed origins for ALL training-history sizes and ALL horizons: fair paired comparison.
    origins = list(range(longest-1, len(series)-furthest, step))
    models = ['persistence','seasonal_naive_7','mean_last_7']
    rows = []
    for origin in origins:
        origin_date = series.index[origin]
        for history in histories:
            train = series.iloc[origin-history+1:origin+1]
            assert len(train) == history
            for h in horizons:
                target_date = series.index[origin + h]
                assert train.index.max() < target_date, 'Future-data leakage'
                actual = float(series.iloc[origin+h])
                for model in models:
                    forecast = predict(train.values, h, model)
                    rows.append({'model':model, 'history_days':history, 'horizon_days':h,
                                 'train_start':str(train.index.min().date()),
                                 'origin_date':str(origin_date.date()),
                                 'target_date':str(target_date.date()),
                                 'actual':actual, 'predicted':forecast,
                                 'error':forecast-actual})
    return pd.DataFrame(rows)


def summarise(forecasts):
    rows=[]
    for (model, history, horizon), frame in forecasts.groupby(['model','history_days','horizon_days'],sort=True):
        actual=frame.actual.to_numpy(dtype=float)
        pred=frame.predicted.to_numpy(dtype=float)
        err=pred-actual
        ss_total=np.sum((actual-actual.mean())**2)
        rows.append({'model':model, 'history_days':history, 'horizon_days':horizon,
                     'n_origins':len(frame), 'MAE':float(np.abs(err).mean()),
                     'RMSE':float(np.sqrt(np.mean(err**2))),
                     'bias_pred_minus_actual':float(err.mean()),
                     'underprediction_rate':float((pred<actual).mean()),
                     'mean_underprediction_count':float(np.maximum(actual-pred,0).mean()),
                     'R2':float(1-np.sum(err**2)/ss_total) if ss_total>0 else float('nan')})
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', choices=['mhlw','jhu','jp'], default='mhlw')
    p.add_argument('--data-dir',type=Path, default=DATA_DIR)
    p.add_argument('--start',default='2022-03-01',help='first included calendar date')
    p.add_argument('--end',default='2022-10-23',help='last included calendar date')
    p.add_argument('--histories',type=int,nargs='+',default=[30,60,90,120])
    p.add_argument('--horizons',type=int,nargs='+',default=[1,3,5,7,14])
    p.add_argument('--step',type=int,default=7,help='days between forecast origins')
    p.add_argument('--output-dir',type=Path,default=RESULTS_DIR / 'baselines')
    args=p.parse_args()
    s=clean_eval_slice(get_infection_series(args.source,args.data_dir),args.start,args.end)
    results=evaluate(s,args.histories,args.horizons,args.step)
    metrics=summarise(results)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    results.to_csv(args.output_dir / 'forecasts.csv',index=False)
    metrics.to_csv(args.output_dir / 'metrics.csv',index=False)
    print(f'Dataset: {args.source} | {s.index.min().date()} to {s.index.max().date()} | {len(s)} days')
    print(f'Origins: {results.origin_date.nunique()} | rows: {len(results)}')
    print('\n5-day ahead baseline metrics (same forecast origins):')
    print(metrics[metrics.horizon_days.eq(5)].to_string(index=False))
    print(f'\nWrote results to: {args.output_dir.resolve()}')

if __name__=='__main__':
    main()
