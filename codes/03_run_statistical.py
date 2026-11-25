"""Step 03 | Leakage-safe, origin-matched ARIMA and SARIMA evaluation.

Important: *each* statistical model is selected only from observations available
at its own forecast origin. This is an exploratory, restricted AICc search, not
an exhaustive order search or a prevalidated forecasting deployment system.

Example (from Naoki root):
  python codes\\03_run_statistical.py --source mhlw --start 2022-03-01 --end 2022-10-23
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from common import DATA_DIR, RESULTS_DIR, clean_eval_slice, get_infection_series
from importlib.util import spec_from_file_location, module_from_spec

# Reuse *exactly* the same origin / history and metric logic as Stage 1.
# The Stage 1 filename begins with a number and cannot be imported normally.
_stage1_path = Path(__file__).with_name('02_run_baselines.py')
_spec = spec_from_file_location('naoki_step02_baselines', _stage1_path)
_baselines = module_from_spec(_spec)
_spec.loader.exec_module(_baselines)
summarise = _baselines.summarise

QUICK_ARIMA = [
    ((0, 1, 0), (0, 0, 0, 0)),
    ((1, 1, 0), (0, 0, 0, 0)),
    ((0, 1, 1), (0, 0, 0, 0)),
    ((1, 1, 1), (0, 0, 0, 0)),
]
QUICK_SARIMA = [
    ((0, 1, 0), (1, 0, 0, 7)),
    ((1, 1, 0), (1, 0, 0, 7)),
    ((0, 1, 1), (1, 0, 0, 7)),
    ((0, 1, 0), (0, 1, 1, 7)),
    ((1, 1, 0), (0, 1, 1, 7)),
    ((0, 1, 1), (0, 1, 1, 7)),
]
EXTENDED_ARIMA = [((p, 1, q), (0, 0, 0, 0)) for p in (0, 1, 2) for q in (0, 1, 2)]
EXTENDED_SARIMA = [((p, 1, q), (P, D, Q, 7))
                   for p in (0, 1) for q in (0, 1)
                   for P in (0, 1) for D in (0, 1) for Q in (0, 1)
                   if P or D or Q]


def score_candidate(train: np.ndarray, order: tuple, seasonal_order: tuple,
                    model_name: str, maxiter: int, allow_nonconverged: bool) -> tuple:
    """Fit one candidate; capture important diagnostics without suppressing failures."""
    info = {'model': model_name, 'order': str(order), 'seasonal_order': str(seasonal_order),
            'aicc': float('nan'), 'aic': float('nan'), 'converged': False,
            'acceptable': False, 'elapsed_sec': float('nan'), 'warning_count': 0,
            'error': ''}
    fitted = None
    tic = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fitted = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                             trend='n', enforce_stationarity=False,
                             enforce_invertibility=False,
                             simple_differencing=False).fit(disp=False,
                                                              maxiter=maxiter,
                                                              method='lbfgs')
        info['warning_count'] = len(caught)
        info['aic'] = float(fitted.aic)
        info['aicc'] = float(fitted.aicc)
        info['converged'] = bool(getattr(fitted, 'mle_retvals', {}).get('converged', False))
        info['acceptable'] = bool(np.isfinite(info['aicc']) and
                                  (info['converged'] or allow_nonconverged))
        if not info['acceptable']:
            info['error'] = 'Nonfinite AICc or optimizer did not converge'
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {str(exc)[:220]}'
        fitted = None
    info['elapsed_sec'] = round(time.perf_counter() - tic, 3)
    return info, fitted


def evaluate(series, histories, horizons, step, search, maxiter,
             max_origins=None, allow_nonconverged=False):
    histories = sorted(set(histories))
    horizons = sorted(set(horizons))
    if min(histories) < 21 or min(horizons) < 1 or step < 1:
        raise ValueError('histories >= 21, horizons >= 1, and step >= 1 are required')
    if len(series) < max(histories) + max(horizons) + 1:
        raise ValueError(f'Not enough daily observations: {len(series)}')
    origins = list(range(max(histories) - 1, len(series) - max(horizons), step))
    if max_origins is not None:
        if max_origins < 1:
            raise ValueError('--max-origins must be >= 1')
        origins = origins[:max_origins]
    grids = {
        'ARIMA': QUICK_ARIMA if search == 'quick' else EXTENDED_ARIMA,
        'SARIMA': QUICK_SARIMA if search == 'quick' else EXTENDED_SARIMA,
    }
    forecasts, diagnostics, failures = [], [], []
    for origin_number, origin in enumerate(origins, start=1):
        origin_date = series.index[origin]
        print(f'Origin {origin_number}/{len(origins)}: {origin_date.date()}', flush=True)
        for history in histories:
            train = series.iloc[origin - history + 1:origin + 1]
            assert len(train) == history
            assert train.index.max() == origin_date
            # Training-only scaling keeps numerical optimizers stable for
            # 6-digit daily case counts; never use statistics from future dates.
            train_values = train.to_numpy(dtype=float)
            train_scale = float(max(np.std(train_values),
                                    np.max(np.abs(train_values))/10.0, 1.0))
            scaled_train = train_values / train_scale
            for model_name, candidates in grids.items():
                best_fit, best_info = None, None
                for order, seasonal_order in candidates:
                    info, fitted = score_candidate(scaled_train, order,
                                                   seasonal_order, model_name,
                                                   maxiter=maxiter,
                                                   allow_nonconverged=allow_nonconverged)
                    info.update({'history_days': history, 'train_scale':train_scale,
                                 'origin_date': str(origin_date.date())})
                    diagnostics.append(info)
                    if info['acceptable'] and (best_info is None or info['aicc'] < best_info['aicc']):
                        best_fit, best_info = fitted, info
                if best_fit is None:
                    failures.append({'origin_date':str(origin_date.date()),
                                     'history_days':history, 'model':model_name,
                                     'error':'No acceptable converged candidate'})
                    print(f'  {model_name} history={history}: FAILED (no acceptable fit)', flush=True)
                    continue
                try:
                    predictions = (np.asarray(best_fit.get_forecast(steps=max(horizons)).predicted_mean,
                                               dtype=float).ravel() * train_scale)
                    if predictions.size != max(horizons) or not np.all(np.isfinite(predictions)):
                        raise ValueError('Non-finite or incorrect-length forecast')
                    for h in horizons:
                        target_date = series.index[origin + h]
                        assert target_date > origin_date, 'Future-data leakage'
                        actual = float(series.iloc[origin + h])
                        prediction = float(predictions[h-1])
                        forecasts.append({'model':model_name, 'history_days':history,
                                          'horizon_days':h,
                                          'train_start':str(train.index.min().date()),
                                          'origin_date':str(origin_date.date()),
                                          'target_date':str(target_date.date()),
                                          'actual':actual, 'predicted':prediction,
                                          'error':prediction-actual,
                                          'order':best_info['order'],
                                          'seasonal_order':best_info['seasonal_order'],
                                          'selected_aicc':best_info['aicc'],
                                          'train_scale':train_scale,
                                          'negative_prediction':prediction < 0})
                    print(f"  {model_name} history={history}: order={best_info['order']} "
                          f"seasonal={best_info['seasonal_order']} AICc={best_info['aicc']:.2f}",
                          flush=True)
                except Exception as exc:
                    failures.append({'origin_date':str(origin_date.date()),
                                     'history_days':history, 'model':model_name,
                                     'error':f'Prediction failure: {type(exc).__name__}: {exc}'})
    return pd.DataFrame(forecasts), pd.DataFrame(diagnostics), pd.DataFrame(failures), origins


def compare_paired_with_baseline(stage2_forecasts: pd.DataFrame, base_file: Path) -> pd.DataFrame:
    """Compare with all three *predefined* Stage 1 baselines on paired targets.

    No baseline is chosen on the test set. Missing pairs are flagged.
    """
    columns = ['model','history_days','horizon_days','baseline_model',
               'n_matched_origins','n_stat_origins','pairs_complete',
               'stat_rmse','baseline_rmse','improvement_pct_vs_baseline']
    if not base_file.is_file() or stage2_forecasts.empty:
        return pd.DataFrame(columns=columns)
    base = pd.read_csv(base_file)
    keys = ['history_days','horizon_days','origin_date','target_date']
    # Require each model/history/horizon/origin to have one forecast, avoiding
    # unintentional many-to-many multiplication when merging.
    if stage2_forecasts.duplicated(keys + ['model']).any():
        raise ValueError('Duplicate statistical forecast for the same origin/target')
    if base.duplicated(keys + ['model']).any():
        raise ValueError('Duplicate baseline forecast for the same origin/target')
    merged = stage2_forecasts.merge(base, on=keys, suffixes=('_stat','_baseline'), validate='many_to_many')
    rows=[]
    for (model, history, horizon, base_model), grp in merged.groupby(
            ['model_stat','history_days','horizon_days','model_baseline']):
        n_stat=int(stage2_forecasts[(stage2_forecasts.model==model) &
                                    (stage2_forecasts.history_days==history) &
                                    (stage2_forecasts.horizon_days==horizon)].origin_date.nunique())
        n_matched=int(grp.origin_date.nunique())
        s_rmse=float(np.sqrt(np.mean((grp.predicted_stat-grp.actual_stat)**2)))
        b_rmse=float(np.sqrt(np.mean((grp.predicted_baseline-grp.actual_baseline)**2)))
        rows.append({'model':model,'history_days':history,'horizon_days':horizon,
                     'baseline_model':base_model,'n_matched_origins':n_matched,
                     'n_stat_origins':n_stat,'pairs_complete':n_matched==n_stat,
                     'stat_rmse':s_rmse,'baseline_rmse':b_rmse,
                     'improvement_pct_vs_baseline':100*(b_rmse-s_rmse)/b_rmse if b_rmse>0 else float('nan')})
    return pd.DataFrame(rows,columns=columns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', choices=['mhlw','jhu','jp'], default='mhlw')
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--start',default='2022-03-01')
    p.add_argument('--end',default='2022-10-23')
    p.add_argument('--histories',nargs='+',type=int,default=[30,60,90,120])
    p.add_argument('--horizons',nargs='+',type=int,default=[1,3,5,7,14])
    p.add_argument('--step',type=int,default=7)
    p.add_argument('--search',choices=['quick','extended'],default='quick')
    p.add_argument('--maxiter',type=int,default=80)
    p.add_argument('--max-origins',type=int,default=None,
                   help='Smoke testing only. Omit for actual evaluation.')
    p.add_argument('--allow-nonconverged',action='store_true',
                   help='Not recommended; use only for diagnostics.')
    p.add_argument('--output-dir',type=Path,default=RESULTS_DIR / 'statistical_quick')
    p.add_argument('--baseline-forecasts',type=Path,
                   default=RESULTS_DIR / 'baselines' / 'forecasts.csv')
    args = p.parse_args()
    s = clean_eval_slice(get_infection_series(args.source,args.data_dir),args.start,args.end)
    f, d, failures, origins = evaluate(s,args.histories,args.horizons,args.step,
                                      args.search,args.maxiter,args.max_origins,
                                      args.allow_nonconverged)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    f.to_csv(args.output_dir/'forecasts.csv',index=False)
    d.to_csv(args.output_dir/'candidate_fits.csv',index=False)
    failures.to_csv(args.output_dir/'failures.csv',index=False)
    expected = len(origins)
    if not f.empty:
        metrics = summarise(f)
        metrics['expected_n_origins'] = expected
        metrics['complete'] = metrics['n_origins'].eq(expected)
        metrics.to_csv(args.output_dir/'metrics.csv',index=False)
        comparison = compare_paired_with_baseline(f,args.baseline_forecasts)
        comparison.to_csv(args.output_dir/'vs_baselines.csv',index=False)
        print('\nFive-day forecasts (any incomplete row must NOT be used for scientific comparisons):')
        print(metrics[metrics.horizon_days.eq(5)].to_string(index=False))
    else:
        pd.DataFrame().to_csv(args.output_dir/'metrics.csv',index=False)
        comparison = pd.DataFrame()
    settings = {'source':args.source,'start':args.start,'end':args.end,
                'histories':sorted(set(args.histories)),
                'horizons':sorted(set(args.horizons)),
                'origin_step_days':args.step,'search':args.search,
                'maxiter':args.maxiter,'max_origins':args.max_origins,
                'allow_nonconverged':args.allow_nonconverged,
                'total_origins':len(origins),'failure_count':len(failures),
                'statsmodels_selection':'minimum AICc among converged candidates (within model class)',
                'train_only_scaling':'max(training std, training abs-max/10, 1); invert for forecasts',
                'negative_predictions':int(f['negative_prediction'].sum()) if not f.empty else 0,
                'analysis_status':'SMOKE_TEST_ONLY' if args.max_origins is not None else
                                  ('INCOMPLETE' if len(failures)>0 else 'COMPLETE')}
    (args.output_dir/'run_config.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print(f'\nExpected origins per setting: {expected}; failures: {len(failures)}')
    print(f'Run status: {settings["analysis_status"]}')
    print(f'Saved: {args.output_dir.resolve()}')
    if failures.shape[0]:
        print('WARNING: Some model/history/origin combinations failed. See failures.csv.')

if __name__ == '__main__':
    main()
