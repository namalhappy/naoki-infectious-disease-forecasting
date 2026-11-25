"""Stage 4: evaluation-only audit and paired-origin bootstrap for Naoki.

Does NOT retrain, select, or change any forecasts. All uncertainty is
clustered over forecast origin, not over random seed or individual forecast.
Runs with pandas and numpy; matplotlib is optional for a figure.

Usage:
 python codes/06_analyse_robustness.py \
   --neural results/neural_full/forecasts.csv \
   --baselines results/baselines/forecasts.csv \
   --statistical results/statistical_quick/forecasts.csv \
   --out results/robustness
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASIC_KEYS = ['model', 'history_days', 'horizon_days', 'origin_date']
NEURAL_KEYS = BASIC_KEYS + ['seed']

def load_forecasts(path: Path, *, with_seed: bool, kind: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    required = set(BASIC_KEYS + ['target_date', 'actual', 'predicted'])
    if with_seed:
        required.add('seed')
    absent = sorted(required - set(d.columns))
    if absent:
        raise ValueError(f'{path} missing required columns: {absent}')
    keys = NEURAL_KEYS if with_seed else BASIC_KEYS
    if d.duplicated(keys).any():
        raise ValueError(f'{kind} duplicated forecast keys: {int(d.duplicated(keys).sum())}')
    for c in ('actual', 'predicted'):
        if not np.isfinite(pd.to_numeric(d[c], errors='coerce')).all():
            raise ValueError(f'{kind} has non-finite {c} values')
    d['loss'] = (d['predicted'] - d['actual'])**2
    d['kind'] = kind
    d['origin_date'] = pd.to_datetime(d.origin_date).dt.strftime('%Y-%m-%d')
    d['target_date'] = pd.to_datetime(d.target_date).dt.strftime('%Y-%m-%d')
    return d

def origin_loss(df: pd.DataFrame, model: str, history: int, horizon: int) -> pd.DataFrame:
    x = df[(df.model == model) & (df.history_days == history) & (df.horizon_days == horizon)]
    if x.empty:
        raise ValueError(f'No data for {model} history={history}, horizon={horizon}')
    # Pool seed losses within origin. Never count seeds as independent test origins.
    out = x.groupby(['origin_date','target_date'], as_index=False).agg(
        loss=('loss','mean'), actual=('actual','mean'), n_seed_predictions=('loss','size'))
    # Confirm target/actual are identical across seeds.
    if x.groupby('origin_date').actual.nunique().gt(1).any():
        raise ValueError('Actual targets differ across seeds')
    if x.groupby('origin_date').target_date.nunique().gt(1).any():
        raise ValueError('Target dates differ across seeds')
    return out

def origin_paired_comparison(a: pd.DataFrame, b: pd.DataFrame, rng,
                             n_boot: int) -> dict:
    m = a.merge(b, on=['origin_date','target_date'], suffixes=('_rnn','_reference'),
                how='inner', validate='one_to_one')
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError(f'Unequal forecast-origin pairs: RNN={len(a)}, comparator={len(b)}, matched={len(m)}')
    if not np.allclose(m.actual_rnn, m.actual_reference):
        raise ValueError('Different target values in compared forecasts')
    if len(m) < 3:
        raise ValueError('Too few matched forecast origins')
    x = m.loss_rnn.to_numpy(float)
    y = m.loss_reference.to_numpy(float)
    rmse_x = np.sqrt(x.mean())
    rmse_y = np.sqrt(y.mean())
    # Cluster bootstrap samples forecast origins. This is exploratory:
    # adjacent origins may still be temporally dependent and 15 is small.
    boots = rng.integers(0, len(m), size=(n_boot, len(m)))
    bx = np.sqrt(x[boots].mean(axis=1)); by = np.sqrt(y[boots].mean(axis=1))
    pct = 100*(by-bx)/np.maximum(by, 1e-12)
    delta = by-bx
    return dict(
        n_origins=int(len(m)),
        rnn_rmse=float(rmse_x), reference_rmse=float(rmse_y),
        improvement_pct=float(100*(rmse_y-rmse_x)/max(rmse_y, 1e-12)),
        improvement_pct_ci_low=float(np.quantile(pct, .025)),
        improvement_pct_ci_high=float(np.quantile(pct, .975)),
        reference_minus_rnn_rmse=float(rmse_y-rmse_x),
        delta_rmse_ci_low=float(np.quantile(delta, .025)),
        delta_rmse_ci_high=float(np.quantile(delta, .975)),
        origins_rnn_lower_mean_squared_loss=int((x<y).sum()),
        bootstrap_fraction_rnn_better=float((delta>0).mean())
    )

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--neural',type=Path,required=True)
    p.add_argument('--baselines',type=Path,default=None)
    p.add_argument('--statistical',type=Path,default=None)
    p.add_argument('--out',type=Path,default=Path('results/robustness'))
    p.add_argument('--bootstraps',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261119)
    p.add_argument('--reference-history',type=int,default=120)
    args=p.parse_args()
    if args.bootstraps<100:
        p.error('--bootstraps must be >= 100')
    neural=load_forecasts(args.neural,with_seed=True,kind='neural')
    baselines=load_forecasts(args.baselines,with_seed=False,kind='baseline') if args.baselines else None
    statistical=load_forecasts(args.statistical,with_seed=False,kind='statistical') if args.statistical else None
    args.out.mkdir(parents=True,exist_ok=True)
    origins=sorted(neural.origin_date.unique())
    seeds=sorted(neural.seed.unique())
    n_expected=len(seeds)
    groups=neural.groupby(BASIC_KEYS).size()
    if groups.ne(n_expected).any():
        raise ValueError(f'Incomplete neural prediction groups: expected {n_expected} seeds per origin')
    counts=groups.groupby(level=[0,1,2]).size()
    if counts.ne(len(origins)).any():
        raise ValueError(f'Incomplete neural origin coverage: expected {len(origins)} per model/history/horizon')
    check=neural.groupby(['history_days','horizon_days','origin_date','target_date']).actual.nunique()
    if (check>1).any():
        raise ValueError('Neural target observations differ across models/seeds')
    rows=[]
    for (model,hist,h),g in neural.groupby(['model','history_days','horizon_days']):
        rows.append(dict(model=model,history_days=int(hist),horizon_days=int(h),
                         n_origins=len(origins),n_seeds=len(seeds),
                         rmse_seed_pooled=float(np.sqrt(g.loss.mean())),
                         mae_seed_pooled=float(np.abs(g.predicted-g.actual).mean()),
                         mean_bias=float((g.predicted-g.actual).mean()),
                         underprediction_fraction=float((g.predicted<g.actual).mean())))
    pd.DataFrame(rows).sort_values(['horizon_days','model','history_days']).to_csv(args.out/'neural_seed_pooled_metrics.csv',index=False)
    rng=np.random.default_rng(args.seed)
    comparisons=[]
    histories=sorted(neural.history_days.unique())
    hs=sorted(neural.horizon_days.unique())
    if args.reference_history not in histories: p.error('Reference history unavailable in neural results')
    for h in hs:
        ref=origin_loss(neural,'RNN',args.reference_history,h)
        for model in sorted(neural.model.unique()):
            if model=='RNN':continue
            other=origin_loss(neural,model,args.reference_history,h)
            comparisons.append(dict(horizon_days=int(h),reference_kind='neural',
                comparator=f'{model} {args.reference_history}d',
                **origin_paired_comparison(ref,other,rng,args.bootstraps)))
        # Predeclared within-RNN training-history comparisons (all shorter histories)
        for hist in histories:
            if hist==args.reference_history:continue
            other=origin_loss(neural,'RNN',hist,h)
            comparisons.append(dict(horizon_days=int(h),reference_kind='RNN_other_history',
                comparator=f'RNN {hist}d',
                **origin_paired_comparison(ref,other,rng,args.bootstraps)))
        for kind,data in (('baseline',baselines),('statistical',statistical)):
            if data is None: continue
            for model in sorted(data.model.unique()):
                x=data[(data.model==model)&(data.history_days==args.reference_history)&(data.horizon_days==h)]
                if x.empty: continue
                other=origin_loss(data,model,args.reference_history,h)
                comparisons.append(dict(horizon_days=int(h),reference_kind=kind,
                    comparator=f'{model} {args.reference_history}d',
                    **origin_paired_comparison(ref,other,rng,args.bootstraps)))
    pd.DataFrame(comparisons).sort_values(['horizon_days','reference_kind','comparator']).to_csv(args.out/'paired_origin_comparisons.csv',index=False)
    # Plot only neural results; use matplotlib's default colors.
    try:
        import matplotlib.pyplot as plt
        a=pd.DataFrame(rows)
        for h in (5,7):
            if h not in hs: continue
            fig,ax=plt.subplots(figsize=(7.2,4.5))
            for model in sorted(a.model.unique()):
                x=a[(a.model==model)&(a.horizon_days==h)].sort_values('history_days')
                ax.plot(x.history_days,x.rmse_seed_pooled,marker='o',label=model)
            ax.set_title(f'{h}-day forecast, 5 seeds, {len(origins)} origins')
            ax.set_xlabel('Training history (days)');ax.set_ylabel('RMSE (daily cases)')
            ax.legend();ax.grid(alpha=.25)
            fig.tight_layout()
            fig.savefig(args.out/f'neural_rmse_{h}day.png',dpi=180)
            plt.close(fig)
    except ImportError:
        print('[INFO] matplotlib not installed; PNG figure skipped')
    print(f'[OK] {len(neural)} forecasts, {len(origins)} origins, {len(seeds)} seeds')
    print(f'[OK] Robustness tables and optional figures saved to: {args.out.resolve()}')
    print('IMPORTANT: Confidence intervals resample 15 forecast origins, not random seeds.')
    print('They are exploratory and may underestimate uncertainty from time dependence.')

if __name__=='__main__':
    main()
