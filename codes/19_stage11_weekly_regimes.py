"""Stage 11: fixed eight-week weekly Mpox ARIMA across growth, peak/turning, decline.

Retrospective descriptive strata use the observed peak, NOT inputs to models.
ARIMA orders selected by training-only AICc, grid frozen to Stage 10 small grid.
The target is nonoverlapping Monday--Sunday weekly *reported* Mpox totals.
All comparisons are exploratory because the same 2022 snapshot was inspected
in earlier stages and the 8-week history was selected after Stage 10 results.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def arima_three(train, max_h=3):
    from statsmodels.tsa.arima.model import ARIMA
    y=np.asarray(train,float)
    scale=max(float(np.std(y)),float(np.max(np.abs(y)))/10,1.)
    z=y/scale
    best=None
    for p in (0,1):
        for d in (0,1):
            for q in (0,1):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        m=ARIMA(z,order=(p,d,q),enforce_stationarity=False,enforce_invertibility=False).fit(method_kwargs={'maxiter':60})
                    if not bool(m.mle_retvals.get('converged',True)):
                        continue
                    k=len(m.params);n=len(z)
                    aicc=float(m.aic)+2*k*(k+1)/(n-k-1) if n>k+1 else np.inf
                    if np.isfinite(aicc) and (best is None or aicc<best[0]):
                        best=(aicc,m,(p,d,q))
                except (ValueError,RuntimeError,np.linalg.LinAlgError):
                    continue
    if best is None: raise RuntimeError('No converged ARIMA for training window')
    pred=np.asarray(best[1].forecast(steps=max_h),float)*scale
    return np.maximum(pred,0.0),str(best[2]),int((pred<0).sum())

def metrics(frame,groups):
    rows=[]
    for keys,g in frame.groupby(groups,dropna=False):
        if not isinstance(keys,tuple):keys=(keys,)
        obs=g.actual.to_numpy(float);pred=g.predicted.to_numpy(float)
        err=pred-obs
        rows.append(dict(zip(groups,keys)) | {'n_origins':len(g),'RMSE':float(np.sqrt(np.mean(err**2))),
          'MAE':float(np.mean(abs(err))),'bias':float(np.mean(err)),
          'p95_absolute_error':float(np.percentile(abs(err),95)),
          'severe_underprediction_n':int(np.sum((obs>=10)&(pred<obs/2))),
          'R2':float(1-sum(err**2)/sum((obs-obs.mean())**2)) if len(obs)>1 and np.var(obs)>0 else np.nan})
    return pd.DataFrame(rows).sort_values(groups).reset_index(drop=True)

def run(weeks_csv, output_dir, include_12w=True):
    weeks_csv=Path(weeks_csv);out=Path(output_dir)
    a=pd.read_csv(weeks_csv,parse_dates=['week_start','week_end']).sort_values('week_start').reset_index(drop=True)
    if len(a)<18 or not {'week_total','week_start','week_end','n_days'}.issubset(a.columns):
        raise ValueError('Expected a complete Stage 10 weekly dataset')
    if a.n_days.ne(7).any() or a.week_total.isna().any() or a.week_total.lt(0).any():
        raise ValueError('Invalid reported case counts or partial week')
    if a.week_start.diff().iloc[1:].ne(pd.Timedelta(days=7)).any():raise ValueError('Nonconsecutive weeks')
    if ((a.week_end-a.week_start).dt.days!=6).any():raise ValueError('Week start/end mismatch')
    if len(a)!=34:raise ValueError(f'Expected 34 complete weeks for frozen Mpox snapshot, got {len(a)}')
    peak_index=int(a.week_total.idxmax())
    max_h=3
    # Weeks 0-6 lack the primary 8-week history. All eligible test origins are retained.
    origins=range(7,len(a)-max_h)
    records=[]
    for i in origins:
        phase='growth' if i<peak_index-2 else ('turning' if i<=peak_index+2 else 'decline')
        for hist in ([8,12] if include_12w and i>=11 else [8]):
            train=a.week_total.iloc[i-hist+1:i+1].to_numpy(float)
            ar_pred,order,n_clipped=arima_three(train,max_h)
            current=train[-1];mean4=float(train[-4:].mean())
            # Frozen trend-aware baseline; use recent two-week mean change per week.
            drift=(float(np.mean(train[-2:]))-float(np.mean(train[-4:-2])))/2.
            for h in range(1,max_h+1):
                actual=float(a.week_total.iloc[i+h]);target=a.week_end.iloc[i+h]
                preds={'weekly_persistence':current,'weekly_mean_last4':mean4,
                       'weekly_local_linear_trend':max(0.,current+h*drift),
                       'weekly_ARIMA_AICc':float(ar_pred[h-1])}
                for model,pred in preds.items():
                    records.append({'origin_index':i,'origin_week_end':a.week_end.iloc[i],
                        'target_week_end':target,'horizon_weeks':h,'history_weeks':hist,
                        'phase_retrospective':phase,'model':model,'actual':actual,
                        'predicted':pred,'arima_order':order if model=='weekly_ARIMA_AICc' else '',
                        'negative_before_clipping_count':n_clipped if model=='weekly_ARIMA_AICc' else 0})
    f=pd.DataFrame(records)
    assert not f.duplicated(['origin_week_end','horizon_weeks','history_weeks','model']).any()
    assert (f.target_week_end>f.origin_week_end).all()
    assert ((f.target_week_end-f.origin_week_end).dt.days == f.horizon_weeks*7).all()
    one=f[f.history_weeks==8].copy()
    main=metrics(one,['phase_retrospective','horizon_weeks','model'])
    overall=metrics(one,['horizon_weeks','model'])
    paired=f[f.origin_index>=11]
    sensitivity=metrics(paired,['history_weeks','horizon_weeks','model'])
    n_by_phase=one[one.model.eq('weekly_persistence') & one.horizon_weeks.eq(1)].groupby('phase_retrospective').size().to_dict()
    assert sum(n_by_phase.values())==24, n_by_phase
    out.mkdir(parents=True,exist_ok=True)
    f.to_csv(out/'weekly_regime_forecasts.csv',index=False)
    main.to_csv(out/'weekly_regime_metrics.csv',index=False)
    overall.to_csv(out/'weekly_overall_metrics.csv',index=False)
    sensitivity.to_csv(out/'weekly_matched_history_sensitivity.csv',index=False)
    peak=a.loc[peak_index,'week_end']
    audit={'status':'COMPLETE','analysis_type':'exploratory retrospective; not independent validation',
         'input_sha256':sha256(weeks_csv),'complete_weeks':len(a),'observed_peak_week_end':str(peak.date()),
         'peak_case_count':float(a.loc[peak_index,'week_total']),'phase_labeling':'retrospective peak-centered: growth before peak-2wk, turning peak±2wk, decline after peak+2wk; labels NOT used by models',
         'phase_origin_counts':{k:int(v) for k,v in n_by_phase.items()},'primary_history_weeks':8,
         'primary_n_origins':24,'paired_history_n_origins':20,'forecast_horizons_weeks':[1,2,3],
         'models':['weekly_persistence','weekly_mean_last4','weekly_local_linear_trend','weekly_ARIMA_AICc'],
         'ARIMA_order_grid':'p,d,q each 0 or 1; AICc selection training-only; converged fits only',
         'forecast_nonnegative':'all predictions clipped to zero where necessary',
         'lookahead_check':'PASSED for forecast origin and targets; retrospective phase labels are descriptive only',
         'limitations':['8-week history explored in Stage10, not externally pre-registered',
           'growth-phase test origins few','target weeks can cross phase boundaries',
           'retrospectively revised surveillance; not real-time case data',
           'no formal significance claims; overlapping 1-3 week targets and correlated origins']}
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Stage 11 complete; origin counts:',n_by_phase)
    print('Overall 8-week history:')
    print(overall[['horizon_weeks','model','n_origins','RMSE','MAE']].to_string(index=False))
    print('By phase 8-week history:')
    print(main[['phase_retrospective','horizon_weeks','model','n_origins','RMSE']].to_string(index=False))
    return audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weeks-csv',default='results/stage10_preflight/complete_weeks.csv')
    p.add_argument('--output-dir',default='results/stage11_final_regimes')
    p.add_argument('--skip-12-week-sensitivity',action='store_true')
    a=p.parse_args();run(a.weeks_csv,a.output_dir,not a.skip_12_week_sensitivity)
if __name__=='__main__':main()
