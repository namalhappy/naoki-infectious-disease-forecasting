"""Stage 10 sensitivity: train-only forecasts of complete Monday-Sunday *weekly totals*.

Separate TARGET / temporal unit from daily Stage 9; do NOT compare the numerical
RMSE between daily counts and weekly sums. Excludes incomplete calendar weeks.
"""
from __future__ import annotations
import argparse,json,hashlib,warnings
from pathlib import Path
import numpy as np
import pandas as pd

def small_arima(train, h):
    from statsmodels.tsa.arima.model import ARIMA
    y=np.asarray(train,float)
    scale=max(float(np.std(y)),float(np.max(abs(y)))/10.,1.)
    z=y/scale
    best=None;fit_error=[]
    for p in (0,1):
        for d in (0,1):
            for q in (0,1):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        m=ARIMA(z,order=(p,d,q),enforce_stationarity=False,enforce_invertibility=False).fit(method_kwargs={'maxiter':60})
                    if not m.mle_retvals.get('converged',True):continue
                    k=int(len(m.params));n=len(z)
                    aic=float(m.aic)
                    # Uniform small-sample AICc correction, conservatively excludes ill-conditioned fits.
                    aicc=aic+2*k*(k+1)/(n-k-1) if n>k+1 else float('inf')
                    if not np.isfinite(aicc):continue
                    if best is None or aicc<best[0]:best=(aicc,m,(p,d,q))
                except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
                    fit_error.append(str(exc)[:100])
    if best is None:raise ValueError('No converged ARIMA order for this origin')
    raw=float(best[1].forecast(steps=h)[-1]*scale)
    return max(0.,raw),str(best[2]),raw<0

def score(frame):
    rows=[]
    for (h,history,model),g in frame.groupby(['horizon_weeks','history_weeks','model']):
        e=g.predicted.to_numpy(float)-g.actual.to_numpy(float)
        y=g.actual.to_numpy(float);ss=np.sum((y-y.mean())**2)
        rows.append(dict(horizon_weeks=int(h),history_weeks=int(history),model=model,n_origins=len(g),
            RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),bias=float(np.mean(e)),
            severe_underprediction_n=int(np.sum((y>=10)&(g.predicted.to_numpy(float)<0.5*y))),
            R2=float(1-np.sum(e**2)/ss) if ss>0 else np.nan))
    return pd.DataFrame(rows)

def run(weeks_csv:Path,out:Path,histories=(8,12,16,20),horizons=(1,2,3),use_arima=True):
    d=pd.read_csv(weeks_csv,parse_dates=['week_start','week_end'])
    if len(d)<max(histories)+max(horizons)+1:raise ValueError('Insufficient complete weeks')
    if (d.n_days!=7).any():raise ValueError('Partial week in weekly evaluation')
    if (d.week_start.diff().dropna()!=pd.Timedelta(days=7)).any():raise ValueError('Gap in weekly data')
    if not ((d.week_end-d.week_start).dt.days==6).all():raise ValueError('Invalid weekly end dates')
    if (d.week_total<0).any() or d.week_total.isna().any():raise ValueError('Invalid weekly case totals')
    origins=list(range(max(histories)-1,len(d)-max(horizons)))
    rec=[]
    for origin in origins:
        for hist in histories:
            train=d.week_total.iloc[origin-hist+1:origin+1].to_numpy(float)
            for h in horizons:
                truth=float(d.week_total.iloc[origin+h])
                candidates={'weekly_persistence':float(train[-1]),'weekly_mean_last4':float(np.mean(train[-4:]))}
                if use_arima:
                    pred,order,clipped=small_arima(train,h);candidates['weekly_ARIMA_AICc']=pred
                for name,pred in candidates.items():
                    rec.append(dict(origin_week_end=d.week_end.iloc[origin],target_week_end=d.week_end.iloc[origin+h],
                        horizon_weeks=h,history_weeks=hist,model=name,actual=truth,predicted=pred,
                        arima_order=order if name=='weekly_ARIMA_AICc' else '',
                        negative_before_clipping=bool(clipped) if name=='weekly_ARIMA_AICc' else False))
    frame=pd.DataFrame(rec)
    if frame.duplicated(['origin_week_end','horizon_weeks','history_weeks','model']).any():raise AssertionError('Duplicate forecasts')
    if not (frame.target_week_end>frame.origin_week_end).all():raise AssertionError('Future target on/before origin')
    if not ((frame.target_week_end-frame.origin_week_end).dt.days==frame.horizon_weeks*7).all():raise AssertionError('Forecast horizon wrong')
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'weekly_forecasts.csv',index=False)
    summary=score(frame);summary.to_csv(out/'weekly_metrics.csv',index=False)
    audit={'n_complete_weeks':len(d),'n_common_origins':len(origins),'histories_weeks':list(histories),
        'horizons_weeks':list(horizons),'models':sorted(frame.model.unique().tolist()),
        'n_forecast_rows':len(frame),'temporal_leakage_check':'PASSED',
        'target':'nonoverlapping Monday-Sunday weekly reported new Mpox cases',
        'protocol':'Train with only preceding complete weeks; common origins; AICc within each training window only',
        'caveat':'34 complete weeks yield few test origins; exploratory weekly sensitivity, not direct daily-model performance comparison'}
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Weekly sensitivity completed:',len(origins),'common origins; reports',out)
    print(summary[summary.horizon_weeks.eq(1)][['history_weeks','model','RMSE','MAE']].to_string(index=False))
    return audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weeks-csv',type=Path,default=Path('results/stage10_preflight/complete_weeks.csv'))
    p.add_argument('--output-dir',type=Path,default=Path('results/stage10_weekly'))
    p.add_argument('--without-arima',action='store_true')
    a=p.parse_args();run(a.weeks_csv,a.output_dir,use_arima=not a.without_arima)
if __name__=='__main__':main()
