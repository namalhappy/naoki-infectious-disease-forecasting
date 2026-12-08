"""PLOS ONE revision: audit archived seed forecasts and evaluate five-member ensembles.
Run from any location: python P01_neural_ensemble.py --repo PATH_TO_CLONED_REPOSITORY
Dependencies: numpy, pandas. Does not train models or modify source archives.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SEEDS={7,42,123,314,2026}
YEARS={2020:21,2021:34,2022:15}
MODELS={'RNN','LSTM','StackedLSTM','Seq2Seq'}
HIST={30,60,90,120}; HOR={1,3,5,7,14}
KEY=['year','model','history_days','horizon_days']
ORIGIN=KEY+['origin_date','target_date']

def require(condition,message):
    if not condition: raise ValueError(message)

def metrics(a,p):
    a=np.asarray(a,float); p=np.asarray(p,float); e=p-a
    eligible=a>=10
    return {'n':len(a),'RMSE':np.sqrt(np.mean(e**2)), 'MAE':np.mean(abs(e)),
            'bias':np.mean(e),'underprediction_rate':np.mean(e<0),
            'severe_underprediction_n':int(np.sum(eligible & (p<0.5*a))),
            'severe_eligible_n':int(eligible.sum()),
            'severe_underprediction_rate':np.mean(p[eligible]<0.5*a[eligible]) if eligible.any() else np.nan,
            'negative_prediction_n':int(np.sum(p<0)),
            'R2':1-np.sum(e**2)/np.sum((a-a.mean())**2) if np.var(a)>0 else np.nan}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--out',type=Path,default=None)
    args=parser.parse_args(); out=args.out or args.repo/'results'/'plos_revision'/'P01'; out.mkdir(parents=True,exist_ok=True)
    frames=[]; audit=[]
    for year,n in YEARS.items():
        path=args.repo/'results'/'published'/'covid'/str(year)/'neural'/'forecasts.csv'
        df=pd.read_csv(path); df['year']=year
        require(set(df.model)==MODELS and set(df.seed)==SEEDS and set(df.history_days)==HIST and set(df.horizon_days)==HOR, f'{year}: unexpected grid')
        require(len(df)==n*4*4*5*5,f'{year}: wrong number of records')
        require(not df.duplicated(ORIGIN+['seed']).any(),f'{year}: duplicate predictions')
        require(np.isfinite(df[['actual','predicted','error']].to_numpy()).all(),f'{year}: nonfinite data')
        require((df.actual>=0).all(),f'{year}: negative actuals')
        require(np.allclose(df.predicted-df.actual,df.error,rtol=0,atol=1e-6),f'{year}: inconsistent errors')
        origin=pd.to_datetime(df.origin_date); target=pd.to_datetime(df.target_date); start=pd.to_datetime(df.train_start)
        require(((target-origin).dt.days==df.horizon_days).all(),f'{year}: invalid horizon')
        require(((origin-start).dt.days+1==df.history_days).all(),f'{year}: invalid history')
        g=df.groupby(ORIGIN,sort=False)
        require(g.seed.nunique().eq(5).all() and g.size().eq(5).all(),f'{year}: incomplete seed group')
        require(g.actual.nunique().eq(1).all(),f'{year}: target mismatch within ensemble')
        require(df.groupby(['origin_date','target_date']).actual.nunique().eq(1).all(),f'{year}: target mismatch across models')
        require(df.groupby(['target_date']).actual.nunique().eq(1).all(),f'{year}: target mismatch across origins')
        sets=df.groupby(['model','history_days','horizon_days','seed']).origin_date.agg(lambda s: tuple(sorted(s)))
        require(len(set(sets))==1 and len(sets.iloc[0])==n,f'{year}: unmatched origins')
        audit.append({'year':year,'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(df),'origins':n,'ensemble_groups':g.ngroups,'negative_seed_predictions':int((df.predicted<0).sum()),'duplicate_rows':0,'incomplete_groups':0})
        frames.append(df)
    data=pd.concat(frames,ignore_index=True)
    # Preserve archived forecasts exactly; do not silently truncate negative predictions.
    ens=data.groupby(ORIGIN,as_index=False).agg(actual=('actual','first'),predicted=('predicted','mean'),seed_sd=('predicted','std'),n_seeds=('seed','nunique'))
    ens['error']=ens.predicted-ens.actual
    ens['predicted_clipped']=ens.predicted.clip(lower=0)
    ens.to_csv(out/'ensemble_forecasts.csv',index=False)
    seed_rows=[]; ensemble_rows=[]
    for key,g in data.groupby(KEY):
        label=dict(zip(KEY,key)); ss=[]
        for s,sg in g.groupby('seed'):
            m=metrics(sg.actual,sg.predicted); ss.append(m['RMSE']); seed_rows.append({**label,'seed':s,**m})
        eg=ens
        for col,value in label.items(): eg=eg[eg[col]==value]
        pm=metrics(g.actual,g.predicted); em=metrics(eg.actual,eg.predicted); cm=metrics(eg.actual,eg.predicted_clipped)
        ensemble_rows.append({**label,'n_origins':len(eg),'n_seeds':len(ss),**{'pooled_'+k:v for k,v in pm.items()},**{'ensemble_'+k:v for k,v in em.items()},**{'clipped_ensemble_'+k:v for k,v in cm.items()},'seed_RMSE_mean':np.mean(ss),'seed_RMSE_SD':np.std(ss,ddof=1),'seed_RMSE_min':min(ss),'seed_RMSE_max':max(ss),'relative_RMSE_reduction_pct':100*(1-em['RMSE']/pm['RMSE']) if pm['RMSE']>0 else np.nan})
    res=pd.DataFrame(ensemble_rows).sort_values(KEY); res.to_csv(out/'ensemble_metrics.csv',index=False)
    pd.DataFrame(seed_rows).sort_values(KEY+['seed']).to_csv(out/'seed_metrics.csv',index=False)
    best=res.loc[res.groupby(['year','horizon_days']).ensemble_RMSE.idxmin()].sort_values(['year','horizon_days']); best.to_csv(out/'retrospective_best_neural.csv',index=False)
    summary=res.groupby(['year','horizon_days']).agg(configurations=('model','size'),mean_relative_reduction_pct=('relative_RMSE_reduction_pct','mean'),min_relative_reduction_pct=('relative_RMSE_reduction_pct','min'),max_relative_reduction_pct=('relative_RMSE_reduction_pct','max')).reset_index(); summary.to_csv(out/'horizon_summary.csv',index=False)
    (out/'audit.json').write_text(json.dumps({'archives':audit,'rows':len(data),'ensemble_predictions':len(ens),'configurations':len(res),'negative_ensemble_predictions':int((ens.predicted<0).sum()),'notes':['Primary analysis preserves archived raw predictions. Clipped ensemble sensitivity clips after averaging.','Severe underprediction rate denominator includes only actual >=10.','Best configurations are retrospective minima, not operational selections.','No MASE or baseline skill computed: training observations and matched baseline forecasts required.']},indent=2),encoding='utf-8')
    cols=['year','model','history_days','n_origins','pooled_RMSE','ensemble_RMSE','ensemble_MAE','seed_RMSE_SD','relative_RMSE_reduction_pct']; print(best.loc[best.horizon_days.eq(5),cols].to_string(index=False));print(f'Outputs: {out.resolve()}')
if __name__=='__main__': main()
