"""Matched all-weekday assessment of 7 Stage-8 weekly-spaced Mpox cohorts.

No model/selector tuning; all weekday cohorts use the unchanged Stage 8 policy.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
POOL=('persistence','seasonal_naive_7','mean_last_7','SARIMA_h60','RNN_h60')
KEY=['origin_date','target_date','horizon_days']

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def calculate(data,cols):
    rows=[]
    for keys,g in data.groupby(cols):
        keys=keys if isinstance(keys,tuple) else (keys,)
        y=g.actual.to_numpy(float);p=g.predicted.to_numpy(float);e=p-y
        rows.append({**dict(zip(cols,keys)),'n_origins':len(g),'RMSE':float(np.sqrt(np.mean(e**2))),
            'MAE':float(np.mean(abs(e))),'bias':float(np.mean(e)),'underprediction_rate':float(np.mean(e<0)),
            'severe_underprediction_n':int(np.sum((y>=10)&(p<0.5*y))),
            'severe_underprediction_rate':float(np.mean((y>=10)&(p<0.5*y))),
            'p95_absolute_error':float(np.quantile(abs(e),.95))})
    return pd.DataFrame(rows)

def build(prepared,preflight,root,out):
    prepared=Path(prepared);preflight=Path(preflight);root=Path(root);out=Path(out)
    qa=json.loads((preflight/'audit.json').read_text(encoding='utf-8'))
    qc=json.loads((prepared/'qc.json').read_text(encoding='utf-8'))
    if qa['adapter_sha256']!=qc['adapter_csv_sha256'] or qa['raw_sha256']!=qc['raw_csv_sha256']:
        raise ValueError('Snapshot mismatch')
    adapter=prepared/'mhlw_adapter'/'newly_confirmed_cases_daily.csv'
    if sha(adapter)!=qa['adapter_sha256']:raise ValueError('Adapter changed since preflight')
    truth=pd.read_csv(prepared/'mpox_daily.csv').set_index('date').new_cases
    plan=pd.read_csv(preflight/'origin_plan.csv')
    frame=[];decision_rows=[]
    for offset in range(7):
        cohort_dirs=list(root.glob(f'offset_{offset}_*'))
        if len(cohort_dirs)!=1:raise FileNotFoundError(f'Expected exactly one cohort for offset={offset}; found {cohort_dirs}')
        cohort=cohort_dirs[0]
        c=json.loads((cohort/'stage10_cohort.json').read_text(encoding='utf-8'))
        if c['adapter_sha256']!=qa['adapter_sha256']:raise ValueError('Cohort snapshot mismatch')
        sel=cohort/'selector'
        decisions=pd.read_csv(sel/'decisions.csv')
        fixed=pd.read_csv(sel/'fixed_forecasts.csv')
        trace=pd.read_csv(sel/'candidate_trace.csv')
        manifest=json.loads((sel/'manifest.json').read_text(encoding='utf-8'))
        expected_params={'lookback':8,'min_history':5,'improvement':0.15,'tail_tolerance':1.10,
            'switch_gain':0.10,'cooldown':2,'tail_weight':0.25,'underweight':1.5,'jump_ratio':3.0,'interval_alpha':0.10}
        if manifest.get('params')!=expected_params or manifest.get('pool')!=list(POOL):
            raise ValueError('Selector rule differs from frozen Stage8')
        for k,filename in [('baseline','baseline'),('statistical','statistical'),('neural','neural')]:
            if manifest['input_sha256'][k]!=sha(cohort/filename/'forecasts.csv'):
                raise ValueError('Forecast changed after selector fit')
        for f in (decisions,fixed,trace):
            f['origin_date']=pd.to_datetime(f.origin_date)
            if 'target_date' in f:f['target_date']=pd.to_datetime(f.target_date)
            if 'latest_used_target_date' in f:
                f['latest_used_target_date']=pd.to_datetime(f.latest_used_target_date)
                valid=f.latest_used_target_date.notna()
                if not (f.loc[valid,'latest_used_target_date']<f.loc[valid,'origin_date']).all():
                    raise AssertionError('Temporal lookahead in selector')
        all_expected=pd.to_datetime(plan[plan.offset.eq(offset)].origin_date).tolist()
        if sorted(decisions.origin_date.unique().tolist())!=sorted(all_expected):raise ValueError('Origin mismatch in offset '+str(offset))
        if decisions.duplicated(KEY).any() or fixed.duplicated(KEY+['strategy']).any():raise ValueError('Duplicate forecasts')
        if not (decisions.origin_date.dt.weekday==(pd.Timestamp(qa['date_start'])+pd.Timedelta(days=119+offset)).weekday()).all():
            raise ValueError('Unexpected origin weekday')
        eligible=decisions[decisions.eligible_history.astype(bool)].copy()
        if eligible.empty:raise ValueError('No post-warmup records in cohort')
        matched=fixed.merge(eligible[KEY],on=KEY,validate='many_to_one')
        if len(matched)!=len(eligible)*len(POOL):raise ValueError('Missing matched fixed candidate')
        eligible=eligible[KEY+['actual','predicted','status','selected']].copy()
        eligible['strategy']='stage8_conservative'
        combined=pd.concat([matched[KEY+['actual','predicted','strategy']],eligible[KEY+['actual','predicted','strategy']]],ignore_index=True)
        for t in (decisions,fixed):
            exp=t.target_date.dt.strftime('%Y-%m-%d').map(truth)
            if exp.isna().any() or not np.allclose(exp,t.actual):raise ValueError('Actual values disagree with Mpox snapshot')
        if combined.predicted.isna().any() or (combined.predicted<0).any():raise ValueError('Unexpected negative prediction after clipping')
        combined['offset']=offset
        combined['weekday']=combined.origin_date.dt.day_name()
        frame.append(combined)
        eligible['offset']=offset
        decision_rows.append(eligible)
    z=pd.concat(frame,ignore_index=True)
    if z.duplicated(KEY+['strategy']).any():raise ValueError('Overlap between weekday cohorts')
    if z.origin_date.dt.dayofweek.nunique()!=7:raise ValueError('Not all weekdays evaluated')
    if not z.groupby(KEY).strategy.nunique().eq(6).all():raise ValueError('Candidate/target missing')
    pooled=calculate(z,['horizon_days','strategy'])
    weekday=calculate(z,['weekday','horizon_days','strategy'])
    reference=pooled[pooled.strategy.eq('seasonal_naive_7')][['horizon_days','RMSE']].rename(columns={'RMSE':'seasonal_rmse'})
    pooled=pooled.merge(reference,on='horizon_days')
    pooled['skill_vs_seasonal_pct']=np.where(pooled.seasonal_rmse>0,100*(pooled.seasonal_rmse-pooled.RMSE)/pooled.seasonal_rmse,np.nan)
    ref=weekday[weekday.strategy.eq('seasonal_naive_7')][['weekday','horizon_days','RMSE']].rename(columns={'RMSE':'seasonal_rmse'})
    weekday=weekday.merge(ref,on=['weekday','horizon_days'])
    weekday['skill_vs_seasonal_pct']=np.where(weekday.seasonal_rmse>0,100*(weekday.seasonal_rmse-weekday.RMSE)/weekday.seasonal_rmse,np.nan)
    dec=pd.concat(decision_rows,ignore_index=True)
    counts=dec.groupby(['offset','status','selected']).size().reset_index(name='count')
    out.mkdir(parents=True,exist_ok=True)
    z.to_csv(out/'matched_forecasts.csv',index=False)
    pooled.to_csv(out/'pooled_strategy_metrics.csv',index=False)
    weekday.to_csv(out/'weekday_strategy_metrics.csv',index=False)
    counts.to_csv(out/'decision_counts.csv',index=False)
    audit={'status':'COMPLETE','n_unique_origin_dates':int(z.origin_date.nunique()),
        'n_after_warmup_origin_horizon_pairs':int(len(z)/6),
        'n_matched_strategy_forecasts':len(z),'n_weekdays':int(z.weekday.nunique()),
        'n_candidate_models_including_selector':6,
        'origin_counts_by_weekday':{str(k):int(v) for k,v in dec.groupby('offset').origin_date.nunique().items()},
        'leakage_checks':'PASSED target_dates strictly earlier than decision origins for calibration',
        'model_policy':'Stage8 unchanged parameters across seven weekly-spaced cohorts',
        'limitations':'Origin shifts vary initial surveillance history by 0-6 days. Many forecast targets overlap; origins are dependent. Retrospective revised data; rules informed by earlier Mpox inspection; no untouched holdout.'}
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
    print('Pooled 5-day RMSE:')
    print(pooled[pooled.horizon_days.eq(5)][['strategy','n_origins','RMSE','severe_underprediction_n','skill_vs_seasonal_pct']].to_string(index=False))
    return audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,default=Path('data/Mpox/prepared/World_2022'))
    p.add_argument('--preflight-dir',type=Path,default=Path('results/stage10_preflight'))
    p.add_argument('--output-root',type=Path,default=Path(r'C:\Naoki_runs\mpox_world_2022\stage10_weekdays'))
    p.add_argument('--output-dir',type=Path,default=Path(r'C:\Naoki_runs\mpox_world_2022\stage10_report'))
    a=p.parse_args();build(a.prepared_dir,a.preflight_dir,a.output_root,a.output_dir)
if __name__=='__main__':main()
