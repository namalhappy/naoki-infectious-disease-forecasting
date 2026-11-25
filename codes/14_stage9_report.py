"""Stage 9: independent-disease report for unchanged Stage 8 policy.

This report never trains, tunes, or selects a winning rule after viewing the mpox
outcomes. It evaluates Stage 8 and every *predeclared* fixed candidate on the
same after-warmup forecast origins, and audits provenance/timing.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

POOL=('persistence','seasonal_naive_7','mean_last_7','SARIMA_h60','RNN_h60')
K=['origin_date','target_date','horizon_days']

def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def calculate(g):
    a=g.actual.to_numpy(dtype=float)
    p=g.predicted.to_numpy(dtype=float)
    error=p-a
    return {'n_origins':len(g),'RMSE':float(np.sqrt(np.mean(error*error))),
            'MAE':float(np.mean(np.abs(error))),
            'bias':float(np.mean(error)),
            'severe_underprediction_n':int(np.sum((a>=10)&(p<0.5*a))),
            'severe_underprediction_rate':float(np.mean((a>=10)&(p<0.5*a))),
            'underprediction_rate':float(np.mean(error<0)),
            'mean_underprediction_count':float(np.mean(np.maximum(a-p,0))),
            'p95_absolute_error':float(np.quantile(np.abs(error),.95)),
            'r2':float(1-np.sum(error**2)/np.sum((a-a.mean())**2))
                  if np.sum((a-a.mean())**2)>0 else None}

def block_ci_from_paired(a,b,nsamples=1200,block=3,seed=2026):
    """Exploratory circular block resampling by *forecast origin*, not seeds."""
    a=np.asarray(a,float);b=np.asarray(b,float)
    if len(a)!=len(b):raise ValueError('Paired predictions not same size')
    n=len(a)
    if n<5:return np.nan,np.nan
    rng=np.random.default_rng(seed);diff=[]
    for _ in range(nsamples):
        idx=[]
        while len(idx)<n:
            j=int(rng.integers(n))
            idx.extend([(j+k)%n for k in range(block)])
        idx=np.asarray(idx[:n])
        base=float(np.sqrt(np.mean(b[idx]**2)))
        adap=float(np.sqrt(np.mean(a[idx]**2)))
        if base>1e-12:diff.append(100*(base-adap)/base)
    if len(diff)<nsamples//2:return np.nan,np.nan
    return map(float,np.quantile(diff,[.025,.975]))

def run(prepared,stage8,output):
    prepared=Path(prepared);stage8=Path(stage8);output=Path(output)
    for f in (prepared/'qc.json',prepared/'mpox_daily.csv',
              stage8/'decisions.csv',stage8/'fixed_forecasts.csv',
              stage8/'candidate_trace.csv',stage8/'manifest.json'):
        if not f.is_file():raise FileNotFoundError(f)
    qc=json.loads((prepared/'qc.json').read_text(encoding='utf-8'))
    if qc['status']!='READY':raise ValueError('Dataset did not pass strict QC')
    adapter=prepared/'mhlw_adapter'/'newly_confirmed_cases_daily.csv'
    if hash_file(adapter)!=qc['adapter_csv_sha256']:
        raise ValueError('Prepared adapter has changed since QC')
    # Verify the source snapshot itself has not been modified.
    src=Path(qc['raw_csv'])
    if src.is_file() and hash_file(src)!=qc['raw_csv_sha256']:
        raise ValueError('Source snapshot hash mismatch')
    decisions=pd.read_csv(stage8/'decisions.csv',parse_dates=['origin_date','target_date','latest_used_target_date'])
    fixed=pd.read_csv(stage8/'fixed_forecasts.csv',parse_dates=['origin_date','target_date'])
    trace=pd.read_csv(stage8/'candidate_trace.csv',parse_dates=['origin_date','latest_used_target_date'])
    manifest=json.loads((stage8/'manifest.json').read_text(encoding='utf-8'))
    # Frozen parameter comparison against expected (this is the *existing* Stage 8 code, not a new policy).
    expected={'lookback':8,'min_history':5,'improvement':.15,'tail_tolerance':1.10,
              'switch_gain':.10,'cooldown':2,'tail_weight':.25,'underweight':1.5,
              'jump_ratio':3.0,'interval_alpha':.10}
    if manifest.get('params')!=expected or manifest.get('pool')!=list(POOL):
        raise ValueError('Stage 8 policy differs from previously frozen parameters / pool')
    if not (decisions.year==int(qc['start'][:4])).all():
        raise ValueError('Stage 8 year does not match prepared dataset')
    if decisions.duplicated(K).any() or fixed.duplicated(K+['strategy']).any():
        raise ValueError('Duplicate forecast key')
    if len(decisions)!=decisions.origin_date.nunique()*decisions.horizon_days.nunique():
        raise ValueError('Incomplete decision grid')
    if not (decisions.target_date>decisions.origin_date).all():
        raise ValueError('Invalid forecast target date')
    if not ((decisions.target_date-decisions.origin_date).dt.days==decisions.horizon_days).all():
        raise ValueError('Target dates inconsistent with horizon')
    for name,f in [('decision',decisions),('trace',trace)]:
        valid=f.latest_used_target_date.notna()
        if not (f.loc[valid,'latest_used_target_date']<f.loc[valid,'origin_date']).all():
            raise ValueError(f'Future target data used in {name}')
    if not fixed.strategy.isin(POOL).all():raise ValueError('Unexpected fixed model name')
    # Ensure every retrospective target matches prepared incidence dataset.
    true_series=pd.read_csv(prepared/'mpox_daily.csv',parse_dates=['date'])
    expected_truth=true_series.set_index('date').new_cases
    for f in (decisions,fixed):
        truth=f.target_date.map(expected_truth)
        if truth.isna().any() or not np.allclose(truth.to_numpy(float),f.actual.to_numpy(float)):
            raise ValueError('Targets disagree with archived prepared dataset')
    valid=decisions[decisions.eligible_history].copy()
    if valid.empty:raise ValueError('Stage 8 has zero after-warmup origins; need longer daily record')
    keys=valid[K].copy()
    fixed=fixed.merge(keys,on=K,how='inner',validate='many_to_one')
    if not fixed.groupby(K).strategy.nunique().eq(len(POOL)).all():
        raise ValueError('Fixed candidate pool incomplete after warmup')
    adaptive=valid[K+['actual','predicted','interval_low','interval_high','selected','status']].copy()
    adaptive['strategy']='stage8_conservative'
    data=pd.concat([adaptive[K+['actual','predicted','strategy']],
                    fixed[K+['actual','predicted','strategy']]],ignore_index=True)
    if (data.predicted<0).any():raise ValueError('Negative post-clipping predictions in comparison')
    summary=[]
    for (h,strategy),grp in data.groupby(['horizon_days','strategy']):
        summary.append({'horizon_days':int(h),'strategy':strategy,**calculate(grp)})
    m=pd.DataFrame(summary)
    anchor=m[m.strategy.eq('seasonal_naive_7')][['horizon_days','RMSE']].rename(columns={'RMSE':'anchor_RMSE'})
    m=m.merge(anchor,on='horizon_days',validate='many_to_one')
    m['rmse_skill_vs_seasonal_naive_pct']=100*(m.anchor_RMSE-m.RMSE)/m.anchor_RMSE
    # No oracle comparison masquerading as a deployable method: every candidate reported separately.
    pair=[]
    for h,grp in data.groupby('horizon_days'):
        piv=grp.pivot(index=['origin_date','target_date','horizon_days'],columns='strategy',values='predicted')
        y=grp.drop_duplicates(K).set_index(K).loc[piv.index,'actual'].to_numpy(dtype=float)
        e_a=piv['stage8_conservative'].to_numpy(dtype=float)-y
        for ref in POOL:
            e_b=piv[ref].to_numpy(dtype=float)-y
            rma=np.sqrt(np.mean(e_a*e_a));rmb=np.sqrt(np.mean(e_b*e_b))
            low,high=block_ci_from_paired(e_a,e_b)
            pair.append({'horizon_days':int(h),'comparator':ref,'n_origins':len(y),
                         'rmse_stage8':float(rma),'rmse_fixed':float(rmb),
                         'rmse_improvement_pct':float(100*(rmb-rma)/rmb) if rmb>0 else np.nan,
                         'block_bootstrap_95_lower_pct':low,
                         'block_bootstrap_95_upper_pct':high})
    switch_counts=decisions.groupby(['horizon_days','status']).size().reset_index(name='count')
    output.mkdir(parents=True,exist_ok=True)
    m.to_csv(output/'matched_strategy_metrics.csv',index=False)
    pd.DataFrame(pair).to_csv(output/'paired_rmse_comparisons.csv',index=False)
    switch_counts.to_csv(output/'decision_frequency.csv',index=False)
    data.to_csv(output/'matched_forecasts.csv',index=False)
    qa={'research_status':'external mpox retrospective data snapshot; 2022 WHO-derived revisions NOT an as-of-vintage real-time archive',
        'disease':'mpox','location':qc['location'],'date_range':[qc['start'],qc['end']],
        'data_sha256':qc['raw_csv_sha256'],'adapter_sha256':qc['adapter_csv_sha256'],
        'stage8_policy':'unchanged Stage 8 fixed defaults',
        'n_total_decisions':int(len(decisions)),'n_after_warmup':int(len(valid)),
        'n_horizons':int(valid.horizon_days.nunique()),
        'n_missing_matched_controls':0,'temporal_leakage_checks':'PASSED',
        'interval_interpretation':'Exploratory rolling bands, not calibrated 90% intervals',
        'bootstrap_interpretation':'Exploratory circular 3-origin block bootstrap; no multiple-testing correction; small samples',
        'data_limitations':'Reported-case dates reflect surveillance process, delays and revision; historic record is retrospective, not contemporaneously available vintage.'}
    (output/'audit.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print('\nStage 9 after-warmup, 5-day matched results:')
    print(m.loc[m.horizon_days.eq(5),['strategy','n_origins','RMSE','MAE',
         'severe_underprediction_n','rmse_skill_vs_seasonal_naive_pct']].to_string(index=False))
    print('\nSaved:',output.resolve())
    return qa

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',required=True,type=Path)
    p.add_argument('--stage8-dir',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args()
    run(a.prepared_dir,a.stage8_dir,a.output_dir)

if __name__=='__main__':main()
