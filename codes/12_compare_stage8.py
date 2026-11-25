"""Compare fixed Stage 8 selector to Stage 7 and frozen naive controls.

This is a retrospective stress test on years already examined during study
planning. It does NOT provide a pristine holdout assessment. All methods are
compared on identical origin/horizon pairs, optionally after BOTH Stage7 and
Stage8 warmups. Never pool raw RMSE across countries/years with different scales.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def summary(f):
    rows=[]
    for (year,h,strategy),g in f.groupby(['year','horizon_days','strategy']):
        e=g.predicted.to_numpy(float)-g.actual.to_numpy(float)
        rows.append(dict(year=int(year),horizon_days=int(h),strategy=strategy,
            n_origins=len(g),RMSE=float(np.sqrt(np.mean(e**2))),
            MAE=float(np.mean(abs(e))),underprediction_rate=float((e<0).mean()),
            bias=float(np.mean(e)),mean_underprediction=float(np.maximum(-e,0).mean()),
            severe_underprediction_rate=float(np.mean((g.actual.to_numpy(float)>=10)&
                                     (e < -0.5*g.actual.to_numpy(float)))),
            p95_absolute_error=float(np.quantile(np.abs(e),0.95))))
    return pd.DataFrame(rows)


def read_year(year,folder,stage7=None):
    folder=Path(folder)
    stage8=pd.read_csv(folder/'decisions.csv',parse_dates=['origin_date','target_date'])
    if not (stage8.year==year).all(): raise ValueError('Incorrect year Stage8 file')
    keys=['origin_date','target_date','horizon_days']
    if stage8.duplicated(keys).any(): raise ValueError('Duplicate Stage8 origins')
    if stage7 is not None:
        old=pd.read_csv(stage7,parse_dates=['origin_date','target_date'])
        if not (old.year==year).all() or old.duplicated(keys).any():
            raise ValueError('Incorrect/duplicated Stage7 rows')
        matched=stage8.merge(old[keys+['predicted','actual','selection_status']],on=keys,
             how='inner',validate='one_to_one',suffixes=('_8','_7'))
        if len(matched)!=len(stage8):
            raise ValueError('Stage7/Stage8 do not contain identical origin/horizon sets')
        if not np.allclose(matched.actual_8,matched.actual_7):
            raise ValueError('Stage7/Stage8 targets disagree')
        keep=matched.eligible_history & matched.selection_status.ne('cold_start_fallback')
        keys_to_keep=matched.loc[keep,keys]
        old=old.merge(keys_to_keep,on=keys,how='inner')
        stage8=stage8.merge(keys_to_keep,on=keys,how='inner')
    else:
        old=None
        stage8=stage8[stage8.eligible_history].copy()
    if stage8.empty: raise ValueError('No shared post-warmup forecasts')
    # The fixed anchor forecasts are preserved in 'fixed_forecasts.csv', generated
    # from the original input forecasts during Stage 8.
    fixed=pd.read_csv(folder/'fixed_forecasts.csv',parse_dates=['origin_date','target_date'])
    fixed=fixed.merge(stage8[keys],on=keys,how='inner')
    if fixed.groupby(keys).strategy.nunique().min()<3:
        raise ValueError('Missing fixed baselines in matched control forecasts')
    combined=[]
    st8=stage8[keys+['actual','predicted']].copy();st8['strategy']='stage8_conservative';st8['year']=year
    combined.append(st8)
    if old is not None:
        st7=old[keys+['actual','predicted']].copy();st7['strategy']='stage7_recent_MAE';st7['year']=year
        combined.append(st7)
    fixed=fixed[fixed.strategy.isin(['persistence','seasonal_naive_7','mean_last_7','SARIMA_h60','RNN_h60'])].copy()
    fixed['year']=year
    combined.append(fixed[['year']+keys+['actual','predicted','strategy']])
    data=pd.concat(combined,ignore_index=True)
    if data.duplicated(['year','strategy']+keys).any():raise ValueError('Duplicate candidate after merging')
    actuals=data.groupby(keys).actual.agg(['min','max'])
    if (actuals['max']-actuals['min']>1e-6).any():raise ValueError('Actual mismatch')
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',action='append',required=True,help='YEAR=stage8-output-folder, repeated')
    p.add_argument('--stage7',action='append',default=[],help='YEAR=Stage7/adaptive_forecasts.csv, repeated')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    def parse_pairs(parts):
        result={}
        for item in parts:
            year,separator,path=item.partition('=')
            if not separator or not year.isdigit() or not path:raise ValueError(f'Invalid YEAR=PATH: {item}')
            if int(year) in result:raise ValueError(f'Duplicate year {year}')
            result[int(year)]=Path(path)
        return result
    inputs=parse_pairs(a.input)
    old=parse_pairs(a.stage7)
    if old and set(inputs)!=set(old):
        raise ValueError('Provide Stage7 files for every Stage8 year or for none')
    data=pd.concat([read_year(y,folder,old.get(y)) for y,folder in sorted(inputs.items())],ignore_index=True)
    summary_df=summary(data)
    anchor=summary_df[summary_df.strategy.eq('seasonal_naive_7')][['year','horizon_days','RMSE']].rename(columns={'RMSE':'anchor_RMSE'})
    result=summary_df.merge(anchor,on=['year','horizon_days'],validate='many_to_one')
    result['relative_skill_vs_seasonal_naive']=1-result.RMSE/result.anchor_RMSE
    year_horizon=data[['year','horizon_days','origin_date']].drop_duplicates().groupby(['year','horizon_days']).size()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.output_dir/'matched_strategy_metrics.csv',index=False)
    data.to_csv(a.output_dir/'matched_forecasts.csv',index=False)
    info={'years':sorted(inputs),'n_unique_origin_horizons':int(len(data[['year','horizon_days','origin_date']].drop_duplicates())),
          'post_warmup_counts_by_year_horizon':{f'{yr}_{h}':int(v) for (yr,h),v in year_horizon.items()},
          'stage7_compared':bool(old),
          'scientific_status':'exploratory retrospective comparison on previously examined years; not independent holdout'}
    (a.output_dir/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('\n5-day matched comparison:')
    print(result[result.horizon_days.eq(5)][['year','strategy','n_origins','RMSE','relative_skill_vs_seasonal_naive']].to_string(index=False))
    print('Saved:',a.output_dir)
if __name__=='__main__':main()
