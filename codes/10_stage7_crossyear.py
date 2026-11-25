"""Summarize completed Stage 7A adaptive runs without pooling case-count scales.

Example:
 python codes/10_stage7_crossyear.py \
   --inputs C:/Naoki_runs/2020/stage7_adaptive C:/Naoki_runs/2021/stage7_adaptive \
   --output-dir C:/Naoki_runs/stage7_comparison
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    metrics=[]
    selections=[]
    audits=[]
    for folder in a.inputs:
        for file in ('strategy_metrics.csv','adaptive_forecasts.csv','audit.json'):
            if not (folder/file).is_file():
                raise FileNotFoundError(f'Expected {folder/file}')
        m=pd.read_csv(folder/'strategy_metrics.csv')
        f=pd.read_csv(folder/'adaptive_forecasts.csv')
        audit=json.loads((folder/'audit.json').read_text(encoding='utf-8'))
        m['year']=int(audit['year'])
        f['year']=int(audit['year'])
        metrics.append(m)
        selections.append(f)
        audits.append(audit)
    if len({x['year'] for x in audits})!=len(audits):
        raise ValueError('Each input must refer to a different year')
    if len({(x['lookback'],x['min_calibration'],x['zero_clipped'],x['alpha']) for x in audits})!=1:
        raise ValueError('Cannot compare runs with different adaptive rules/interval settings')
    m=pd.concat(metrics,ignore_index=True)
    f=pd.concat(selections,ignore_index=True)
    compare=m.pivot_table(index=['year','horizon_days','evaluation_subset'],
                          columns='strategy',values='RMSE',aggfunc='first').reset_index()
    if {'adaptive_recent_MAE','persistence'}.issubset(compare.columns):
        compare['adaptive_skill_pct_vs_persistence']=100*(
            1-compare.adaptive_recent_MAE/compare.persistence)
    choice=(f.groupby(['year','horizon_days','selection_status','candidate'])
            .size().reset_index(name='n_selected'))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    m.to_csv(a.output_dir/'all_strategy_metrics.csv',index=False)
    compare.to_csv(a.output_dir/'rmse_comparison_by_year_horizon.csv',index=False)
    choice.to_csv(a.output_dir/'selection_frequencies.csv',index=False)
    (a.output_dir/'input_audits.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    print('\nStage 7A adaptive skill relative to persistence. Positive means better:')
    cols=['year','horizon_days','evaluation_subset','adaptive_skill_pct_vs_persistence']
    print(compare[cols].to_string(index=False))
    print('\nInterpretation: within-year normalized skill only. These are not independent pathogen replicates.')
    print('Output:',a.output_dir.resolve())

if __name__=='__main__':
    main()
