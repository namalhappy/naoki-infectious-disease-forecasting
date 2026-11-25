"""Stage 10: seven offset cohorts preserve Stage 8 weekly calibration semantics.

Use unchanged Naoki Stage 1/2/3/8 scripts and fixed model settings. Because
Stage 8 uses the past 8 *forecast origins*, changing --step to 1 would change
its lookback to 8 days; we keep --step 7 in seven separate weekday cohorts.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import pandas as pd

STAGES=('baseline','statistical','neural','selector')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read_study(prepared,preflight):
    qc=json.loads((prepared/'qc.json').read_text(encoding='utf-8'))
    audit=json.loads((preflight/'audit.json').read_text(encoding='utf-8'))
    if qc.get('status')!='READY' or audit.get('status')!='READY':raise ValueError('Preflight not ready')
    adapter=prepared/'mhlw_adapter'/'newly_confirmed_cases_daily.csv'
    if sha(adapter)!=qc['adapter_csv_sha256'] or qc['adapter_csv_sha256']!=audit['adapter_sha256']:
        raise ValueError('Snapshot changed since preflight')
    return qc,audit,adapter

def complete_config(path,required,expected):
    if not path.is_file():return False
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get(required)!='COMPLETE':return False
    if 'failure_count' in data and data['failure_count']!=0:return False
    if 'training_fits_complete' in data and data['training_fits_complete']!=data.get('expected_training_fits'):return False
    if data.get('n_expected_origins',data.get('total_origins'))!=expected:return False
    return True

def run(prepared,preflight,root,offsets,stages,dry_run=False):
    prepared=Path(prepared);preflight=Path(preflight);root=Path(root)
    qc,audit,adapter=read_study(prepared,preflight)
    plan=pd.read_csv(preflight/'origin_plan.csv')
    if plan.origin_date.duplicated().any() or plan.weekday.nunique()!=7:raise ValueError('Invalid origin plan')
    start=pd.Timestamp(qc['start']);end=pd.Timestamp(qc['end'])
    for offset in offsets:
        if offset not in range(7):raise ValueError('Offsets must be 0..6')
        dates=plan.loc[plan.offset==offset,'origin_date'].tolist()
        expected=len(dates)
        if expected<8:raise ValueError('Insufficient origins in cohort')
        cohort=root/f'offset_{offset}_{pd.Timestamp(dates[0]).day_name().lower()}'
        outputs={s:cohort/s for s in STAGES}
        sample_start=str((start+pd.Timedelta(days=offset)).date())
        common=['--source','mhlw','--data-dir',str(adapter.parent),'--start',sample_start,'--end',str(end.date()),'--step','7']
        cmds={
            'baseline':[sys.executable,'codes/02_run_baselines.py',*common,'--output-dir',str(outputs['baseline'])],
            'statistical':[sys.executable,'codes/03_run_statistical.py',*common,'--baseline-forecasts',str(outputs['baseline']/'forecasts.csv'),'--output-dir',str(outputs['statistical'])],
            'neural':[sys.executable,'codes/04_run_neural.py',*common,'--seeds','42','123','2026','7','314','--epochs','200','--device','cuda',
                '--baseline-forecasts',str(outputs['baseline']/'forecasts.csv'),'--output-dir',str(outputs['neural']),'--resume'],
            'selector':[sys.executable,'codes/11_conservative_selector.py','--year','2022',
                '--baseline',str(outputs['baseline']/'forecasts.csv'),
                '--statistical',str(outputs['statistical']/'forecasts.csv'),
                '--neural',str(outputs['neural']/'forecasts.csv'),
                '--output-dir',str(outputs['selector'])]
        }
        print(f'\n=== Cohort offset={offset}, weekday={pd.Timestamp(dates[0]).day_name()}, origins={expected} ===',flush=True)
        for stage in STAGES:
            if stage not in stages:continue
            path=outputs[stage]
            if stage=='baseline':
                done=(path/'forecasts.csv').is_file()
                if done:
                    b=pd.read_csv(path/'forecasts.csv')
                    ours=b[b.model.eq('persistence')&b.history_days.eq(120)&b.horizon_days.eq(5)]
                    if sorted(ours.origin_date.tolist())!=sorted(dates):raise ValueError(f'Stale baseline output: {path}')
            elif stage=='statistical':
                done=complete_config(path/'run_config.json','analysis_status',expected) and (path/'forecasts.csv').is_file()
            elif stage=='neural':
                done=complete_config(path/'run_config.json','status',expected) and (path/'forecasts.csv').is_file()
            else:
                done=(path/'manifest.json').is_file() and (path/'decisions.csv').is_file()
                if done:
                    m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
                    for kind,pth in [('baseline',outputs['baseline']/'forecasts.csv'),
                                     ('statistical',outputs['statistical']/'forecasts.csv'),('neural',outputs['neural']/'forecasts.csv')]:
                        if m.get('input_sha256',{}).get(kind)!=sha(pth):raise ValueError('Selector input changed: '+str(pth))
            if done:
                print('SKIP complete:',stage,flush=True)
                continue
            cmd=cmds[stage]
            print(('DRY ' if dry_run else 'RUN ')+subprocess.list2cmdline(cmd),flush=True)
            if dry_run:continue
            if stage=='selector' and path.exists() and any(path.iterdir()):
                raise ValueError('Selector output exists but is incomplete; use a NEW empty output root; do not overwrite')
            subprocess.run(cmd,check=True)
            if stage=='statistical' and not complete_config(path/'run_config.json','analysis_status',expected):
                raise RuntimeError('Statistical fit incomplete; inspect failures.csv')
            if stage=='neural' and not complete_config(path/'run_config.json','status',expected):
                raise RuntimeError('Neural fit incomplete; inspect run_config.json and failures.csv')
        if not dry_run:
            cohort.mkdir(parents=True,exist_ok=True)
            (cohort/'stage10_cohort.json').write_text(json.dumps(dict(offset=offset,weekday=pd.Timestamp(dates[0]).day_name(),
                first_origin=dates[0],last_origin=dates[-1],expected_origins=expected,
                adapter_sha256=audit['adapter_sha256'],raw_sha256=audit['raw_sha256'],
                run_type='exploratory retrospective, unchanged Stage8 policy within each weekly-spaced cohort'),indent=2),encoding='utf-8')
    print('\nCohort runner finished. Completed stages:',', '.join(stages))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,default=Path('data/Mpox/prepared/World_2022'))
    p.add_argument('--preflight-dir',type=Path,default=Path('results/stage10_preflight'))
    p.add_argument('--output-root',type=Path,default=Path(r'C:\Naoki_runs\mpox_world_2022\stage10_weekdays'))
    p.add_argument('--offsets',type=int,nargs='+',default=list(range(7)))
    p.add_argument('--stages',choices=STAGES,nargs='+',default=list(STAGES))
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();run(a.prepared_dir,a.preflight_dir,a.output_root,a.offsets,a.stages,a.dry_run)
if __name__=='__main__':main()
