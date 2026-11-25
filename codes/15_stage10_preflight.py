"""Stage 10 frozen Mpox snapshot check, weekday-origin cohort plan and complete-week totals."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def build(prepared:Path,out:Path, max_history=120,max_horizon=14):
    prepared=Path(prepared);out=Path(out)
    qc=json.loads((prepared/'qc.json').read_text(encoding='utf-8'))
    if qc.get('status')!='READY': raise ValueError('Stage 9 QC is not READY')
    adapter=prepared/'mhlw_adapter'/'newly_confirmed_cases_daily.csv'
    canonical=prepared/'mpox_daily.csv'
    if sha(adapter)!=qc['adapter_csv_sha256']: raise ValueError('Adapter snapshot hash mismatch')
    raw=Path(qc['raw_csv'])
    if raw.is_file() and sha(raw)!=qc['raw_csv_sha256']:raise ValueError('Raw Mpox snapshot changed')
    f=pd.read_csv(canonical)
    if list(f.columns)!=['date','new_cases']:raise ValueError('Wrong prepared CSV schema')
    f.date=pd.to_datetime(f.date,errors='raise')
    if f.date.duplicated().any():raise ValueError('Duplicate dates')
    if len(f)!=len(pd.date_range(f.date.iloc[0],f.date.iloc[-1],freq='D')):raise ValueError('Missing date')
    if (f.date.diff().dropna()!=pd.Timedelta(days=1)).any():raise ValueError('Nonconsecutive dates')
    if f.new_cases.isna().any() or not np.isfinite(f.new_cases).all() or (f.new_cases<0).any():raise ValueError('Invalid counts')
    if len(f)<max_history+max_horizon+1:raise ValueError('Not enough days')
    l=pd.read_csv(adapter)
    if not np.array_equal(pd.to_datetime(l.Date).values,f.date.values) or not np.allclose(l.ALL,f.new_cases):
        raise ValueError('Adapter and canonical series disagree')
    f['weekday']=f.date.dt.day_name();f['weekday_index']=f.date.dt.weekday
    origin_rows=[]
    for offset in range(7):
        sliced=f.iloc[offset:].reset_index(drop=True)
        origins=list(range(max_history-1,len(sliced)-max_horizon,7))
        if not origins:raise ValueError('Not enough origins for weekday offset '+str(offset))
        for o in origins:
            origin_rows.append(dict(offset=offset,origin_date=sliced.date.iloc[o],weekday=sliced.weekday.iloc[o],
                target_last=sliced.date.iloc[o+max_horizon]))
    origin=pd.DataFrame(origin_rows).sort_values('origin_date').reset_index(drop=True)
    if origin.origin_date.duplicated().any():raise AssertionError('Overlapping weekday cohorts')
    if origin.weekday.nunique()!=7:raise AssertionError('Some weekdays missing')
    origin['origin_date']=origin.origin_date.dt.strftime('%Y-%m-%d')
    origin['target_last']=origin.target_last.dt.strftime('%Y-%m-%d')
    f['week_start']=f.date-pd.to_timedelta(f.date.dt.weekday,unit='D')
    weekly=f.groupby('week_start').agg(week_total=('new_cases','sum'),n_days=('date','count')).reset_index()
    full=weekly[weekly.n_days.eq(7)].copy()
    full['week_end']=full.week_start+pd.Timedelta(days=6)
    if len(full)<23:raise ValueError('Too few full ISO weeks for planned weekly evaluation')
    # Verify all consecutive full weeks; do not treat partial weeks as zero or extrapolate.
    if (full.week_start.diff().dropna()!=pd.Timedelta(days=7)).any(): raise ValueError('Missing complete week')
    full['week_start']=full.week_start.dt.strftime('%Y-%m-%d')
    full['week_end']=full.week_end.dt.strftime('%Y-%m-%d')
    weekly_day=f.groupby('weekday_index').agg(weekday=('weekday','first'),n_days=('new_cases','size'),
        mean_cases=('new_cases','mean'),zero_days=('new_cases',lambda a:int((a==0).sum())),
        total_cases=('new_cases','sum')).reset_index()
    out.mkdir(parents=True,exist_ok=True)
    origin.to_csv(out/'origin_plan.csv',index=False)
    full.to_csv(out/'complete_weeks.csv',index=False)
    weekly_day.to_csv(out/'weekday_reporting.csv',index=False)
    audit={'status':'READY','study':'Stage10 weekday-balanced daily origin cohorts and non-overlapping weekly sensitivity',
        'raw_sha256':qc['raw_csv_sha256'],'adapter_sha256':qc['adapter_csv_sha256'],
        'stage9_qc_sha256':sha(prepared/'qc.json'),'series_sha256':sha(canonical),
        'date_start':str(f.date.iloc[0].date()),'date_end':str(f.date.iloc[-1].date()),
        'n_daily_records':len(f),'n_weekday_cohorts':7,
        'n_unique_forecast_origins':len(origin),'origins_by_weekday':{str(k):int(v) for k,v in origin.weekday.value_counts().items()},
        'n_complete_monday_sunday_weeks':len(full),'excluded_partial_weeks':int((weekly.n_days<7).sum()),
        'daily_protocol':'Seven fixed 7-day-spaced weekday cohorts; Stage 8 calibration retains 8 WEEKLY decisions per horizon',
        'weekly_protocol':'Separate outcome: nonoverlapping Monday-Sunday reported-case totals; incomplete weeks discarded',
        'research_status':'exploratory retrospective dataset; Mpox outcomes previously inspected; NOT independent prospective validation'}
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
    return audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-dir',type=Path,default=Path('data/Mpox/prepared/World_2022'))
    p.add_argument('--output-dir',type=Path,default=Path('results/stage10_preflight'))
    a=p.parse_args();build(a.prepared_dir,a.output_dir)
if __name__=='__main__':main()
