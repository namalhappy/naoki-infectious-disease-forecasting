"""Fast synthetic checks: run from Naoki root with python tests/test_stage10.py."""
import sys, tempfile, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

CODES=Path(__file__).resolve().parents[1]/'codes'
sys.path.insert(0,str(CODES))
import importlib.util

def load(num,filename):
    s=importlib.util.spec_from_file_location(f'stage10_{num}',CODES/filename)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

pre=load('15','15_stage10_preflight.py')
week=load('16','16_stage10_weekly.py')
runner=load('17','17_stage10_weekday_runner.py')

def checks():
    with tempfile.TemporaryDirectory(prefix='naoki_stage10_') as td:
        root=Path(td);prepared=root/'data/Mpox/prepared/World_2022'
        adapter=prepared/'mhlw_adapter';adapter.mkdir(parents=True)
        dates=pd.date_range('2022-05-01','2022-12-31')
        rng=np.random.default_rng(42)
        daily=(rng.poisson(60,len(dates))*np.where(dates.weekday==0,5,1)).astype(int)
        f=pd.DataFrame({'date':dates.strftime('%Y-%m-%d'),'new_cases':daily})
        f.to_csv(prepared/'mpox_daily.csv',index=False)
        f.rename(columns={'date':'Date','new_cases':'ALL'}).to_csv(adapter/'newly_confirmed_cases_daily.csv',index=False)
        h=hashlib.sha256((adapter/'newly_confirmed_cases_daily.csv').read_bytes()).hexdigest()
        (prepared/'qc.json').write_text(json.dumps({'status':'READY','start':'2022-05-01','end':'2022-12-31',
            'raw_csv':'missing_source.csv','raw_csv_sha256':'synthetic-test', 'adapter_csv_sha256':h}))
        p=root/'stage10_preflight'
        audit=pre.build(prepared,p)
        assert audit['n_unique_forecast_origins']==112
        assert audit['n_complete_monday_sunday_weeks']==34
        assert len(pd.read_csv(p/'origin_plan.csv'))==112
        assert pd.read_csv(p/'origin_plan.csv').weekday.value_counts().eq(16).all()
        w=root/'weekly';report=week.run(p/'complete_weeks.csv',w,use_arima=False)
        assert report['n_common_origins']==12
        forecasts=pd.read_csv(w/'weekly_forecasts.csv')
        assert len(forecasts)==12*4*3*2
        assert not forecasts.duplicated(['origin_week_end','history_weeks','horizon_weeks','model']).any()
        assert len(pd.read_csv(w/'weekly_metrics.csv'))==4*3*2
        # Preview command generation without launching fitting scripts.
        runner.run(prepared,p,root/'cohorts',[0,1],['baseline','statistical'],dry_run=True)
        # A changed adapter must be rejected.
        with (adapter/'newly_confirmed_cases_daily.csv').open('a') as fp:fp.write('\n')
        try:pre.build(prepared,root/'new_preflight')
        except ValueError as exc:assert 'hash' in str(exc)
        else:raise AssertionError('Mutation of source adapter went undetected')
    print('Stage 10 synthetic data, origin allocation, weekly target and checksum checks: PASSED')

if __name__=='__main__':checks()
