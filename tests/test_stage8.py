"""Unit tests and one end-to-end synthetic CSV test for Naoki Stage8."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codes'))
import json
import numpy as np
import pandas as pd
from stage8_common import load_pool, POOL, KEY
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('conservative',Path(__file__).resolve().parents[1]/'codes'/'11_conservative_selector.py')
mod=module_from_spec(spec);spec.loader.exec_module(mod)


def make_files(dir, year, origins=18, bad_future=False):
    dir.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42+year)
    base=[]; stats=[]; neural=[]
    start=pd.Timestamp(f'{year}-06-01')
    for idx in range(origins):
        origin=start+pd.Timedelta(days=7*idx)
        for h in (1,3,5,7,14):
            target=origin+pd.Timedelta(days=h)
            # True series changes with time to stress model selection
            actual=float(500+30*idx+70*np.sin(idx/2)+h*10)
            persistence=actual+(110 if idx%5==0 else 35)
            s7=actual+(-55 if idx%2 else 35)
            mean=actual+(-60 if idx%3 else 15)
            for hist in (30,60,90,120):
                for model,pred in [('persistence',persistence),('seasonal_naive_7',s7),('mean_last_7',mean)]:
                    base.append(dict(model=model,history_days=hist,horizon_days=h,
                                     origin_date=origin,target_date=target,actual=actual,predicted=pred))
                stats.append(dict(model='SARIMA',history_days=hist,horizon_days=h,
                                  origin_date=origin,target_date=target,actual=actual,
                                  predicted=actual+(26 if hist==60 else 75)))
                for seed in (42,123,2026,7,314):
                    neural.append(dict(model='RNN',history_days=hist,seed=seed,horizon_days=h,
                                     origin_date=origin,target_date=target,actual=actual,
                                     predicted=actual+25+rng.normal(0,4)))
    for name,table in [('baseline',base),('statistical',stats),('neural',neural)]:
        pd.DataFrame(table).to_csv(dir/f'{name}.csv',index=False)
    return [dir/f'{name}.csv' for name in ('baseline','statistical','neural')]


def main():
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        paths=make_files(Path(root)/'data',2021)
        f=load_pool(*paths,n_seeds=5,year=2021)
        assert set(f.candidate)==set(POOL)
        selections,trace,metric,audit=mod.evaluate(f,year=2021)
        assert audit['n_origins']==18
        assert audit['n_predictions']==90
        assert selections.duplicated(['horizon_days','origin_date']).sum()==0
        assert (trace.loc[trace.latest_used_target_date.notna(),'latest_used_target_date']<
                trace.loc[trace.latest_used_target_date.notna(),'origin_date']).all()
        assert (selections.loc[selections.latest_used_target_date.notna(),'latest_used_target_date']<
                selections.loc[selections.latest_used_target_date.notna(),'origin_date']).all()
        assert all(selections[selections.n_prior_origins<5].selected=='seasonal_naive_7')
        assert {'cold_start','switched'} & set(selections.status)
        assert audit['n_switches']>0
        # Caught wrong-year labels rather than incorrectly pooling years.
        try:
            load_pool(*paths,year=2022)
            raise AssertionError('Wrong year passed unexpectedly')
        except ValueError: pass
        # Force a target inconsistency between model files and confirm failure.
        stats=pd.read_csv(paths[1]);stats.loc[stats.history_days.eq(60).idxmax(),'actual']+=1
        stats.to_csv(paths[1],index=False)
        try:
            load_pool(*paths,year=2021)
            raise AssertionError('Target mismatch not detected')
        except ValueError:pass
        print('PASS: synthetic Stage8 shortlisting, strict as-of timing, completeness, and mismatch checks')
if __name__=='__main__':main()
