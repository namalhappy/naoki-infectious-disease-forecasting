"""Self-contained Stage 7 behavior tests: synthetic candidates, no user data required."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location('stage7adaptive', Path(__file__).resolve().parents[1] / 'codes' / '08_adaptive_selection.py')
a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a)


def run():
    rows=[]
    for i in range(12):
        origin=pd.Timestamp('2020-07-01')+pd.Timedelta(days=7*i)
        for h in (1,7,14):
            actual=100+i*13+h
            for candidate,offset in [('persistence',20),('seasonal_naive_7',15),('mean_last_7',18),
                                     ('ARIMA_h30', 6),('SARIMA_h90',7),('RNN_h120',3)]:
                rows.append(dict(model=candidate.split('_h')[0],candidate=candidate,
                                 history_days=30,horizon_days=h,origin_date=origin,
                                 target_date=origin+pd.Timedelta(days=h),actual=float(actual),
                                 predicted=float(actual+offset),seed_sd=np.nan))
    cand=pd.DataFrame(rows)
    sel,trace,metrics,audit=a.analyze(cand,year=2020)
    assert len(sel)==36
    assert sel.groupby('horizon_days').origin_date.nunique().eq(12).all()
    assert (sel.actual >= 0).all()
    assert (sel.loc[sel.selection_status=='past_error_selection','candidate']=='RNN_h120').all()
    assert trace.dropna(subset=['latest_used_target_date']).eval('latest_used_target_date <= origin_date').all()
    assert sel.iloc[0].selection_status=='cold_start_fallback'
    assert sel.iloc[0].candidate=='persistence'
    assert 'adaptive_recent_MAE' in set(metrics.strategy)
    assert audit['n_candidates']==6
    # Critical leakage regression test: a current forecast target is never eligible
    # until target_date <= the later origin (horizon 14 requires two origin steps).
    for _,record in trace.dropna(subset=['latest_used_target_date']).iterrows():
        assert record.latest_used_target_date<=record.origin_date
    # If future model is perfect only at the *current* target, selector must
    # still choose using past matured errors (not current targets).
    mod=cand.copy()
    mid=mod[(mod.candidate=='SARIMA_h90')&(mod.horizon_days==1)].index[-1]
    mod.loc[mid,'predicted']=mod.loc[mid,'actual']
    sel2,_,_,_=a.analyze(mod,year=2020)
    last=sel2[(sel2.horizon_days==1)].sort_values('origin_date').iloc[-1]
    assert last.candidate=='RNN_h120', 'Look-ahead selection regression'
    print('PASS: adaptive prequential selection, as-of dates, comparators, no target leakage')

if __name__ == '__main__':
    run()
