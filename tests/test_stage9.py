"""Synthetic Stage 9 checks; does not use real Mpox observations."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def dynamic(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

prep=dynamic(ROOT/'codes'/'13_prepare_mpox.py','stage9_preparer')
reportmod=dynamic(ROOT/'codes'/'14_stage9_report.py','stage9_report')

class TestStage9(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.days=pd.date_range('2022-05-01','2022-12-31',freq='D')
        rg=np.random.default_rng(42)
        self.values=np.maximum(0,np.rint(30 + 6*np.sin(np.arange(len(self.days))*2*np.pi/7)
                                           + 8*np.sin(np.arange(len(self.days))*2*np.pi/70)
                                           + rg.normal(0,3,len(self.days)))).astype(int)
        self.source=self.root/'raw.csv'
        self.make_source()
    def tearDown(self):self.tmp.cleanup()
    def make_source(self,drop=None,negative=None):
        rows=[]
        for i,(d,v) in enumerate(zip(self.days,self.values)):
            if drop is not None and i==drop:continue
            if negative is not None and i==negative:v=-1
            rows.append({'iso_code':'OWID_WRL','location':'World','date':d.strftime('%Y-%m-%d'),
                         'new_cases':int(v),'total_cases':int(self.values[:i+1].sum())})
        pd.DataFrame(rows).to_csv(self.source,index=False)
    def prepare(self):
        return prep.prepare(self.source,self.root/'prepared','World','2022-05-01','2022-12-31')
    def test_ready_and_source_is_immutable(self):
        before=prep.sha256(self.source)
        qc=self.prepare()
        self.assertEqual(qc['status'],'READY')
        self.assertEqual(prep.sha256(self.source),before)
        self.assertEqual(qc['n_candidate_origins'],16)
        adapter=pd.read_csv(self.root/'prepared'/'mhlw_adapter'/'newly_confirmed_cases_daily.csv')
        self.assertEqual(adapter.columns.tolist(),['Date','ALL'])
        self.assertEqual(int(adapter.ALL.sum()),int(self.values.sum()))
    def test_missing_dates_blocked_no_adapter(self):
        self.make_source(drop=35)
        qc=self.prepare()
        self.assertEqual(qc['status'],'BLOCKED_QC')
        self.assertEqual(qc['n_missing_calendar_dates'],1)
        self.assertFalse((self.root/'prepared'/'mhlw_adapter'/'newly_confirmed_cases_daily.csv').exists())
    def test_negative_revision_blocked(self):
        self.make_source(negative=55)
        qc=self.prepare()
        self.assertEqual(qc['status'],'BLOCKED_QC')
        self.assertEqual(qc['n_negative'],1)
    def create_test_policy(self):
        qc=self.prepare()
        self.assertEqual(qc['status'],'READY')
        st=self.root/'stage8';st.mkdir()
        dates=pd.to_datetime(self.days)
        cand=reportmod.POOL
        anchors=[];ctr=[];trace=[]
        for h in (1,3,5,7,14):
            idxs=list(range(119,len(dates)-14,7))
            for i,j in enumerate(idxs):
                origin=dates[j]
                target=dates[j+h]
                actual=float(self.values[j+h])
                prev=dates[idxs[max(0,i-2)]+h] if i>=2 else pd.NaT
                if pd.notna(prev) and prev>=origin:prev=pd.NaT
                eligible=i>=5
                prev_for_trace=dates[idxs[i-4]+h] if i>=5 else pd.NaT
                if pd.notna(prev_for_trace) and prev_for_trace>=origin:prev_for_trace=pd.NaT
                for x,c in enumerate(cand):
                    pred=max(0,float(self.values[j]+(x-2)*2))
                    ctr.append({'origin_date':origin,'target_date':target,'horizon_days':h,
                                'strategy':c,'actual':actual,'predicted':pred})
                    trace.append({'origin_date':origin,'horizon_days':h,'candidate':c,
                                  'latest_used_target_date':prev_for_trace})
                anchors.append({'year':2022,'origin_date':origin,'target_date':target,'horizon_days':h,
                                'actual':actual,'predicted':max(0,float(self.values[j]-2)),
                                'selected':'seasonal_naive_7','status':'retained_incumbent',
                                'eligible_history':eligible,'interval_low':0,'interval_high':100,
                                'latest_used_target_date':prev_for_trace})
        pd.DataFrame(anchors).to_csv(st/'decisions.csv',index=False)
        pd.DataFrame(ctr).to_csv(st/'fixed_forecasts.csv',index=False)
        pd.DataFrame(trace).to_csv(st/'candidate_trace.csv',index=False)
        info={'params':{'lookback':8,'min_history':5,'improvement':.15,'tail_tolerance':1.10,
                        'switch_gain':.10,'cooldown':2,'tail_weight':.25,
                        'underweight':1.5,'jump_ratio':3.0,'interval_alpha':.10},
              'pool':list(cand)}
        (st/'manifest.json').write_text(json.dumps(info))
        return st
    def test_report_and_leakage_check(self):
        st=self.create_test_policy()
        qa=reportmod.run(self.root/'prepared',st,self.root/'report')
        self.assertEqual(qa['temporal_leakage_checks'],'PASSED')
        self.assertTrue((self.root/'report'/'matched_strategy_metrics.csv').is_file())
        data=pd.read_csv(st/'candidate_trace.csv')
        data.loc[0,'latest_used_target_date']=data.loc[0,'origin_date']
        data.to_csv(st/'candidate_trace.csv',index=False)
        with self.assertRaisesRegex(ValueError,'Future target'):
            reportmod.run(self.root/'prepared',st,self.root/'reportbad')

if __name__=='__main__':unittest.main(verbosity=2)
