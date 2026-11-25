#!/usr/bin/env python3
"""Reconstruct the published Mpox *processed* 2022 daily series and exact Windows Stage9 CSV adapter.

This is NOT the original raw OWID/WHO source CSV. It only reconstructs the subset
preserved as processed daily reported counts and verifies the published adapter hash.
"""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out-dir',type=Path,default=ROOT/'data/Mpox/prepared/World_2022')
a=p.parse_args()
source=ROOT/'data/processed/mpox_world_2022_daily_reported_cases.csv'
qc=json.loads((ROOT/'data/provenance/mpox_world_2022_qc.json').read_text())
f=pd.read_csv(source)
assert f.columns.tolist()==['date','reported_new_cases','qc_missing','qc_negative']
assert (f.qc_missing==False).all() and (f.qc_negative==False).all()
assert len(f)==245
f['date']=pd.to_datetime(f['date'],errors='raise')
assert not f.date.duplicated().any()
assert (f.date.diff().dropna()==pd.Timedelta(days=1)).all()
assert f.reported_new_cases.notna().all() and (f.reported_new_cases>=0).all()
assert (f.reported_new_cases%1==0).all()
canonical=pd.DataFrame({'date':f.date.dt.strftime('%Y-%m-%d'),'new_cases':f.reported_new_cases.astype(int)})
adapter=canonical.rename(columns={'date':'Date','new_cases':'ALL'})
a.out_dir.mkdir(parents=True,exist_ok=True)
(a.out_dir/'mhlw_adapter').mkdir(exist_ok=True)
# Preserve CRLF line endings used by the recorded Windows pandas output.
# This ensures that the byte-level SHA256 matches the original Stage 9 adapter.
data=adapter.to_csv(index=False,lineterminator='\r\n').encode('utf-8')
hash_actual=hashlib.sha256(data).hexdigest()
assert hash_actual==qc['adapter_csv_sha256'],f"Fixed adapter mismatch {hash_actual} != {qc['adapter_csv_sha256']}"
(a.out_dir/'mhlw_adapter/newly_confirmed_cases_daily.csv').write_bytes(data)
canonical.to_csv(a.out_dir/'mpox_daily.csv',index=False)
qc['raw_csv']=str(ROOT/'data/Mpox/raw/owid_monkeypox_snapshot.csv') # Expected location; absent by default
qc['reconstruction']='derived published daily records, NOT the full original downloaded source archive'
(a.out_dir/'qc.json').write_text(json.dumps(qc,indent=2),encoding='utf-8')
print('Restored processed Mpox (245 days):',a.out_dir)
print('Original Windows adapter SHA256 verified:',hash_actual)
print('The archived full original OWID CSV is still not included.')
