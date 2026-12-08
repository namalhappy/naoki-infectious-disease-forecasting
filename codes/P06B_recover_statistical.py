"""Recover 2020/2021 ARIMA/SARIMA using original protocol, then refresh P02-P05.
Does not overwrite original data, published archives or existing revision outputs.
Run in Github/codes. Refit outputs are NOT treated as archived originals unless
P02's strict RMSE/MAE and grid checks pass; even then label as reproduced refits.
"""
import argparse, hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument('--mhlw',type=Path); a=ap.parse_args()
    repo=a.repo.resolve(); codes=repo/'codes'; root=repo/'results/plos_revision'; mhlw=(a.mhlw or repo.parent/'data/COVID-19/newly_confirmed_cases_daily.csv').resolve()
    if not mhlw.is_file(): raise FileNotFoundError(mhlw)
    if mhlw.name!='newly_confirmed_cases_daily.csv': raise ValueError('Original MHLW filename required by legacy runner')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f'); run=repo/'results/recovered_statistical'/stamp; run.mkdir(parents=True)
    out=root/'P06B'/stamp; out.mkdir(parents=True)
    def call(script,*args):
        cmd=[sys.executable,'-u',str(codes/script),*map(str,args)]; print('RUN',subprocess.list2cmdline(cmd),flush=True); subprocess.run(cmd,cwd=repo,check=True)
    orig=repo.parent/'results'; comparisons=[]; reports=[]
    for year,start,end,n in [(2020,'2020-04-01','2020-12-31',21),(2021,'2021-01-01','2021-12-31',34)]:
        dest=run/str(year); dest.mkdir()
        call('02_run_baselines.py','--source','mhlw','--data-dir',mhlw.parent,'--start',start,'--end',end,'--output-dir',dest/'baselines')
        call('03_run_statistical.py','--source','mhlw','--data-dir',mhlw.parent,'--start',start,'--end',end,'--histories',30,60,90,120,'--horizons',1,3,5,7,14,'--step',7,'--search','quick','--maxiter',80,'--output-dir',dest/'statistical','--baseline-forecasts',dest/'baselines/forecasts.csv')
        key=['model','history_days','horizon_days']; old=pd.read_csv(repo/f'results/published/covid/{year}/statistical/metrics.csv'); new=pd.read_csv(dest/'statistical/metrics.csv'); cmp=old.merge(new,on=key,suffixes=('_archived','_refit'),validate='one_to_one',how='outer',indicator=True)
        ok=len(cmp)==40 and cmp['_merge'].eq('both').all() and cmp.n_origins_refit.eq(n).all()
        for metric in ['RMSE','MAE']:
            cmp[metric+'_delta']=cmp[metric+'_refit']-cmp[metric+'_archived']; ok=ok and np.allclose(cmp[metric+'_refit'],cmp[metric+'_archived'],rtol=1e-7,atol=1e-5)
        cmp['year']=year; comparisons.append(cmp); reports.append({'year':year,'reproduces_archived_metrics':bool(ok),'forecast_sha256':sha(dest/'statistical/forecasts.csv'),'path':str(dest/'statistical/forecasts.csv')})
    pd.concat(comparisons).to_csv(out/'statistical_refit_comparison.csv',index=False)
    # P02 searches the new refits as well as original archive; outputs in a new location.
    call('P02_comprehensive_metrics.py','--repo',repo,'--mhlw',mhlw,'--search-dir',orig,'--out',out/'P02')
    call('P03_paired_bootstrap.py','--repo',repo,'--input',out/'P02/evaluation_forecasts.csv','--out',out/'P03')
    call('P04_ets_holt.py','--repo',repo,'--mhlw',mhlw,'--input',out/'P02/evaluation_forecasts.csv','--out',out/'P04')
    call('P05_statistical_ensembles.py','--repo',repo,'--p02',out/'P02/evaluation_forecasts.csv','--p04',out/'P04/ets_forecasts.csv','--out',out/'P05')
    audit=json.loads((out/'P02/audit.json').read_text(encoding='utf-8')); summary={'status':audit['status'],'mhlw_sha256':sha(mhlw),'refits':reports,'p02_covid':audit['covid'],'note':'Refits, not original forecasts; matching aggregate metrics do not establish byte identity. If P02 rejects, do not relax tolerance without explicit revised benchmark design.'}; (out/'recovery_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # Include refit records/configs to make numerical checks independently reproducible.
    for year in [2020,2021]:
        d=out/'refits'/str(year); d.mkdir(parents=True)
        for name in ['forecasts.csv','metrics.csv','run_config.json','candidate_fits.csv','failures.csv']:
            p=run/str(year)/'statistical'/name
            if p.exists(): shutil.copy2(p,d/name)
    archive=root/f'P06B_{stamp}.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,'P06B/'+p.relative_to(out).as_posix())
    print(json.dumps(summary,indent=2)); print('UPLOAD:',archive)
if __name__=='__main__': main()
