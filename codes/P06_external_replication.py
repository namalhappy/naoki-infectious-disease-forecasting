"""P06: fixed geographic replication; uses original Stage 2/3 model functions.
Run from Github/codes. No external downloads, no tuning on replication targets.
Per-origin/history checkpoints are resumable; smoke/preflight outputs are separate.
"""
import argparse, hashlib, importlib.util, json, os, platform, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SEEDS=[42,123,2026,7,314]
FAMILIES=['RNN','LSTM']
HIST_COVID=[30,60,90,120]
HIST_MPOX=[60]
KEY=['origin_date','target_date','horizon']
MODELS=['persistence','seasonal_naive_7','mean_last_7','ARIMA','SARIMA','SES','Holt','Holt_damped','ETS_add_weekday','ETS_damped_weekday','RNN_ensemble','LSTM_ensemble','ENS_ARIMA_SARIMA','ENS_RNN_LSTM']
MP_SHA='2764761fd455f9fb295101129b10e37cf1f4e7acf1ae3c779b6f6d2b25b2c927'

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic_json(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def load_module(p,name):
    spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def window(s,t,L):
    x=s.reindex(pd.date_range(end=t,periods=L,freq='D')).to_numpy(float)
    require(np.isfinite(x).all() and (x>=0).all(),f'Invalid historical window {t} L={L}');return x

def load_data(covid,mpox,gridpath):
    c=pd.read_csv(covid); m=pd.read_csv(mpox,parse_dates=['date']); grid=pd.read_csv(gridpath,parse_dates=['origin_date','target_date'])
    dates=[]
    for col in c.columns:
        try: dates.append((col,pd.to_datetime(col,format='%m/%d/%y',errors='raise')))
        except (ValueError,TypeError): pass
    cols,ix=zip(*dates); series={}; plans={}; qc=[]
    for country,raw in [('South_Korea','Korea, South'),('United_Kingdom','United Kingdom')]:
        # UK national row only: exclude separately reported overseas territories/dependencies.
        f=c[c['Country/Region'].eq(raw)&c['Province/State'].isna()];require(len(f)==1,f'Expected one national row for {raw}')
        s=pd.Series(pd.to_numeric(f.iloc[0][list(cols)],errors='raise').to_numpy(float),index=pd.DatetimeIndex(ix)).sort_index().diff().iloc[1:]
        scope='COVID_'+country+'_2020';g=grid[grid.scope.eq('COVID_2020_full_grid')][KEY].drop_duplicates().sort_values(KEY)
        # Only retain origins with all original horizons available; preserve original weekly alignment.
        g=g[g.origin_date+pd.Timedelta(days=14)<=s.index.max()].copy()
        series[scope]=s;plans[scope]=(g,HIST_COVID,120)
    for country,raw in [('United_States','United States'),('Brazil','Brazil')]:
        f=m[m.location.eq(raw)&m.date.between('2022-05-01','2022-12-31')];require(not f.date.duplicated().any(),f'Duplicate dates {raw}')
        s=f.set_index('date').new_cases.astype(float).sort_index();scope='Mpox_'+country+'_2022'
        g=grid[grid.scope.eq('Mpox_daily_matched')][KEY].drop_duplicates().sort_values(KEY)
        series[scope]=s;plans[scope]=(g,HIST_MPOX,60)
    for scope,(g,hist,L) in plans.items():
        s=series[scope];require(len(g)>0 and not g.duplicated(KEY).any(),f'Empty/duplicate grid {scope}')
        require(((g.target_date-g.origin_date).dt.days==g.horizon).all(),f'Bad horizon {scope}')
        require(not s.index.has_duplicates and s.index.equals(pd.date_range(s.index.min(),s.index.max(),freq='D')),f'Calendar gap {scope}')
        require(np.isfinite(s).all() and (s>=0).all(),f'Negative/missing cases {scope}; no automatic repair')
        for t in g.origin_date.unique():window(s,pd.Timestamp(t),L)
        a=s.reindex(g.target_date).to_numpy(float);require(np.isfinite(a).all(),f'Missing targets {scope}');g['actual']=a
        qc.append(dict(scope=scope,source_start=str(s.index.min().date()),source_end=str(s.index.max().date()),source_days=len(s),origins=int(g.origin_date.nunique()),targets=len(g),first_origin=str(g.origin_date.min().date()),last_origin=str(g.origin_date.max().date()),last_target=str(g.target_date.max().date()),history=hist,zero_days=int((s==0).sum()),horizon_counts={str(k):int(v) for k,v in g.groupby('horizon').size().items()}))
    return series,plans,qc

def metrics(y,p,scale):
    e=p-y; elig=y>=10; den=np.sum((y-y.mean())**2)
    return dict(RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),bias=float(e.mean()),MASE=float(np.mean(abs(e)/scale)) if (np.isfinite(scale)&(scale>0)).all() else np.nan,R2=float(1-np.sum(e**2)/den) if den>0 else np.nan,severe_eligible_n=int(elig.sum()),severe_underprediction_rate=float(np.mean(p[elig]<.5*y[elig])) if elig.any() else np.nan,negative_prediction_n=int((p<0).sum()))

def evaluate(f,plans,reps):
    rng=np.random.default_rng(20261203); met=[];boot=[];cache={}
    for scope,(grid,hist,L) in plans.items():
        sub=f[f.scope==scope]; expected=grid.set_index(KEY).sort_index()
        for history in hist:
            for h in sorted(grid.horizon.unique()):
                target=expected[expected.index.get_level_values('horizon')==h]; n=len(target)
                b=sub[(sub.history==history)&(sub.model=='seasonal_naive_7')&(sub.horizon==h)].set_index(KEY).sort_index()
                require(b.index.equals(target.index),'Baseline incomplete')
                for name in MODELS:
                    g=sub[(sub.history==history)&(sub.model==name)&(sub.horizon==h)].set_index(KEY).sort_index();complete=g.index.equals(target.index)
                    for variant in ['raw','clipped']:
                        row=dict(scope=scope,model=name,history=history,horizon=h,variant=variant,n=len(g),expected_n=n,complete=complete)
                        if complete:
                            y=g.actual.to_numpy(float);p=g.predicted.to_numpy(float);q=b.predicted.to_numpy(float);sc=g.scale.to_numpy(float)
                            require(np.allclose(y,target.actual) and np.allclose(y,b.actual),'Actual mismatch')
                            if variant=='clipped':p=np.maximum(p,0);q=np.maximum(q,0)
                            st=metrics(y,p,sc);bs=metrics(y,q,sc);row.update(st,RMSE_skill=1-st['RMSE']/bs['RMSE'] if bs['RMSE'] else np.nan,MAE_skill=1-st['MAE']/bs['MAE'] if bs['MAE'] else np.nan)
                            # Pointwise paired intervals against the fixed seasonal naive comparator.
                            if variant=='raw' and name!='seasonal_naive_7':
                                for block in ([2,3,4] if scope.startswith('COVID') else [7,14,21]):
                                    if block>n:continue
                                    ck=(scope,h,block,n)
                                    if ck not in cache:
                                        starts=rng.integers(0,n-block+1,size=(reps,int(np.ceil(n/block))))
                                        cache[ck]=(starts[:,:,None]+np.arange(block)).reshape(reps,-1)[:,:n]
                                    j=cache[ck]
                                    for metric,ep,eq,fun in [('RMSE',(p-y)**2,(q-y)**2,np.sqrt),('MAE',abs(p-y),abs(q-y),lambda a:a)]:
                                        num=fun(ep[j].mean(1));den=fun(eq[j].mean(1));valid=den>0;dist=1-num[valid]/den[valid];lo,hi=np.quantile(dist,[.025,.975]) if len(dist) else (np.nan,np.nan)
                                        boot.append(dict(scope=scope,model=name,history=history,horizon=h,metric=metric,reference='seasonal_naive_7',n=n,block=block,primary_block=block==(3 if scope.startswith('COVID') else 14),relative_reduction=row[metric+'_skill'],ci_low=lo,ci_high=hi,valid_replicates=int(valid.sum())))
                        met.append(row)
    return pd.DataFrame(met),pd.DataFrame(boot)

def main():
    ap=argparse.ArgumentParser(description=__doc__);here=Path(__file__).resolve();ap.add_argument('--repo',type=Path,default=here.parent.parent if here.parent.name.lower()=='codes' else Path.cwd());ap.add_argument('--covid',type=Path);ap.add_argument('--mpox',type=Path);ap.add_argument('--grid',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');ap.add_argument('--preflight',action='store_true');ap.add_argument('--smoke',action='store_true');args=ap.parse_args();repo=args.repo.resolve()
    require(not(args.preflight and args.smoke),'Choose one test mode')
    covid=args.covid or repo.parent/'data/COVID-19/time_series_covid19_confirmed_global.csv';mpox=args.mpox or repo.parent/'data/Mpox/raw/owid_monkeypox_snapshot.csv';gridpath=args.grid or repo/'results/plos_revision/P02/evaluation_forecasts.csv'
    mode='preflight' if args.preflight else ('smoke' if args.smoke else 'full');out=args.out or repo/'results/plos_revision'/('P06' if mode=='full' else 'P06_'+mode);out.mkdir(parents=True,exist_ok=True)
    inputs={str(p):sha(p) for p in [covid,mpox,gridpath]};require(inputs[str(mpox)]==MP_SHA,'Mpox raw SHA-256 differs from original snapshot')
    series,plans,qc=load_data(covid,mpox,gridpath)
    if args.smoke:
        plans={s:(g[g.origin_date==g.origin_date.min()].copy(),hist[:1],L) for s,(g,hist,L) in plans.items()}
    pd.DataFrame(qc).to_csv(out/'data_qc.csv',index=False)
    pd.concat([g.assign(scope=s) for s,(g,_,_) in plans.items()]).to_csv(out/'evaluation_grid.csv',index=False,date_format='%Y-%m-%d')
    pd.concat([v.rename('reported_cases').rename_axis('date').reset_index().assign(scope=s) for s,v in series.items()]).to_csv(out/'source_series.csv',index=False,date_format='%Y-%m-%d')
    design=dict(mode=mode,inputs=inputs,settings=dict(seeds=SEEDS,families=FAMILIES,epochs=2 if args.smoke else 200,window=7,hidden=64,batch_size=16,lr=.001,weight_decay=.001,dropout=0,ARIMA_search='quick',maxiter=80,bootstrap_reps=100 if args.smoke else 5000),qc=qc,limitations=['Retrospective geographic replication, not prospective validation.','US/Brazil contribute to World Mpox aggregate and are not independent of original data.','COVID-19 uses truncated 2020 grid and UK national row only; surveillance sources differ from Japan MHLW.','Representative neural families RNN/LSTM only; no architecture search on replication targets.','Fixed origin-specific scale: trailing 120 days COVID, 60 days Mpox, lag 7.'])
    if args.preflight:
        atomic_json(out/'audit.json',dict(design,status='PREFLIGHT_ONLY'));print(json.dumps(qc,indent=2));return
    import torch, statsmodels
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device));require(device.type!='cuda' or torch.cuda.is_available(),'CUDA not available')
    if device.type=='cpu':torch.set_num_threads(min(4,os.cpu_count() or 1))
    stat=load_module(repo/'codes/03_run_statistical.py','p06_original_stat');neural=load_module(repo/'codes/04_run_neural.py','p06_original_nn')
    ets=load_module(repo/'codes/P04_ets_holt.py','p06_ets')
    design['versions']=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=str(torch.__version__),statsmodels=statsmodels.__version__,device=str(device));design['code_hashes']={p.name:sha(p) for p in [here,repo/'codes/03_run_statistical.py',repo/'codes/04_run_neural.py',repo/'codes/P04_ets_holt.py',repo/'codes/02_run_baselines.py',repo/'codes/common.py']}
    fingerprint=hashlib.sha256(json.dumps(design,sort_keys=True).encode()).hexdigest();ckdir=out/'checkpoints';ckdir.mkdir(exist_ok=True);manifest=out/'run_manifest.json'
    if manifest.exists():require(json.loads(manifest.read_text())['fingerprint']==fingerprint,'Existing checkpoint settings differ; use new --out directory')
    else:atomic_json(manifest,dict(fingerprint=fingerprint,design=design))
    allf=[];allseeds=[];alllogs=[];total=sum(len(hist)*g.origin_date.nunique() for g,hist,L in plans.values());done=0
    for scope,(grid,hist,L) in plans.items():
        s=series[scope]
        for t,g in grid.groupby('origin_date'):
            common=window(s,t,L);scale=float(np.mean(abs(common[7:]-common[:-7])))
            for history in hist:
                done+=1;ck=ckdir/f'{scope}_{t:%Y%m%d}_{history}.json'
                if ck.exists():
                    r=json.loads(ck.read_text());require(r['fingerprint']==fingerprint,'Checkpoint fingerprint mismatch');allf+=r['forecasts'];allseeds+=r['seeds'];alllogs+=r['logs'];print(f'{done}/{total} cached {scope} {t.date()} L={history}',flush=True);continue
                print(f'{done}/{total} {scope} {t.date()} L={history}',flush=True);x=window(s,t,history);pred={};logs=[];seedrows=[]
                def log(model,status,detail='',seed=None):logs.append(dict(scope=scope,history=history,origin_date=str(t.date()),model=model,seed=seed,status=status,detail=str(detail)))
                pred['persistence']=np.repeat(x[-1],14);pred['seasonal_naive_7']=np.tile(x[-7:],2);pred['mean_last_7']=np.repeat(x[-7:].mean(),14)
                for name,cands in [('ARIMA',stat.QUICK_ARIMA),('SARIMA',stat.QUICK_SARIMA)]:
                    norm=max(np.std(x),np.max(abs(x))/10,1.);best=None;bestinfo=None
                    for order,seasonal in cands:
                        info,fit=stat.score_candidate(x/norm,order,seasonal,name,80,False)
                        if info['acceptable'] and (bestinfo is None or info['aicc']<bestinfo['aicc']):best,bestinfo=fit,info
                    try:
                        require(best is not None,'No converged finite AICc candidate');p=np.asarray(best.get_forecast(steps=14).predicted_mean)*norm;require(len(p)==14 and np.isfinite(p).all(),'Invalid forecast');pred[name]=p;log(name,'ok',f"{bestinfo['order']} {bestinfo['seasonal_order']}; AICc={bestinfo['aicc']}")
                    except Exception as ex:log(name,'failed',ex)
                for name,kw in ets.MODELS.items():
                    try:
                        norm=max(1.,np.max(abs(x)))
                        with warnings.catch_warnings(record=True) as ws:
                            warnings.simplefilter('always');fit=ExponentialSmoothing(x/norm,initialization_method='estimated',**kw).fit(optimized=True,use_brute=True);p=np.asarray(fit.forecast(14))*norm
                        ret=getattr(fit,'mle_retvals',None);require((ret is None or ret.get('success',True)) and not any(issubclass(v.category,ConvergenceWarning) for v in ws),'Nonconverged');require(np.isfinite(p).all(),'Nonfinite');pred[name]=p;log(name,'ok',' | '.join(str(v.message) for v in ws))
                    except Exception as ex:log(name,'failed',ex)
                for family in FAMILIES:
                    pp=[]
                    for seed in SEEDS:
                        try:
                            p,info=neural.train_and_forecast(x,family=family,seed=seed,device=device,window=7,out_steps=14,hidden=64,epochs=2 if args.smoke else 200,batch_size=16,lr=.001,weight_decay=.001,dropout=0.);p=np.asarray(p,float);require(len(p)==14 and np.isfinite(p).all(),'Invalid neural forecast');pp.append(p);log(family,'ok',f"parameters={info.get('n_parameters')}",seed)
                            for z in g.itertuples(index=False):seedrows.append(dict(scope=scope,model=family,seed=seed,history=history,origin_date=str(t.date()),target_date=str(z.target_date.date()),horizon=int(z.horizon),actual=float(z.actual),predicted=float(p[z.horizon-1]),scale=scale))
                        except Exception as ex:log(family,'failed',ex,seed)
                    if len(pp)==len(SEEDS):pred[family+'_ensemble']=np.mean(pp,axis=0)
                for name,members in [('ENS_ARIMA_SARIMA',['ARIMA','SARIMA']),('ENS_RNN_LSTM',['RNN_ensemble','LSTM_ensemble'])]:
                    if all(m in pred for m in members):pred[name]=np.mean([pred[m] for m in members],axis=0)
                rows=[]
                for name,p in pred.items():
                    for z in g.itertuples(index=False):rows.append(dict(scope=scope,model=name,history=history,origin_date=str(t.date()),target_date=str(z.target_date.date()),horizon=int(z.horizon),actual=float(z.actual),predicted=float(p[z.horizon-1]),scale=scale))
                atomic_json(ck,dict(fingerprint=fingerprint,forecasts=rows,seeds=seedrows,logs=logs));allf+=rows;allseeds+=seedrows;alllogs+=logs
    f=pd.DataFrame(allf);seeds=pd.DataFrame(allseeds);logs=pd.DataFrame(alllogs);require(not f.duplicated(['scope','model','history',*KEY]).any(),'Duplicate forecast records')
    f.to_csv(out/'forecasts.csv',index=False);seeds.to_csv(out/'seed_forecasts.csv',index=False);logs.to_csv(out/'fit_audit.csv',index=False)
    for k in KEY[:2]:f[k]=pd.to_datetime(f[k])
    met,boot=evaluate(f,plans,100 if args.smoke else 5000);met.to_csv(out/'metrics.csv',index=False);boot.to_csv(out/'paired_bootstrap.csv',index=False);met[(met.variant=='raw')&(met.horizon==5)].to_csv(out/'primary_summary.csv',index=False)
    design.update(status='SMOKE_ONLY' if args.smoke else ('PARTIAL_FIT_FAILURES' if (~met.complete).any() else 'COMPLETE'),forecast_rows=len(f),seed_rows=len(seeds),fit_status={str(k):int(v) for k,v in logs.status.value_counts().items()},incomplete_metric_rows=int((~met.complete).sum()));atomic_json(out/'audit.json',design)
    # Upload compact output archive, not the checkpoint files.
    dest=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*')):
            if p.is_file():z.write(p,arcname=f'{out.name}/{p.name}')
    print(design['status'], 'Archive:',dest.resolve(),flush=True)

if __name__=='__main__':main()
