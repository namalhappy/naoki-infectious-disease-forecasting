"""PLOS revision P02: matched point forecast evaluation; no neural retraining.
Requires numpy/pandas. Run from codes or repository root. Missing source files
are reported; no current-vintage downloads, interpolation or fabricated forecasts.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

KEY=['origin_date','target_date','horizon']; YRS={2020:21,2021:34,2022:15}
HIST=[30,60,90,120]; HOR=[1,3,5,7,14]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return pd.read_csv(p)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def series(p,date,val):
    d=read(p); idx=pd.to_datetime(d[date],errors='raise').dt.normalize(); s=pd.Series(pd.to_numeric(d[val],errors='raise').to_numpy(float),index=idx).sort_index()
    require(not s.index.has_duplicates and not s.index.isna().any(),f'Invalid dates: {p}')
    return s

def valid_window(s,t,n,step=1):
    idx=pd.date_range(end=pd.Timestamp(t),periods=n,freq=f'{step}D'); x=s.reindex(idx).to_numpy(float)
    require(np.isfinite(x).all() and (x>=0).all(),f'Missing/negative/nonfinite history at {t}, n={n}, step={step}')
    return x

def normalized(d,hcol,step=1):
    d=d.rename(columns={hcol:'horizon'}).copy(); d['horizon']=pd.to_numeric(d.horizon,errors='raise').astype(int)
    for c in ['origin_date','target_date']: d[c]=pd.to_datetime(d[c],errors='raise').dt.strftime('%Y-%m-%d')
    require(((pd.to_datetime(d.target_date)-pd.to_datetime(d.origin_date)).dt.days==step*d.horizon).all(),'Invalid forecast dates/horizons')
    require(np.isfinite(d[['actual','predicted']].to_numpy(float)).all() and (d.actual>=0).all(),'Invalid counts')
    return d

def verify_actual(d,s):
    a=s.reindex(pd.to_datetime(d.target_date)).to_numpy(float)
    require(np.isfinite(a).all() and np.allclose(a,d.actual,rtol=0,atol=1e-8),'Archived actuals differ from supplied observations')

def scale_rows(d,s,n,lag,step):
    scales={}
    for t in d.origin_date.unique():
        x=valid_window(s,t,n,step); scales[t]=float(np.mean(np.abs(x[lag:]-x[:-lag])))
    d=d.copy(); d['scale']=d.origin_date.map(scales); return d

def metrics(a,p,q):
    a=np.asarray(a,float);p=np.asarray(p,float);q=np.asarray(q,float);e=p-a; eligible=a>=10; valid=np.isfinite(q)&(q>0); var=np.sum((a-a.mean())**2)
    # Strict full-sample scaled score; unavailable if any denominator is zero or absent.
    return dict(n=len(a),RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),MASE=float(np.mean(abs(e)/q)) if valid.all() else np.nan,MASE_valid_n=int(valid.sum()),bias=float(e.mean()),R2=float(1-np.sum(e**2)/var) if var>0 else np.nan,underprediction_rate=float(np.mean(e<0)),severe_underprediction_n=int(np.sum(eligible&(p<0.5*a))),severe_eligible_n=int(eligible.sum()),severe_underprediction_rate=float(np.mean(p[eligible]<0.5*a[eligible])) if eligible.any() else np.nan,negative_prediction_n=int((p<0).sum()))

def evaluate(d,baseline,scope):
    rows=[]; d=d.copy()
    require(not d.duplicated(['model','history']+KEY).any(),f'{scope}: duplicate forecasts')
    require(d.groupby(KEY).actual.nunique().eq(1).all(),f'{scope}: inconsistent actuals')
    base=d[d.model.eq(baseline)][KEY+['actual','predicted']].drop_duplicates()
    require(not base.duplicated(KEY).any(),f'{scope}: inconsistent baseline across histories')
    for (model,history,h),g in d.groupby(['model','history','horizon'],dropna=False):
        q=g.scale if 'scale' in g else np.full(len(g),np.nan)
        for variant in ['raw','clipped']:
            p=g.predicted if variant=='raw' else g.predicted.clip(lower=0)
            m=metrics(g.actual,p,q); rec=dict(scope=scope,model=model,history=history,horizon=h,variant=variant,**m,baseline=baseline,n_matched=0,RMSE_skill=np.nan,MAE_skill=np.nan,baseline_RMSE=np.nan,baseline_MAE=np.nan)
            pair=g[KEY+['actual','predicted']].merge(base,on=KEY,suffixes=('','_base'),validate='one_to_one')
            rec['n_matched']=len(pair)
            if len(pair)==len(g):
                require(np.allclose(pair.actual,pair.actual_base,rtol=0,atol=1e-8),'Baseline target mismatch')
                bp=pair.predicted_base.to_numpy(); bp=np.maximum(bp,0) if variant=='clipped' else bp
                b=metrics(pair.actual,bp,np.full(len(pair),np.nan)); rec.update(baseline_RMSE=b['RMSE'],baseline_MAE=b['MAE'],RMSE_skill=1-m['RMSE']/b['RMSE'] if b['RMSE']>0 else np.nan,MAE_skill=1-m['MAE']/b['MAE'] if b['MAE']>0 else np.nan)
            rows.append(rec)
    return rows

def recover_stat(repo,year,ref,files,log):
    published=repo/f'results/published/covid/{year}/statistical/metrics.csv'
    old=read(published); candidates=[]; expected=set(map(tuple,ref[KEY].drop_duplicates().to_numpy()))
    for p in files:
        try:
            head=pd.read_csv(p,nrows=2)
            if not {'model','history_days','horizon_days','origin_date','target_date','actual','predicted'}.issubset(head): continue
            if not set(head.model).intersection({'ARIMA','SARIMA'}): continue
            d=read(p);d=d[d.model.isin(['ARIMA','SARIMA'])].copy();d=normalized(d,'horizon_days');d['history']=d.history_days.astype(int)
            d=d[d.origin_date.str.startswith(str(year))]
            if len(d)!=len(expected)*len(HIST)*2: continue
            if d.duplicated(['model','history']+KEY).any(): continue
            if set(d.model)!={'ARIMA','SARIMA'} or set(d.history)!=set(HIST): continue
            if not all(set(map(tuple,g[KEY].to_numpy()))==expected for _,g in d.groupby(['model','history'])): continue
            chk=d.merge(ref[KEY+['actual']].drop_duplicates(),on=KEY,suffixes=('','_ref'),validate='many_to_one')
            if not np.allclose(chk.actual,chk.actual_ref,rtol=0,atol=1e-8): continue
            ms=[]
            for (model,L,h),g in d.groupby(['model','history','horizon']):
                m=metrics(g.actual,g.predicted,np.full(len(g),np.nan));ms.append(dict(model=model,history_days=L,horizon_days=h,RMSE=m['RMSE'],MAE=m['MAE']))
            cmp=pd.DataFrame(ms).merge(old,on=['model','history_days','horizon_days'],suffixes=('','_old'),validate='one_to_one')
            if len(cmp)!=40 or not all(np.allclose(cmp[k],cmp[k+'_old'],rtol=1e-7,atol=1e-5) for k in ['RMSE','MAE']):
                log.append(f'{year}: rejected {p}: does not reproduce archived RMSE/MAE'); continue
            candidates.append((p,d))
        except (ValueError,KeyError,TypeError,OSError,pd.errors.ParserError) as ex: log.append(f'Skipped {p}: {ex}')
    if not candidates: return None,None
    p,d=candidates[0]; canon=d.sort_values(['model','history']+KEY).predicted.to_numpy()
    for p2,d2 in candidates[1:]:
        if not np.allclose(canon,d2.sort_values(['model','history']+KEY).predicted.to_numpy(),rtol=0,atol=1e-8):
            log.append(f'{year}: conflicting valid-looking statistical archives {p} and {p2}; omitted');return None,None
    return p,d

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name=='codes' else Path.cwd());ap.add_argument('--mhlw',type=Path);ap.add_argument('--search-dir',type=Path,action='append',default=[]);ap.add_argument('--out',type=Path);args=ap.parse_args();repo=args.repo.resolve();out=args.out or repo/'results/plos_revision/P02';out.mkdir(parents=True,exist_ok=True)
    pub=repo/'results/published';p01=repo/'results/plos_revision/P01/ensemble_forecasts.csv'; ens=normalized(read(p01),'horizon_days');ens['history']=ens.history_days.astype(int);ens['model']=ens.model+'_ensemble'; require(len(ens)==5600 and ens.n_seeds.eq(5).all(),'Unexpected P01 records')
    audit={'inputs':{str(p01):sha(p01)},'warnings':[],'covid':{},'design':{'COVID_MASE':'common trailing 120 days, lag 7, origin-specific denominator','Mpox_daily_MASE':'common trailing 60 days, lag 7','Mpox_weekly_MASE':'trailing 8 weeks, lag 1','skill':'1 - model error / baseline error on identical origin-target pairs','zero_scale':'strict MASE missing if any origin scale is zero/missing; valid count reported','primary':'raw archived predictions; clipping is separate sensitivity','retrospective':'no model selection or refit'}}
    mp=args.mhlw or repo/'data/COVID-19/newly_confirmed_cases_daily.csv'; s=None
    if mp.is_file():
        s=series(mp,'Date','ALL');audit['inputs'][str(mp)]=sha(mp)
        # Verify entire target set and all required history windows before using source.
        verify_actual(ens,s)
        for t in ens.origin_date.unique(): valid_window(s,t,120)
        audit['warnings'].append('MHLW target agreement checked; exact historical file identity still requires author confirmation unless original source hash is available.')
    else: audit['warnings'].append(f'Missing MHLW: {mp}; COVID MASE and full-grid naive skill unavailable.')
    files=sorted(set(p.resolve() for root in [repo/'results',*args.search_dir] if root.exists() for pattern in ['forecasts.csv','forecast.csv'] for p in root.rglob(pattern) if 'plos_revision' not in p.parts))
    rows=[]; allf=[]; legacy=[]
    for year,n in YRS.items():
        d=ens[ens.year.eq(year)].copy();ref=d[KEY+['actual']].drop_duplicates();require(len(ref)==n*5,f'{year}: bad P01 target grid');require(d.groupby(['model','history','horizon']).size().eq(n).all(),f'{year}: incomplete P01 grid');scope=f'COVID_{year}_full_grid';frames=[d]; p,st=recover_stat(repo,year,ref,files,audit['warnings'])
        if st is not None: frames.append(st);audit['inputs'][str(p)]=sha(p)
        else:
            old=read(pub/f'covid/{year}/statistical/metrics.csv');old['year']=year;legacy.append(old);audit['warnings'].append(f'{year}: no verified statistical forecast-level archive; published aggregate metrics retained separately, not used for paired inference.')
        if s is not None:
            base=[]
            for r in ref.itertuples(index=False):
                x=valid_window(s,r.origin_date,120)
                for model,pred in [('persistence',x[-1]),('seasonal_naive_7',x[((r.horizon-1)%7)-7]),('mean_last_7',x[-7:].mean())]:base.append(dict(origin_date=r.origin_date,target_date=r.target_date,horizon=r.horizon,actual=r.actual,predicted=pred,model=model,history=0))
            frames.append(pd.DataFrame(base))
        d=pd.concat(frames,ignore_index=True);d=d[['model','history']+KEY+['actual','predicted']];d=scale_rows(d,s,120,7,1) if s is not None else d.assign(scale=np.nan);rows+=evaluate(d,'seasonal_naive_7',scope);allf.append(d.assign(scope=scope));audit['covid'][str(year)]={'origins':n,'statistical_archive':str(p) if p else None,'mhlw_available':s is not None}
        # Adaptive methods are evaluated on common full-origin records, separately from the matched warm-up benchmark.
        ads=[]
        for label,rel in [('adaptive_27','adaptive_27/forecast.csv'),('stage8_conservative','adaptive_conservative/decisions.csv')]:
            pp=pub/f'covid/{year}'/rel; ad=normalized(read(pp),'horizon_days');ad['model']=label;ad['history']=0;ads.append(ad[['model','history']+KEY+['actual','predicted']]);audit['inputs'][str(pp)]=sha(pp)
        ad=pd.concat(ads); require(set(map(tuple,ad[KEY].drop_duplicates().to_numpy()))==set(map(tuple,ref[KEY].to_numpy())),f'{year}: adaptive target grid differs');require(ad.groupby('model').size().eq(len(ref)).all(),'Incomplete adaptive archives');ad=ad.merge(ref,on=KEY,suffixes=('','_ref'),validate='many_to_one');require(np.allclose(ad.actual,ad.actual_ref,rtol=0,atol=1e-8),'Adaptive actual mismatch');ad=ad.drop(columns='actual_ref');ad=pd.concat([ad,d[d.model.isin(['persistence','seasonal_naive_7','mean_last_7'])][ad.columns]],ignore_index=True);ad=scale_rows(ad,s,120,7,1) if s is not None else ad.assign(scale=np.nan);scope=f'COVID_{year}_adaptive_all_origins';rows+=evaluate(ad,'seasonal_naive_7',scope);allf.append(ad.assign(scope=scope))
    mpath=repo/'data/processed/mpox_world_2022_daily_reported_cases.csv';m=series(mpath,'date','reported_new_cases');audit['inputs'][str(mpath)]=sha(mpath)
    pp=pub/'mpox/world_2022/day_of_week/matched_forecasts.csv';d=normalized(read(pp),'horizon_days');d['model']=d.strategy;d['history']=0;verify_actual(d,m);require(len(d)==2184 and d.origin_date.nunique()==77,'Unexpected daily Mpox archive');require(d.groupby('model').size().eq(364).all(),'Incomplete daily Mpox strategy grid');d=scale_rows(d,m,60,7,1);scope='Mpox_daily_matched';rows+=evaluate(d,'seasonal_naive_7',scope);allf.append(d.assign(scope=scope));audit['inputs'][str(pp)]=sha(pp)
    pp=pub/'mpox/world_2022/weekly/weekly_regime_forecasts.csv';d=read(pp).rename(columns={'origin_week_end':'origin_date','target_week_end':'target_date'});d=normalized(d,'horizon_weeks',7);d['history']=d.history_weeks.astype(int);d=d[d.history.eq(8)].copy();w=m.resample('W-SUN').agg(['sum','count']);w=w.loc[w['count'].eq(7),'sum'];verify_actual(d,w);require(d.origin_date.nunique()==24,'Unexpected weekly Mpox origins');require(d.groupby(['model','horizon']).size().eq(24).all(),'Incomplete weekly archive');d=scale_rows(d,w,8,1,7);scope='Mpox_weekly_8week';rows+=evaluate(d,'weekly_persistence',scope);allf.append(d.assign(scope=scope));audit['inputs'][str(pp)]=sha(pp)
    res=pd.DataFrame(rows);res.to_csv(out/'comprehensive_metrics.csv',index=False);pd.concat(allf,ignore_index=True)[['scope','model','history']+KEY+['actual','predicted','scale']].to_csv(out/'evaluation_forecasts.csv',index=False)
    pd.concat(legacy,ignore_index=True).to_csv(out/'legacy_statistical_metrics_unpaired.csv',index=False) if legacy else pd.DataFrame(columns=['year','model','RMSE','MAE']).to_csv(out/'legacy_statistical_metrics_unpaired.csv',index=False)
    res[(res.variant=='raw') & (((res.scope.str.startswith('COVID'))&(res.horizon==5))|((res.scope.str.startswith('Mpox'))))].to_csv(out/'primary_summary.csv',index=False)
    audit['status']='COMPLETE_ARCHIVE_EVALUATION' if s is not None and all(v['statistical_archive'] for v in audit['covid'].values()) else 'PARTIAL_MISSING_INPUTS';audit['metric_rows']=len(res);(out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(audit['status']);print('\n'.join(audit['warnings']));print('Outputs:',out.resolve())
if __name__=='__main__': main()
