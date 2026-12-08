"""P05: fixed equal-weight forecast combinations, matched-grid metrics and paired bootstrap.
Run from Github/codes or repository root. No model fitting or test-driven weights.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd

KEY=['scope','origin_date','target_date','horizon']
ID=['scope','model','history','origin_date','target_date','horizon']
COLS=ID+['actual','predicted','scale']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name=='codes' else Path.cwd())
    ap.add_argument('--p02',type=Path); ap.add_argument('--p04',type=Path); ap.add_argument('--out',type=Path)
    ap.add_argument('--reps',type=int,default=5000); ap.add_argument('--seed',type=int,default=20261203)
    args=ap.parse_args(); root=args.repo.resolve()/'results/plos_revision'
    p2=args.p02 or root/'P02/evaluation_forecasts.csv'; p4=args.p04 or root/'P04/ets_forecasts.csv'
    out=args.out or root/'P05'; out.mkdir(parents=True,exist_ok=True)
    require(args.reps>0,'reps must be positive')
    d=pd.concat([pd.read_csv(p2),pd.read_csv(p4)],ignore_index=True)[COLS]
    require(not d.duplicated(ID).any(),'Duplicate model-origin records')
    require(np.isfinite(d[['actual','predicted']]).all().all(),'Nonfinite observations/predictions')
    require((d.actual>=0).all(),'Negative observed cases')
    require((pd.to_datetime(d.target_date)>pd.to_datetime(d.origin_date)).all(),'Target must follow origin')
    require((d.groupby(KEY).actual.nunique()==1).all(),'Actual mismatch')
    scales=d.groupby(KEY).scale.agg(['min','max','count','size'])
    require(np.allclose(scales['min'],scales['max'],equal_nan=True),'Scale mismatch')
    require(((scales['count']==0)|(scales['count']==scales['size'])).all(),'Mixed missing scales')
    ets=['SES','Holt','Holt_damped','ETS_add_weekday','ETS_damped_weekday']
    neural=['RNN_ensemble','LSTM_ensemble','StackedLSTM_ensemble','Seq2Seq_ensemble']
    naive=['persistence','seasonal_naive_7','mean_last_7']
    specs=[]
    def add(s,n,L,ms): specs.append((s,n,L,ms))
    for y in [2020,2021,2022]:
        s=f'COVID_{y}_full_grid'
        add(s,'ENS_naive3',0,[(x,0) for x in naive])
        for L in [30,60,90,120]:
            e=[(x,L) for x in ets]; nn=[(x,L) for x in neural]
            add(s,'ENS_ETS5',L,e)
            add(s,'ENS_neural4',L,nn)
            add(s,'ENS_ETS5_seasonal_naive',L,e+[('seasonal_naive_7',0)])
            add(s,'ENS_ETS5_neural4',L,e+nn)
            add(s,'ENS_ARIMA_SARIMA',L,[('ARIMA',L),('SARIMA',L)])
            add(s,'ENS_statistical7',L,e+[('ARIMA',L),('SARIMA',L)])
    s='Mpox_daily_matched'
    add(s,'ENS_naive3',0,[(x,0) for x in naive])
    add(s,'ENS_ETS5',60,[(x,60) for x in ets])
    add(s,'ENS_SARIMA_RNN',60,[('SARIMA_h60',0),('RNN_h60',0)])
    add(s,'ENS_SARIMA_seasonal_naive',60,[('SARIMA_h60',0),('seasonal_naive_7',0)])
    add(s,'ENS_statistical6',60,[(x,60) for x in ets]+[('SARIMA_h60',0)])
    s='Mpox_weekly_8week'
    add(s,'ENS_ETS3',8,[(x,8) for x in ets[:3]])
    add(s,'ENS_ARIMA_trend',8,[('weekly_ARIMA_AICc',8),('weekly_local_linear_trend',8)])
    add(s,'ENS_weekly_statistical5',8,[(x,8) for x in ets[:3]]+[('weekly_ARIMA_AICc',8),('weekly_local_linear_trend',8)])
    add(s,'ENS_weekly_naive_trend',8,[(x,8) for x in ['weekly_persistence','weekly_mean_last4','weekly_local_linear_trend']])
    groups={k:g.set_index(KEY).sort_index() for k,g in d.groupby(['scope','model','history'])}
    grids={s:g[KEY].drop_duplicates().sort_values(KEY).set_index(KEY).index for s,g in d.groupby('scope')}
    rows=[]; composition=[]; skipped=[]; pairs=[]
    for s,n,L,ms in specs:
        missing=[f'{m}@{h}' for m,h in ms if (s,m,h) not in groups]
        if missing:
            skipped.append(dict(scope=s,model=n,history=L,reason='missing members: '+', '.join(missing))); continue
        gs=[groups[(s,m,h)] for m,h in ms]; grid=grids[s]
        if not all(g.index.equals(grid) for g in gs):
            skipped.append(dict(scope=s,model=n,history=L,reason='incomplete matched grid'));continue
        # Average raw member predictions; clip only the combined output for sensitivity.
        g=gs[0][['actual','scale']].copy()
        g['predicted']=np.mean(np.stack([x.predicted.to_numpy() for x in gs]),axis=0)
        g=g.reset_index();g['model']=n;g['history']=L;rows.append(g[COLS])
        groups[(s,n,L)]=g.set_index(KEY).sort_index()
        composition.extend(dict(scope=s,model=n,history=L,member=m,member_history=h,weight=1/len(ms)) for m,h in ms)
        base=('weekly_persistence',8) if 'weekly' in s else ('seasonal_naive_7',0)
        for ref,rh in dict.fromkeys([base]+ms):
            pairs.append((s,n,L,ref,rh))
    require(bool(rows),'No complete ensembles')
    ens=pd.concat(rows,ignore_index=True); allf=pd.concat([d,ens],ignore_index=True)
    def stats(y,p,scale):
        e=p-y; elig=y>=10; rmse=np.sqrt(np.mean(e**2)); mae=np.mean(abs(e))
        return dict(RMSE=rmse,MAE=mae,bias=np.mean(e),MASE=np.mean(abs(e)/scale) if np.isfinite(scale).all() and (scale>0).all() else np.nan,
                    severe_eligible_n=int(elig.sum()),severe_underprediction_rate=np.mean(p[elig]<.5*y[elig]) if elig.any() else np.nan,
                    negative_prediction_n=int((p<0).sum()))
    def skill(v,b):return 1-v/b if b>0 else np.nan
    metrics=[]
    for (s,n,L,h),g in allf.groupby(['scope','model','history','horizon']):
        g=g.sort_values(KEY); base=('weekly_persistence',8) if 'weekly' in s else ('seasonal_naive_7',0)
        r=groups[(s,*base)];r=r[r.index.get_level_values('horizon')==h]
        require(g.set_index(KEY).index.equals(r.index),f'Baseline grid mismatch {s}/{n}/{L}/{h}')
        y=g.actual.to_numpy();scale=g.scale.to_numpy()
        for variant in ['raw','clipped']:
            pred=g.predicted.to_numpy();q=r.predicted.to_numpy()
            if variant=='clipped':pred=np.maximum(pred,0);q=np.maximum(q,0)
            st=stats(y,pred,scale);bs=stats(y,q,scale)
            metrics.append(dict(scope=s,model=n,history=L,horizon=h,variant=variant,n=len(g),baseline=base[0],**st,
                                RMSE_skill=skill(st['RMSE'],bs['RMSE']),MAE_skill=skill(st['MAE'],bs['MAE'])))
    metrics=pd.DataFrame(metrics)
    # Paired noncircular moving blocks over chronologically ordered forecast origins.
    rng=np.random.default_rng(args.seed); cache={}; boot=[]
    for s,n,L,ref,rh in pairs:
        g=groups[(s,n,L)];q=groups[(s,ref,rh)]
        for h in sorted(g.index.get_level_values('horizon').unique()):
            u=g[g.index.get_level_values('horizon')==h];v=q[q.index.get_level_values('horizon')==h]
            require(u.index.equals(v.index),'Pairing mismatch')
            y=u.actual.to_numpy(); p=u.predicted.to_numpy(); z=v.predicted.to_numpy(); N=len(y)
            blocks=[7,14,21] if s=='Mpox_daily_matched' else [2,3,4]
            for block in blocks:
                if block>N:continue
                ck=(tuple(u.index),block)
                if ck not in cache:
                    starts=rng.integers(0,N-block+1,size=(args.reps,int(np.ceil(N/block))))
                    cache[ck]=(starts[:,:,None]+np.arange(block)).reshape(args.reps,-1)[:,:N]
                ix=cache[ck]
                for variant in ['raw','clipped']:
                    pp=np.maximum(p,0) if variant=='clipped' else p
                    zz=np.maximum(z,0) if variant=='clipped' else z
                    for name,ep,er in [('RMSE',(pp-y)**2,(zz-y)**2),('MAE',abs(pp-y),abs(zz-y))]:
                        f=np.sqrt if name=='RMSE' else lambda x:x
                        num=f(ep[ix].mean(axis=1));den=f(er[ix].mean(axis=1))
                        valid=den>0; dist=1-num[valid]/den[valid]
                        est=skill(f(ep.mean()),f(er.mean()))
                        lo,hi=np.quantile(dist,[.025,.975]) if len(dist) else (np.nan,np.nan)
                        boot.append(dict(scope=s,model=n,history=L,reference=ref,reference_history=rh,horizon=h,variant=variant,metric=name,
                                         n=N,block=block,primary_block=block==(14 if s=='Mpox_daily_matched' else 3),
                                         relative_reduction=est,ci_low=lo,ci_high=hi,valid_replicates=len(dist)))
    boot=pd.DataFrame(boot)
    ens.to_csv(out/'ensemble_forecasts.csv',index=False)
    allf.to_csv(out/'combined_forecasts.csv',index=False)
    metrics.to_csv(out/'combined_metrics.csv',index=False)
    metrics[(metrics.variant=='raw')&((metrics.horizon==5)|metrics.scope.str.contains('weekly'))].to_csv(out/'primary_summary.csv',index=False)
    pd.DataFrame(composition).to_csv(out/'ensemble_members.csv',index=False)
    pd.DataFrame(skipped,columns=['scope','model','history','reason']).to_csv(out/'skipped_ensembles.csv',index=False)
    boot.to_csv(out/'paired_bootstrap.csv',index=False)
    audit=dict(status='PARTIAL_MISSING_MEMBERS' if skipped else 'COMPLETE',inputs={str(x):sha(x) for x in [p2,p4]},
               ensemble_configurations=len(rows),ensemble_forecasts=len(ens),combined_forecasts=len(allf),metric_rows=len(metrics),bootstrap_rows=len(boot),
               skipped=skipped,reps=args.reps,seed=args.seed,design='Fixed equal weights over specified members; no performance-based weights; strict full-grid matching; raw primary, clipping sensitivity after averaging; pointwise paired moving-block intervals, not multiplicity adjusted. Configurations specified after inspecting previous results; exploratory.')
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
