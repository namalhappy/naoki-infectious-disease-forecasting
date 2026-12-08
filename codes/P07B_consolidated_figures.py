"""P07B: final archive-based figures/tables. Reads P01.zip, P06B_*.zip, P06.zip.
No model fitting. Fixed-history comparisons are exploratory, not prospective.
Run from Github/codes or supply --p01, --recovery, --p06, --out.
"""
from pathlib import Path
import argparse, hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

H=[1,3,5,7,14]; YEARS=[2020,2021,2022]; L=[30,60,90,120]
NAMES={'seasonal_naive_7':'Seasonal naive','mean_last_7':'7-day mean','persistence':'Persistence','RNN_ensemble':'RNN','LSTM_ensemble':'LSTM','StackedLSTM_ensemble':'Stacked LSTM','Seq2Seq_ensemble':'Seq2Seq','Holt_damped':'Damped Holt','ETS_add_weekday':'Seasonal ETS','ETS_damped_weekday':'Damped seasonal ETS','ENS_ARIMA_SARIMA':'ARIMA + SARIMA','ENS_neural4':'Neural ensemble (4)','ENS_ETS5':'ETS ensemble (5)','ENS_statistical7':'Statistical ensemble (7)','ENS_naive3':'Naive ensemble (3)','SARIMA_h60':'SARIMA','RNN_h60':'RNN','stage8_conservative':'Adaptive selector','adaptive_27':'Unrestricted selector','ENS_SARIMA_RNN':'SARIMA + RNN','weekly_local_linear_trend':'Local trend','weekly_ARIMA_AICc':'ARIMA','weekly_persistence':'Persistence','weekly_mean_last4':'4-week mean','ENS_ARIMA_trend':'ARIMA + trend','ENS_ETS3':'ETS ensemble (3)','ENS_ETS5_neural4':'ETS + neural ensemble','ENS_ETS5_seasonal_naive':'ETS + seasonal naive'}
C={'naive':'#6C757D','ARIMA/SARIMA':'#0072B2','ETS/Holt':'#009E73','neural':'#D55E00','combination':'#CC79A7','adaptive':'#785BA7','trend':'#E69F00'}
def label(x):return NAMES.get(x,x)
def family(x):
 if x.startswith('ENS_'):return 'combination'
 if x in ('stage8_conservative','adaptive_27'):return 'adaptive'
 if x.startswith(('RNN','LSTM','StackedLSTM','Seq2Seq')):return 'neural'
 if 'ARIMA' in x:return 'ARIMA/SARIMA'
 if x.startswith(('ETS','Holt','SES')):return 'ETS/Holt'
 if 'trend' in x:return 'trend'
 return 'naive'
def load(z,suffix):
 names=[n for n in z.namelist() if n.endswith(suffix)];assert len(names)==1,(suffix,names)
 return pd.read_csv(z.open(names[0]))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def locate(root,pattern):
 p=sorted(root.glob(pattern));
 if not p:raise FileNotFoundError(f'{pattern} in {root}')
 return p[-1]
def save(fig,out,name):
 fig.savefig(out/name,dpi=400,bbox_inches='tight',facecolor='white');plt.close(fig)
def boot(a,b,block,reps=5000,seed=20261204):
 n=len(a);rng=np.random.default_rng(seed);k=int(np.ceil(n/block));idx=(rng.integers(0,n-block+1,size=(reps,k,1))+np.arange(block)).reshape(reps,-1)[:,:n]
 ans=[]
 for metric in ['RMSE','MAE']:
  fn=(lambda x:np.sqrt(np.mean(x*x,axis=-1))) if metric=='RMSE' else (lambda x:np.mean(np.abs(x),axis=-1))
  ref=fn(b[idx]);cand=fn(a[idx]);v=1-cand[ref>0]/ref[ref>0];base=fn(b);point=1-fn(a)/base if base>0 else np.nan
  ans.append((metric,point,*((np.quantile(v,[.025,.975])).tolist() if len(v) else [np.nan,np.nan]),len(v)))
 return ans

def main():
 p=argparse.ArgumentParser(description=__doc__);root=Path(__file__).resolve().parent.parent/'results'/'plos_revision';p.add_argument('--p01',type=Path);p.add_argument('--recovery',type=Path);p.add_argument('--p06',type=Path);p.add_argument('--out',type=Path,default=root/'P07B');a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
 p1=a.p01 or locate(root,'P01.zip');pr=a.recovery or locate(root,'P06B_*.zip');p6=a.p06 or locate(root,'P06.zip')
 with zipfile.ZipFile(pr) as z:
  m=load(z,'/P05/combined_metrics.csv');f=load(z,'/P05/combined_forecasts.csv');refits=load(z,'/statistical_refit_comparison.csv');b3=load(z,'/P03/paired_bootstrap_primary.csv');b5=load(z,'/P05/paired_bootstrap.csv')
 with zipfile.ZipFile(p1) as z:nn=load(z,'/ensemble_metrics.csv')
 with zipfile.ZipFile(p6) as z:ext=load(z,'/metrics.csv')
 key=['scope','model','history','horizon','origin_date','target_date'];assert not f.duplicated(key).any();assert np.isfinite(f[['actual','predicted','scale']]).all().all();assert (refits[['MAE_delta','RMSE_delta']]==0).all().all()
 # Independent recomputation of raw metrics and comparison to supplied metric records.
 f['error']=f.predicted-f.actual;f['sq']=f.error**2;f['abs']=f.error.abs();g=f.groupby(key[:4]);check=g.agg(n=('error','size'),mse=('sq','mean'),MAE=('abs','mean')).reset_index();check['RMSE']=np.sqrt(check.mse);v=check.merge(m[m.variant.eq('raw')],on=key[:4],suffixes=('_calc','_archive'),validate='one_to_one');assert len(v)==len(check)==len(m[m.variant.eq('raw')]);assert np.allclose(v.RMSE_calc,v.RMSE_archive) and np.allclose(v.MAE_calc,v.MAE_archive) and (v.n_calc==v.n_archive).all()
 m['family']=m.model.map(family);ext['family']=ext.model.map(family);m.to_csv(out/'Table_original_all_metrics.csv',index=False);ext.to_csv(out/'Table_replication_all_metrics.csv',index=False);nn.to_csv(out/'Table_neural_seed_ensemble.csv',index=False);refits.to_csv(out/'Table_statistical_reproduction.csv',index=False);b3.to_csv(out/'Table_core_bootstrap_primary.csv',index=False);b5[b5.primary_block].to_csv(out/'Table_ensemble_bootstrap_primary.csv',index=False)
 # Distinguish retrospective minima by metric and model family; preserve ties.
 mins=[]
 for df,domain in [(m,'original'),(ext,'replication')]:
  for (s,h,vv),q in df.groupby(['scope','horizon','variant']):
   for fam,t in [('all',q),*list(q.groupby('family'))]:
    for met in ['RMSE','MAE','MASE']:
     best=t[met].min();w=t[np.isclose(t[met],best,rtol=1e-10,atol=1e-10)].copy();w['selection_metric']=met;w['selection_family']=fam;w['domain']=domain;mins.append(w)
 pd.concat(mins,ignore_index=True).to_csv(out/'Table_retrospective_minima.csv',index=False)
 # Fixed-history comparisons (naive baselines use history=0; daily Mpox archived h60/naive/adaptive use 0 as identifier).
 covidmodels=['seasonal_naive_7','persistence','mean_last_7','ARIMA','SARIMA','SES','Holt','Holt_damped','ETS_add_weekday','ETS_damped_weekday','RNN_ensemble','LSTM_ensemble','StackedLSTM_ensemble','Seq2Seq_ensemble','ENS_ARIMA_SARIMA','ENS_ETS5','ENS_neural4','ENS_statistical7','ENS_ETS5_neural4','ENS_ETS5_seasonal_naive','ENS_naive3']
 def fixedrow(r):
  return (r.history in [0,60] if r.scope.endswith('full_grid') or r.scope=='Mpox_daily_matched' else r.history==8 if r.scope=='Mpox_weekly_8week' else r.history==0)
 fixed=m[m.apply(fixedrow,axis=1)].copy();fixed.to_csv(out/'Table_fixed_history_original.csv',index=False)
 # Paired comparisons to the predefined naive reference, including ETS. Use fixed windows and all target pairs.
 intervals=[];errors=[]
 for (s,h),q in f.groupby(['scope','horizon']):
  q=q[q.apply(fixedrow,axis=1)];base='weekly_persistence' if 'weekly' in s else 'seasonal_naive_7';r=q[q.model.eq(base)].sort_values(['origin_date','target_date']);assert len(r)>0
  block=14 if s=='Mpox_daily_matched' else 3
  for (model,history),t in q.groupby(['model','history']):
   t=t.sort_values(['origin_date','target_date']);assert t[['origin_date','target_date']].reset_index(drop=True).equals(r[['origin_date','target_date']].reset_index(drop=True));assert np.allclose(t.actual,r.actual)
   for vv in ['raw','clipped']:
    pred=t.predicted.to_numpy();ref=r.predicted.to_numpy();actual=t.actual.to_numpy();
    if vv=='clipped':pred=pred.clip(0);ref=ref.clip(0)
    for met,pt,lo,hi,valid in boot(pred-actual,ref-actual,block):intervals.append(dict(scope=s,horizon=h,model=model,history=history,variant=vv,reference=base,block_origins=block,n=len(t),metric=met,relative_reduction=pt,ci_low=lo,ci_high=hi,valid_replicates=valid))
 ci=pd.DataFrame(intervals);ci.to_csv(out/'Table_fixed_history_bootstrap.csv',index=False)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'figure.dpi':120,'savefig.dpi':400,'font.family':'DejaVu Sans'})
 # Figure 1: seed ensemble gains; show all 16 architecture/history combinations per horizon.
 fig,axs=plt.subplots(1,3,figsize=(11,3.6),sharey=True,layout='constrained')
 for ax,y in zip(axs,YEARS):
  z=nn[nn.year.eq(y)];groups=[z[z.horizon_days.eq(h)].relative_RMSE_reduction_pct for h in H];bp=ax.boxplot(groups,patch_artist=True,widths=.6,showfliers=False);[b.set_facecolor('#B7D4E8') for b in bp['boxes']]
  for i,vals in enumerate(groups):ax.scatter(i+1+np.linspace(-.17,.17,len(vals)),vals,s=12,color='#0072B2',alpha=.65,zorder=3)
  ax.set_xticks(range(1,6),H);ax.set_xlabel('Horizon (days)');ax.set_title(str(y));ax.grid(axis='y',alpha=.2);ax.axhline(0,color='0.5',lw=.8)
 axs[0].set_ylabel('RMSE reduction vs pooled seeds (%)');save(fig,out,'Fig_P07B01_neural_ensemble.png')
 # Figure 2: five-day history sensitivity, with a common color range and annotated exact values.
 models=['ARIMA','SARIMA','SES','Holt','Holt_damped','ETS_add_weekday','ETS_damped_weekday','RNN_ensemble','LSTM_ensemble','StackedLSTM_ensemble','Seq2Seq_ensemble','ENS_ARIMA_SARIMA','ENS_ETS5','ENS_neural4','ENS_statistical7','ENS_ETS5_neural4']
 fig,axs=plt.subplots(1,3,figsize=(12,7),sharey=True,layout='constrained');norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=60)
 for ax,y in zip(axs,YEARS):
  t=m[(m.scope==f'COVID_{y}_full_grid')&(m.variant=='raw')&(m.horizon==5)].pivot(index='model',columns='history',values='RMSE_skill').reindex(index=models,columns=L)*100;im=ax.imshow(t.clip(-100,60),cmap='RdBu',norm=norm,aspect='auto');ax.set_title(str(y));ax.set_xticks(range(4),L);ax.set_yticks(range(len(models)),[label(x) for x in models]);ax.set_xlabel('History (days)');
  for i in range(len(models)):
   for j in range(4):
    val=t.iloc[i,j];ax.text(j,i,f'{val:.0f}' if np.isfinite(val) else '–',ha='center',va='center',fontsize=8,color='white' if val<-65 or val>40 else 'black')
 fig.colorbar(im,ax=axs,label='RMSE skill vs seasonal naive (%)',shrink=.78,extend='both');save(fig,out,'Fig_P07B02_covid_history_skill.png')
 # Figure 3: fixed-history paired bootstrap; model list chosen by family, not minima.
 selected=['ARIMA','SARIMA','Holt_damped','ETS_damped_weekday','RNN_ensemble','LSTM_ensemble','ENS_ARIMA_SARIMA','ENS_neural4','ENS_statistical7'];fig,axs=plt.subplots(1,3,figsize=(12,5),sharey=True,layout='constrained')
 for ax,y in zip(axs,YEARS):
  t=ci[(ci.scope==f'COVID_{y}_full_grid')&(ci.horizon==5)&(ci.variant=='raw')&(ci.metric=='RMSE')].set_index('model').reindex(selected);ax.axvline(0,color='0.4',ls='--');
  for i,(model,r) in enumerate(t.iterrows()):ax.plot([100*r.ci_low,100*r.ci_high],[i,i],color=C[family(model)],lw=1.5);ax.scatter(100*r.relative_reduction,i,color=C[family(model)],s=25,zorder=3)
  ax.set_yticks(range(len(selected)),[label(x) for x in selected]);ax.set_title(str(y));ax.set_xlabel('RMSE skill (%)');ax.grid(axis='x',alpha=.2)
 axs[0].invert_yaxis();save(fig,out,'Fig_P07B03_covid_fixed60_uncertainty.png')
 # Figure 4: Mpox accuracy and safety; raw predictions; no retrospective model selection in panels.
 daily=['seasonal_naive_7','SARIMA_h60','RNN_h60','stage8_conservative','ETS_damped_weekday','ENS_SARIMA_RNN'];weekly=['weekly_persistence','weekly_ARIMA_AICc','weekly_local_linear_trend','Holt_damped','ENS_ARIMA_trend']
 fig,axs=plt.subplots(2,2,figsize=(10,7.2),layout='constrained')
 for j,(s,models,hs,unit) in enumerate([('Mpox_daily_matched',daily,H,'days'),('Mpox_weekly_8week',weekly,[1,2,3],'weeks')]):
  t=m[(m.scope==s)&(m.variant=='raw')];
  for i,model in enumerate(models):
   z=t[t.model.eq(model)].sort_values('horizon');color=plt.get_cmap('tab10')(i);axs[0,j].plot(z.horizon,z.RMSE,marker='o',color=color,label=label(model));axs[1,j].plot(z.horizon,100*z.severe_underprediction_rate,marker='o',color=color)
  for ax in axs[:,j]:ax.set_xticks(hs);ax.set_xlabel(f'Horizon ({unit})');ax.grid(alpha=.2)
  axs[0,j].set_title('Daily reported cases' if j==0 else 'Weekly totals');axs[0,j].legend(fontsize=8,frameon=False,ncol=2);axs[0,j].set_ylabel('RMSE');axs[1,j].set_ylabel('Severe underprediction (%)');axs[1,j].set_ylim(bottom=0)
 save(fig,out,'Fig_P07B04_mpox_accuracy_safety.png')
 # Figure 5: raw vs clipped primary minima per family and fixed comparison metrics already in tables.
 focus=m[(m.variant=='raw')&(((m.scope.str.contains('weekly'))&(m.horizon==1))|(~m.scope.str.contains('weekly')&(m.horizon==5)))].copy();focus.to_csv(out/'Table_primary_horizons.csv',index=False)
 audit=dict(status='COMPLETE',input_sha256={p.name:digest(p) for p in [p1,pr,p6]},forecast_rows=len(f),raw_metrics_independently_checked=len(v),refit_metric_rows=len(refits),fixed_bootstrap_rows=len(ci),bootstrap_reps=5000,bootstrap_seed=20261204,notes=['Original predictions raw; nonnegative clipping is a sensitivity.','Fixed 60 days for daily fitted models and 8 weeks for weekly models; history=0 is an archived identifier for fixed naive/adaptive and daily Mpox h60 methods.','Retrospective minima are descriptive, including ties; no prospective model selection.','Pointwise noncircular moving-block intervals conditional on forecasts; 3 weekly-spaced or 14 daily origins; no multiplicity adjustment.','MHLW exact original file identity requires author confirmation. P06 Mpox geographic replication is not independent of global aggregate.'])
 (out/'audit.json').write_text(json.dumps(audit,indent=2));zip_path=out.with_suffix('.zip');
 with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):
   if p.is_file():z.write(p,arcname=f'P07B/{p.name}')
 print(json.dumps(audit,indent=2));print(zip_path)
if __name__=='__main__':main()
