"""Publication-ready geographic replication tables and figures from completed P06.
Use raw predictions as primary; clipping sensitivity is tabulated separately.
No fitting or test-based selection except clearly labeled retrospective summaries.
"""
from pathlib import Path
import argparse,json,hashlib,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SCOPES=['COVID_South_Korea_2020','COVID_United_Kingdom_2020','Mpox_United_States_2022','Mpox_Brazil_2022']
LABELS=['South Korea — COVID-19','United Kingdom — COVID-19','United States — Mpox','Brazil — Mpox']
HOR=[1,3,5,7,14]
MODELS=['persistence','seasonal_naive_7','mean_last_7','ARIMA','SARIMA','SES','Holt','Holt_damped','ETS_add_weekday','ETS_damped_weekday','RNN_ensemble','LSTM_ensemble','ENS_ARIMA_SARIMA','ENS_RNN_LSTM']
NAMES=['Persistence','Seasonal naive','7-day mean','ARIMA','SARIMA','SES','Holt','Damped Holt','Seasonal ETS','Damped seasonal ETS','RNN (5 seeds)','LSTM (5 seeds)','ARIMA + SARIMA','RNN + LSTM']

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--input',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    root=a.repo/'results/plos_revision';src=a.input or root/'P06';out=a.out or root/'P07A';out.mkdir(parents=True,exist_ok=True)
    audit=json.loads((src/'audit.json').read_text()); assert audit['status']=='COMPLETE' and audit['incomplete_metric_rows']==0
    m=pd.read_csv(src/'metrics.csv');b=pd.read_csv(src/'paired_bootstrap.csv');f=pd.read_csv(src/'forecasts.csv')
    assert set(m.scope)==set(SCOPES) and m.complete.all() and not m.duplicated(['scope','model','history','horizon','variant']).any()
    assert not f.duplicated(['scope','model','history','origin_date','target_date','horizon']).any()
    assert len(f)==audit['forecast_rows']
    r=m[m.variant.eq('raw')].copy(); fixed=r[r.history.eq(60)].copy(); assert len(fixed)==4*14*5
    # Common 60-day window prevents retrospective history optimization in the main heatmap.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    fig,axs=plt.subplots(1,4,figsize=(13,6.0),sharey=True,layout='constrained')
    norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1)
    for i,(scope,label,ax) in enumerate(zip(SCOPES,LABELS,axs)):
        d=fixed[fixed.scope.eq(scope)].pivot(index='model',columns='horizon',values='RMSE_skill').reindex(index=MODELS,columns=HOR)
        im=ax.imshow(d.to_numpy().clip(-1,1),cmap='RdBu',norm=norm,aspect='auto')
        for y in range(len(MODELS)):
            for x in range(len(HOR)):
                v=d.iloc[y,x];ax.text(x,y,f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(v)>.65 else 'black')
        ax.set_xticks(range(5),HOR);ax.set_yticks(range(len(MODELS)),NAMES);ax.set_title(f'{chr(65+i)}  {label}',fontsize=10,loc='left');ax.set_xlabel('Horizon (days)');ax.tick_params(length=0)
    fig.colorbar(im,ax=axs,shrink=.82,label='RMSE skill vs seasonal naive (color clipped at ±1)',extend='min');fig.savefig(out/'Fig_P06A_fixed60_skill.png',dpi=400,bbox_inches='tight');plt.close(fig)
    # Fixed SARIMA and representative neural comparisons; no best-model filtering.
    q=b[(b.primary_block==True)&b.metric.eq('RMSE')&b.history.eq(60)&b.model.isin(['SARIMA','RNN_ensemble','LSTM_ensemble'])].copy()
    fig,axs=plt.subplots(2,2,figsize=(9,6.4),layout='constrained',sharex=True)
    for i,(scope,label,ax) in enumerate(zip(SCOPES,LABELS,axs.flat)):
        ax.axhline(0,color='.4',ls='--',lw=.8)
        for j,(model,name) in enumerate([('SARIMA','SARIMA'),('RNN_ensemble','RNN'),('LSTM_ensemble','LSTM')]):
            t=q[(q.scope==scope)&(q.model==model)].sort_values('horizon');x=np.arange(5)+(j-1)*.16
            assert len(t)==5
            color=['#1b7837','#2166ac','#b35806'][j];v=t.relative_reduction.to_numpy();lo=t.ci_low.to_numpy();hi=t.ci_high.to_numpy()
            ax.vlines(x,lo,hi,color=color,lw=1.3);ax.scatter(x,v,color=color,label=name,s=19,zorder=3)
        ax.set_title(f'{chr(65+i)}  {label}',loc='left');ax.set_xticks(range(5),HOR);ax.set_xlabel('Horizon (days)');ax.set_ylabel('Relative RMSE reduction')
    axs[0,0].legend(frameon=False,fontsize=8,loc='best');fig.savefig(out/'Fig_P06B_fixed60_uncertainty.png',dpi=400,bbox_inches='tight');plt.close(fig)
    # Full metrics and deterministic retrospective minima; all exact ties retained.
    m.to_csv(out/'Table_replication_all_metrics.csv',index=False);fixed.to_csv(out/'Table_replication_fixed60.csv',index=False);q.to_csv(out/'Table_replication_fixed60_CI.csv',index=False)
    group=['scope','horizon','variant'];best=m[m.RMSE.eq(m.groupby(group).RMSE.transform('min'))].sort_values(group+['model','history']);best.to_csv(out/'Table_replication_retrospective_minima.csv',index=False)
    # Same fixed history comparisons with clipped sensitivity; no pooling across countries.
    m[m.history.eq(60)&m.horizon.eq(5)].to_csv(out/'Table_replication_5day_raw_clipped.csv',index=False)
    report={'status':'COMPLETE_P06_FIGURES','source':{x:hashlib.sha256((src/x).read_bytes()).hexdigest() for x in ['audit.json','metrics.csv','paired_bootstrap.csv','forecasts.csv']},'fixed_history_days':60,'interpretation':'Raw forecast primary; intervals pointwise and exploratory. Best configurations retrospective; exact ties retained. Mpox countries contribute to global aggregate. These figures do not resolve missing original Japan 2020/2021 ARIMA/SARIMA archives.'}
    (out/'audit.json').write_text(json.dumps(report,indent=2));archive=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for x in sorted(out.iterdir()):
            if x.is_file(): z.write(x,out.name+'/'+x.name)
    print('Outputs:',archive)
if __name__=='__main__': main()
