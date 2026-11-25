"""Generate all seven Naoki manuscript figures as PNG files only.

Usage (from the directory containing this script and data_inputs/):
    python make_naoki_figures_png.py

Optional paths/resolution:
    python make_naoki_figures_png.py --data-dir data_inputs --out-dir figures_png --dpi 350

Inputs are copies of the experimentally generated CSV tables listed in data_inputs/.
No experimental measurements are simulated. The study-design figure is schematic.
All evaluations are retrospective/exploratory and must be described as such.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.dates as mdates

parser = argparse.ArgumentParser(description="Generate seven manuscript figures as high-resolution PNGs")
parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "analysis" / "figure_inputs",
                    help="Directory containing the 13 experimental CSV files")
parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "figures",
                    help="Directory for PNG files")
parser.add_argument("--dpi", type=int, default=320,
                    help="PNG resolution, usually 300-400 dpi (default: 320)")
args = parser.parse_args()
src = args.data_dir.resolve()
out = args.out_dir.resolve()
REQUIRED_CSVS = [
    "metrics(4).csv", "metrics(5).csv", "metrics - Copy.csv", "metrics(6).csv",
    "metrics(1).csv", "metrics(3).csv", "qc_daily.csv",
    "weekday_strategy_metrics.csv", "weekly_regime_metrics.csv",
    "weekly_overall_metrics.csv", "weekly_matched_history_sensitivity.csv",
    "matched_strategy_metrics.csv", "pooled_strategy_metrics.csv"
]
missing = [name for name in REQUIRED_CSVS if not (src / name).is_file()]
if missing:
    parser.error("Missing source CSVs in " + str(src) + ": " + ", ".join(missing))
if args.dpi < 72:
    parser.error("--dpi must be at least 72")
out.mkdir(parents=True, exist_ok=True)
print(f"Reading data from: {src}")
print(f"Writing PNG figures to: {out}")
NAVY='#17324D'; INK='#1D3447'; MUTED='#526879'; GRID='#E2E9EC'; TEAL='#148F87'; BLUE='#4279B4'; GOLD='#DFA443'; RED='#C4685D'; PURPLE='#8270B1'; BG='#FFFFFF'
PALETTE={'RNN':TEAL,'LSTM':BLUE,'StackedLSTM':GOLD,'Seq2Seq':PURPLE,'ARIMA':RED,'SARIMA':NAVY}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.titlesize':17,'axes.labelsize':15,'xtick.labelsize':13.3,'ytick.labelsize':13.3,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAB8C1','axes.labelcolor':INK,'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','savefig.pad_inches':0.16,'axes.grid':False,'pdf.fonttype':42,'svg.fonttype':'none'})

def save(fig, name):
    path = out / (name + ".png")
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.name} ({path.stat().st_size / (1024**2):.2f} MB)")

def axis(ax,y=True):
    ax.spines[['top','right']].set_visible(False); ax.spines['left'].set_color(GRID); ax.spines['bottom'].set_color(GRID)
    if y:ax.grid(axis='y',color=GRID,alpha=.76,lw=.75);ax.set_axisbelow(True)

def top(fig,title,sub=None):
    fig.text(.06,.972,title,color=NAVY,fontsize=24,fontweight='bold',va='top')
    if sub: fig.text(.06,.924,sub,color=MUTED,fontsize=14,va='top')

# Figure 1: protocol diagram
fig,ax=plt.subplots(figsize=(15,5.8));ax.set_xlim(0,15);ax.set_ylim(0,6);ax.axis('off'); top(fig,'01  |  A leakage-aware forecasting benchmark','Three surveillance settings  •  matched forecast origins  •  explicit evaluation dimensions')
blocks=[(.45,3.1,'DATA STREAMS',BLUE,["Japan COVID-19 (2020–22)","Mpox daily reports","Mpox weekly totals"]),
        (4.55,3.25,'TEMPORAL DESIGN',TEAL,["History: 30–120 days","Daily: 1–14 days ahead","Weekly: 1–3 weeks ahead"]),
        (8.85,2.7,'MODELS',PURPLE,["Naive baselines","ARIMA · SARIMA","RNN · LSTM · Seq2Seq"]),
        (12.55,2.05,'AUDIT',GOLD,["Matched targets","No future labels","RMSE / tail risk"])]
for x,w,t,c,lines in blocks:
    rect=FancyBboxPatch((x,1.65),w,3.27,boxstyle='round,pad=.16,rounding_size=.21',facecolor='#FAFCFD',edgecolor='#CFDCE3',linewidth=1.4);ax.add_patch(rect)
    ax.add_patch(FancyBboxPatch((x+.17,4.25),w-.34,.46,boxstyle='round,pad=.02,rounding_size=.1',facecolor=c,edgecolor='none'))
    ax.text(x+.32,4.48,t,fontsize=14,color='white',fontweight='bold',va='center')
    for i,line in enumerate(lines):
        ax.text(x+.31,3.75-.69*i,line,fontsize=11.3,va='center',color=INK)
for x1,x2 in [(3.7,4.43),(7.88,8.72),(11.62,12.42)]:
    ax.add_patch(FancyArrowPatch((x1,3.24),(x2,3.24),arrowstyle='-|>',mutation_scale=14,linewidth=1.8,color='#7B919E'))
ax.text(7.5,1.03,'At origin t, model fitting and selection use observations available no later than t.',fontsize=15,ha='center',color=NAVY,fontweight='bold')
ax.text(7.5,.54,'Retrospective case-count forecasting: not a prospective forecast of a previously unseen pathogen.',ha='center',fontsize=12.7,color=MUTED)
save(fig,'Fig01_study_design')

# Load daily 5-day cases
mapping={2020:('metrics(4).csv','metrics(5).csv'),2021:('metrics - Copy.csv','metrics(6).csv'),2022:('metrics(1).csv','metrics(3).csv')}
years={}
models=['ARIMA','SARIMA','RNN','LSTM','StackedLSTM','Seq2Seq']
for year,(sf,nf) in mapping.items():
    a=pd.read_csv(src/sf);b=pd.read_csv(src/nf);z=pd.concat([a,b],ignore_index=True)
    years[year]=z[z.horizon_days.eq(5)]

# Figure 2 heatmap
fig,axs=plt.subplots(1,3,figsize=(18.1,7.4),sharey=False)
fig.subplots_adjust(left=.09,right=.95,top=.78,bottom=.18,wspace=.34)
top(fig,'02  |  Five-day accuracy across three COVID-19 periods','Same 4 training-history windows and 6 model families; cell values = RMSE / best within that year (retrospective reference)')
cmap=LinearSegmentedColormap.from_list('skill',['#D6EEEA','#84C6BF','#F7DDA0','#D67A6D'])
for j,(year,ax) in enumerate(zip([2020,2021,2022],axs)):
    z=years[year]; pivot=z.pivot(index='model',columns='history_days',values='RMSE').reindex(index=models,columns=[30,60,90,120]);minrm=pivot.min().min();vals=pivot.values/minrm
    im=ax.imshow(vals,cmap=cmap,vmin=1,vmax=3.0,aspect='auto')
    ax.set_title(f'{year}   ·   best RMSE {minrm:,.0f}',fontweight='bold',color=NAVY,pad=11,fontsize=15.5)
    ax.set_xticks(range(4),['30d','60d','90d','120d']);ax.set_yticks(range(6),['ARIMA','SARIMA','RNN','LSTM','Stacked LSTM','Seq2Seq'])
    ax.tick_params(length=0,pad=6,labelsize=12.2);ax.set_xlabel('Training history',labelpad=13)
    for r in range(6):
        for c in range(4):
            v=vals[r,c];ax.text(c,r,f'{v:.2f}×',ha='center',va='center',fontsize=13.1,weight='bold' if v<1.02 else 'normal',color='#133148' if v<2.3 else 'white')
    for sp in ax.spines.values():sp.set_visible(False)
fig.text(.06,.08,'Note: The minimum within each period is selected after inspecting test errors. Comparisons are descriptive, not an operational selector.',color=MUTED,fontsize=12)
cbar=fig.colorbar(im,ax=axs,orientation='horizontal',fraction=.038,pad=.15,shrink=.5,aspect=35)
cbar.set_label('RMSE relative to that year’s best tested configuration  (1.00 = lowest)',fontsize=12,color=MUTED);cbar.outline.set_visible(False)
save(fig,'Fig02_covid_model_history_heatmap')

# Figure 3 neural history
fig,axs=plt.subplots(1,3,figsize=(14.7,5.5),sharey=True);fig.subplots_adjust(left=.09,right=.98,top=.76,bottom=.19,wspace=.16)
top(fig,'03  |  Additional history is not uniformly beneficial','Five-day neural forecast RMSE, normalized to each architecture’s own 30-day history')
for ax,year in zip(axs,[2020,2021,2022]):
    z=years[year]
    for model in ['RNN','LSTM','StackedLSTM','Seq2Seq']:
        q=z[z.model==model].set_index('history_days').loc[[30,60,90,120],'RMSE'];v=q/q.iloc[0]
        ax.plot([30,60,90,120],v.values,'-o',color=PALETTE[model],label={'StackedLSTM':'Stacked LSTM'}.get(model,model),lw=2.5,ms=5.5)
    ax.axhline(1,color='#7C919E',linestyle='--',lw=1.0,alpha=.85);ax.set_title(str(year),fontsize=16,fontweight='bold',color=NAVY)
    ax.set_xticks([30,60,90,120]);ax.set_xlabel('History (days)');axis(ax)
    if year==2020:ax.set_ylabel('RMSE / 30-day RMSE')
    ax.set_ylim(.60,1.51)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.51,.03),fontsize=13)
save(fig,'Fig03_covid_history_sensitivity')

# Figure 4 reporting bias
qc=pd.read_csv(src/'qc_daily.csv',parse_dates=['date']); qc['dow']=qc.date.dt.dayofweek
counts=qc.groupby('dow').reported_new_cases.agg(['mean','sum']).reindex(range(7));fraction=counts.loc[0,'sum']/counts['sum'].sum()
wd=pd.read_csv(src/'weekday_strategy_metrics.csv'); wd5=wd[wd.horizon_days.eq(5)]
fig=plt.figure(figsize=(14.8,8.6));gs=fig.add_gridspec(2,2,height_ratios=[1.05,1],left=.08,right=.96,top=.85,bottom=.1,hspace=.38,wspace=.22)
top(fig,'04  |  Reported incidence is shaped by the reporting calendar','Global Mpox 2022: daily observations, day-of-week concentration, and origin-weekday sensitivity')
ax=fig.add_subplot(gs[0,:]);y=qc.reported_new_cases.to_numpy();ax.vlines(qc.date,0,y,color='#A7C4C6',lw=.75,alpha=.9);ax.plot(qc.date,qc.reported_new_cases.rolling(7,min_periods=1).mean(),color=TEAL,lw=2.5,label='Trailing 7-day mean')
m=qc[qc.dow==0];ax.scatter(m.date,m.reported_new_cases,color=GOLD,s=12,alpha=.9,label='Monday reports',zorder=4)
ax.set_ylabel('Daily reported cases');ax.set_title('A  |  Daily case reports',loc='left',color=NAVY,pad=9,fontweight='bold');ax.xaxis.set_major_locator(mdates.MonthLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'));axis(ax);ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=12.5)
ax1=fig.add_subplot(gs[1,0]); days=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']; cols=[GOLD if i==0 else '#87B2B2' for i in range(7)]
ax1.bar(days,counts['mean'].values,color=cols,width=.74,zorder=3);axis(ax1);ax1.set_title('B  |  Mean cases by report weekday',loc='left',color=NAVY,pad=10,fontweight='bold');ax1.set_ylabel('Mean daily reports');ax1.text(.04,.94,f'{fraction*100:.1f}% of reports are dated Monday',transform=ax1.transAxes,ha='left',va='top',color='#A46618',fontsize=10,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=3))
ax2=fig.add_subplot(gs[1,1]);
for strategy,label,c in [('seasonal_naive_7','Seasonal naive','#9DABB4'),('stage8_conservative','Conservative selector',TEAL),('SARIMA_h60','SARIMA 60d',BLUE)]:
    q=wd5[wd5.strategy==strategy].set_index('weekday').reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
    ax2.plot(range(7),q.RMSE,'-o',ms=4.9,lw=2.2,color=c,label=label)
ax2.set_xticks(range(7),days);ax2.set_ylabel('5-day forecast RMSE');ax2.set_title('C  |  Error depends on issuance weekday',loc='left',color=NAVY,pad=10,fontweight='bold');axis(ax2);ax2.legend(frameon=False,loc='upper right',fontsize=12.5)
save(fig,'Fig04_mpox_weekday_reporting')

# Figure 5 weekly phases
q=qc.copy(); q['week_end']=q.date.dt.to_period('W-SUN').dt.end_time.dt.normalize();w=q.groupby('week_end').reported_new_cases.agg(['sum','count']);w=w[w['count']==7];peak=w['sum'].idxmax(); startturn=peak-pd.Timedelta(days=14);endturn=peak+pd.Timedelta(days=14)
reg=pd.read_csv(src/'weekly_regime_metrics.csv');reg=reg[reg.horizon_weeks==1]
fig=plt.figure(figsize=(14.7,7.5));gs=fig.add_gridspec(2,1,left=.085,right=.97,top=.84,bottom=.11,hspace=.49,height_ratios=[1.05,1])
top(fig,'05  |  Forecast performance changes across epidemic phases','Weekly global Mpox counts and one-week forecasting errors; phases are retrospective descriptive labels')
ax=fig.add_subplot(gs[0]); ax.axvspan(w.index.min(),startturn,color='#E5F3F0',zorder=0);ax.axvspan(startturn,endturn,color='#FFF2DB',zorder=0);ax.axvspan(endturn,w.index.max(),color='#ECF1F8',zorder=0)
ax.plot(w.index,w['sum'].values,color=NAVY,lw=2.5,marker='o',ms=4.2);ax.scatter([peak],[w.loc[peak,'sum']],s=90,color=RED,zorder=5)
ax.annotate(f'Observed peak: {w.loc[peak,"sum"]:,.0f}\nweek ending {peak:%d %b}',(peak,w.loc[peak,'sum']),xytext=(22,-45),textcoords='offset points',arrowprops=dict(arrowstyle='-',lw=1.0,color=RED),fontsize=13.4,color=RED)
for x,txt in [(w.index.min()+pd.Timedelta(days=15),'GROWTH'),(startturn+pd.Timedelta(days=5),'TURNING'),(endturn+pd.Timedelta(days=20),'DECLINE')]: ax.text(x,7800,txt,fontsize=12.5,fontweight='bold',color=MUTED,ha='left')
ax.set_ylim(0,8400);ax.set_ylabel('Reported cases per week');ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'));ax.xaxis.set_major_locator(mdates.MonthLocator());axis(ax);ax.set_title('A  |  Epidemic trajectory and phase definitions',loc='left',fontweight='bold',color=NAVY,pad=10)
ax2=fig.add_subplot(gs[1]);phases=['growth','turning','decline'];cx=np.arange(3);width=.23
for i,(mo,label,c) in enumerate([('weekly_local_linear_trend','Local trend',TEAL),('weekly_persistence','Persistence',GOLD),('weekly_ARIMA_AICc','ARIMA',BLUE)]):
    vals=[float(reg[(reg.phase_retrospective==ph)&(reg.model==mo)].RMSE.iloc[0]) for ph in phases]
    xx=cx+(i-1)*width;ax2.bar(xx,vals,width,color=c,label=label,zorder=3)
    for xp,v in zip(xx,vals):ax2.text(xp,v+35,f'{v:,.0f}',ha='center',va='bottom',fontsize=11.8,color=INK)
ax2.set_xticks(cx,['Growth  ·  n=5','Turning  ·  n=5','Decline  ·  n=14']);ax2.set_ylabel('One-week forecast RMSE');ax2.set_ylim(0,2150);axis(ax2);ax2.set_title('B  |  Accuracy depends on evaluated epidemic phase',loc='left',fontweight='bold',color=NAVY,pad=10);ax2.legend(frameon=False,ncol=3,loc='upper right')
save(fig,'Fig05_mpox_epidemic_phases')

# Figure 6 weekly evaluation + history
weekly=pd.read_csv(src/'weekly_overall_metrics.csv'); mh=pd.read_csv(src/'weekly_matched_history_sensitivity.csv'); fig,axs=plt.subplots(1,2,figsize=(14.6,5.7));fig.subplots_adjust(left=.08,right=.97,top=.78,bottom=.19,wspace=.27);top(fig,'06  |  Simple trend baselines remain formidable','Nonoverlapping weekly Mpox totals; the two panels use different matched-origin sets')
ax=axs[0]; inds=np.arange(3);barw=.19
for i,(key,label,c) in enumerate([('weekly_local_linear_trend','Local trend',TEAL),('weekly_persistence','Persistence',GOLD),('weekly_ARIMA_AICc','ARIMA',BLUE),('weekly_mean_last4','4-week mean',PURPLE)]):
    z=weekly[weekly.model==key].sort_values('horizon_weeks')
    ax.bar(inds+(i-1.5)*barw,z.RMSE,barw,label=label,color=c,zorder=3)
ax.set_xticks(inds,['1 week','2 weeks','3 weeks']);ax.set_ylabel('RMSE (weekly cases)');ax.set_title('A  |  Full phase-spanning evaluation  ·  24 origins',fontweight='bold',color=NAVY,fontsize=15);axis(ax);ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=8.7)
ax=axs[1];
for hist,c in [(8,TEAL),(12,RED)]:
    z=mh[(mh.model=='weekly_ARIMA_AICc')&(mh.history_weeks==hist)].sort_values('horizon_weeks')
    ax.plot(z.horizon_weeks,z.RMSE,'-o',lw=3,ms=7,color=c,label=f'ARIMA  ·  {hist}-week history')
ax.set_xticks([1,2,3],['1 week','2 weeks','3 weeks']);ax.set_ylabel('RMSE (weekly cases)');ax.set_title('B  |  Matched-history sensitivity  ·  20 origins',fontweight='bold',color=NAVY,fontsize=15);axis(ax);ax.legend(frameon=False,fontsize=12.5,loc='upper left')
fig.text(.08,.068,'Interpretation: the 8-week history was explored previously; this analysis is retrospective, not an untouched confirmatory test.',color=MUTED,fontsize=12)
save(fig,'Fig06_weekly_benchmark')

# Figure 7: accuracy and underprediction risk (matched 2020-22 and Mpox cohorts).
s8=pd.read_csv(src/'matched_strategy_metrics.csv')
pool=pd.read_csv(src/'pooled_strategy_metrics.csv')
fig,axs=plt.subplots(1,3,figsize=(20.8,6.4))
fig.subplots_adjust(left=.065,right=.985,top=.78,bottom=.27,wspace=.28)
top(fig,'07  |  Model switching: accuracy is not the only criterion',
    'Matched five-day RMSE and severe-underprediction frequency on the same retrospective evaluation records')
# Panel A: Japan COVID-19 5-day, post-warmup.
ax=axs[0]; m=s8[s8.horizon_days==5]
strategies=[('seasonal_naive_7','Seasonal naive','#98ABB5'),('SARIMA_h60','SARIMA 60d',BLUE),
            ('stage7_recent_MAE','Recent-error selection',RED),('stage8_conservative','Conservative selection',TEAL)]
inds=np.arange(3); bw=.19
for i,(st,la,c) in enumerate(strategies):
    ratios=[]
    for yr in [2020,2021,2022]:
        zz=m[m.year==yr];base=zz[zz.strategy=='seasonal_naive_7'].RMSE.iloc[0]
        ratios.append(zz[zz.strategy==st].RMSE.iloc[0]/base)
    ax.bar(inds+(i-1.5)*bw,ratios,bw,color=c,label=la,zorder=3)
ax.set_xticks(inds,['2020','2021','2022']);ax.set_ylabel('RMSE / seasonal-naive RMSE')
ax.axhline(1,color='#788E9B',ls='--',lw=1.2)
ax.set_title('A  |  Japan COVID-19',fontweight='bold',color=NAVY,fontsize=14)
axis(ax);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,fontsize=9.8,frameon=False)
# Panel B: daily Mpox 5-day performance.
ax=axs[1]; subset=pool[pool.horizon_days==5]
strategies2=[('seasonal_naive_7','Seasonal naive','#98ABB5'),('SARIMA_h60','SARIMA 60d',BLUE),
             ('RNN_h60','RNN 60d',GOLD),('stage8_conservative','Conservative',TEAL)]
for i,(st,la,c) in enumerate(strategies2):
    v=float(subset[subset.strategy==st].RMSE.iloc[0])
    ax.bar(i,v,width=.7,color=c,zorder=3)
    ax.text(i,v+1.7,f'{v:.1f}',ha='center',fontsize=10.3,color=INK)
ax.set_ylim(0,80);ax.set_ylabel('Five-day RMSE (reported cases)')
ax.set_xticks(range(4),['Seasonal\nnaive','SARIMA','RNN','Conservative'])
ax.set_title('B  |  Mpox accuracy',fontweight='bold',color=NAVY,fontsize=14);axis(ax)
# Panel C: all-horizon severe underpredictions in 77-origin matched Mpox sample.
ax=axs[2]
for i,(st,la,c) in enumerate(strategies2):
    vals=pool[pool.strategy==st]
    count=int(vals.severe_underprediction_n.sum());N=int(vals.n_origins.sum())
    v=100*count/N
    ax.bar(i,v,width=.7,color=c,zorder=3)
    ax.text(i,v+.45,f'{count}/{N}',ha='center',fontsize=10,color=INK)
ax.set_ylim(0,30);ax.set_ylabel('Severe underprediction (%)')
ax.set_xticks(range(4),['Seasonal\nnaive','SARIMA','RNN','Conservative'])
ax.set_title('C  |  Mpox underprediction risk',fontweight='bold',color=NAVY,fontsize=14);axis(ax)
fig.text(.065,.035,'Severe underprediction: actual ≥ 10 cases and predicted < 50% of actual. Models and selection rules were inspected retrospectively.',
         fontsize=10.6,color=MUTED)
save(fig,'Fig07_adaptive_accuracy')
print(f"\nDONE: 7 PNG figures saved in {out}")
print(f"Observed Monday reporting fraction: {fraction:.3%}")
