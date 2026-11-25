"""Generate audited supplementary CSVs, paired block-bootstrap results and Fig08.

Run from any directory:
    python analysis/make_supplements_and_fig8.py

The inputs are the experiment outputs bundled in analysis/inputs. This script
DOES NOT train models or modify the archived experiment results.
All uncertainty intervals are EXPLORATORY; no multiplicity correction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]
IN=BASE/'analysis'/'inputs'
OUT=BASE/'supplement';OUT.mkdir(exist_ok=True)
FIG=BASE/'figures';FIG.mkdir(exist_ok=True)
B=2500
rng=np.random.default_rng(20261125)

neural={2020:pd.read_csv(IN/'neural_2020.csv'),2021:pd.read_csv(IN/'neural_2021.csv'),2022:pd.read_csv(IN/'neural_2022.csv')}
stat={2020:pd.read_csv(IN/'stat_2020.csv'),2021:pd.read_csv(IN/'stat_2021.csv'),2022:pd.read_csv(IN/'stat_2022.csv')}
met_neural={2020:pd.read_csv(IN/'metrics_neural_2020.csv'),2021:pd.read_csv(IN/'metrics_neural_2021.csv'),2022:pd.read_csv(IN/'metrics_neural_2022.csv')}
matched=pd.read_csv(IN/'covid_matched_stage8_metrics.csv')
mpox=pd.read_csv(IN/'mpox_matched_forecasts.csv')
weekly=pd.read_csv(IN/'weekly_regime_forecasts.csv')

# S1: All model/history/horizon/year RMSE and MAE. Never mix with post-warmup comparisons.
allrows=[]
for year in (2020,2021,2022):
    for origin,df in [('statistical',stat[year]),('neural_seed_pooled',met_neural[year])]:
        for r in df.itertuples(index=False):
            allrows.append(dict(year=year,comparison='full_origin_backtest',family=origin,model=r.model,
                                history_days=int(r.history_days),horizon_days=int(r.horizon_days),
                                n_origin_seed_records=int(r.n_origins),RMSE=float(r.RMSE),MAE=float(r.MAE),R2=float(r.R2)))
s1=pd.DataFrame(allrows).sort_values(['year','horizon_days','family','model','history_days'])
s1.to_csv(OUT/'Table_S1_All_COVID_Model_History_Horizon_Metrics.csv',index=False)

# S2: matched, after-warmup, fixed and selector 2020-22 (5 horizons)
matched.sort_values(['year','horizon_days','strategy']).to_csv(OUT/'Table_S2_COVID_Matched_Strategy_Metrics.csv',index=False)

# Source auditing: ensure neural data contain exactly five seed predictions for each origin.
for year,f in neural.items():
    assert set(f.seed.unique())=={7,42,123,314,2026}
    assert f.groupby(['model','history_days','horizon_days','origin_date']).seed.nunique().eq(5).all()
    assert f.groupby(['model','history_days','horizon_days','origin_date']).actual.nunique().eq(1).all()

# Preserves seed repetition within forecast-origin blocks: per-origin MSE=mean squared loss over seeds.
def neurrisk(year,model,history,h):
    f=neural[year]
    q=f[(f.model==model)&(f.history_days==history)&(f.horizon_days==h)].copy()
    q['sq']=(q.predicted-q.actual)**2
    return q.groupby('origin_date').sq.mean().sort_index()

def block_gain(mse_new,mse_ref,block,B=2500):
    """Paired circular moving-block bootstrap of *origin-level* squared errors.
    Gain in RMSE = 100*(1 - RMSE_new/RMSE_reference).
    No pseudo-independent seed replicates; no parametric p-values.
    """
    a=np.asarray(mse_new,dtype=float)
    b=np.asarray(mse_ref,dtype=float)
    assert len(a)==len(b) and len(a)>2 and np.isfinite(a).all() and np.isfinite(b).all()
    n=len(a)
    est=100*(1-np.sqrt(a.mean()/b.mean()))
    boots=np.empty(B)
    for i in range(B):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        ix=np.concatenate([np.arange(x,x+block)%n for x in starts])[:n]
        boots[i]=100*(1-np.sqrt(a[ix].mean()/b[ix].mean()))
    return est,*np.quantile(boots,[.025,.975])

records=[]
# Explicitly exploratory, pre-discussed neural comparisons, horizon 5.
for yr,mod,ha,hb in [(2020,'RNN',30,120),(2021,'StackedLSTM',30,120),(2022,'RNN',120,30)]:
    a,b=neurrisk(yr,mod,ha,5).align(neurrisk(yr,mod,hb,5),join='inner')
    v=block_gain(a,b,3,B)
    records.append(dict(dataset=f'Japan COVID-19 {yr}',horizon='5 days',comparison=f'{mod} {ha}d vs {mod} {hb}d',n_origins=len(a),block_origins=3,rmse_reduction_percent=v[0],ci95_lo=v[1],ci95_hi=v[2]))
# fixed-history RNN vs LSTM, separate per year, not cross-year meta-analysis.
for yr in (2020,2021,2022):
    a,b=neurrisk(yr,'RNN',120,5).align(neurrisk(yr,'LSTM',120,5),join='inner')
    v=block_gain(a,b,3,B)
    records.append(dict(dataset=f'Japan COVID-19 {yr}',horizon='5 days',comparison='RNN 120d vs LSTM 120d',n_origins=len(a),block_origins=3,rmse_reduction_percent=v[0],ci95_lo=v[1],ci95_hi=v[2]))
# Mpox after-warmup, weekday-balanced, 77 origins / horizon; compare on same dates.
for h in (1,3,5,7,14):
    z=mpox[mpox.horizon_days==h]
    pp=z.pivot(index='origin_date',columns='strategy',values='predicted').sort_index()
    yy=z.groupby('origin_date').actual.first().reindex(pp.index)
    for contender,reference in [('stage8_conservative','seasonal_naive_7'),('stage8_conservative','SARIMA_h60')]:
        a=(pp[contender]-yy).to_numpy()**2
        b=(pp[reference]-yy).to_numpy()**2
        v=block_gain(a,b,7,B)
        records.append(dict(dataset='Global Mpox daily 2022 (matched all-weekday)',horizon=f'{h} days',comparison=f'{contender} vs {reference}',n_origins=len(a),block_origins=7,rmse_reduction_percent=v[0],ci95_lo=v[1],ci95_hi=v[2]))
# Weekly Mpox, overlap by h but entire block sampled at origin unit.
w=weekly[weekly.history_weeks==8]
for h in (1,2,3):
    z=w[w.horizon_weeks==h]
    pp=z.pivot(index='origin_week_end',columns='model',values='predicted').sort_index()
    yy=z.groupby('origin_week_end').actual.first().reindex(pp.index)
    for reference in ['weekly_persistence','weekly_ARIMA_AICc']:
        a=(pp['weekly_local_linear_trend']-yy).to_numpy()**2
        b=(pp[reference]-yy).to_numpy()**2
        v=block_gain(a,b,3,B)
        records.append(dict(dataset='Global Mpox weekly 2022 (phase-spanning)',horizon=f'{h} weeks',comparison=f'local trend vs {reference}',n_origins=len(a),block_origins=3,rmse_reduction_percent=v[0],ci95_lo=v[1],ci95_hi=v[2]))
intervals=pd.DataFrame(records)
intervals.insert(len(intervals.columns),'bootstrap_replicates',B)
intervals.insert(len(intervals.columns),'inference_note','Exploratory circular-block percentile interval; no multiplicity correction')
intervals.to_csv(OUT/'Table_S3_Exploratory_Paired_Block_Bootstrap.csv',index=False)

# S4 weekday-specific Mpox (from original experiment calculations)
wd=pd.read_csv(IN/'mpox_weekday_strategy_metrics.csv')
wd.to_csv(OUT/'Table_S4_Mpox_Weekday_By_Horizon.csv',index=False)

# S5 safety and matched risks of Mpox; raw actual in COUNT units, checked against QC snapshot.
q=pd.read_csv(IN/'qc_daily.csv');r=q.set_index('date').reported_new_cases
assert (mpox.target_date.map(r)==mpox.actual).all(), 'Mpox target mismatch!'
assert mpox.origin_date.nunique()==77
assert mpox.groupby(['origin_date','horizon_days']).strategy.nunique().eq(6).all()
saf=[]
for (h,s),g in mpox.groupby(['horizon_days','strategy']):
    e=g.predicted-g.actual
    severe=((g.actual>=10)&(g.predicted<.5*g.actual))
    saf.append(dict(horizon_days=h,strategy=s,n_origins=len(g),RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(np.abs(e)),
                    bias=np.mean(e),severe_underprediction_n=int(severe.sum()),severe_underprediction_rate=severe.mean()))
pd.DataFrame(saf).sort_values(['horizon_days','strategy']).to_csv(OUT/'Table_S5_Mpox_Accuracy_and_Safety.csv',index=False)

# S6 weekly by phase/ overall, S7 history, S8 onset
pd.read_csv(IN/'weekly_regime_metrics.csv').to_csv(OUT/'Table_S6_Weekly_Regime_Metrics.csv',index=False)
pd.read_csv(IN/'weekly_matched_history_sensitivity.csv').to_csv(OUT/'Table_S7_Weekly_History_Sensitivity.csv',index=False)
pd.read_csv(IN/'onset_summary.csv').to_csv(OUT/'Table_S8_Surveillance_Onset_Prefix.csv',index=False)

# S9 explicit parameter counts, validated from Stage3 torch model dimensions.
params=[('RNN',5198),('LSTM',18062),('StackedLSTM',51342),('Seq2Seq',34369)]
pd.DataFrame([{'model':k,'trainable_parameters':v,'input_window':7,'hidden_width':64,'output_horizon_max':14,'optimization_epochs':200,'random_seeds':'7, 42, 123, 314, 2026'} for k,v in params]).to_csv(OUT/'Table_S9_Neural_Model_Specifications.csv',index=False)

# S10 exact protocol origin dates, per dataset.
protocol=[]
for yr,df in neural.items():
    dates=pd.to_datetime(df.origin_date.unique())
    protocol.append(dict(setting=f'Japan COVID-19 {yr} daily',first_origin=dates.min().date().isoformat(),last_origin=dates.max().date().isoformat(),origin_count=len(dates),histories='30, 60, 90, 120 days',horizons='1, 3, 5, 7, 14 days',warmup='not applicable for fixed-model main benchmark',notes='common origins; retrospective revised record'))
dates=pd.to_datetime(mpox.origin_date.unique())
protocol.append(dict(setting='Global Mpox daily after conservative-selector warmup',first_origin=dates.min().date().isoformat(),last_origin=dates.max().date().isoformat(),origin_count=len(dates),histories='30, 60, 90, 120 days; selector candidates fixed 60-day history',horizons='1, 3, 5, 7, 14 days',warmup='5 matured previous forecasts required in each weekly cohort',notes='77 distinct dates, 11 for each weekday; origins/targets correlated'))
dates=pd.to_datetime(w.origin_week_end.unique())
protocol.append(dict(setting='Global Mpox weekly 8-week history',first_origin=dates.min().date().isoformat(),last_origin=dates.max().date().isoformat(),origin_count=len(dates),histories='8 weeks',horizons='1, 2, 3 weeks',warmup='8 complete weekly history observations before each origin',notes='phase groups assigned retrospectively'))
pd.DataFrame(protocol).to_csv(OUT/'Table_S10_Evaluation_Protocol_Dates.csv',index=False)

# Figure 8: all horizons, all three periods, matched after-warmup candidates.
COL={'seasonal_naive_7':'#586F83','persistence':'#D69B38','SARIMA_h60':'#3C78AE','RNN_h60':'#8D6BC1','stage8_conservative':'#118B83'}
LABEL={'seasonal_naive_7':'Weekly seasonal naive','persistence':'Persistence','SARIMA_h60':'SARIMA (60 days)','RNN_h60':'RNN (60 days)','stage8_conservative':'Conservative selector'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(17.3,5.2),sharey=False)
fig.subplots_adjust(left=.07,right=.985,top=.77,bottom=.235,wspace=.22)
fig.text(.065,.96,'08  |  Five forecasting horizons, three epidemic periods',fontsize=21.5,color='#17324D',fontweight='bold',va='top')
fig.text(.065,.88,'RMSE normalized to the weekly seasonal-naive forecast on identical post-warmup origins; lower is better.',fontsize=12,color='#526879',va='top')
for ax,yr in zip(axs,(2020,2021,2022)):
    z=matched[matched.year==yr].copy()
    baseline=z[z.strategy=='seasonal_naive_7'].set_index('horizon_days').RMSE
    for st in LABEL:
        q=z[z.strategy==st].sort_values('horizon_days')
        ratios=q.RMSE.to_numpy()/baseline.loc[q.horizon_days].to_numpy()
        ax.plot(q.horizon_days,ratios,marker='o',lw=2.25,ms=5.7,color=COL[st],label=LABEL[st],zorder=4)
    ax.axhline(1,color='#71818C',ls='--',lw=1.2,zorder=2)
    ax.set_title(f'{yr}  |  {int(z[z.horizon_days==5].n_origins.iloc[0])} five-day origins',fontweight='bold',color='#17324D',fontsize=15)
    ax.set_xticks([1,3,5,7,14]);ax.set_xlabel('Forecast horizon (days)')
    ax.grid(axis='y',alpha=.19);ax.set_axisbelow(True)
    if yr==2020:ax.set_ylabel('RMSE / seasonal-naive RMSE')
    ax.set_ylim(0,3.40)
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.07),fontsize=11.5)
fig.text(.07,.027,'Descriptive post-warmup comparison: selection settings were informed by previously inspected years; horizons and neighboring errors are not independent.',fontsize=10.1,color='#526879')
fig.savefig(FIG/'Fig08_all_horizons_comparison.png',dpi=340,bbox_inches='tight',facecolor='white');plt.close(fig)

# Figure 9: paired block-bootstrap intervals for a *pre-specified reporting subset*.
forest=intervals[((intervals.dataset=='Global Mpox daily 2022 (matched all-weekday)')&(intervals.horizon=='5 days'))|
                 ((intervals.dataset=='Global Mpox weekly 2022 (phase-spanning)')&(intervals.horizon=='1 weeks'))].copy()
forest['short']=['' for _ in range(len(forest))]
forest['short']=[('Daily: conservative vs naive' if 'seasonal_naive' in x else 'Daily: conservative vs SARIMA') if 'daily' in d else ('Weekly: trend vs persistence' if 'persistence' in x else 'Weekly: trend vs ARIMA') for d,x in zip(forest.dataset,forest.comparison)]
fig,ax=plt.subplots(figsize=(10.8,4.2))
fig.subplots_adjust(left=.34,right=.95,top=.83,bottom=.22)
for i,r in enumerate(forest.itertuples(index=False)):
    c='#138C82' if r.rmse_reduction_percent>0 else '#C6715C'
    ax.plot([r.ci95_lo,r.ci95_hi],[i,i],color=c,lw=2.5)
    ax.plot(r.rmse_reduction_percent,i,'o',color=c,ms=8)
ax.axvline(0,color='#516473',ls='--',lw=1.2)
ax.set_yticks(range(len(forest)),forest.short);ax.invert_yaxis()
ax.set_xlabel('RMSE reduction relative to comparison (%)\nPositive values favor first-listed strategy')
ax.grid(axis='x',alpha=.15)
fig.text(.06,.965,'09  |  Exploratory paired-origin uncertainty',fontsize=20,color='#17324D',fontweight='bold',va='top')
fig.text(.06,.895,'Circular moving-block bootstrap; no claim of confirmatory significance',fontsize=11.5,color='#526879',va='top')
fig.savefig(FIG/'Fig09_paired_uncertainty.png',dpi=340,bbox_inches='tight',facecolor='white');plt.close(fig)

# A machine-readable audit of claims and units.
import json
report={'n_COVID_full_model_history_metric_rows':len(s1),'n_COVID_matched_control_metric_rows':len(matched),
        'n_daily_mpox_matched_records':len(mpox),'n_mpox_unique_origins':mpox.origin_date.nunique(),
        'mpox_predictions_checked_against_original_reported_case_counts':True,
        'n_weekly_evaluation_origins':w.origin_week_end.nunique(),
        'block_bootstrap_replicates':B,'bootstrap_unit':'forecast origin (seeds grouped in per-origin MSE)',
        'bootstrap_warning':'Exploratory intervals from previously inspected datasets; no correction for multiple comparisons; not independent confirmatory validation'}
(OUT/'ANALYSIS_AUDIT.json').write_text(json.dumps(report,indent=2))
print('Generated',len(list(OUT.glob('*.csv'))),'supplementary CSV files and two PNG figures')
print('Selected exploratory 95% intervals:\n',forest[['short','rmse_reduction_percent','ci95_lo','ci95_hi']].to_string(index=False))
