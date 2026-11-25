"""Stage 8 conservative *prequential* selector, operating on existing forecasts.

NO training/retraining. All tuning parameters are deliberately fixed defaults,
which were chosen after exploratory exposure to 2020-22: these years are NOT
untouched prospective validation datasets. Compare on matched forecast dates.

At origin t only forecast losses with TARGET date strictly before t are used.
The fallback is seven-day seasonal naive. A model changes only if historical
risk improvement and tail-safety evidence satisfy the fixed gate.
"""
from __future__ import annotations
import argparse
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from stage8_common import POOL, ANCHOR, KEY, sha256, load_pool, metrics

DEFAULTS=dict(lookback=8,min_history=5,improvement=0.15,tail_tolerance=1.10,
              switch_gain=0.10,cooldown=2,tail_weight=0.25,
              underweight=1.5,jump_ratio=3.0,interval_alpha=0.10)


def selection_score(errors: np.ndarray, underweight: float, tail_weight: float)->tuple[float,float,float]:
    e=np.asarray(errors,float)
    w=np.where(e<0,underweight,1.0)
    risk=float(np.sqrt(np.mean(w*e**2)))
    p90=float(np.quantile(abs(e),0.9))
    return risk+tail_weight*p90,risk,p90


def band_quantile(errors, alpha):
    e=np.sort(np.abs(np.asarray(errors,float)))
    index=max(0,min(len(e)-1,int(np.ceil((len(e)+1)*(1-alpha)))-1))
    return float(e[index])


def evaluate(frame:pd.DataFrame, year:int, *, lookback=8,min_history=5,
             improvement=.15,tail_tolerance=1.10,switch_gain=.10,cooldown=2,
             tail_weight=.25,underweight=1.5,jump_ratio=3.0,interval_alpha=.10):
    if not 1<=min_history<=lookback: raise ValueError('min_history must lie in [1, lookback]')
    if not all(0<=x<1 for x in [improvement,switch_gain,interval_alpha]):
        raise ValueError('Invalid improvement, switching, or alpha setting')
    if tail_tolerance<1 or tail_weight<0 or underweight<1 or jump_ratio<1 or cooldown<0:
        raise ValueError('Invalid safety settings')
    frame=frame.copy()
    if not (frame.origin_date.dt.year==year).all(): raise ValueError('Year mismatch')
    if not set(frame.candidate)==set(POOL): raise ValueError('Wrong candidate pool')
    if frame.duplicated(['candidate']+KEY).any(): raise ValueError('Duplicate candidate forecasts')
    n=frame.groupby(KEY).candidate.nunique()
    if not n.eq(len(POOL)).all(): raise ValueError('Candidate gaps in forecast panel')
    rows=[]; traces=[]
    for h,f in frame.groupby('horizon_days'):
        incumbent=ANCHOR
        last_change_at=-10**6
        past_selected=[]
        past_models={name:[] for name in POOL}
        for i,(origin,fs) in enumerate(f.groupby('origin_date',sort=True)):
            curr={row.candidate:row for row in fs.itertuples(index=False)}
            if set(curr)!=set(POOL): raise ValueError('Missing candidate at forecast origin')
            matured=sorted([r for r in past_models[ANCHOR] if r['target_date']<origin],key=lambda r:r['origin_date'])
            chosen_origins=[r['origin_date'] for r in matured[-lookback:]]
            n_hist=len(chosen_origins)
            scores={}; risks={}; tails={}; diagnostics={}
            persistence=float(curr['persistence'].predicted)
            for name in POOL:
                observations=[r for r in past_models[name] if r['origin_date'] in chosen_origins]
                observations=sorted(observations,key=lambda r:r['origin_date'])
                if len(observations)!=n_hist: raise ValueError('Misaligned matured history')
                if any(r['target_date']>=origin for r in observations):
                    raise AssertionError('Future target entered model selection')
                if n_hist>=min_history:
                    score,risk,tail=selection_score([r['error'] for r in observations],underweight,tail_weight)
                else: score=risk=tail=float('nan')
                scores[name],risks[name],tails[name]=score,risk,tail
                pred=float(curr[name].predicted)
                jump_ok=(name in ('persistence','seasonal_naive_7','mean_last_7') or
                         persistence<25 or (pred+1)/(persistence+1)<=jump_ratio and
                         (pred+1)/(persistence+1)>=1/jump_ratio)
                diagnostics[name]=dict(jump_ok=bool(jump_ok),latest_target_date=(observations[-1]['target_date'] if observations else pd.NaT))
            if n_hist<min_history:
                selected=ANCHOR
                reason='cold_start'
            else:
                anchor_score=scores[ANCHOR]
                anchor_tail=tails[ANCHOR]
                qualified=[]
                for name in POOL:
                    if name==ANCHOR: continue
                    qualifies=(np.isfinite(scores[name]) and
                               scores[name]<=(1-improvement)*anchor_score and
                               tails[name]<=tail_tolerance*anchor_tail and
                               diagnostics[name]['jump_ok'])
                    if qualifies: qualified.append(name)
                desired=min(qualified,key=lambda s:(scores[s],s)) if qualified else ANCHOR
                if desired==incumbent:
                    selected=incumbent
                    reason='retained_incumbent' if selected!=ANCHOR else 'anchor_no_evidence'
                elif desired==ANCHOR:
                    selected=ANCHOR
                    reason='safety_fallback' if incumbent!=ANCHOR else 'anchor_no_evidence'
                else:
                    # Switching between non-anchor models requires an additional
                    # margin versus incumbent, not merely versus the anchor.
                    improves_incumbent=(incumbent==ANCHOR or
                                        scores[desired]<=(1-switch_gain)*scores[incumbent])
                    if not improves_incumbent:
                        selected=incumbent if incumbent in qualified else ANCHOR
                        reason='blocked_switch_insufficient_margin'
                    elif i-last_change_at<cooldown:
                        selected=incumbent if incumbent in qualified else ANCHOR
                        reason='blocked_switch_cooldown'
                    else:
                        selected=desired
                        reason='switched'
                if selected!=incumbent:
                    incumbent=selected
                    last_change_at=i
            chosen=curr[selected]
            matured_errors=[r['error'] for r in past_selected if r['target_date']<origin][-lookback:]
            width=(band_quantile(matured_errors,interval_alpha)
                   if len(matured_errors)>=min_history else float('nan'))
            low=max(0,float(chosen.predicted)-width) if np.isfinite(width) else np.nan
            high=float(chosen.predicted)+width if np.isfinite(width) else np.nan
            selection_row=dict(year=year,origin_date=origin,target_date=chosen.target_date,
                horizon_days=int(h),selected=selected,strategy='stage8_conservative',
                status=reason,eligible_history=bool(n_hist>=min_history),
                n_prior_origins=n_hist,latest_used_target_date=(matured[-1]['target_date'] if matured else pd.NaT),
                predicted=float(chosen.predicted),predicted_raw=float(chosen.predicted_raw),
                actual=float(chosen.actual),error=float(chosen.error),
                anchor_score=scores[ANCHOR],selected_score=scores[selected],
                interval_low=low,interval_high=high,interval_halfwidth=width,
                negative_raw=bool(chosen.predicted_raw<0))
            rows.append(selection_row)
            past_selected.append(dict(target_date=chosen.target_date,error=float(chosen.error)))
            for name in POOL:
                r=curr[name]
                is_qualified=(n_hist>=min_history and name!=ANCHOR and
                    scores[name]<=(1-improvement)*scores[ANCHOR] and
                    tails[name]<=tail_tolerance*tails[ANCHOR] and diagnostics[name]['jump_ok'])
                traces.append(dict(year=year,origin_date=origin,horizon_days=int(h),candidate=name,
                    prior_n=n_hist,latest_used_target_date=diagnostics[name]['latest_target_date'],
                    weighted_risk=risks[name],tail_p90=tails[name],score=scores[name],
                    jump_ok=diagnostics[name]['jump_ok'],qualified=bool(is_qualified),selected=(name==selected)))
                past_models[name].append(dict(origin_date=origin,target_date=r.target_date,error=float(r.error)))
    selections=pd.DataFrame(rows).sort_values(['horizon_days','origin_date']).reset_index(drop=True)
    trace=pd.DataFrame(traces)
    for t in (trace,selections):
        valid=t.latest_used_target_date.notna()
        if not (t.loc[valid,'latest_used_target_date']<t.loc[valid,'origin_date']).all():
            raise AssertionError('Leakage: target date must be strictly earlier than forecast origin')
    if selections.duplicated(['origin_date','horizon_days']).any(): raise AssertionError('Duplicate selected forecasts')
    controls=frame.copy()
    controls=controls.rename(columns={'candidate':'strategy'})
    controls['year']=year
    controls=controls.merge(selections[KEY+['eligible_history']],on=KEY,validate='many_to_one')
    combined=pd.concat([selections,controls],ignore_index=True)
    combined['evaluation_subset']='all_origins'
    after=combined[combined.eligible_history].copy()
    after['evaluation_subset']='after_warmup'
    m=metrics(pd.concat([combined,after],ignore_index=True))
    audit=dict(year=year,candidate_pool=list(POOL),n_origins=int(selections.origin_date.nunique()),
        n_horizons=int(selections.horizon_days.nunique()),n_predictions=int(len(selections)),
        n_after_warmup=int(selections.eligible_history.sum()),
        n_switches=int((selections.status=='switched').sum()),
        n_raw_negative_predictions=int((frame.predicted_raw<0).sum()),
        n_selected_negative_raw=int(selections.negative_raw.sum()),
        status_counts={k:int(v) for k,v in selections.status.value_counts().items()},
        selected_candidates={k:int(v) for k,v in selections.selected.value_counts().items()},
        leakage_check='PASSED: all target_date strictly less than origin_date',
        interval_warning='Retrospective error bands, NOT guaranteed prediction coverage')
    return selections,trace,m,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--year',type=int,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--statistical',type=Path,required=True)
    p.add_argument('--neural',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--expected-seeds',type=int,default=5)
    a=p.parse_args()
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        raise FileExistsError('Stage 8 output directory must be new/empty to avoid stale mixed results')
    frame=load_pool(a.baseline,a.statistical,a.neural,n_seeds=a.expected_seeds,year=a.year)
    selections,trace,m,audit=evaluate(frame,year=a.year,**DEFAULTS)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    selections.to_csv(a.output_dir/'decisions.csv',index=False)
    trace.to_csv(a.output_dir/'candidate_trace.csv',index=False)
    m.to_csv(a.output_dir/'strategy_metrics.csv',index=False)
    controls=frame.rename(columns={'candidate':'strategy'}).copy()
    controls['year']=a.year
    controls[['year','origin_date','target_date','horizon_days','strategy','actual','predicted']].to_csv(
        a.output_dir/'fixed_forecasts.csv',index=False)
    manifest=dict(stage='Stage8',algorithm='Conservative shortlist with safety gate',
        params=DEFAULTS,expected_seeds=a.expected_seeds,pool=list(POOL),anchor=ANCHOR,
        input_sha256={k:sha256(v) for k,v in [('baseline',a.baseline),('statistical',a.statistical),('neural',a.neural)]},
        python_version=sys.version,pandas_version=pd.__version__,numpy_version=np.__version__,
        validation_status='retrospective exploratory: years 2020-2022 previously inspected')
    (a.output_dir/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
    print('\nFive-day after-warmup results:')
    print(m[(m.horizon_days==5)&(m.evaluation_subset=='after_warmup')][['strategy','n_origins','RMSE','MAE','underprediction_rate']].to_string(index=False))
    print(f'Results: {a.output_dir.resolve()}')
if __name__=='__main__': main()
