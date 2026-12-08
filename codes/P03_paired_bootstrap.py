"""P03: paired moving-block bootstrap of archived P02 forecasts.
Run from codes or repository root. Requires numpy and pandas.
No refitting, no imputation, no selection of best model by test error.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

KEY = ["origin_date", "target_date", "horizon"]
ARCH = ["RNN_ensemble", "LSTM_ensemble", "StackedLSTM_ensemble", "Seq2Seq_ensemble"]
METRICS = ["RMSE_reduction_pct", "MAE_reduction_pct", "RMSE_difference",
           "MAE_difference", "severe_underprediction_difference_pp"]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def measures(a, p, q):
    """Positive differences or reductions favor the candidate, including severe risk."""
    e, b = p-a, q-a
    rm, rb = np.sqrt(np.mean(e**2, axis=-1)), np.sqrt(np.mean(b**2, axis=-1))
    mm, mb = np.mean(np.abs(e), axis=-1), np.mean(np.abs(b), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.where(rb>0, 100*(1-rm/rb), np.nan)
        mr = np.where(mb>0, 100*(1-mm/mb), np.nan)
        eligible = a>=10
        ne = eligible.sum(axis=-1)
        sr = np.where(ne>0, 100*((eligible & (q<.5*a)).sum(axis=-1) -
                                 (eligible & (p<.5*a)).sum(axis=-1))/ne, np.nan)
    return np.stack([rr, mr, rb-rm, mb-mm, sr], axis=-1)

def bootstrap_indices(n, block, reps, rng):
    """Noncircular overlapping moving blocks; truncate final block to n."""
    starts = rng.integers(0, n-block+1, size=(reps, int(np.ceil(n/block))))
    return (starts[...,None]+np.arange(block)).reshape(reps,-1)[:,:n]

def make_specs(d):
    specs=[]
    def add(scope, a, ah, b, bh, family, other=None):
        specs.append((scope, a, ah, other or scope, b, bh, family))
    for y in [2020,2021,2022]:
        full=f"COVID_{y}_full_grid"; ad=f"COVID_{y}_adaptive_all_origins"
        add(ad,"stage8_conservative",0,"adaptive_27",0,"adaptive_vs_adaptive")
        for L in [30,60,90,120]:
            for a in ARCH[1:]:
                add(full,a,L,"RNN_ensemble",L,"neural_architecture")
            for a in ARCH:
                if ((d.scope==full)&(d.model=="seasonal_naive_7")).any():
                    add(full,a,L,"seasonal_naive_7",0,"neural_vs_naive")
                for b in ["ARIMA","SARIMA"]:
                    if ((d.scope==full)&(d.model==b)&(d.history==L)).any():
                        add(full,a,L,b,L,"neural_vs_statistical")
            for a in ["ARIMA","SARIMA"]:
                if ((d.scope==full)&(d.model==a)&(d.history==L)).any() and ((d.scope==full)&(d.model=="seasonal_naive_7")).any():
                    add(full,a,L,"seasonal_naive_7",0,"statistical_vs_naive")
        for a in ARCH:
            for L in [60,90,120]:
                add(full,a,L,a,30,"training_history")
        for a in ["stage8_conservative","adaptive_27"]:
            add(ad,a,0,"RNN_ensemble",60,"adaptive_vs_fixed_RNN60",full)
            if ((d.scope==ad)&(d.model=="seasonal_naive_7")).any():
                add(ad,a,0,"seasonal_naive_7",0,"adaptive_vs_naive")
    scope="Mpox_daily_matched"
    for a in ["RNN_h60","SARIMA_h60","mean_last_7","persistence","stage8_conservative"]:
        add(scope,a,0,"seasonal_naive_7",0,"daily_vs_seasonal_naive")
    for a in ["RNN_h60","stage8_conservative"]:
        add(scope,a,0,"SARIMA_h60",0,"daily_vs_SARIMA")
    scope="Mpox_weekly_8week"
    for a in ["weekly_ARIMA_AICc","weekly_local_linear_trend","weekly_mean_last4"]:
        add(scope,a,8,"weekly_persistence",8,"weekly_vs_persistence")
    add(scope,"weekly_local_linear_trend",8,"weekly_ARIMA_AICc",8,"weekly_trend_vs_ARIMA")
    return specs

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,default=Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name=="codes" else Path.cwd())
    ap.add_argument("--input",type=Path,help="Override P02 evaluation_forecasts.csv")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--reps",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20261203)
    args=ap.parse_args()
    require(args.reps>=1000,"Use at least 1000 replicates")
    repo=args.repo.resolve()
    path=args.input or repo/"results/plos_revision/P02/evaluation_forecasts.csv"
    out=args.out or repo/"results/plos_revision/P03"
    out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(path)
    require(set(["scope","model","history","actual","predicted",*KEY]).issubset(d.columns),"P02 columns missing")
    for col in ["origin_date","target_date"]:
        d[col]=pd.to_datetime(d[col],errors="raise").dt.normalize()
    for col in ["history","horizon"]:
        v=pd.to_numeric(d[col],errors="raise")
        require(np.isfinite(v).all() and (v==v.astype(int)).all(),f"Bad {col}")
        d[col]=v.astype(int)
    require(np.isfinite(d[["actual","predicted"]].to_numpy(float)).all() and (d.actual>=0).all(),"Invalid forecasts")
    require(not d.duplicated(["scope","model","history",*KEY]).any(),"Duplicate forecasts")
    require(d.groupby(["scope",*KEY]).actual.nunique().eq(1).all(),"Inconsistent target actuals")
    groups={(s,m,int(L)):g for (s,m,L),g in d.groupby(["scope","model","history"])}
    specs=make_specs(d)
    rng=np.random.default_rng(args.seed)
    rows=[]; pairaudit=[]; skipped=[]
    # Shared resampling indices for all comparisons with the same dated origin grid.
    cache={}
    for scope,a,ah,other,b,bh,family in specs:
        ga,gb=groups.get((scope,a,ah)),groups.get((other,b,bh))
        tag=dict(scope=scope,candidate=a,candidate_history=ah,reference_scope=other,reference=b,reference_history=bh,family=family)
        if ga is None or gb is None:
            skipped.append(dict(**tag,reason="missing model"));continue
        for h in sorted(set(ga.horizon)&set(gb.horizon)):
            x=ga[ga.horizon==h][KEY+["actual","predicted"]]
            y=gb[gb.horizon==h][KEY+["actual","predicted"]]
            p=x.merge(y,on=KEY,suffixes=("","_ref"),validate="one_to_one").sort_values("origin_date")
            require(np.allclose(p.actual,p.actual_ref,rtol=0,atol=1e-8),"Actual mismatch")
            # Require the complete target grid for both methods; no silent intersections.
            if len(p)!=len(x) or len(p)!=len(y) or p.origin_date.duplicated().any():
                skipped.append(dict(**tag,horizon=int(h),reason="incomplete or nonunique paired grid"));continue
            n=len(p)
            spacing=1 if scope=="Mpox_daily_matched" else 7
            step=(p.target_date-p.origin_date).dt.days
            require((step==h*(7 if scope=="Mpox_weekly_8week" else 1)).all(),"Horizon/date mismatch")
            require(p.origin_date.diff().dropna().dt.days.eq(spacing).all(),"Unexpected origin spacing")
            blocks=[7,14,21] if spacing==1 else [2,3,4]
            primary=14 if spacing==1 else 3
            if n<max(blocks):
                skipped.append(dict(**tag,horizon=int(h),reason="insufficient origins"));continue
            aa=p.actual.to_numpy(float); pp=p.predicted.to_numpy(float); qq=p.predicted_ref.to_numpy(float)
            pairaudit.append(dict(**tag,horizon=int(h),n=n,spacing_days=spacing,first_origin=str(p.origin_date.min().date()),last_origin=str(p.origin_date.max().date())))
            for variant in ["raw","clipped"]:
                u,v=(pp,qq) if variant=="raw" else (np.maximum(pp,0),np.maximum(qq,0))
                obs=measures(aa,u,v)
                for block in blocks:
                    cachekey=(tuple(p.origin_date.astype(str)),block)
                    if cachekey not in cache:
                        cache[cachekey]=bootstrap_indices(n,block,args.reps,rng)
                    ii=cache[cachekey]
                    draws=measures(aa[ii],u[ii],v[ii])
                    for j,metric in enumerate(METRICS):
                        valid=draws[:,j][np.isfinite(draws[:,j])]
                        enough=len(valid)>=.95*args.reps and np.isfinite(obs[j])
                        lo,hi=np.quantile(valid,[.025,.975]) if enough else (np.nan,np.nan)
                        rows.append(dict(**tag,horizon=int(h),horizon_unit="weeks" if scope=="Mpox_weekly_8week" else "days",n=n,variant=variant,block_origins=block,block_days=block*spacing,primary_block=block==primary,metric=metric,estimate=float(obs[j]),ci_low=float(lo),ci_high=float(hi),valid_reps=len(valid),reps=args.reps,interval_excludes_zero=bool(enough and (lo>0 or hi<0))))
    result=pd.DataFrame(rows)
    require(not result.empty,"No valid comparisons")
    result.to_csv(out/"paired_bootstrap_all.csv",index=False)
    primary=result[(result.variant=="raw") & result.primary_block].copy()
    primary.to_csv(out/"paired_bootstrap_primary.csv",index=False)
    # Concise core comparison summary; other comparisons are exploratory supplementary results.
    focus=primary[(primary.metric.isin(["RMSE_reduction_pct","MAE_reduction_pct","severe_underprediction_difference_pp"])) & (
        primary.family.isin(["weekly_trend_vs_ARIMA","daily_vs_SARIMA","adaptive_vs_adaptive","adaptive_vs_naive"]) |
        ((primary.family=="daily_vs_seasonal_naive") & primary.candidate.isin(["SARIMA_h60","stage8_conservative"])) |
        ((primary.family=="weekly_vs_persistence") & primary.candidate.eq("weekly_local_linear_trend")))]
    focus.to_csv(out/"core_comparisons.csv",index=False)
    pd.DataFrame(pairaudit).to_csv(out/"pairing_audit.csv",index=False)
    pd.DataFrame(skipped,columns=list(dict(scope=0,candidate=0,candidate_history=0,reference_scope=0,reference=0,reference_history=0,family=0,horizon=0,reason=0))).to_csv(out/"skipped_comparisons.csv",index=False)
    sensitivity=result[(result.variant=="raw") & result.metric.isin(["RMSE_reduction_pct","MAE_reduction_pct"])]
    cols=["scope","candidate","candidate_history","reference_scope","reference","reference_history","family","horizon","metric"]
    sens=sensitivity.groupby(cols,as_index=False).agg(estimate=("estimate","first"),min_ci_low=("ci_low","min"),max_ci_high=("ci_high","max"),n_blocks=("block_origins","nunique"))
    sens["all_blocks_same_nonzero_direction"]=(sens.min_ci_low>0)|(sens.max_ci_high<0)
    sens.to_csv(out/"block_sensitivity.csv",index=False)
    missing=[]
    for y in [2020,2021,2022]:
        s=d[d.scope==f"COVID_{y}_full_grid"]
        for model in ["ARIMA","SARIMA","seasonal_naive_7"]:
            if model not in set(s.model): missing.append(f"{y}: {model} forecast-level records unavailable")
    audit=dict(status="COMPLETE_AVAILABLE_PAIRS" if not missing else "PARTIAL_MISSING_INPUTS",
               input=str(path.resolve()),input_sha256=sha(path),input_records=len(d),
               comparison_horizon_pairs=len(pairaudit),bootstrap_rows=len(result),skipped=len(skipped),
               missing=missing,seed=args.seed,reps=args.reps,
               design="Paired noncircular moving-block percentile bootstrap, ordered forecast origins, common complete target grids; no refitting. Positive values favor candidate. Raw primary; clipping sensitivity. Daily Mpox blocks 7/14/21 origins; weekly-spaced blocks 2/3/4 origins. Shared indices for equal date grids.",
               limitations=["Exploratory pointwise 95% intervals; no multiplicity adjustment or prospective validation.",
                            "Small origin counts, epidemic nonstationarity, block choice and overlapping targets limit inferential precision.",
                            "No inference from aggregate-only statistical metrics; no fabricated baseline forecasts.",
                            "Severe-underprediction contrast uses common actual>=10 denominator in each resample; conditional on eligible origins.",
                            "Intervals condition on archived fitted forecasts and do not include refitting or surveillance revision uncertainty."])
    (out/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit["status"], "| pairs:",len(pairaudit),"| bootstrap rows:",len(result))
    for msg in missing: print("MISSING:",msg)
    print("Outputs:",out.resolve())

if __name__=="__main__":
    main()
