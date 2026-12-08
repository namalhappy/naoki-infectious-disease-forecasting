"""P04: fixed exponential-smoothing benchmarks on original P02 origin grids.
Requires numpy, pandas, statsmodels. No test-set tuning or neural retraining.
Run from codes or repository root. COVID is skipped if original MHLW is absent.
"""
from pathlib import Path
import argparse, hashlib, json, warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def series(path,date,value):
    d=pd.read_csv(path)
    idx=pd.to_datetime(d[date],errors="raise").dt.normalize()
    s=pd.Series(pd.to_numeric(d[value],errors="raise").to_numpy(float),index=idx).sort_index()
    require(not s.index.has_duplicates and not s.index.isna().any(),f"Invalid dates: {path}")
    return s

def window(s,t,n,step):
    x=s.reindex(pd.date_range(end=t,periods=n,freq=f"{step}D")).to_numpy(float)
    require(np.isfinite(x).all() and (x>=0).all(),f"Invalid training data at {t}, history={n}")
    return x

def metrics(a,p):
    e=p-a; eligible=a>=10
    return dict(RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(abs(e))),bias=float(e.mean()),
                severe_eligible_n=int(eligible.sum()),severe_underprediction_rate=float(np.mean(p[eligible]<.5*a[eligible])) if eligible.any() else np.nan)

MODELS={
    "SES":dict(trend=None,damped_trend=False,seasonal=None),
    "Holt":dict(trend="add",damped_trend=False,seasonal=None),
    "Holt_damped":dict(trend="add",damped_trend=True,seasonal=None),
    "ETS_add_weekday":dict(trend="add",damped_trend=False,seasonal="add",seasonal_periods=7),
    "ETS_damped_weekday":dict(trend="add",damped_trend=True,seasonal="add",seasonal_periods=7)
}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,default=Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name=="codes" else Path.cwd())
    ap.add_argument("--mhlw",type=Path)
    ap.add_argument("--input",type=Path)
    ap.add_argument("--mpox",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args(); repo=args.repo.resolve()
    path=args.input or repo/"results/plos_revision/P02/evaluation_forecasts.csv"
    out=args.out or repo/"results/plos_revision/P04";out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(path)
    for c in ["origin_date","target_date"]: d[c]=pd.to_datetime(d[c],errors="raise").dt.normalize()
    require(not d.duplicated(["scope","model","history","origin_date","target_date","horizon"]).any(),"Duplicate P02 records")
    require(d.groupby(["scope","origin_date","target_date","horizon"]).actual.nunique().eq(1).all(),"Inconsistent P02 actuals")
    mp=args.mpox or repo/"data/processed/mpox_world_2022_daily_reported_cases.csv"
    m=series(mp,"date","reported_new_cases")
    w=m.resample("W-SUN").agg(["sum","count"]); w=w.loc[w["count"]==7,"sum"]
    cp=args.mhlw or repo/"data/COVID-19/newly_confirmed_cases_daily.csv"
    c=series(cp,"Date","ALL") if cp.is_file() else None
    audit={"inputs":{str(path):sha(path),str(mp):sha(mp)},"missing":[],"fits":{}}
    if c is not None: audit["inputs"][str(cp)]=sha(cp)
    else: audit["missing"].append(f"Original MHLW absent: {cp}; COVID benchmarks skipped")
    tasks=[(f"COVID_{y}_full_grid",c,[30,60,90,120],1,"seasonal_naive_7") for y in [2020,2021,2022]]
    tasks += [("Mpox_daily_matched",m,[60],1,"seasonal_naive_7"),("Mpox_weekly_8week",w,[8],7,"weekly_persistence")]
    forecasts=[];fitlog=[];comparisons=[]
    key=["origin_date","target_date","horizon"]
    for scope,s,hist,step,baseline in tasks:
        if s is None: continue
        grid=d[d.scope==scope][key+["actual"]].drop_duplicates().sort_values(key)
        require(len(grid)>0 and not grid.duplicated(key).any(),f"Bad target grid: {scope}")
        require(((grid.target_date-grid.origin_date).dt.days==step*grid.horizon).all(),f"Date mismatch: {scope}")
        aa=s.reindex(grid.target_date).to_numpy(float)
        require(np.isfinite(aa).all() and np.allclose(aa,grid.actual,rtol=0,atol=1e-8),f"Original dataset target mismatch: {scope}")
        models=MODELS if step==1 else {k:v for k,v in MODELS.items() if v["seasonal"] is None}
        for L in hist:
            for t,g in grid.groupby("origin_date"):
                x=window(s,t,L,step); scale=float(np.mean(np.abs(x[(7 if step==1 else 1):]-x[:-(7 if step==1 else 1)])))
                # Scale common across model histories, matching P02 rather than configuration-specific scaling.
                common=120 if scope.startswith("COVID") else (60 if step==1 else 8)
                xs=window(s,t,common,step); lag=7 if step==1 else 1
                scale=float(np.mean(abs(xs[lag:]-xs[:-lag])))
                # Numerical scaling depends only on training data, not target observations.
                norm=max(1.,float(np.max(abs(x))))
                for name,kw in models.items():
                    log=dict(scope=scope,model=name,history=L,origin_date=t,status="ok",warning="")
                    try:
                        with warnings.catch_warnings(record=True) as ws:
                            warnings.simplefilter("always")
                            fit=ExponentialSmoothing(x/norm,initialization_method="estimated",**kw).fit(optimized=True,use_brute=True)
                            pred=np.asarray(fit.forecast(int(g.horizon.max())),float)*norm
                        log["warning"]=" | ".join(str(v.message) for v in ws)
                        ret=getattr(fit,"mle_retvals",None)
                        success=True if ret is None else bool(ret.get("success",True))
                        if not success or any(issubclass(v.category,ConvergenceWarning) for v in ws):
                            log["status"]="nonconverged"
                        if not np.isfinite(pred).all(): log["status"]="nonfinite"
                        if log["status"]=="ok":
                            for r in g.itertuples(index=False):
                                forecasts.append(dict(scope=scope,model=name,history=L,origin_date=t,target_date=r.target_date,horizon=int(r.horizon),actual=float(r.actual),predicted=float(pred[int(r.horizon)-1]),scale=scale))
                    except Exception as e:
                        log["status"]="failed";log["warning"]=str(e)
                    fitlog.append(log)
        audit["fits"][scope]={"origins":int(grid.origin_date.nunique()),"histories":hist,"models":list(models)}
    f=pd.DataFrame(forecasts,columns=["scope","model","history",*key,"actual","predicted","scale"])
    require(len(f)>0,"No successful fits")
    f.to_csv(out/"ets_forecasts.csv",index=False,date_format="%Y-%m-%d")
    logs=pd.DataFrame(fitlog);logs.to_csv(out/"fit_audit.csv",index=False,date_format="%Y-%m-%d")
    # Keep failed fits visible. Only complete configurations get full-grid metrics.
    for scope,s,hist,step,baseline in tasks:
        if s is None: continue
        grid=d[d.scope==scope][key+["actual"]].drop_duplicates()
        base=d[(d.scope==scope)&(d.model==baseline)][key+["actual","predicted"]].drop_duplicates()
        if len(base)==0:
            vals=[]
            for r in grid.itertuples(index=False):
                x=window(s,r.origin_date,7 if step==1 else 1,step)
                vals.append(x[((int(r.horizon)-1)%7)-7] if step==1 else x[-1])
            base=grid.assign(predicted=vals)
        require(not base.duplicated(key).any(),"Duplicate baseline")
        models=MODELS if step==1 else {k:v for k,v in MODELS.items() if v["seasonal"] is None}
        for L in hist:
            for model in models:
                for h,targets in grid.groupby("horizon"):
                    g=f[(f.scope==scope)&(f.model==model)&(f.history==L)&(f.horizon==h)]
                    matched=g.merge(base,on=key,suffixes=("","_base"),validate="one_to_one")
                    complete=len(g)==len(targets)==len(matched)
                    if len(matched): require(np.allclose(matched.actual,matched.actual_base,rtol=0,atol=1e-8),"Baseline target mismatch")
                    for variant in ["raw","clipped"]:
                        row=dict(scope=scope,model=model,history=L,horizon=int(h),variant=variant,n=len(g),expected_n=len(targets),complete=bool(complete),baseline=baseline)
                        if complete:
                            a=matched.actual.to_numpy(float);p=matched.predicted.to_numpy(float);q=matched.predicted_base.to_numpy(float)
                            if variant=="clipped":p=np.maximum(p,0);q=np.maximum(q,0)
                            mm=metrics(a,p); bm=metrics(a,q);sc=matched.scale.to_numpy(float)
                            row.update(mm,MASE=float(np.mean(abs(p-a)/sc)) if (np.isfinite(sc)&(sc>0)).all() else np.nan,RMSE_skill=1-mm["RMSE"]/bm["RMSE"] if bm["RMSE"]>0 else np.nan,MAE_skill=1-mm["MAE"]/bm["MAE"] if bm["MAE"]>0 else np.nan,negative_prediction_n=int((p<0).sum()))
                        comparisons.append(row)
    met=pd.DataFrame(comparisons);met.to_csv(out/"ets_metrics.csv",index=False)
    met[(met.variant=="raw") & ((met.scope.str.startswith("Mpox"))|(met.horizon==5))].to_csv(out/"primary_summary.csv",index=False)
    audit.update(status="PARTIAL_MISSING_INPUTS" if audit["missing"] else ("FIT_FAILURES" if (logs.status!="ok").any() else "COMPLETE"),fit_status=logs.status.value_counts().to_dict(),forecast_records=len(f),metric_rows=len(met),incomplete_metric_rows=int((~met.complete).sum()),design="Fixed additive Holt-Winters specifications; optimized only inside each historical window. Raw primary; clipping sensitivity; failed/nonconverged fits excluded and incomplete full-grid metrics withheld. Weekly models nonseasonal; no annual season estimated from 8 weeks.",limitations=["No current-vintage replacement for original MHLW.","Retrospective benchmark, not untouched test.","Matching archived target values does not prove exact raw-file identity."])
    (out/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit["status"],audit["fit_status"],"Outputs:",out.resolve())

if __name__=="__main__":main()
