"""Naoki Stage 7B: observational-onset / prefix-length forecasting experiment.

The date is an explicitly chosen surveillance start, NOT verified biological
pathogen emergence. A forecast at day 30 sees exactly days 1..30; day 60
sees days 1..60, etc. These are DIFFERENT forecast dates; effects of data
volume and changing epidemic regime are necessarily confounded.

Reuse Stage 2 AICc ARIMA/SARIMA and Stage 3 GPU model implementations
without changing hyperparameters or training labels. No training from any
observation later than each forecast origin. Results use a separate output dir.

Example:
  python codes/09_run_onset.py --episode-start 2020-01-16 \
    --end 2020-06-30 --device cuda --output-dir C:/Naoki_runs/onset_2020
"""
from __future__ import annotations
import argparse
import json
import platform
import traceback
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import DATA_DIR, clean_eval_slice, get_infection_series


def load_stage_script(filename, unique_name):
    spec=spec_from_file_location(unique_name,Path(__file__).with_name(filename))
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stage1=load_stage_script('02_run_baselines.py','naoki7_baselines')
stage2=load_stage_script('03_run_statistical.py','naoki7_stats')
stage3=load_stage_script('04_run_neural.py','naoki7_neural')


def forecast_stats(train, horizons, maxiter, *, search='quick'):
    values=train.to_numpy(float)
    factor=float(max(np.std(values),np.max(np.abs(values))/10,1))
    scaled=values/factor
    grids={'ARIMA':stage2.QUICK_ARIMA,'SARIMA':stage2.QUICK_SARIMA}
    if search=='extended':
        grids={'ARIMA':stage2.EXTENDED_ARIMA,'SARIMA':stage2.EXTENDED_SARIMA}
    output={}
    diagnostics=[]
    for model,options in grids.items():
        best=None
        best_info=None
        for order,seasonal_order in options:
            info,fit=stage2.score_candidate(scaled,order,seasonal_order,model,maxiter,False)
            diagnostics.append({**info,'history_days':len(values),'train_scale':factor})
            if fit is not None and info['acceptable'] and (best_info is None or info['aicc'] < best_info['aicc']):
                best,best_info=fit,info
        if best is None:
            output[model]=None
        else:
            y=best.get_forecast(steps=max(horizons)).predicted_mean
            output[model]=np.asarray(y,float).ravel()*factor
    return output,diagnostics


def key_done(df,model,seed,prefix,horizons):
    if df.empty:
        return False
    mask=(df.model.eq(model)&df.history_days.eq(prefix)&df.seed.eq(seed))
    return (int(mask.sum())==len(horizons) and
            set(df.loc[mask,'horizon_days'])==set(horizons) and
            df.loc[mask,'predicted'].notna().all())


def safe_save(df,path):
    tmp=path.with_suffix(path.suffix+'.partial')
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['mhlw','jhu','jp'],default='mhlw')
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--episode-start',default='2020-01-16')
    p.add_argument('--end',default='2020-06-30')
    p.add_argument('--prefixes',nargs='+',type=int,default=[30,60,90,120])
    p.add_argument('--horizons',nargs='+',type=int,default=[1,3,5,7,14])
    p.add_argument('--models',nargs='+',choices=['RNN','LSTM','StackedLSTM','Seq2Seq'],
                   default=['RNN','LSTM','StackedLSTM','Seq2Seq'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026,7,314])
    p.add_argument('--window',type=int,default=7)
    p.add_argument('--hidden',type=int,default=64)
    p.add_argument('--dropout',type=float,default=0)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--weight-decay',type=float,default=0.001)
    p.add_argument('--maxiter',type=int,default=80)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--max-prefixes',type=int,default=None,help='Smoke tests only')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    a.prefixes=sorted(set(a.prefixes))
    a.horizons=sorted(set(a.horizons))
    a.models=list(dict.fromkeys(a.models))
    a.seeds=list(dict.fromkeys(a.seeds))
    if not a.prefixes or min(a.prefixes)<max(a.window+2,21) or not a.horizons or min(a.horizons)<1:
        p.error('Need prefixes >=21 and >window+1; horizons>=1')
    if a.max_prefixes is not None:
        a.prefixes=a.prefixes[:a.max_prefixes]
    if a.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but torch.cuda.is_available() is False')
    device=torch.device('cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu')
    s=clean_eval_slice(get_infection_series(a.source,a.data_dir),a.episode_start,a.end)
    expected_end=pd.Timestamp(a.episode_start)
    if s.index.min()!=expected_end:
        raise ValueError(f'First available date {s.index.min().date()} does not match chosen start {expected_end.date()}')
    if len(s)<max(a.prefixes)+max(a.horizons):
        raise ValueError('Not enough consecutive observations for all requested prefix/horizon pairs')
    config={'source':a.source,'episode_start':a.episode_start,'end':a.end,
            'prefixes':a.prefixes,'horizons':a.horizons,'models':a.models,'seeds':a.seeds,
            'window':a.window,'hidden':a.hidden,'dropout':a.dropout,'epochs':a.epochs,
            'batch_size':a.batch_size,'lr':a.lr,'weight_decay':a.weight_decay,
            'maxiter':a.maxiter,'device':str(device),'torch_version':str(torch.__version__),
            'cuda_compiled':str(torch.version.cuda),
            'max_prefixes':a.max_prefixes,
            'interpretation':'retrospective observation-prefix dates; not matched origins or proven pathogen-onset dates'}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    cfg_path=a.output_dir/'run_config.json'
    forecast_file=a.output_dir/'forecasts.csv'
    if cfg_path.exists():
        prior=json.loads(cfg_path.read_text(encoding='utf-8'))
        mismatches={k:(prior.get(k),v) for k,v in config.items() if prior.get(k)!=v}
        if mismatches:
            raise ValueError(f'Existing onset output has incompatible configuration: {mismatches}')
        if not a.resume:
            raise FileExistsError('Output directory exists; use --resume with identical configuration or new output')
    else:
        if forecast_file.exists():
            raise FileExistsError('Existing forecasts.csv without configuration; choose fresh output directory')
        cfg_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    df=pd.read_csv(forecast_file) if forecast_file.exists() else pd.DataFrame()
    diags=[]
    fails=[]
    stage3.torch.set_num_threads(min(4,stage3.torch.get_num_threads()))
    for prefix in a.prefixes:
        train=s.iloc[:prefix]
        origin=train.index[-1]
        origin_str=origin.strftime('%Y-%m-%d')
        print(f'Prefix {prefix} days | origin {origin_str}',flush=True)
        base_models=['persistence','seasonal_naive_7','mean_last_7']
        todo_stat=any(not key_done(df,m,-1,prefix,a.horizons) for m in ['ARIMA','SARIMA'])
        stat_predictions={}
        if todo_stat:
            try:
                stat_predictions, ds=forecast_stats(train,a.horizons,a.maxiter)
                diags.extend([{**d,'origin_date':origin_str} for d in ds])
            except Exception as exc:
                fails.append({'history_days':prefix,'model':'stats','error':str(exc),'traceback':traceback.format_exc()[-1000:]})
                print(f'  Stats error: {exc}',flush=True)
        for model in base_models + ['ARIMA','SARIMA'] + a.models:
            seeds=a.seeds if model in a.models else [-1]
            for seed in seeds:
                if key_done(df,model,seed,prefix,a.horizons):
                    continue
                try:
                    if model in base_models:
                        preds={h:stage1.predict(train.to_numpy(float),h,model) for h in a.horizons}
                    elif model in ['ARIMA','SARIMA']:
                        pred=stat_predictions.get(model)
                        if pred is None:
                            raise RuntimeError(f'No converged {model} candidate')
                        preds={h:float(pred[h-1]) for h in a.horizons}
                    else:
                        pred,_=stage3.train_and_forecast(train.to_numpy(float),
                            family=model,seed=seed,device=device,window=a.window,
                            out_steps=max(a.horizons),hidden=a.hidden,epochs=a.epochs,
                            batch_size=a.batch_size,lr=a.lr,weight_decay=a.weight_decay,
                            dropout=a.dropout)
                        preds={h:float(pred[h-1]) for h in a.horizons}
                    records=[]
                    for h,pred in preds.items():
                        date=s.index[prefix-1+h]
                        actual=float(s.iloc[prefix-1+h])
                        records.append({'experiment':'surveillance_start_prefix','source':a.source,
                                        'episode_start':a.episode_start,'phase_day':prefix,
                                        'model':model,'seed':seed,'history_days':prefix,
                                        'horizon_days':h,'train_start':a.episode_start,
                                        'origin_date':origin_str,'target_date':str(date.date()),
                                        'actual':actual,'predicted':pred,'error':pred-actual,
                                        'negative_prediction':pred<0})
                    df=pd.concat([df,pd.DataFrame(records)],ignore_index=True)
                    safe_save(df,forecast_file)
                    print(f'  {model} seed {seed}: saved',flush=True)
                except Exception as exc:
                    fails.append({'history_days':prefix,'model':model,'seed':seed,
                                  'error':f'{type(exc).__name__}: {exc}',
                                  'traceback':traceback.format_exc()[-1000:]})
                    print(f'  FAILED {model} seed {seed}: {exc}',flush=True)
    if diags:
        pd.DataFrame(diags).to_csv(a.output_dir/'candidate_fits_this_execution.csv',index=False)
    pd.DataFrame(fails,columns=['history_days','model','seed','error','traceback']).to_csv(
        a.output_dir/'failures_this_execution.csv',index=False)
    if df.empty:
        raise RuntimeError('No forecasts; inspect failures')
    if df.duplicated(['model','seed','history_days','horizon_days','origin_date']).any():
        raise ValueError('Duplicate predictions')
    expected=(len(a.prefixes)*len(a.horizons)*
              (3+2+len(a.models)*len(a.seeds)))
    config['expected_predictions']=expected
    config['completed_predictions']=len(df)
    config['status']='COMPLETE' if len(df)==expected else 'INCOMPLETE'
    cfg_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    # Each prefix has exactly one forecast origin. Do NOT compute R^2 from
    # different seeds or call seed replicates independent test examples.
    summary=(df.groupby(['phase_day','horizon_days','model']).agg(
        n_seed_predictions=('predicted','size'),
        actual=('actual','first'),mean_prediction=('predicted','mean'),
        prediction_sd_across_seeds=('predicted','std'),
        mean_absolute_error_across_seeds=('error',lambda x:float(np.mean(np.abs(x)))))
        .reset_index())
    summary['ensemble_abs_error']=abs(summary.mean_prediction-summary.actual)
    summary.to_csv(a.output_dir/'onset_summary.csv',index=False)
    print(f"Status: {config['status']} | {len(df)}/{expected} predictions")
    print(summary.loc[summary.horizon_days.eq(5),
        ['phase_day','model','n_seed_predictions','ensemble_abs_error']].to_string(index=False))
    print('Single onset trajectory: do NOT use these four phases as independent replicated outbreaks.')

if __name__=='__main__':
    main()
