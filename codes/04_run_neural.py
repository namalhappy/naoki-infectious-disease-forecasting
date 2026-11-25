"""Stage 3 | Leakage-safe GPU/CPU outbreak forecasting with PyTorch.

Compare RNN, LSTM, 2-layer LSTM, and autoregressive LSTM Seq2Seq.
Forecasts all horizons 1..H (direct heads or autoregressive decoder) and
scores *only* future observations at the same fixed origins as Stages 1-2.

Training data: fixed-length W windows ending before the forecast origin;
labels are masked whenever target would be later than this origin. All
normalization is fit to the training-history slice, independently by origin.

Hyperparameters and epochs are fixed *before* evaluating test origins. No
validation/test-based early stopping or tuning takes place. Multiple seeds
measure initialization stability, not independent test examples.

From the Naoki root:
 python codes\\04_run_neural.py --max-origins 2 --seeds 42 --epochs 5 --device cpu --output-dir results\\neural_smoke
 python codes\\04_run_neural.py --seeds 42 --device auto --output-dir results\\neural_pilot
 python codes\\04_run_neural.py --seeds 42 123 2026 7 314 --device auto --output-dir results\\neural_full
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
import platform
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import DATA_DIR, RESULTS_DIR, clean_eval_slice, get_infection_series
from importlib.util import spec_from_file_location, module_from_spec

_earlier_script = Path(__file__).with_name('02_run_baselines.py')
_spec = spec_from_file_location('naoki_stage1_baselines', _earlier_script)
_baselines = module_from_spec(_spec)
_spec.loader.exec_module(_baselines)
summarise = _baselines.summarise


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Fail instead of silently switching to nondeterministic kernels.
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False


class SimpleRecurrent(nn.Module):
    def __init__(self, family: str, hidden: int, out_steps: int, dropout: float):
        super().__init__()
        if family == 'RNN':
            self.core = nn.RNN(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        elif family == 'LSTM':
            self.core = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        elif family == 'StackedLSTM':
            self.core = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=2,
                                batch_first=True, dropout=dropout)
        else:
            raise ValueError(f'Unrecognized model: {family}')
        self.head = nn.Linear(hidden, out_steps)

    def forward(self, x):
        states, _ = self.core(x)
        return self.head(states[:, -1, :])


class Seq2Seq(nn.Module):
    """LSTM encoder-decoder, recursive future predictions, no teacher forcing."""
    def __init__(self, hidden: int, out_steps: int):
        super().__init__()
        self.encoder = nn.LSTM(1, hidden, batch_first=True)
        self.decoder = nn.LSTMCell(1, hidden)
        self.head = nn.Linear(hidden, 1)
        self.out_steps = out_steps

    def forward(self, x):
        _, (h, c) = self.encoder(x)
        h, c = h.squeeze(0), c.squeeze(0)
        decoder_input = x[:, -1, :]
        outputs = []
        for _ in range(self.out_steps):
            h, c = self.decoder(decoder_input, (h, c))
            decoder_input = self.head(h)
            outputs.append(decoder_input)
        return torch.cat(outputs, dim=1)


def construct_model(family: str, hidden: int, out_steps: int, dropout: float):
    return (Seq2Seq(hidden, out_steps) if family == 'Seq2Seq'
            else SimpleRecurrent(family, hidden, out_steps, dropout))


def make_training_windows(train_values: np.ndarray, window: int, out_steps: int):
    """Only observed labels at/before the forecast origin contribute.

    A last-available input window without any observed future label is not
    included. More recent windows may have fewer than out_steps valid labels,
    so no part of training uses a date after the forecast origin.
    """
    a = np.asarray(train_values, dtype=np.float32).ravel()
    x_items, y_items, masks = [], [], []
    for input_end in range(window - 1, len(a) - 1):
        x = a[input_end - window + 1:input_end + 1]
        y = np.zeros(out_steps, dtype=np.float32)
        m = np.zeros(out_steps, dtype=np.float32)
        available = min(out_steps, len(a) - input_end - 1)
        y[:available] = a[input_end + 1:input_end + 1 + available]
        m[:available] = 1.0
        x_items.append(x[:, None])
        y_items.append(y)
        masks.append(m)
    if not x_items:
        raise ValueError(f'History length {len(a)} leaves no windows for input W={window}')
    return (torch.from_numpy(np.stack(x_items)),
            torch.from_numpy(np.stack(y_items)),
            torch.from_numpy(np.stack(masks)))


def masked_loss(pred, y, mask):
    # Equal loss contribution per horizon, including the longer horizons
    # for which fewer within-history labels are available.
    cnt = mask.sum(dim=0).clamp_min(1)
    by_h = ((pred - y).square() * mask).sum(dim=0) / cnt
    return by_h.mean()


def train_and_forecast(train_values: np.ndarray, *, family: str, seed: int,
                       device: torch.device, window: int, out_steps: int,
                       hidden: int, epochs: int, batch_size: int,
                       lr: float, weight_decay: float, dropout: float):
    seed_everything(seed)
    raw = np.asarray(train_values, dtype=np.float64)
    # Origin-local, train-only standardization. No forecast-side statistics.
    center = float(np.mean(raw))
    scale = float(max(np.std(raw), 1.0))
    z = ((raw - center) / scale).astype(np.float32)
    xs, ys, ms = make_training_windows(z, window, out_steps)
    dataset = TensorDataset(xs, ys, ms)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True,
                        num_workers=0, generator=g)
    model = construct_model(family, hidden, out_steps, dropout).to(device)
    params = sum(x.numel() for x in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    tic = time.perf_counter()
    model.train()
    loss_value = float('nan')
    for _ in range(epochs):
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite neural loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_value = float(loss.detach().cpu())
    model.eval()
    with torch.no_grad():
        x_last = torch.from_numpy(z[-window:].reshape(1, window, 1)).to(device)
        normalized_forecast = model(x_last).reshape(-1).cpu().numpy().astype(np.float64)
    predictions = normalized_forecast * scale + center
    if not np.isfinite(predictions).all():
        raise FloatingPointError('Nonfinite predicted cases')
    info = {'last_minibatch_train_loss':loss_value, 'n_windows':len(dataset),
            'n_parameters':params,'train_center':center, 'train_scale':scale,
            'runtime_seconds':round(time.perf_counter() - tic, 3)}
    return predictions, info


def safe_save(df: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + '.partial')
    df.to_csv(temp, index=False)
    temp.replace(path)


def records_for_key(forecasts: pd.DataFrame, *, origin_date, family, history, seed,
                    horizons) -> bool:
    if forecasts.empty:
        return False
    match = forecasts.loc[(forecasts.model == family) &
                          (forecasts.history_days == history) &
                          (forecasts.seed == seed) &
                          (forecasts.origin_date == origin_date)]
    return (len(match) == len(horizons) and
            set(match.horizon_days) == set(horizons) and
            match.predicted.notna().all())


def verify_baseline_alignment(forecasts: pd.DataFrame, baseline_path: Path) -> None:
    if not baseline_path.exists():
        print(f'[WARN] Baseline file not found: {baseline_path}')
        return
    baseline = pd.read_csv(baseline_path)
    keys = ['history_days','horizon_days','origin_date','target_date']
    b = baseline[baseline.model.eq('persistence')][keys+['actual']]
    if b.duplicated(keys).any():
        raise ValueError('Duplicates in baseline persistence origins')
    cur = forecasts.merge(b, on=keys, how='left', suffixes=('','_baseline'),validate='many_to_one')
    if cur.actual_baseline.isna().any() or not np.allclose(cur.actual, cur.actual_baseline):
        raise ValueError('Neural vs baseline origin and target mismatch')
    print('All neural forecast targets match Stage 1 baseline targets.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['mhlw','jhu','jp'],default='mhlw')
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    p.add_argument('--start',default='2022-03-01')
    p.add_argument('--end',default='2022-10-23')
    p.add_argument('--histories',nargs='+',type=int,default=[30,60,90,120])
    p.add_argument('--horizons',nargs='+',type=int,default=[1,3,5,7,14])
    p.add_argument('--models',nargs='+',choices=['RNN','LSTM','StackedLSTM','Seq2Seq'],
                   default=['RNN','LSTM','StackedLSTM','Seq2Seq'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--step',type=int,default=7)
    p.add_argument('--window',type=int,default=7)
    p.add_argument('--hidden',type=int,default=64)
    p.add_argument('--dropout',type=float,default=0.0)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--weight-decay',type=float,default=0.001)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--max-origins',type=int,default=None,help='Smoke test only')
    p.add_argument('--resume',action='store_true',help='Resume runs with identical configuration')
    p.add_argument('--output-dir',type=Path,default=RESULTS_DIR/'neural_pilot')
    p.add_argument('--baseline-forecasts',type=Path,default=RESULTS_DIR/'baselines'/'forecasts.csv')
    args = p.parse_args()
    args.models=list(dict.fromkeys(args.models))
    args.histories=sorted(set(args.histories))
    args.horizons=sorted(set(args.horizons))
    args.seeds=list(dict.fromkeys(args.seeds))
    if args.window < 2 or args.epochs < 1 or args.step < 1 or min(args.histories) <= args.window:
        p.error('Need --window>=2, --epochs>=1, --step>=1 and all histories > window')
    if min(args.horizons)<1 or args.hidden<1 or not(0<=args.dropout<1):
        p.error('Horizons, hidden size and dropout must be valid')
    if args.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable. Verify PyTorch CUDA wheel and NVIDIA driver.')
    device = torch.device('cuda' if (args.device=='auto' and torch.cuda.is_available())
                          or args.device=='cuda' else 'cpu')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    print(f'Python {platform.python_version()} | PyTorch {torch.__version__} | device {device}')
    if device.type=='cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)} | compiled CUDA: {torch.version.cuda}')
    else:
        print('[WARN] Running on CPU. Install a CUDA-enabled PyTorch wheel for GPU training.')
    series = clean_eval_slice(get_infection_series(args.source,args.data_dir),args.start,args.end)
    if len(series) < max(args.histories) + max(args.horizons) + 1:
        p.error('Not enough observations for requested histories and horizons')
    origins=list(range(max(args.histories)-1,len(series)-max(args.horizons),args.step))
    if args.max_origins is not None:
        if args.max_origins < 1: p.error('--max-origins must be >=1')
        origins=origins[:args.max_origins]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {'source':args.source,'start':args.start,'end':args.end,
              'histories':args.histories,'horizons':args.horizons,'models':args.models,
              'seeds':args.seeds,'step':args.step,'window':args.window,'hidden':args.hidden,
              'dropout':args.dropout,'epochs':args.epochs,'batch_size':args.batch_size,
              'lr':args.lr,'weight_decay':args.weight_decay, 'max_origins':args.max_origins,
              'device_requested':args.device,'device_actual':str(device),
              'training_mode':'direct 1..max_horizon outputs; autoregressive Seq2Seq; observed-label masks; fixed epochs',
              'normalization':'mean/std fit ONLY to each origin/history training period',
              'metric_protocol':'same origins and target dates as Stage 1/2; raw predictions; no test selection',
              'n_expected_origins':len(origins),'torch_version':str(torch.__version__),
              'cuda_compiled':str(torch.version.cuda)}
    config_file=args.output_dir/'run_config.json'
    if args.resume and config_file.exists():
        old=json.loads(config_file.read_text(encoding='utf-8'))
        changed={key:(old.get(key),value) for key,value in config.items() if old.get(key)!=value}
        if changed: raise ValueError(f'Cannot resume changed experiment configuration: {changed}')
    else:
        if (args.output_dir/'forecasts.csv').exists():
            raise FileExistsError(f'Existing forecasts at {args.output_dir}. Use --resume or a new output directory.')
        config_file.write_text(json.dumps(config,indent=2),encoding='utf-8')
    records = pd.read_csv(args.output_dir/'forecasts.csv') if args.resume and (args.output_dir/'forecasts.csv').exists() else pd.DataFrame()
    logs = pd.read_csv(args.output_dir/'training_log.csv') if args.resume and (args.output_dir/'training_log.csv').exists() else pd.DataFrame()
    fails = pd.read_csv(args.output_dir/'failures.csv') if args.resume and (args.output_dir/'failures.csv').exists() else pd.DataFrame()
    for n, origin in enumerate(origins,1):
        origin_date=str(series.index[origin].date())
        print(f'Origin {n}/{len(origins)}: {origin_date}',flush=True)
        for history in args.histories:
            train=series.iloc[origin-history+1:origin+1]
            assert len(train)==history
            for family in args.models:
                for seed in args.seeds:
                    if records_for_key(records, origin_date=origin_date, family=family,
                                       history=history, seed=seed,horizons=args.horizons):
                        continue
                    try:
                        values, info = train_and_forecast(train.to_numpy(),family=family,seed=seed,
                                device=device,window=args.window,out_steps=max(args.horizons),
                                hidden=args.hidden,epochs=args.epochs,batch_size=args.batch_size,
                                lr=args.lr,weight_decay=args.weight_decay,dropout=args.dropout)
                        rows=[]
                        for h in args.horizons:
                            actual=float(series.iloc[origin+h])
                            predicted=float(values[h-1])
                            rows.append({'model':family,'seed':seed,'history_days':history,
                                         'horizon_days':h,'train_start':str(train.index.min().date()),
                                         'origin_date':origin_date,'target_date':str(series.index[origin+h].date()),
                                         'actual':actual,'predicted':predicted,'error':predicted-actual,
                                         'negative_prediction':predicted<0})
                        records=pd.concat([records,pd.DataFrame(rows)],ignore_index=True)
                        logs=pd.concat([logs,pd.DataFrame([{'model':family,'seed':seed,
                                'history_days':history,'origin_date':origin_date,'epochs':args.epochs,
                                **info}])],ignore_index=True)
                        safe_save(records,args.output_dir/'forecasts.csv')
                        safe_save(logs,args.output_dir/'training_log.csv')
                        print(f'  {family:12s} {history:3d}d seed={seed}: '
                              f"windows={info['n_windows']} loss={info['last_minibatch_train_loss']:.4f}",flush=True)
                    except Exception as exc:
                        fails=pd.concat([fails,pd.DataFrame([{'model':family,'seed':seed,
                                'history_days':history,'origin_date':origin_date,
                                'error':f'{type(exc).__name__}: {exc}',
                                'traceback':traceback.format_exc()[-1200:]}])],ignore_index=True)
                        safe_save(fails,args.output_dir/'failures.csv')
                        print(f'  ERROR {family} {history} seed={seed}: {exc}',flush=True)
        # The forecast CSV is incrementally saved after every completed fit,
        # so --resume can continue after interruption.
    if records.empty:
        print('No completed forecasts yet. See failures.csv')
        return
    dups=records.duplicated(['model','seed','history_days','horizon_days','origin_date'])
    if dups.any():
        raise ValueError(f'Duplicate prediction keys: {dups.sum()}')
    summary = summarise(records.drop(columns=['seed'],errors='ignore'))
    # Overall summary pools seeds (does not imply independent test samples).
    summary['expected_n_origins_and_seeds']=len(origins)*len(args.seeds)
    summary['complete']=summary.n_origins.eq(len(origins)*len(args.seeds))
    safe_save(summary,args.output_dir/'metrics.csv')
    seed_rows=[]
    for seed, group in records.groupby('seed'):
        tmp=summarise(group.drop(columns=['seed']))
        tmp['seed']=seed
        seed_rows.append(tmp)
    safe_save(pd.concat(seed_rows,ignore_index=True),args.output_dir/'metrics_by_seed.csv')
    if args.max_origins is None and summary.complete.all() and fails.empty:
        verify_baseline_alignment(records,args.baseline_forecasts)
    config['training_fits_complete']=int(len(logs))
    config['expected_training_fits']=len(origins)*len(args.histories)*len(args.models)*len(args.seeds)
    config['n_negative_predictions']=int(records.negative_prediction.astype(bool).sum())
    config['n_failed_fit_attempts']=len(fails)
    config['status']='SMOKE_TEST_ONLY' if args.max_origins is not None else (
        'COMPLETE' if summary.complete.all() else 'INCOMPLETE')
    config_file.write_text(json.dumps(config,indent=2),encoding='utf-8')
    if not fails.empty: safe_save(fails,args.output_dir/'failures.csv')
    print('\n5-day aggregate metrics (seed-pooled; see metrics_by_seed.csv for variability):')
    print(summary[summary.horizon_days.eq(5)].to_string(index=False))
    print(f"\nStatus: {config['status']} | Completed fits {config['training_fits_complete']}/{config['expected_training_fits']}")
    print(f"Results saved in: {args.output_dir.resolve()}")


if __name__=='__main__':
    main()
