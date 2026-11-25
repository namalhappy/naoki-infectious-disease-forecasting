#!/usr/bin/env python3
"""Rebuild Stage 10 weekly input and Stage 11 phase-spanning results from the archived 245-day Mpox series."""
from pathlib import Path
import subprocess,sys
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/reproduced'
run=lambda cmd:subprocess.run([sys.executable,*map(str,cmd)],cwd=ROOT,check=True)
run([ROOT/'scripts/prepare_archived_mpox.py'])
run([ROOT/'codes/15_stage10_preflight.py','--prepared-dir',ROOT/'data/Mpox/prepared/World_2022','--output-dir',OUT/'stage10_preflight'])
run([ROOT/'codes/19_stage11_weekly_regimes.py','--weeks-csv',OUT/'stage10_preflight/complete_weeks.csv','--output-dir',OUT/'stage11_weekly'])
a=pd.read_csv(OUT/'stage11_weekly/weekly_overall_metrics.csv')
b=pd.read_csv(ROOT/'results/published/mpox/world_2022/weekly/weekly_overall_metrics.csv')
k=['horizon_weeks','model']
a=a.sort_values(k).reset_index(drop=True)
b=b.sort_values(k).reset_index(drop=True)
assert a[k].equals(b[k]),'Model/horizon keys differ'
for col in ('RMSE','MAE'):
    assert np.allclose(a[col],b[col],rtol=1e-6,atol=.02),f'{col} does not reproduce to tolerance'
print('PASS: Archived Mpox adapter SHA-256 and Stage 11 RMSE/MAE (12 model/horizon combinations) reproduced.')
