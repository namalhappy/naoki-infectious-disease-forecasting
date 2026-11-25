#!/usr/bin/env python3
"""Run network-free, synthetic regression tests for stages 7–10."""
from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
for name in ['test_stage7.py','test_stage8.py','test_stage9.py','test_stage10.py']:
    print(f'\n[TEST] {name}',flush=True)
    subprocess.run([sys.executable,str(ROOT/'tests'/name)],cwd=ROOT,check=True)
print('PASS: all available synthetic regression tests')
