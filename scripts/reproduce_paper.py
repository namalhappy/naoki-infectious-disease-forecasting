#!/usr/bin/env python3
"""Regenerate paper's PNG figures and supplement CSVs from ARCHIVED outputs; no model fitting."""
from pathlib import Path
import argparse,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'paper'
parser=argparse.ArgumentParser()
parser.add_argument('--dpi',type=int,default=320)
parser.add_argument('--check-only',action='store_true',help='Use temporary output paths and verify reproducibility without changing tracked figures/tables')
a=parser.parse_args()
run=lambda cmd:subprocess.run([sys.executable,*map(str,cmd)],cwd=ROOT,check=True)
if a.check_only:
    # no changes to committed files, check file availability, data integrity, and run figure generation to temp folder.
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)
        run([PAPER/'source/make_naoki_figures_png.py','--data-dir',PAPER/'analysis/figure_inputs','--out-dir',out,'--dpi',str(a.dpi)])
        figures=list(out.glob('Fig*.png'))
        assert len(figures)==7,(len(figures),[x.name for x in figures])
    run([ROOT/'scripts/check_repository.py'])
    print('PASS: seven regenerated figures and archived-input hashes. Full supplement rebuild is available without --check-only.')
else:
    run([PAPER/'source/make_naoki_figures_png.py','--data-dir',PAPER/'analysis/figure_inputs','--out-dir',PAPER/'figures','--dpi',str(a.dpi)])
    run([PAPER/'analysis/make_supplements_and_fig8.py'])
    run([PAPER/'supplement/make_supplement_tex.py'])
    imgs=list((PAPER/'figures').glob('Fig*.png'))
    tables=list((PAPER/'supplement').glob('Table_S*.csv'))
    assert len(imgs)==9,(len(imgs),'expected 9 figures')
    assert len(tables)==10,(len(tables),'expected 10 supplement tables')
    print('PASS: regenerated 9 figures and 10 supplementary tables from archived outputs.')
