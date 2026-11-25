#!/usr/bin/env python3
"""Verify fixed archived result inputs and report omitted source datasets without misrepresenting them."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'provenance/archived_files_sha256.json').read_text())
errors=[]
for rel,hash_expected in manifest['archived_data_files'].items():
    p=ROOT/rel
    if not p.is_file():errors.append('MISSING: '+rel);continue
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h!=hash_expected:errors.append('HASH MISMATCH: '+rel)
print('Verified archive files:',len(manifest['archived_data_files']))
raw=ROOT/'data/Mpox/raw/owid_monkeypox_snapshot.csv'
expected=manifest['source_dataset_hashes']['owid_mpox_world_2022_raw']
if raw.exists():
    actual=hashlib.sha256(raw.read_bytes()).hexdigest()
    if actual!=expected:errors.append('Mpox raw historical snapshot mismatch: '+actual)
    else:print('Mpox source snapshot: correct fixed SHA-256')
else:print('Mpox raw source: NOT INCLUDED (see data/README.md)')
mhlw=ROOT/'data/COVID-19/newly_confirmed_cases_daily.csv'
if mhlw.exists():print('MHLW source: present; record hash:',hashlib.sha256(mhlw.read_bytes()).hexdigest())
else:print('MHLW source: NOT INCLUDED (see data/README.md)')
if errors:
    for e in errors:print('ERROR:',e,file=sys.stderr)
    sys.exit(1)
print('PASS: all included archived data files match the manifest.')
