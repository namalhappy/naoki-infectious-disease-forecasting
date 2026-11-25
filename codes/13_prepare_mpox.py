"""Stage 9: archive and strictly QC OWID/WHO-derived mpox *reported* daily incidence.

Output is both a canonical mpox file and a schema adapter for unchanged Naoki
Stage 1-3 runners. The adapter's 'mhlw' schema is deliberate compatibility only;
it does NOT indicate that the data come from Japan's MHLW.

Never fill gaps, assume missing cases are zero, interpolate the test interval,
use smoothed series as raw observations, or silently clip revisions.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE_URL = 'https://raw.githubusercontent.com/owid/monkeypox/main/owid-monkeypox-data.csv'
DEFAULT_START = '2022-05-01'
DEFAULT_END = '2022-12-31'

def sha256(path):
    obj=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(2**20),b''):obj.update(c)
    return obj.hexdigest()

def get_raw(args):
    if args.input_csv:
        p=Path(args.input_csv)
        if not p.is_file(): raise FileNotFoundError(p)
        return p.resolve(), 'local user-provided CSV', False
    if not args.download:
        raise ValueError('Supply either --input-csv PATH or --download')
    p=Path(args.raw_save)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        print(f'[REUSING SNAPSHOT] {p} (not downloading a newer revision)')
        return p.resolve(), SOURCE_URL, True
    tmp=p.with_name(p.name+'.downloading')
    try:
        request=urllib.request.Request(SOURCE_URL, headers={'User-Agent':'NaokiResearchStage9/1.0'})
        with urllib.request.urlopen(request,timeout=90) as incoming, tmp.open('wb') as fout:
            while True:
                chunk=incoming.read(2**20)
                if not chunk:break
                fout.write(chunk)
        if tmp.stat().st_size<100: raise ValueError('Downloaded file is suspiciously small')
        os.replace(tmp,p)
    finally:
        if tmp.exists():tmp.unlink()
    print('[SAVED SOURCE SNAPSHOT]',p)
    return p.resolve(),SOURCE_URL,False

def prepare(raw_path:Path,output_dir:Path,location:str,start:str,end:str,iso_code:str|None=None,
            source_name:str='OWID/WHO mpox', reused_snapshot:bool|None=None):
    """Return report; write adapter only if QC passes. Always write QC report."""
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    raw_path=Path(raw_path).resolve()
    s=pd.Timestamp(start).normalize();e=pd.Timestamp(end).normalize()
    if e<=s:raise ValueError('End must be later than start')
    if s.year!=e.year:
        raise ValueError('Frozen Stage 8 CLI currently evaluates single-year origin dates only; use a 2022-only period')
    if not raw_path.is_file():raise FileNotFoundError(raw_path)
    df=pd.read_csv(raw_path,low_memory=False)
    columns=set(df.columns)
    must={'date','new_cases'}
    if not must.issubset(columns):
        raise ValueError(f'Expected {sorted(must)}; found {list(df.columns)}. Use unsmoothed confirmed new_cases.')
    if not ({'location','iso_code'} & columns):
        raise ValueError('Missing both location and iso_code in source CSV')
    if iso_code:
        if 'iso_code' not in df:raise ValueError('No iso_code column in dataset')
        chosen=df.loc[df.iso_code.astype(str).str.casefold()==iso_code.casefold()].copy()
    else:
        if 'location' not in df:raise ValueError('No location column; use --iso-code')
        chosen=df.loc[df.location.astype(str).str.casefold()==location.casefold()].copy()
    if chosen.empty:
        available=df.location.dropna().unique().tolist()[:40] if 'location' in df else []
        raise ValueError(f'Cannot find {location!r} / iso={iso_code!r}; example locations: {available}')
    places=chosen.location.dropna().unique().tolist() if 'location' in chosen else []
    codes=chosen.iso_code.dropna().unique().tolist() if 'iso_code' in chosen else []
    if len(places)>1 or len(codes)>1:
        raise ValueError(f'Ambiguous location: names={places} codes={codes}')
    chosen['date']=pd.to_datetime(chosen['date'],errors='coerce').dt.normalize()
    invalid_dates=int(chosen.date.isna().sum())
    chosen=chosen.loc[chosen.date.between(s,e)].copy()
    duplicated=int(chosen.date.duplicated().sum())
    calendar=pd.DataFrame({'date':pd.date_range(s,e,freq='D')})
    if duplicated:
        # Preserve duplicate information in the QC report but never merge with arbitrary precedence.
        found=chosen.loc[chosen.date.duplicated(keep=False),'date'].dt.strftime('%Y-%m-%d').tolist()[:10]
        duplicates_example=found
        chosen=chosen.drop_duplicates('date',keep='first')
    else:duplicates_example=[]
    source_dates=set(chosen.date)
    missing_days=calendar.loc[~calendar.date.isin(source_dates),'date']
    subset=calendar.merge(chosen[['date','new_cases']].copy(),on='date',how='left',validate='one_to_one')
    nums=pd.to_numeric(subset.new_cases,errors='coerce')
    not_finite=~np.isfinite(nums.to_numpy(dtype=float))
    negative=(nums<0).fillna(False)
    bad_fractional=(np.abs(nums-nums.round())>1e-7).fillna(False)
    zero_fraction=float((nums==0).sum()/max(int(nums.notna().sum()),1))
    # These checks do NOT prove that a source's zeros are truly zero surveillance counts.
    # Data-source cadence and historical revisions remain epidemiological limitations.
    n=len(calendar)
    issues=[]
    if invalid_dates:issues.append('unparseable source dates')
    if duplicated:issues.append('duplicate dates')
    if len(missing_days):issues.append('missing calendar rows')
    if int(not_finite.sum()):issues.append('missing/nonfinite case values')
    if int(negative.sum()):issues.append('negative revisions')
    if int(bad_fractional.sum()):issues.append('noninteger daily counts')
    if len(calendar)<135:issues.append('fewer than 135 calendar days (120 history + 14-day horizon + next origin)')
    if nums.notna().all() and (nums==0).all():issues.append('all case counts are zero')
    report={
        'status':'READY' if not issues else 'BLOCKED_QC',
        'research_label':'mpox external-disease validation; retrospective, revised data snapshot',
        'location':places[0] if places else location,'iso_code':codes[0] if codes else iso_code,
        'start':str(s.date()),'end':str(e.date()),'source_metric':'new_cases (unsmoothed, daily reported confirmed cases)',
        'source_name':source_name,'source_url':SOURCE_URL,'raw_csv':str(raw_path),
        'raw_csv_sha256':sha256(raw_path),'raw_size_bytes':raw_path.stat().st_size,
        'prepared_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'reused_snapshot':reused_snapshot,'n_calendar_days':n,'n_source_rows_for_period':len(chosen),
        'n_missing_calendar_dates':len(missing_days),'n_nonfinite_or_missing_case_values':int(not_finite.sum()),
        'n_negative':int(negative.sum()),'n_noninteger':int(bad_fractional.sum()),
        'n_duplicate_dates':duplicated,'n_invalid_source_dates':invalid_dates,
        'n_nonzero':int((nums>0).sum()),'zero_fraction_of_observed':zero_fraction,
        'median_of_observed':float(nums.median()) if nums.notna().any() else None,
        'max_of_observed':float(nums.max()) if nums.notna().any() else None,
        'first_missing_calendar_dates':[str(x.date()) for x in missing_days.head(12)],
        'first_missing_values':[str(x.date()) for x in subset.loc[not_finite,'date'].head(12)],
        'first_negative_dates':[str(x.date()) for x in subset.loc[negative,'date'].head(12)],
        'first_duplicate_dates':duplicates_example,
        'issues':issues,
        'constraints':'No gap filling, retrospective interpolation, nonnegative clipping, or smoothing',
        'warning':'Reported-case date is not infection onset; WHO revisions and reporting delays may change historical values. This snapshot is not a real-time data vintage.'
    }
    (output_dir/'qc.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    pd.DataFrame({'date':calendar.date.dt.strftime('%Y-%m-%d'),'reported_new_cases':nums,
                  'qc_missing':not_finite,'qc_negative':negative}).to_csv(output_dir/'qc_daily.csv',index=False)
    if issues:
        print('[BLOCKED] Dataset does not meet strict daily QC:',', '.join(issues))
        print('QC saved:',output_dir/'qc.json')
        return report
    canonical=pd.DataFrame({'date':calendar.date.dt.strftime('%Y-%m-%d'),
                            'new_cases':nums.astype('int64')})
    canonical.to_csv(output_dir/'mpox_daily.csv',index=False)
    adapter=output_dir/'mhlw_adapter';adapter.mkdir(parents=True,exist_ok=True)
    legacy=canonical.rename(columns={'date':'Date','new_cases':'ALL'})
    legacy.to_csv(adapter/'newly_confirmed_cases_daily.csv',index=False)
    report['adapter_csv_sha256']=sha256(adapter/'newly_confirmed_cases_daily.csv')
    report['n_candidate_origins']=len(range(120-1,len(canonical)-14,7))
    (output_dir/'qc.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    print('[READY]',report['location'],'dates',report['start'],'to',report['end'],
          'origins',report['n_candidate_origins'])
    print('Legacy-schema adapter (NOT Japan MHLW data):',adapter)
    print('QC:',output_dir/'qc.json')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input-csv',type=Path,help='Already downloaded OWID/WHO-format CSV')
    source.add_argument('--download',action='store_true',help='Download archived WHO-derived OWID CSV (or reuse preserved snapshot)')
    p.add_argument('--raw-save',type=Path,default=Path('data/Mpox/raw/owid_monkeypox_snapshot.csv'))
    p.add_argument('--location',default='World')
    p.add_argument('--iso-code',default=None)
    p.add_argument('--start',default=DEFAULT_START)
    p.add_argument('--end',default=DEFAULT_END)
    p.add_argument('--output-dir',type=Path,default=Path('data/Mpox/prepared/World_2022'))
    a=p.parse_args()
    raw,origin,reused=get_raw(a)
    qc=prepare(raw,a.output_dir,a.location,a.start,a.end,a.iso_code,source_name=origin,reused_snapshot=reused)
    if qc['status']!='READY':raise SystemExit(2)

if __name__=='__main__':main()
