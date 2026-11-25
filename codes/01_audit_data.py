"""Step 01: inventory original CSVs; preserve raw data; report QC problems."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

from common import DATA_DIR, RESULTS_DIR, get_infection_series


def inspect_file(path):
    df = pd.read_csv(path, low_memory=False)
    row = {'file': path.name, 'rows': len(df), 'columns': len(df.columns),
           'column_names': ' | '.join(map(str,df.columns[:14])),
           'empty_cells': int(df.isna().sum().sum()),
           'duplicate_rows': int(df.duplicated().sum()),
           'first_date': '', 'last_date': '', 'negative_numeric_cells': 0,
           'error': ''}
    datecol = next((c for c in ['Date','date'] if c in df.columns), None)
    if datecol:
        dates = pd.to_datetime(df[datecol], errors='coerce')
        good = dates.notna()
        if good.any():
            row['first_date'] = str(dates[good].min().date())
            row['last_date'] = str(dates[good].max().date())
            row['duplicate_dates'] = int(dates[good].duplicated().sum())
            row['unparseable_dates'] = int((~good).sum())
    elif 'Country/Region' in df.columns:
        datecols = []
        for c in df.columns:
            try:
                pd.to_datetime(c, format='%m/%d/%y', errors='raise')
                datecols.append(c)
            except (ValueError, TypeError):
                pass
        if datecols:
            row['first_date'] = str(pd.to_datetime(datecols[0], format='%m/%d/%y').date())
            row['last_date'] = str(pd.to_datetime(datecols[-1], format='%m/%d/%y').date())
    num = df.select_dtypes(include='number')
    row['negative_numeric_cells'] = int((num < 0).sum().sum())
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--output-dir', type=Path, default=RESULTS_DIR / 'audit')
    args = p.parse_args()
    if not args.data_dir.is_dir():
        raise SystemExit(f'Data folder not found: {args.data_dir}')
    files = sorted(args.data_dir.glob('*.csv'))
    if not files:
        raise SystemExit(f'No CSV files in {args.data_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in files:
        try:
            row = inspect_file(path)
        except Exception as e:
            row = {'file':path.name, 'error':repr(e)}
        rows.append(row)
        print(f"{path.name}: {row.get('rows','?')} rows, {row.get('columns','?')} cols; {row['error'] or 'OK'}")
    pd.DataFrame(rows).to_csv(args.output_dir / 'csv_inventory.csv', index=False)
    for source in ('mhlw','jhu','jp'):
        try:
            s = get_infection_series(source, args.data_dir)
            qa = {'source':source, 'start':str(s.index.min().date()),'end':str(s.index.max().date()),
                  'n':len(s), 'missing_values':int(s.isna().sum()),
                  'negative_values':int((s<0).sum()),
                  'missing_calendar_days':len(pd.date_range(s.index.min(),s.index.max(),freq='D').difference(s.index)),
                  'minimum': float(s.min()), 'maximum': float(s.max())}
            print(f'{source}: {qa}')
            (args.output_dir / f'{source}_summary.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
        except Exception as e:
            print(f'{source}: cannot load: {e}')
            (args.output_dir / f'{source}_error.txt').write_text(str(e), encoding='utf-8')
    print(f'\nSaved audit reports under: {args.output_dir.resolve()}')

if __name__ == '__main__':
    main()
