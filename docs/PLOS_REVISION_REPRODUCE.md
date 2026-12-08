# Expanded PLOS ONE benchmark (release preparation)

This overlay adds the P01–P07 analyses and verified archived results. Original Stages 1–11 and their repository files remain unchanged. The proposed release is v1.0.0; no DOI is assigned yet. The manuscript and artwork remain separate submission files.

## Archive-based reproduction (no GPU training)
Run from the repository root in the documented Python environment:

```bash
python -m pip install -r requirements.txt
python codes/P07B_consolidated_figures.py
python codes/P07A_replication_figures.py
```
P07B consumes the exact P01, P06B and P06 ZIPs supplied under `results/plos_revision`. The original P06 input grid is in `results/plos_revision/provenance/P02_before_statistical_recovery.zip`; P06B is the final original-domain evaluation. Their archives have been preserved byte-for-byte. The extracted P02–P05 outputs are from P06B. Audit metadata contains historical local working paths; these are provenance, not required execution paths. Inspect before public release.

## Full refitting and source data
Raw third-party files are not included in this overlay. The authors must verify redistribution rights and supply the exact datasets or compliant access instructions. The installation helper can copy verified raw files from the original project directory when expressly enabled. The original MHLW file used in earlier training has not been independently fingerprinted; the hash below identifies the file used for the expanded refits. The 2020/2021 statistical refits reproduce archived metrics, not necessarily identical forecast bytes. The original 2022 statistical file is also needed for P02 archive recovery; the helper checks its hash. P06 source series and evaluation grid are already in the derived archive. These do not replace the full frozen source files for end-to-end provenance.

| Input | SHA-256 |
|---|---|
| MHLW daily cases | 489cc4370a45b5e9784d318db699d94744869d27303a72b9f985ad1b13330feb |
| JHU global cumulative archive | 9fa8640bc9cd8fb7b12ce2c094d15a142fccdd1824aa736b7dee2c6b1fe0548d |
| OWID mpox snapshot | 2764761fd455f9fb295101129b10e37cf1f4e7acf1ae3c779b6f6d2b25b2c927 |
| 2022 original statistical forecasts | 803a369eebc60a8bc73748c14daac8e4694915ed244cac0535719ba1a4b9f438 |

Sources: MHLW https://www.mhlw.go.jp/stf/covid-19/open-data.html ; JHU https://github.com/CSSEGISandData/COVID-19 ; OWID https://github.com/owid/monkeypox . Each source retains its own licensing and attribution terms. Do not replace historical snapshots silently.

## Scope
Retrospective benchmarking, not prospective validation. Bootstrap intervals are exploratory. The country mpox series contribute to the global aggregate. See the manuscript for limitations and model settings.
