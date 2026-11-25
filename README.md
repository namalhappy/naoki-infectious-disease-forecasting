# Naoki — Infectious Disease Forecasting Benchmark

**Reproducibility code and selected archived outputs for:**

*When Does Model Complexity Help? Benchmarking Infectious Disease Forecasting under Limited Training History, Nonstationarity, and Reporting Artifacts* (manuscript draft; authors: Yukinobu Hoshino, Naoki Doi, Namal Rathnayake).

This repository contains the complete **available staged research scripts** (Stages 1–11), archived forecast-level outputs used in the paper, nine figure-generation inputs/figures, reproducibility audits, and Supplementary Information. It examines Japanese reported COVID-19 cases (2020–2022) and global reported Mpox cases (2022).

> **Scope:** Retrospective exploratory benchmarking. This is not evidence of operational forecasting for an unseen pathogen, and the conservative selector does not consistently outperform strong fixed baselines.

## Quickstart: regenerate the paper outputs without GPU or downloading data

```bash
python -m pip install -r requirements.txt
python scripts/check_repository.py
python scripts/run_tests.py
python scripts/reproduce_paper.py
```

The final command rebuilds Figures 1–9 and the 10 supplementary CSV tables from the **included archive of previously computed forecasts**. Output is placed under `paper/figures/` and `paper/supplement/`. It does **not** rerun model fitting. The original figure-generation source is editable and produces PNG only.

For GPU training: install a platform-compatible PyTorch build per <https://pytorch.org/get-started/locally/>; the source requires the original surveillance CSV files described in [`data/README.md`](data/README.md). Python 3.11 is the experiment base environment.

## Project map

| Directory | Contents |
|---|---|
| `codes/` | Dataset QC, naive baselines, ARIMA/SARIMA, recurrent networks, adaptive selection, Mpox preflight, weekday/weekly analysis, onset and regime sensitivity (scripts 00–19) |
| `tests/` | Synthetic leakage/timing and data-integrity tests for Stages 7–10 |
| `paper/main.tex` | Revised MDPI-oriented manuscript source (bring the journal's current official class/template to compile) |
| `paper/source/` | PNG-only figure generator |
| `paper/analysis/inputs/` | Archived experiment outputs used for final summary/uncertainty analysis |
| `paper/analysis/figure_inputs/` | Exact 13 named CSV inputs for Figures 1–7 |
| `paper/figures/` | High-resolution final PNGs (Figures 1–9) |
| `paper/supplement/` | Supplementary Tables S1–S10 (CSV), LaTeX generator and source |
| `results/published/` | Structured forecast-level examples, model metrics, audits and selector traces from all major experiments |
| `data/processed/` | Processed Mpox reported-case series (retrospectively revised) |
| `data/provenance/` | Archived OWID snapshot metadata and SHA-256; raw snapshot not included |
| `docs/` | Protocol, reproducibility levels, missing source files, citation and link instructions |

## Reproducibility status

| Task | Status |
|---|---|
| Rebuild reported figures and supplementary tables from archived results | Supported and checked in package creation |
| Run synthetic implementation tests | Supported |
| Refit all experiments with original source CSVs and exact CUDA binaries | **Not fully self-contained**: two raw datasets and some original forecast-level files are missing |
| Independently confirm prospective / untuned out-of-sample skill | Not established by this retrospective study |

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/MISSING_FOR_FULL_REPRODUCTION.md`](docs/MISSING_FOR_FULL_REPRODUCTION.md), and [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Data source attribution

- Japan COVID-19: Ministry of Health, Labour and Welfare (MHLW), Japanese publicly reported daily cases. Full source CSV not republished here; exact series needed for full training replication.
- Mpox: WHO-derived global daily reported cases via [Our World in Data](https://github.com/owid/monkeypox); frozen retrospective dataset hash is in `data/provenance/mpox_world_2022_qc.json`. The source is periodically revised; current downloads must not be substituted silently.

The weekly Mpox analysis uses nonoverlapping Monday–Sunday reported totals and does not claim reconstruction of infection-onset incidence.

## Citation and code availability

See [`CITATION.cff`](CITATION.cff) for authors and software title. **No repository DOI or URL has been assigned yet.** Once the release is published and archived, use [`docs/MANUSCRIPT_LINK.md`](docs/MANUSCRIPT_LINK.md) to insert its verified URL/DOI into the manuscript. All author declarations and code/data licensing must be approved before public release.

## Verified independent Mpox weekly rerun

The repository also supports re-computation of the Stage 11 weekly-analysis metrics **starting from the 245 observed counts included here**, rather than only replaying archived forecasts:

```bash
python scripts/reproduce_weekly_from_archive.py
```

The adapter is checked against the exact historical Windows CSV checksum. This does **not** replace the missing complete raw data snapshot.
