# Code history and traceability

The scripts under `codes/00_...` through `codes/19_...` are assembled without changing their modeling definitions from the author's staged research packages (Stages 1–11). These versions should be treated as the original research pipeline, not as newly independently reviewed software.

The final paper-generation scripts are `paper/source/make_naoki_figures_png.py`, `paper/analysis/make_supplements_and_fig8.py`, and `paper/supplement/make_supplement_tex.py`.

`paper/analysis/inputs/` contains the archived tables passed to the final manuscript-generation scripts. `paper/analysis/figure_inputs/` contains the 13 named CSV inputs used by the seven-figure script. `results/published/` groups additional annotated forecast-level traces, earlier selectors, and weekly summaries. Some duplicated CSVs are retained intentionally because the historical scripts use their exact names.

Historical Windows-specific launchers, some containing example machine paths, are moved under `docs/historical_windows_runners/` so they are not mistaken for portable entrypoints. No virtual environments, compiled bytecode, old legacy TensorFlow projects, checkpoints or personal documents are included.
