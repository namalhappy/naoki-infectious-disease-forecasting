# How to link this repository from the manuscript

The following text is a template. Replace `OWNER`, `REPOSITORY`, `v1.0.0`, and `DOI_TO_BE_ASSIGNED` **only after** publishing a tested GitHub release and (optionally) a Zenodo deposit.

**Code Availability (provisional):**

> Analysis and forecasting scripts, reproducibility tests, fixed experimental configurations, archived forecast-level outputs, supplementary tables and figure-generation code are available at `https://github.com/OWNER/REPOSITORY` (release `v1.0.0`; DOI: `DOI_TO_BE_ASSIGNED`). The archived bundle enables regeneration of the reported figures and summary analyses. The original historical MHLW CSV and complete frozen OWID snapshot must be obtained separately as described in the repository's provenance documentation unless authorized redistribution is arranged. The study uses retrospectively revised reports, not contemporaneously archived real-time data.

**Repository publication steps:**

1. Obtain code license agreement from all rights holders; add a `LICENSE` file.
2. Choose a public GitHub repository name, e.g. `naoki-infectious-disease-forecasting`.
3. Upload the files (exclude `.gitignore` raw/source machine-specific files); verify `python scripts/reproduce_paper.py` works.
4. Tag `v1.0.0` only when contents are frozen.
5. Link GitHub to Zenodo or create a Zenodo deposition; record the immutable release DOI.
6. Replace the placeholder in `paper/main.tex` data/code-availability declarations with the real link and DOI.

Do not use a guessed GitHub or Zenodo URL in the manuscript.
