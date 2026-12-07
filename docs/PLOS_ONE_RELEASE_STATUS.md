# PLOS ONE revision release preparation

Target manuscript: *Effects of training history and reporting patterns on infectious disease forecasting: A retrospective benchmark of COVID-19 and mpox*.

Proposed version: v1.0.0 (not yet released). The original Stages 1–11 remain intact.

The expanded reproducibility package will add P01–P07 scripts, five-seed ensemble results, comprehensive metrics, block-bootstrap results, ETS/Holt models, fixed-weight combinations, geographic replication, statistical refits and revised publication tables under the existing project structure.

## Before creating a public release

- Copy the verified revision scripts and archived results into the repository; check file hashes and the complete set of source-series inputs.
- Confirm author order and surname (the revised manuscript spells Naoki's surname Dohi, while the original CITATION.cff spells it Doi).
- Confirm software license with rights holders and source-specific redistribution permissions. The full MHLW, OWID and JHU snapshots must not be published without checking their respective terms; the MHLW historical file identity needs confirmation.
- Ensure the published package contains the numerical data underlying all reported findings, with source attribution, exact input fingerprints, and instructions for accessing any excluded source records.
- Review the repository, including its Git history, for unintended private files and paths before switching visibility to public.
- Enable the public repository in Zenodo **before** creating the GitHub release. Alternatively deposit a verified complete archive manually in Zenodo. Use the version-specific DOI in the final Data Availability Statement only after verifying the record and its files.

This file records the release preparation, not a claim that public access, licensing, deposition or a DOI already exists.
