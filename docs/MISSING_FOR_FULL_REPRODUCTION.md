# Missing inputs and actions before claiming full end-to-end replication

- [ ] Copy exact historical MHLW `newly_confirmed_cases_daily.csv` used for Japan 2020–2022; record SHA-256 and permission to redistribute.
- [ ] Copy exact frozen 13 MB OWID Mpox raw source matching `data/provenance/mpox_world_2022_qc.json` SHA-256; verify license and archive without revision.
- [ ] Copy full original Stage 1 baseline and Stage 2 ARIMA/SARIMA **forecast-level** records for each year, not only aggregate metrics. Some baseline and statistical plots/selection traces remain reproducible from included downstream results, but an end-to-end retest needs these files.
- [ ] Add the original runtime package lock (`pip freeze`) per machine, NVIDIA driver metadata and source archive commit SHA if available.
- [ ] Obtain all three authors' final approval of authorship, funding, licenses and acknowledgements.
- [ ] Obtain a public repository URL; tag a versioned release; archive the release to Zenodo for a DOI, and add DOI to paper and CITATION.cff.
- [ ] Perform an independent reproducibility run from a clean environment; confirm numbers and note unavoidable GPU nondeterminism.

Do not state “all raw results can be reproduced” until these are completed. Figures and supplied forecast-level tables are already reproducible at the *archived-output* level.
