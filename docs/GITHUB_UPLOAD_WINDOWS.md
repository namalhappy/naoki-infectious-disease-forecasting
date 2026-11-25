# Upload to GitHub from Windows 11 (Anaconda Prompt / Git Bash)

First review `LICENSE_DECISION.md`, `data/README.md`, and `docs/MISSING_FOR_FULL_REPRODUCTION.md`. **Get author approval for a public software license and data redistribution terms** before making the repository public. Put an approved `LICENSE` in the root.

1. Extract `Naoki_GitHub_Research_Reproducibility.zip` somewhere convenient, e.g. `E:\JAMSTEC\Colabs\Hoshino\`.
2. In GitHub's web UI, create an **empty repository** named `naoki-infectious-disease-forecasting`. Do not initialize it with a README or a license: the archive already contains a README, and licensing still needs author approval.
3. Open **Git Bash** in the extracted project folder (or open CMD with Git installed) and run:

```bash
git init
git add .
git commit -m "Add reproducibility code, archived experiments and figures"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/naoki-infectious-disease-forecasting.git
git push -u origin main
```

Replace `YOUR_GITHUB_USERNAME` with your account (or your lab's organization). The push requires GitHub authentication. If the remote already exists, use `git remote set-url origin ...` instead of `git remote add origin ...`. Make sure that raw datasets, personal files and environments have not been added by running `git status --short` before committing.

4. Before declaring the release citable, run:

```bash
python -m pip install -r requirements.txt
python scripts/check_repository.py
python scripts/run_tests.py
python scripts/reproduce_paper.py
python scripts/reproduce_weekly_from_archive.py
```

5. Publish a versioned GitHub Release (for example `v1.0.0`) and optionally link to Zenodo to mint a DOI for that immutable version. Update `CITATION.cff`, and your manuscript's Code/Data Availability Statement, with the **actual** URL/DOI.

Do not insert a fabricated repository DOI or an unverified GitHub link in the manuscript. GitHub hosting alone does not assign a DOI.
