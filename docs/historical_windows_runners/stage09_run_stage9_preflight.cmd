@echo off
setlocal EnableExtensions
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not on PATH. Activate the naoki_5090 Conda environment first.
  exit /b 1
)
python codes\13_prepare_mpox.py --download --raw-save "data\Mpox\raw\owid_monkeypox_snapshot.csv" --location World --start 2022-05-01 --end 2022-12-31 --output-dir "data\Mpox\prepared\World_2022"
if errorlevel 1 (
  echo.
  echo [STOPPED] Data QC did not pass or the download failed.
  echo Check data\Mpox\prepared\World_2022\qc.json before running any model.
  exit /b 2
)
echo.
echo [OK] Stage 9 data passed structural QC. Review qc.json before training.
