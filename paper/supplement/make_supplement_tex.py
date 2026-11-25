"""Create compact supplementary LaTeX overview; full numeric tables remain as CSVs."""
from pathlib import Path
import pandas as pd
base=Path(__file__).resolve().parent
ci=pd.read_csv(base/'Table_S3_Exploratory_Paired_Block_Bootstrap.csv')
saf=pd.read_csv(base/'Table_S5_Mpox_Accuracy_and_Safety.csv')
protocol=pd.read_csv(base/'Table_S10_Evaluation_Protocol_Dates.csv')
model=pd.read_csv(base/'Table_S9_Neural_Model_Specifications.csv')

def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')

lines=[r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{booktabs,longtable,array,amsmath,hyperref}
\usepackage[T1]{fontenc}
\title{Supplementary Information\\\large When Does Model Complexity Help?}
\author{Yukinobu Hoshino, Naoki Doi, Namal Rathnayake}
\date{25 November 2026 -- exploratory retrospective benchmark}
\begin{document}
\maketitle
\section*{Supplementary file inventory}
This supplement accompanies the revised MDPI \emph{Forecasting} manuscript. The full numeric tables are delivered as independent machine-readable CSVs; the compact tables below summarize critical design choices and matched comparisons. All computations were exploratory, with no prospective holdout or correction for multiplicity.
\begin{description}
\item[Table S1.] All daily COVID-19 statistical and neural configurations by year, history and horizon (RMSE, MAE, $R^2$).
\item[Table S2.] COVID-19 fixed and adaptive strategies compared at identical post-warmup origins across all five horizons.
\item[Table S3.] Origin-block bootstrap of paired RMSE reductions.
\item[Table S4.] Mpox weekday-specific metrics across all horizons.
\item[Table S5.] Mpox matched accuracy and severe-underprediction metrics.
\item[Table S6.] Mpox weekly phase-stratified statistics.
\item[Table S7.] Mpox weekly ARIMA matched-history sensitivity.
\item[Table S8.] Surveillance-onset prefix experiment (one forecast origin at each milestone).
\item[Table S9.] Neural architecture parameter counts.
\item[Table S10.] Exact period dates, origins, horizons, and selection warmup rules.
\end{description}
\section*{S1. Model implementation specifications}
''']
lines.append(r'\begin{tabular}{lrrrr}\toprule Architecture & Trainable parameters & Window & Hidden width & Max daily horizon\\\midrule')
for x in model.itertuples(index=False):
 lines.append(f'{esc(x.model)} & {int(x.trainable_parameters):,} & {x.input_window} & {x.hidden_width} & {x.output_horizon_max}\\\\')
lines.append(r'\bottomrule\end{tabular}')
lines.append(r'''\par\medskip\noindent All four architectures used 200 fixed Adam epochs, batch size 16, hidden width 64, and five random seeds. The networks were fit separately for each common origin and each rolling-history length.
\section*{S2. Evaluation schedules}
\begin{longtable}{p{31mm}p{27mm}p{27mm}rp{52mm}}
\toprule Setting & First origin & Last origin & $n$ & Horizon specification\\\midrule\endhead''')
for x in protocol.itertuples(index=False):
 lines.append(f'{esc(x.setting)} & {x.first_origin} & {x.last_origin} & {x.origin_count} & {esc(x.horizons)}\\\\')
lines.append(r'\bottomrule\end{longtable}')
lines.append(r'''\noindent The main daily benchmark uses all eligible common origins; post-warmup adaptive comparisons use fewer origins. Weekly and daily outcomes are different targets and their RMSE values are not directly comparable. The 2022 Mpox record is a retrospectively revised data snapshot, not a real-time vintage.
\section*{S3. Paired origin-block bootstrap results}
\noindent Relative RMSE reduction equals $100(1-\mathrm{RMSE}_{\rm first}/\mathrm{RMSE}_{\rm second})$. Positive values favor the first-listed method. The 95\% limits are percentile intervals from 2,500 circular-block resamples, not adjusted for the number of comparisons. Neural seed outcomes were grouped within forecast origins rather than resampled as independent cases.
\small
\begin{longtable}{p{25mm}p{60mm}r r r r}
\toprule Dataset & Pair & Origins & Reduction (\%) & 2.5\% & 97.5\%\\\midrule\endhead''')
for r in ci.itertuples(index=False):
 dataset=('COVID '+r.dataset[-4:] if 'Japan COVID-19' in r.dataset else ('Mpox weekly' if 'weekly' in r.dataset else 'Mpox daily'))
 lines.append(f'{esc(dataset)} & {esc(r.comparison)} ({esc(r.horizon)}) & {r.n_origins} & {r.rmse_reduction_percent:.1f} & {r.ci95_lo:.1f} & {r.ci95_hi:.1f}\\\\')
lines.append(r'''\bottomrule\end{longtable}\normalsize
\noindent Blocks contain three forecast origins for each COVID-19 year and the weekly Mpox analysis and seven consecutive daily origin dates for the weekday-balanced Mpox sample. Adjacent origins and overlapping forecast targets remain statistically dependent. These bootstrap intervals are descriptive only.
\section*{S4. Severe-underprediction definition and results}
Severe underprediction was defined as an actual count $y\geq10$ paired with a forecast $\hat y<0.5y$. In the 77-origin five-horizon Mpox matched panel, each fixed strategy and the conservative strategy contributes 364 forecast records.\par\medskip
\begin{tabular}{lrrr}\toprule Strategy & Forecasts & Severe misses & Rate (\%)\\\midrule''')
for m in ['seasonal_naive_7','SARIMA_h60','RNN_h60','stage8_conservative']:
 x=saf[saf.strategy==m]
 num=int(x.severe_underprediction_n.sum());den=int(x.n_origins.sum())
 lines.append(f'{esc(m)} & {den} & {num} & {100*num/den:.1f}\\\\')
lines.append(r'''\bottomrule\end{tabular}
\section*{S5. Reproducibility and unresolved submission items}
The bundled analysis source verifies the Mpox daily target values against the unmodified prepared case-count series, computes model/horizon tables from recorded forecasts, and performs origin-based paired block bootstrap. Independent re-execution requires the archived MHLW CSV, the exact OWID snapshot with SHA-256 fingerprint from the manuscript, and all original training and statistical-forecast scripts and configurations. A public repository DOI is not assigned in this draft.

Author contributions, funding and acknowledgments should be approved by all three authors prior to the final submission. There is no claim that ETS, Holt, DLinear, or country-specific external validation experiments were conducted.
\end{document}''')
(base/'Supplementary_Information.tex').write_text('\n'.join(lines),encoding='utf-8')
print('Supplementary TeX generated',len(lines),'chunks')
