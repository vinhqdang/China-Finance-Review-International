# China-Finance-Review-International

Price limits for risk-warning stocks: the 6 July 2026 widening from 5% to 10% on China's main boards.

## Contents
- `manuscript/` – anonymised manuscript, supplementary material and title page (Word), text sources and `build.py`
- `docs/` – research design (recorded before estimation), implementation notes and the plan for analyses added after review
- `code/` – data download, panel construction, analysis and figures
- `results/` – result tables (CSV) and figures
- `data/` – derived lists (risk-warning spells, matched groups). The unpacked market data are not tracked.
- `data_archive/` – raw downloads and processed panels, compressed and split into parts; see `data_archive/README.txt` for how to join them

The manuscript notes where the analysis departs from, or adds to, the design. Files in `results/` beginning `rev_` are the later, exploratory analyses; the cross-year checks in `14_years.py` were added after the 2024 placebo result was seen. Files beginning `rev2_` come from the second round (`docs/revision_plan_2.md`), whose rules were fixed before the 2021-2023 placebo years were estimated. Files beginning `rev3_` come from the third (`docs/revision_plan_3.md`). Files beginning `rev4_` come from the fourth (`docs/revision_plan_4.md`). Files beginning `rev5_` fix the time since the warning at the freeze date (step 25).

## Reproduce
Python 3 with pandas, numpy, scipy, pyfixest, pyarrow, matplotlib, python-docx; pandoc for the Word files. Run from the repository root:

```
python code/01_download.py
python code/02_st_status.py
python code/03_panel.py
python code/04_intraday.py
python code/05_analysis.py
python code/06_exploratory.py
python code/07_figures.py
(cd code && python 08_h3_composition.py)
python code/09_decomposition.py
python code/10_eventstudy.py        # needs R with HonestDiD 0.2.6, see the file header
python code/11_placebo2024.py
python code/12_robust.py
python code/13_earnings.py
python code/14_years.py
python code/15_figure_years.py
python code/16_placebo_years.py all  # 2021-2023 placebo samples; a long download
python code/17_decomposition_fe.py
python code/19_inclusion.py
python code/18_years_all.py         # needs R with HonestDiD 0.2.6 and about 8 GB of memory
python code/21_between_logvr.py
python code/23_main_sample.py
for s in between honest logvr age exchange; do python code/22_years_sensitivity.py --step $s; done   # honest needs R, see the file header
for s in paired length holm; do python code/24_variance_samples.py --step $s; done
python code/25_age_at_freeze.py
python code/20_figures_years.py
python manuscript/build.py
python manuscript/build_supplement.py
```

The sources are public quotation services with a limited history (daily bars: last 640 per stock; 30-minute bars: last 1,970), so a later download may no longer cover the full sample.
