# China-Finance-Review-International

Price limits for risk-warning stocks: the 6 July 2026 widening from 5% to 10% on China's main boards.

## Contents
- `manuscript/` – anonymised manuscript and title page (Word), text sources and `build.py`
- `docs/` – research design (recorded before estimation) and implementation notes
- `code/` – data download, panel construction, analysis and figures
- `results/` – result tables (CSV) and figures
- `data/` – derived lists (risk-warning spells, matched groups). Market data are not stored; the scripts download them.

The manuscript notes where the analysis departs from, or adds to, the design.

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
python manuscript/build.py
```

The sources are public quotation services with a limited history (daily bars: last 640 per stock; 30-minute bars: last 1,970), so a later download may no longer cover the full sample.
