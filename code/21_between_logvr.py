"""Between-year test and reading rule for the log variance-ratio effects, and limit-down runs by year.

Usage (repository root):  python3 code/21_between_logvr.py
Writes results/rev2_between_logvr.csv and results/rev2_limit_down_months.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
v = pd.read_csv(ROOT / "results" / "rev2_logvr.csv")
rows = []
for k, g in v.groupby("k"):
    s = g.set_index("year").logVR_effect
    b, p = s[2026], s.drop(2026)
    J, m, sd = len(p), p.mean(), p.std(ddof=1)
    pm = 2 * stats.t.sf(abs(m / (sd / np.sqrt(J))), J - 1)
    same = int((np.sign(p) == np.sign(b)).sum())
    rows.append({"k": k, "b2026": b, "placebo_mean": m, "placebo_sd": sd, "mean_p": pm, "n_same_sign": same,
                 "between_p": 2 * stats.t.sf(abs((b - m) / (sd * np.sqrt(1 + 1 / J))), J - 1),
                 "recurring": bool(same >= 4 and pm < 0.05)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "rev2_between_logvr.csv", index=False)
print(out.round(4).to_string(index=False))

rows = []
for y in range(2021, 2027):
    f = ROOT / "data" / (f"panel_{y}.parquet" if y >= 2025 else f"placebo{y}/panel_{y}.parquet")
    d = pd.read_parquet(f)
    d = d[(d.group == "MT") & (d.st_daily == 1)].copy()
    d["month"] = d.date.astype(str).str.replace("-", "").str[4:6]
    simple = d.close / d.prev_close - 1
    d["dn"] = (simple <= -0.0485) & (simple >= -0.0555)
    for m, g in d.groupby("month"):
        rows.append({"year": y, "month": m, "share_down_about_5pct": g.dn.mean(), "stock_days": len(g)})
w = pd.DataFrame(rows)
w.to_csv(ROOT / "results" / "rev2_limit_down_months.csv", index=False)
print(w.pivot(index="year", columns="month", values="share_down_about_5pct").round(3).to_string())
