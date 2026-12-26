"""Inclusion check for the placebo years (docs/revision_plan_2.md, B1), computed the same way for every year.

Main risk-warning days: treated (MT) panel rows on which the stock carried the warning. Beyond the limit: a close outside
the exchange-rounded 5% prices, ex-dates excluded. Growth-board stocks: distinct GT codes in the panel.

Usage (repository root):  python3 code/19_inclusion.py   -> results/rev2_inclusion.csv (read by 18_years_all.py)
"""
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("a05", HERE / "05_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

rows = []
for y in (2021, 2022, 2023, 2024, 2025):
    path = ROOT / "data" / ("panel_2025.parquet" if y == 2025 else f"placebo{y}/panel_{y}.parquet")
    d = pd.read_parquet(path)
    m = d[(d.group == "MT") & (d.st_daily == 1) & (~d.exdate.fillna(False).astype(bool))]
    up, dn = A.rounded_limits(m.prev_close.values)
    beyond = (m.close.values > up + 1e-6) | (m.close.values < dn - 1e-6)
    n = d.groupby("group").code.nunique()
    rows.append({"year": y, "main_st_days": len(m), "main_st_beyond_limit_days": int(beyond.sum()),
                 "growth_st_stocks_in_panel": int(n["GT"]), "main_st_stocks_in_panel": int(n["MT"]),
                 "main_controls": int(n["MC"]), "growth_controls": int(n["GC"])})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "rev2_inclusion.csv", index=False)
print(out.to_string(index=False))
