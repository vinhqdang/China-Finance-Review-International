"""Figures for the cross-year comparison: estimates by year, and variance-ratio effects by horizon.

Usage (repository root):  python3 code/20_figures_years.py   (reads results/rev2_years.csv, rev2_between.csv, rev3_logvr.csv)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
BLUE, GREY, BAND = "#2a78d6", "#6b6b6b", "#e6e6e6"
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

y = pd.read_csv(RES / "rev2_years.csv", low_memory=False)
y = y[(y.table == "single-year") & (y["sample"] == "all") & (y.variant == "full")].copy()
y["year"] = y.year.astype(float).astype(int)
b = pd.read_csv(RES / "rev2_between.csv")
b = b[(b["sample"] == "all") & (b.variant == "full")].set_index("outcome")

panels = [("limit_close", "Closes at limit (percentage points)", 100), ("y_on_all_w", "Overnight after large move (%)", 1),
          ("C1", "C1: all days, threshold (%)", 1), ("C2", "C2: all days, no threshold (%)", 1),
          ("range_w", "Intraday range (%)", 1), ("abs_ret_w", "Absolute return (%)", 1)]
fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8))
for ax, (o, title, k) in zip(axes.flat, panels):
    s = y[y.outcome == o].set_index("year").loc[YEARS]
    ax.axhspan(b.loc[o, "pi_lo"] * k, b.loc[o, "pi_hi"] * k, color=BAND, zorder=0)
    ax.axhline(0, color="#888888", linewidth=0.8, zorder=1)
    for i, yr in enumerate(YEARS):
        c, m = (BLUE, "o") if yr == 2026 else (GREY, "s")
        ax.errorbar(i, s.coef[yr] * k, yerr=1.96 * s.se[yr] * k, color=c, marker=m, markersize=6, linewidth=1.5, zorder=3)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.set_xticks(range(6), [f"’{str(v)[2:]}" for v in YEARS])
    ax.set_xlim(-0.5, 5.5)
fig.tight_layout()
fig.savefig(RES / "rev2_fig_years.png", dpi=300)

v = pd.read_csv(RES / "rev3_logvr.csv")
v = v[v.variant == "full"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ks = [2, 3, 5, 10, 20]
r = v[v.year == 2026].set_index("k").loc[ks]
ax.fill_between(range(5), r["joint_lo_maxt95"], r["joint_hi_maxt95"], color=BLUE, alpha=0.13, linewidth=0)
for yr, mk in zip(YEARS[:-1], ["s", "^", "D", "v", "P"]):
    ax.plot(range(5), v[v.year == yr].set_index("k").loc[ks, "logVR_effect"], color=GREY, marker=mk, linewidth=1.1,
            markersize=5, linestyle="--", label=str(yr))
ax.plot(range(5), r["logVR_effect"], color=BLUE, marker="o", linewidth=2.2, markersize=6, label="2026 (reform)")
ax.axhline(0, color="#888888", linewidth=0.8)
ax.set_xticks(range(5), [str(k) for k in ks])
ax.set_xlabel("Return horizon (trading days)")
ax.set_ylabel("Effect on log variance ratio")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
fig.tight_layout()
fig.savefig(RES / "rev3_fig_logvr.png", dpi=300)
