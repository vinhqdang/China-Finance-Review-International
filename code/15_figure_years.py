"""Monthly triple-difference coefficients of overnight carry-over, reform and placebo years."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
d = pd.read_csv(RES / "rev_years_monthly.csv")
names = {o: ("Overnight return after large move" if o.lower().startswith("y_on") else "C2: all days, no threshold")
         for o in d.outcome.unique()}
order = sorted(names, key=lambda o: not o.lower().startswith("y_on"))
styles = {2026: ("#2a78d6", "o", "-", "Reform 2026"), 2025: ("#eb6834", "s", "--", "Placebo 2025"),
          2024: ("#1baa7a", "^", ":", "Placebo 2024")}
fig, axes = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True)
for ax, o in zip(axes, order):
    for i, (year, (colour, marker, line, label)) in enumerate(styles.items()):
        s = d[(d.year == year) & (d.outcome == o)].sort_values("month")
        x = s.month.str[5:7].astype(int) + (i - 1) * 0.16
        ax.errorbar(x, s.coef, yerr=1.96 * s.se.fillna(0), color=colour, marker=marker, linestyle=line,
                    linewidth=1.6, markersize=4.5, elinewidth=0.8, label=label)
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.axvline(6.5, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_title(names[o], fontsize=10, loc="left")
    ax.set_ylabel("Percentage points", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
axes[0].legend(frameon=False, fontsize=8, ncol=3)
fig.tight_layout()
fig.savefig(RES / "fig3_years_monthly.png", dpi=300)
