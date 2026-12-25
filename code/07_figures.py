"""Figures for the manuscript, drawn from the saved result tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, lw=0.8)


e = pd.read_csv("results/event_study.csv", parse_dates=["week_start"])
e = e[(e.table == "Event study 2026") & (e.outcome == "range_w")].sort_values("week_start")
e["se"] = e["se"].fillna(0)
fig, ax = plt.subplots(figsize=(6.3, 3.0), dpi=300)
style(ax)
ax.errorbar(e.week_start, e.coef, yerr=1.96 * e.se, fmt="o", ms=3.5, color=BLUE, elinewidth=0.9, capsize=0)
ref = pd.Timestamp("2026-07-02")
ax.axvline(ref, color=INK, lw=0.8, ls="--")
ax.annotate("6 July reform", (ref, ax.get_ylim()[1]), xytext=(4, -2), textcoords="offset points", va="top", fontsize=8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_ylabel("Coefficient (percentage points)")
fig.tight_layout()
fig.savefig("results/fig1_event_study.png")

r = pd.read_csv("results/regressions.csv")
fig, ax = plt.subplots(figsize=(6.3, 3.0), dpi=300)
style(ax)
ks = [1, 2, 3, 5, 10, 20]
for table, label, colour, marker, off in [("H2 main", "Reform year 2026", BLUE, "o", -0.08),
                                          ("Placebo 2025 H2", "Placebo year 2025", ORANGE, "s", 0.08)]:
    d = r[r.table == table].drop_duplicates("k").set_index("k").loc[ks]
    x = [i + off for i in range(len(ks))]
    ax.errorbar(x, d.coef, yerr=1.96 * d.se, fmt=marker + "-", ms=4, lw=1.5, elinewidth=0.9, color=colour, label=label)
ax.set_xticks(range(len(ks)), [str(k) for k in ks])
ax.set_xlabel("Return horizon k (trading days)")
ax.set_ylabel("Effect on log variance")
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig("results/fig2_variance_horizon.png")
