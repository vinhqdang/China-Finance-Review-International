"""Composition of the large-move events behind the continuation results (added after the main analysis)."""
import importlib

import numpy as np
import pandas as pd

m = importlib.import_module("05_analysis")

p = m.prep(m.load_panel("panel_2026"), 2026, None)
E = m.h3_events(p)
W = E[E["window_ok"]].copy()
W["event_size"] = W["simple_pct"].abs()
W["total_move"] = W["event_size"] + W["y_on_w"]
W["at_limit"] = ((W["hit_up"] == 1) | (W["hit_dn"] == 1)).astype(float)
keys = set(zip(E["code"], E["cal"]))
W["first"] = [(c, k - 1) not in keys for c, k in zip(W["code"], W["cal"])]

# event indicator on every stock-day whose t+1..t+5 window lies inside the same period
p["cal"] = p["date_s"].map(m.CAL_IDX).astype(int)
p["event"] = [float((c, k) in keys) for c, k in zip(p["code"], p["cal"])]
last = {post: max(m.CAL_IDX[x] for x in m.year_days(2026, post)) for post in (0, 1)}
S = p[p["cal"] + 5 <= p["post"].map(last)].copy()

rows = []
m.run(rows, "H3 composition", "Model A, all stock-days", "event", S, ["st_main_post"])
for y in ["event_size", "total_move"]:
    m.run(rows, "H3 composition", "Model A, events", y, W, ["st_main_post"])
m.run(rows, "H3 first event in run", "Model A, first event of consecutive event days", "y_on_w",
      W[W["first"]], ["st_main_post"])
assert not m.ERRORS
pd.DataFrame(rows).to_csv(m.RESULTS / "h3_composition.csv", index=False)

means = []
for (g, post), s in S.groupby(["group", "post"]):
    e = W[(W["group"] == g) & (W["post"] == post)]
    means.append({"group": g, "period": "post" if post else "pre", "stock_days": len(s), "events": len(e),
                  "event_share": s["event"].mean(), "event_size": e["event_size"].mean(),
                  "overnight": e["y_on_w"].mean(), "total_move": e["total_move"].mean(),
                  "at_limit_events": int(e["at_limit"].sum()),
                  "overnight_at_limit": e.loc[e["at_limit"] == 1, "y_on_w"].mean(),
                  "first_events": int(e["first"].sum()), "overnight_first": e.loc[e["first"], "y_on_w"].mean()})
means = pd.DataFrame(means)
means.to_csv(m.RESULTS / "h3_composition_means.csv", index=False)
print(pd.DataFrame(rows)[["table", "outcome", "coef", "se", "p", "N"]].to_string(index=False))
print(means.round(3).to_string(index=False))
