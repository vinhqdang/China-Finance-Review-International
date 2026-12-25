"""Stage 6 (EXPLORATORY): incumbent-ST sample and 2026-minus-2025 differences of triple differences.

Run from the repository root:  python3 code/06_exploratory.py   (after 03, 04, 05)

Nothing here is pre-specified. Every output is labelled EXPLORATORY.

(1) Incumbent sample. ST stocks (MT and GT) are kept only if ST on the first day of the window and still ST on the
    freeze date: 2026 = ST on 2026-01-05 and on 2026-07-03; placebo = ST on 2025-01-06 and on 2025-07-04.
    Controls (MC, GC) are unchanged. Runs H1, H5, H2 (all k, bootstrap k1-k10 and k1-k20), H3, H4 and the weekly
    event study with lead tests (2026), and H1, H2, H5 for the 2025 placebo analogue.
(2) Differences of triple differences: TD_2026(k) - TD_2025(k) for H2 and the H1 outcomes, for the main and the
    incumbent samples. The bootstrap resamples stocks with replacement within group (MT, MC, GT, GC), independently
    within each year, 2000 draws, seed 20260706. For H1 the statistic is the triple difference of stock-level
    post-minus-pre means (an approximation to the day-level Model A coefficient, which is also reported).

Outputs (results/)
  exploratory_incumbent_regressions.csv   Model A-type rows, column `sample` (incumbent 2026 / incumbent placebo 2025)
  exploratory_incumbent_bootstrap.csv     H2 contrasts k1-k10, k1-k20 (incumbent 2026 and placebo)
  exploratory_incumbent_event_study.csv   weekly coefficients (incumbent 2026)
  exploratory_incumbent_event_wald.csv    lead tests (incumbent 2026)
  exploratory_incumbent_counts.csv        stock and stock-day counts, incumbent vs full sample
  exploratory_year_difference.csv         2026 minus 2025 triple differences, main and incumbent samples
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "05_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

DATA, RESULTS = an.DATA, an.RESULTS
GROUPS = an.GROUPS
LABEL = "EXPLORATORY"
SEED = an.SEED
B = an.N_BOOT
H1_OUT, H5_OUT, H2_KS = an.H1_OUT, an.H5_OUT, an.H2_KS
PAIRS = [(1, 10), (1, 20)]

SP = pd.read_csv(DATA / "st_spells.csv", dtype=str)


def st_codes_on(day: str) -> set:
    m = (SP["start"] <= day) & (SP["end"] >= day)
    return set(SP.loc[m, "code"])


def incumbents(first_day: str, freeze_day: str, codes_pool) -> set:
    """ST on both dates (spells as in 03_panel.py: start <= day <= end)."""
    return st_codes_on(first_day) & st_codes_on(freeze_day) & set(codes_pool)


def restrict_incumbent(d: pd.DataFrame, inc: set) -> pd.DataFrame:
    """Keep all controls (MC, GC); keep MT/GT only if incumbent."""
    keep = d["group"].isin(["MC", "GC"]) | d["code"].isin(inc)
    return d[keep].copy()


def boot_tri(delta: pd.DataFrame, grp: pd.Series, rng) -> np.ndarray:
    """(B, K) bootstrap draws of the stock-level triple difference, resampling within group."""
    delta = delta.dropna()
    grp = grp.loc[delta.index]
    D = delta.values
    gi = {g: np.where(grp.values == g)[0] for g in GROUPS}
    means = {}
    for g in GROUPS:
        draws = rng.integers(0, len(gi[g]), size=(B, len(gi[g])))
        means[g] = D[gi[g]][draws].mean(axis=1)
    return (means["MT"] - means["MC"]) - (means["GT"] - means["GC"])


def tri(delta: pd.Series, grp: pd.Series) -> float:
    """Triple difference with group labels aligned to the (non-missing) stock index."""
    delta = delta.dropna()
    return an.triple(delta, grp.loc[delta.index])


def pct_p(x: np.ndarray):
    lo, hi = np.percentile(x, [2.5, 97.5])
    p = min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))
    return float(lo), float(hi), float(p)


def h2_block(rows, boots, L, label, sample, rng):
    """H2 regressions (all k) and bootstrap contrasts for one long ln var table."""
    an.h2_regs(rows, L, f"{label} H2", "Model A on ln var (stock x period)", ks=H2_KS, sample=sample, label=LABEL)
    delta, grp = an.h2_delta(L, ks=H2_KS)
    ks = list(delta.columns)
    point = {k: tri(delta[k], grp) for k in ks}
    draws = boot_tri(delta, grp, rng)
    for k1, k2 in PAIRS:
        i1, i2 = ks.index(k1), ks.index(k2)
        c = draws[:, i1] - draws[:, i2]
        lo, hi, p = pct_p(c)
        boots.append({"sample": sample, "label": LABEL, "contrast": f"k{k1} - k{k2}",
                      "coef": point[k1] - point[k2], "boot_se": float(c.std(ddof=1)),
                      "ci_lo_2.5": lo, "ci_hi_97.5": hi, "boot_p_two_sided": p, "B": B,
                      "n_stocks": int(len(delta.dropna())), "triple_point_k1": point[k1], "triple_point_k2": point[k2]})


def counts_row(sample, d):
    rec = []
    for g in ["MT", "MC", "GT", "GC"]:
        x = d[d["group"] == g]
        rec.append({"sample": sample, "group": g, "stocks": int(x["code"].nunique()),
                    "stock_days": int(len(x))})
    return rec


def main():
    rng = np.random.default_rng(SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rv = pd.read_parquet(DATA / "rv_daily_2026.parquet")
    rv["code"] = rv["code"].astype(str)
    rv["date_s"] = pd.to_datetime(rv["date"]).dt.strftime("%Y-%m-%d")
    rv["rv_sqrt"] = np.sqrt(rv["rv_off"])
    rv = rv[["code", "date_s", "rv_sqrt"]].drop_duplicates(["code", "date_s"])
    intr = pd.read_parquet(DATA / "intraday_2026.parquet")
    intr["code"] = intr["code"].astype(str)

    p26 = an.prep(an.load_panel("panel_2026"), 2026, rv)
    p25 = an.prep(an.load_panel("panel_2025"), 2025, None)
    st_pool26 = set(p26.loc[p26["group"].isin(["MT", "GT"]), "code"])
    st_pool25 = set(p25.loc[p25["group"].isin(["MT", "GT"]), "code"])
    inc26 = incumbents("2026-01-05", "2026-07-03", st_pool26)
    inc25 = incumbents("2025-01-06", "2025-07-04", st_pool25)
    pi26 = restrict_incumbent(p26, inc26)
    pi25 = restrict_incumbent(p25, inc25)

    # ---------------- counts
    cnt = counts_row("full matched 2026", p26) + counts_row("incumbent 2026", pi26) \
        + counts_row("full matched 2025 placebo", p25) + counts_row("incumbent 2025 placebo", pi25)
    pd.DataFrame(cnt).to_csv(RESULTS / "exploratory_incumbent_counts.csv", index=False)
    print("incumbent 2026 MT/GT stocks:", int(pi26[pi26.group == "MT"].code.nunique()),
          int(pi26[pi26.group == "GT"].code.nunique()), "of", len(st_pool26), "ST stocks (MT+GT in sample)")
    print("incumbent 2025 MT/GT stocks:", int(pi25[pi25.group == "MT"].code.nunique()),
          int(pi25[pi25.group == "GT"].code.nunique()), "of", len(st_pool25))

    rows, boots, ev_rows, wald_rows = [], [], [], []
    S26, S25 = "incumbent 2026", "incumbent 2025 placebo"

    # ---------------- 2026 incumbent: H1, H5
    for y in H1_OUT + H5_OUT:
        an.run(rows, "Incumbent H1/H5", "Model A", y, pi26, ["st_main_post"], sample=S26, label=LABEL)

    # ---------------- 2026 incumbent: H2 (+ bootstrap)
    L_i26 = an.h2_long(pi26, "ret", 2026)
    h2_block(rows, boots, L_i26, "Incumbent 2026", S26, rng)

    # ---------------- 2026 incumbent: H3
    E = an.h3_events(pi26)
    Ew = E[E["window_ok"]]
    for y in ["y_on_w", "y_nd_w", "y_cum_w"]:
        an.run(rows, "Incumbent H3", "Model A on event sample", y, Ew, ["st_main_post"], sample=S26, label=LABEL)
    ev_counts = (Ew.groupby(["group", "period", "direction"]).size().rename("events_in_window").reset_index())
    ev_counts.assign(sample=S26, label=LABEL).to_csv(RESULTS / "exploratory_incumbent_h3_events.csv", index=False)

    # ---------------- 2026 incumbent: H4
    F_all = an.h4_triggers(intr, pi26, level=True, exclude=True)
    F = F_all[F_all["kept"]]
    Fr = F[F["reach"].notna()]
    an.run(rows, "Incumbent H4", "Model A (LPM) on trigger sample", "reach", Fr, ["st_main_post"], sample=S26, label=LABEL)
    an.run(rows, "Incumbent H4 exploratory", "Model A + trigger-bar FE (EXPLORATORY)", "reach", Fr, ["st_main_post"],
           fe=an.FE_MAIN + ["trig_time"], sample=S26, label=LABEL)
    tr = (F.groupby(["group", "period", "direction"]).agg(triggers=("reach", "size"), reach_rate=("reach", "mean"))
          .reset_index())
    tr.assign(sample=S26, label=LABEL).to_csv(RESULTS / "exploratory_incumbent_h4_triggers.csv", index=False)

    # ---------------- 2026 incumbent: weekly event study with lead tests
    an.event_study(ev_rows, wald_rows, pi26, H1_OUT + H5_OUT, "Incumbent event study 2026")

    # ---------------- 2025 placebo incumbent: H1, H5, H2 (+ bootstrap)
    for y in ["abs_ret_w", "range_w"]:
        an.run(rows, "Incumbent placebo H1", "Model A, pseudo-event 2025-07-07", y, pi25, ["st_main_post"],
               sample=S25, label=LABEL)
    pi25f = an.fixed_limit_flags(pi25)  # touch/limit with true limits (5% MT throughout)
    for y in [o for o in H5_OUT if o not in ("touch_any", "limit_close")]:
        an.run(rows, "Incumbent placebo H5", "Model A, pseudo-event 2025-07-07", y, pi25, ["st_main_post"],
               sample=S25, label=LABEL)
    for y in ["touch_any", "limit_close"]:
        an.run(rows, "Incumbent placebo H5 (supplementary)", "Model A, limits 5% MT throughout", y, pi25f,
               ["st_main_post"], sample=S25, label=LABEL)
    L_i25 = an.h2_long(pi25, "ret", 2025)
    h2_block(rows, boots, L_i25, "Incumbent placebo 2025", S25, rng)

    reg = pd.DataFrame(rows)
    reg.to_csv(RESULTS / "exploratory_incumbent_regressions.csv", index=False)
    pd.DataFrame(boots).to_csv(RESULTS / "exploratory_incumbent_bootstrap.csv", index=False)
    es = pd.DataFrame(ev_rows)
    es["label"] = LABEL
    es.to_csv(RESULTS / "exploratory_incumbent_event_study.csv", index=False)
    pd.DataFrame(wald_rows).assign(label=LABEL).to_csv(RESULTS / "exploratory_incumbent_event_wald.csv", index=False)

    # ---------------- 2026 minus 2025 differences of triple differences (main and incumbent samples)
    diffs = []
    diffs += year_diff("main", p26, p25, L26=an.h2_long(p26, "ret", 2026), L25=an.h2_long(p25, "ret", 2025),
                       rng=rng)
    diffs += year_diff("incumbent", pi26, pi25, L26=L_i26, L25=L_i25, rng=rng)
    main_reg = pd.read_csv(RESULTS / "regressions.csv")
    diffs += fe_year_diffs("main", main_reg, [
        ("H1/H5 main", "Placebo 2025 H1", ["abs_ret_w", "range_w"]),
        ("H2 main", "Placebo 2025 H2", [f"lnvar_k{k}" for k in H2_KS])])
    diffs += fe_year_diffs("incumbent", reg, [
        ("Incumbent H1/H5", "Incumbent placebo H1", ["abs_ret_w", "range_w"]),
        ("Incumbent 2026 H2", "Incumbent placebo 2025 H2", [f"lnvar_k{k}" for k in H2_KS])])
    pd.DataFrame(diffs).to_csv(RESULTS / "exploratory_year_difference.csv", index=False)

    print(pd.DataFrame(boots)[["sample", "contrast", "coef", "ci_lo_2.5", "ci_hi_97.5", "boot_p_two_sided"]].round(3)
          .to_string())
    print(reg[["sample", "table", "outcome", "term", "coef", "se", "p", "N", "n_stocks"]].round(3).to_string())
    if an.ERRORS:
        print("ERRORS:", an.ERRORS, file=sys.stderr)


def year_diff(sample_name, d26, d25, L26, L25, rng):
    """2026 minus 2025 triple differences, for H2 (all k) and the H1 outcomes."""
    out = []
    # H2: stock-level post-minus-pre ln var; independent stock resampling within each year
    dl26, g26 = an.h2_delta(L26, ks=H2_KS)
    dl25, g25 = an.h2_delta(L25, ks=H2_KS)
    t26 = {k: tri(dl26[k], g26) for k in H2_KS}
    t25 = {k: tri(dl25[k], g25) for k in H2_KS}
    b26 = boot_tri(dl26, g26, rng)
    b25 = boot_tri(dl25, g25, rng)
    ks26, ks25 = list(dl26.columns), list(dl25.columns)
    for k in H2_KS:
        diff_b = b26[:, ks26.index(k)] - b25[:, ks25.index(k)]
        lo, hi, p = pct_p(diff_b)
        out.append({"sample": sample_name, "block": "H2", "outcome": f"lnvar_k{k}", "label": LABEL,
                    "tri_2026": t26[k], "tri_2025_placebo": t25[k], "diff_2026_minus_2025": t26[k] - t25[k],
                    "boot_se": float(diff_b.std(ddof=1)), "ci_lo_2.5": lo, "ci_hi_97.5": hi,
                    "boot_p_two_sided": p, "B": B, "n_stocks_2026": int(dl26[k].notna().sum()),
                    "n_stocks_2025": int(dl25[k].notna().sum())})
    # H1: stock-level mean triple difference (bootstrap statistic); FE Model A coefficients reported alongside
    for y in ["abs_ret_w", "range_w"]:
        s26 = an.stock_delta(d26, y).to_frame(y)
        s25 = an.stock_delta(d25, y).to_frame(y)
        g26_ = d26.groupby("code")["group"].first()
        g25_ = d25.groupby("code")["group"].first()
        tp26 = tri(s26[y], g26_)
        tp25 = tri(s25[y], g25_)
        bb26 = boot_tri(s26, g26_, rng)[:, 0]
        bb25 = boot_tri(s25, g25_, rng)[:, 0]
        diff_b = bb26 - bb25
        lo, hi, p = pct_p(diff_b)
        out.append({"sample": sample_name, "block": "H1 (stock-level means)", "outcome": y, "label": LABEL,
                    "tri_2026": tp26, "tri_2025_placebo": tp25, "diff_2026_minus_2025": tp26 - tp25,
                    "boot_se": float(diff_b.std(ddof=1)), "ci_lo_2.5": lo, "ci_hi_97.5": hi,
                    "boot_p_two_sided": p, "B": B, "n_stocks_2026": int(len(s26)), "n_stocks_2025": int(len(s25))})
    return out


def fe_year_diffs(sample_name, reg, specs):
    """Model A coefficient differences, 2026 minus 2025 placebo. Normal approximation: the two years are
    independent samples, so var = se26^2 + se25^2. No bootstrap for these rows."""
    out = []
    for t26, t25, outcomes in specs:
        for y in outcomes:
            a = reg[(reg.table == t26) & (reg.outcome == y) & (reg.term == "st_main_post")]
            b = reg[(reg.table == t25) & (reg.outcome == y) & (reg.term == "st_main_post")]
            if a.empty or b.empty:
                continue
            c26, s26_ = float(a.coef.iloc[0]), float(a.se.iloc[0])
            c25, s25_ = float(b.coef.iloc[0]), float(b.se.iloc[0])
            d = c26 - c25
            se = float(np.sqrt(s26_ ** 2 + s25_ ** 2))
            out.append({"sample": sample_name, "block": "Model A FE (normal approx)", "outcome": y,
                        "label": LABEL, "tri_2026": c26, "tri_2025_placebo": c25, "diff_2026_minus_2025": d,
                        "boot_se": se, "ci_lo_2.5": d - 1.96 * se, "ci_hi_97.5": d + 1.96 * se,
                        "boot_p_two_sided": float(2 * (1 - __import__("scipy.stats", fromlist=["norm"]).norm.cdf(abs(d / se)))),
                        "B": np.nan, "n_stocks_2026": int(a.n_stocks.iloc[0]), "n_stocks_2025": int(b.n_stocks.iloc[0])})
    return out


if __name__ == "__main__":
    main()
