"""Build the anonymised supplementary material (Word) from the result tables."""
import pandas as pd

from build import (RES, STARS, TITLE, YEARS, between, build, cell, fmt, md_table, num, pnum, single, stars, table_robustness, versus_mean, Y)


def s1():
    a = pd.read_csv(RES / "rev2_attrition.csv")
    a = a[(a.group == "MT") & (a.year == 2026)].set_index(["quantity", "period"]).value
    rows = []
    for lab, q in [("Stock-days", "stock_days"), ("Large-move events", "events"), ("Of which closing at the limit", "limit_close_events"),
                   ("Stock-days dropped: fewer than five following trading days", "stock_days_dropped_no_t5"),
                   ("Events dropped for the same reason", "events_dropped_no_t5"),
                   ("Events with five following trading days", "events_with_t5_room"),
                   ("Events with complete five-day windows", "events_complete_window"),
                   ]:
        rows.append([lab] + [f"{int(a[(q, p)]):,}" for p in ("pre", "post")])
    n = pd.read_csv(RES / "rev3_event_n.csv")
    reg = n[n.table == "regression"].set_index("year")
    n = n[n.table == "events"]
    g = n[(n.year == 2026) & (n.group == "MT")].set_index("period")
    rows.insert(3, ["Events with a valid next opening price in the same estimation period (main sample)"]
                + [f"{int(g.n_events[q]):,}" for q in ("pre", "post")])
    e = pd.read_csv(RES / "rev2_all_events.csv")
    t = md_table("Table S1. Treated observations in 2026", ["Quantity", "Before", "After"], rows,
                 "Main-board risk-warning stocks. The main estimates use the events in the fourth row; later rows show the five-day sample of the design note. The five-day condition first drops the "
                 "last five trading days of each period; windows interrupted by a suspension are then incomplete.")
    rows = []
    for y in (2026, 2025, 2024):
        r = [str(y)]
        for smp in ("old window sample (H3)", "all events with valid next open"):
            x = e[(e.year == y) & (e["sample"] == smp) & e.outcome.str.startswith("y_on_w")].iloc[0]
            r.append(f"{num(x.estimate)}{stars(x.clust_p)} ({num(x.clust_se)})")
        rows.append(r)
    t += "\n\n" + md_table("Table S1b. Overnight effect in the two event samples", ["Year", "Five-day sample", "All events"], rows, STARS)
    rows = []
    for y in YEARS:
        x = n[n.year == y].set_index(["group", "period"])
        rows.append([str(y)] + [" / ".join(f"{int(x.n_events[(q, z)]):,}" for z in ("pre", "post")) + f" ({int(max(x.n_stocks[(q, 'pre')], x.n_stocks[(q, 'post')]))})"
                                for q in ("MT", "MC", "GT", "GC")] + [str(int(reg.n_input[y] - reg.n_used[y])), f"{int(reg.n_used[y]):,}"])
    return t + "\n\n" + md_table("Table S1c. Events in the main overnight regression", ["Year", "MT", "MC", "GT", "GC", "Singletons", "Regression N"], rows,
                                 "Events before / after the event date, with the larger of the two numbers of stocks in parentheses. "
                                 "Groups as in Table 1 of the paper. Events in singleton fixed-effect cells are dropped in "
                                 "estimation. In 2026, 152 of the 153 identified treated stocks have at least one event (151 before and 144 after the event date).")


def s2():
    inc = pd.read_csv(RES / "rev2_inclusion.csv").set_index("year")
    rows = []
    for y in (2021, 2022, 2023, 2024, 2025):
        r = inc.loc[y]
        name = "balance_std_diff_2025.csv" if y == 2025 else f"rev_placebo{y}_balance_std_diff.csv"
        b = pd.read_csv(RES / name)
        b = b[b.market == "main"].set_index("feature").std_diff
        bal = [num(b["lnmv"], 2), num(b["lnprice"], 2)]
        rows.append([str(y), f"{int(r.main_st_days):,}", str(int(r.main_st_beyond_limit_days)), str(int(r.main_st_stocks_in_panel)),
                     str(int(r.growth_st_stocks_in_panel))] + bal)
    c = pd.read_csv(RES / "rev3_exchange_counts.csv").set_index(["year", "group", "exchange"]).n_stocks
    cr = [[str(y)] + [str(int(c.get((y, g, e), 0))) for g, e in (("MT", "sh"), ("MT", "sz"), ("GT", "sh"), ("GT", "sz"))] for y in YEARS]
    t2 = md_table("Table S2b. Risk-warning stocks by board", ["Year", "Shanghai main board", "Shenzhen main board", "STAR", "ChiNext"], cr,
                  "Warned stocks with at least one stock-day in the estimation panel. In 2026 the identified treated cohort has 153 stocks; one has no usable stock-day.")
    return md_table("Table S2. Placebo-year samples", ["Year", "Main-board warned stock-days", "Closes beyond 5% limit", "Main-board warned stocks",
                                                      "Growth-board warned stocks", "Size gap", "Price gap"], rows,
                    "Gaps are standardised mean differences between treated and matched main-board stocks.") + "\n\n" + t2


def s3():
    a = pd.read_csv(RES / "rev2_asymmetry.csv")
    rows = []
    vl = {"full": "Full sample", "without_spring": "Without spring", "warned_since_jan": "Warned since January"}
    sl = {"all": "", "sh": ", Shanghai", "sz": ", Shenzhen"}
    for v in vl:
        for s in sl:
            for o, ol in [("A_C1", "C1"), ("A_C2", "C2")]:
                x = a[(a.variant == v) & (a["sample"] == s) & (a.outcome == o)]
                assert len(x) == 1
                x = x.iloc[0]
                na = pd.isna(x.pooled_minus_mean)
                rows.append([f"{vl[v]}{sl[s]}: {ol}", f"{num(x.b_2026)} ({num(x.se_2026)})",
                             "n.e." if na else f"{num(x.pooled_minus_mean)} ({num(x.pooled_se)})",
                             "n.e." if na else num(x.pooled_p), num(x.between_p) if pd.notna(x.between_p) else "n.e."])
    return md_table("Table S3. Upward minus downward carry-over", ["Sample and measure", "2026", "2026 minus placebo mean", "Clustered p", "Prediction test p"],
                    rows, "The outcome is the upward part of the measure minus its downward part, on the same stock-days. Standard errors in "
                    "parentheses. n.e.: not estimable, because no STAR risk-warning stock is available in some placebo years. The Shanghai "
                    "prediction test uses only the years that can be estimated.")


def s4():
    h = pd.read_csv(RES / "rev3_holm_between.csv")
    names = {"range_w": "Intraday range", "limit_close": "Closes at limit", "C1": "C1", "C2": "C2",
             "y_on_all_w": "Overnight after large move", "A_C1": "Upward minus downward, C1", "A_C2": "Upward minus downward, C2"}
    vn = {"full": "Full sample", "without_spring": "Without spring", "warned_since_jan": "Warned since January"}
    rows = []
    for q in h.to_dict("records"):
        rows.append([f"{vn[q['variant']]}: {names[q['outcome']]}", num(q["diff"]), pnum(q["p_between"], 4), pnum(q["p_between_holm"], 4),
                     pnum(q["p_pooled_contrast"], 4), pnum(q["p_pooled_holm"], 4)])
    t = md_table("Table S4a. 2026 against the placebo years: raw and Holm-adjusted p-values",
                 ["Sample and outcome", "2026 minus placebo mean", "Prediction test: raw", "Adjusted", "Clustered: raw", "Adjusted"], rows,
                 "Families: five outcomes in each sample, and the two directional tests. If the 15 prediction tests of the three samples form one "
                 "family, only C1 without spring stays below 5% (H15).")
    h15 = pd.read_csv(RES / "rev4_holm15.csv")
    lo = h15[h15.p_holm_15 < 0.05]
    assert len(lo) == 1 and (lo.variant.iloc[0], lo.outcome.iloc[0]) == ("without_spring", "C1")
    lc = h15[h15.outcome == "limit_close"].set_index("variant").p_holm_15
    t = t.replace("H15", f"adjusted p = {pnum(lo.p_holm_15.iloc[0])}; limit closes: {pnum(lc['full'])} in the full sample, "
                  f"{pnum(lc['without_spring'])} without spring and {pnum(lc['warned_since_jan'])} warned since January")
    w = pd.read_csv(RES / "rev3_holm_2026.csv")
    wn = {"C1": "C1", "C2": "C2", "C3": "overnight share of variance", "abs_ret_w": "absolute return", "range_w": "intraday range",
          "rv_sqrt_w": "realised volatility", "log_turnover_w": "log turnover", "ln_amihud_w": "log Amihud ratio",
          "zero_range": "no price range", "touch_any": "touches limit", "limit_close": "closes at limit",
          "y_on_all_w": "overnight return (all events)", "y_nd_w": "next-day return", "y_cum_w": "five-day return"}
    fam = {"P": "carry-over", "H1": "volatility", "H5": "trading", "H3": "continuation"}
    w = w[w.family.isin(fam)]
    rows = [[f"2026 {fam[q.family]}: {wn[q.label]}", num(q.coef), pnum(q.p_raw, 4), pnum(q.p_holm, 4)] for q in w.itertuples()]
    e = pd.read_csv(RES / "rev2_holm_earnings.csv")
    e = e[e.family.str.startswith("earnings main")]
    en = {"lead": "signed overnight return after the announcement", "limit": "limit close", "abs_ON0": "absolute overnight return",
          "abs_ID0": "absolute intraday return", "share": "share of the four-day absolute move"}
    rows += [["Earnings forecasts: " + en[q.outcome], num(q.coef), pnum(q.p_raw, 4), pnum(q.p_holm, 4)] for q in e.itertuples()]
    return t + "\n\n" + md_table("Table S4b. Estimates for 2026 and earnings-forecast test", ["Family and outcome", "Estimate", "Raw p", "Adjusted p"], rows,
                    "Clustered standard errors. The next-day and five-day returns are defined only for events with complete five-day windows. "
                    "The earnings-forecast test compares main-board warned and non-warned stocks, July with January, 2026 with "
                    "2025; the share is the absolute move on the announcement day divided by the sum of absolute moves over four days.")


def s5():
    h = pd.read_csv(RES / "rev3_honest.csv")
    lab = [("y_on_all_w", "Overnight after large move"), ("C1", "C1"), ("C1_up", "C1, upward moves"), ("C2", "C2"), ("limit_close", "Closes at limit")]
    assert not h[h.kind == "relative_magnitudes"].at_edge.astype(bool).any()
    out = []
    for pre, title in [("a", "2026"), ("b", "2026 minus the placebo mean")]:
        rows = []
        for o, l in lab:
            for cv, cl in (("stock", "stock"), ("twoway", "stock and date")):
                x = h[(h.series == pre) & (h.outcome == o) & (h["cov"] == cv)]
                r = [f"{l}; {cl}"]
                for m in (0, 0.25, 0.5, 1, 1.5):
                    z = x[(x.kind == "relative_magnitudes") & (x.Mbar == m)]
                    assert len(z) == 1
                    r.append(f"[{num(z.lb.iloc[0], 2)}, {num(z.ub.iloc[0], 2)}]")
                rows.append(r + [num(x[x.kind == "breakdown_Mbar"].value.iloc[0], 2)])
        out.append(md_table(f"Table S5{pre}. Sensitivity to non-parallel trends: {title}",
                            ["Outcome; clustering", "M = 0", "M = 0.25", "M = 0.5", "M = 1", "M = 1.5", "Breakdown"], rows,
                            "Robust 95% confidence sets for the average effect in July to December under the relative-magnitudes restriction: "
                            "M bounds post-reform violations of parallel trends relative to the largest violation between consecutive "
                            "pre-reform months. Monthly coefficients with June as reference; the five pre-reform coefficients of the overnight measure in 2026 are jointly insignificant (p = 0.50, or 0.48 with two-way clustering); those of its difference from the placebo mean give p = 0.046 and 0.084. Breakdown: the smallest M at which the set includes "
                            "zero. The search region was widened until both end points lay inside it for every set; doubling the number of grid points "
                            "to 2,000 changed no end point by more than MAXCHG. No covariance matrix needed adjustment to be positive semidefinite."))
    x = h[h.kind == "relative_magnitudes"]
    chg = max((x.lb - x.lb_2000).abs().max(), (x.ub - x.ub_2000).abs().max())
    assert not h.psd_adjusted.astype(bool).any()
    import math
    return "\n\n".join(out).replace("MAXCHG", f"{math.ceil(chg * 1000) / 1000:.3f}")


VL = {"full": "Full sample", "without_spring": "Without spring", "warned_since_jan": "Warned since January"}


def s6():
    v = pd.read_csv(RES / "rev2_variance_levels.csv")
    v = v[v.block.fillna("").str.startswith("levels")]
    rows = []
    for o, l in [("v_on", "Overnight variance"), ("v_id", "Intraday variance"), ("cov2", "Twice the covariance"), ("v_cc", "Close-to-close variance")]:
        r = [l]
        for y in (2026, 2025, 2024):
            x = v[(v.year == y) & (v.outcome == o)].iloc[0]
            r.append(f"{num(x.estimate, 2)}{stars(x.clust_p)} ({num(x.clust_se, 2)})")
        rows.append(r)
    t = md_table("Table S6. Components of daily variance in levels", ["Component", "2026", "2025", "2024"], rows,
                 "Triple difference on stock-by-period variances of percentage returns; the first three rows add up to the fourth. " + STARS)
    lv = pd.read_csv(RES / "rev3_logvr.csv")
    assert set(lv.B) == {1999}
    bl = pd.read_csv(RES / "rev3_between_logvr.csv")
    rows, rows2 = [], []
    for v in VL:
        for k in (2, 3, 5, 10, 20):
            q = lv[(lv.variant == v) & (lv.k == k)].set_index("year")
            r = [f"{VL[v]}: {k}"] + [num(q.logVR_effect[y], 2) for y in YEARS]
            z = q.loc[2026]
            rows.append(r + [f"[{num(z['joint_lo_maxt95'], 2)}, {num(z['joint_hi_maxt95'], 2)}]"])
            m = bl[(bl.variant == v) & (bl.k == k)].iloc[0]
            loo = [m[f"loo_p_omit{y}"] for y in YEARS[:-1]]
            rows2.append([f"{VL[v]}: {k}", num(m.placebo_mean, 2), pnum(m.mean_p), f"{int(m.n_same_sign)} of 5", pnum(m.between_p),
                          f"{pnum(min(loo))} to {pnum(max(loo))}"])
    return (t + "\n\n" + md_table("Table S7a. Effect on the log variance ratio", ["Sample: horizon"] + [str(y) for y in YEARS] + ["2026 joint 95%"], rows,
                                  "Effect on log k-day variance less the effect on log one-day variance. Joint interval across horizons from 1,999 bootstrap draws.")
            + "\n\n" + md_table("Table S7b. Recurrence of the log variance-ratio effect and historical prediction test",
                                ["Sample: horizon", "Placebo mean", "p (mean = 0)", "Same sign as 2026", "Prediction test p", "Leave one year out: p"], rows2,
                                "The last column gives the range of the prediction-test p-value when each placebo year is omitted in turn."))


def s8():
    rows = []
    for l, o in [("Realised volatility", "rv_sqrt_w"), ("Log turnover", "log_turnover_w"), ("Log Amihud ratio", "ln_amihud_w"),
                 ("No price range", "zero_range"), ("Touches limit", "touch_any")]:
        pl = "n.a." if o == "rv_sqrt_w" else cell("Placebo 2025 H5 (supplementary)" if o == "touch_any" else "Placebo 2025 H5", o)
        rows.append([l, cell("H1/H5 main", o), pl])
    return md_table("Table S8. Other volatility and trading outcomes", ["Outcome", "Reform 2026", "Placebo 2025"], rows,
                    "Triple-difference estimates. " + STARS)


def s10():
    d = pd.read_csv(RES / "rev3_loo.csv")
    re = pd.read_csv(RES / "rev3_random_effects.csv")
    rows = []
    for v in VL:
        for o, l in [("limit_close", "Closes at limit"), ("y_on_all_w", "Overnight after large move"), ("C1", "C1"), ("C1_up", "C1, upward moves"),
                     ("C1_dn", "C1, downward moves"), ("C2", "C2"), ("range_w", "Intraday range"), ("abs_ret_w", "Absolute return")]:
            x = d[(d.variant == v) & (d["sample"] == "all") & (d.outcome == o)].set_index("omitted").p
            z = re[(re.variant == v) & (re.outcome == o)]
            assert len(z) == 1
            rows.append([f"{VL[v]}: {l}"] + [pnum(x[q]) for q in ("none", "2021", "2022", "2023", "2024", "2025")] + [pnum(z.p_df4_reml.iloc[0])])
    return md_table("Table S10. Historical prediction test: leaving out one placebo year, and random effects",
                    ["Sample: outcome", "All five", "Omit 2021", "Omit 2022", "Omit 2023", "Omit 2024", "Omit 2025", "Random effects"], rows,
                    "Unadjusted p-values. Omitting a year leaves 3 degrees of freedom. The last column uses a random-effects model in which each "
                    "annual estimate has its own sampling variance and the between-year variance is estimated by restricted maximum likelihood "
                    "(4 degrees of freedom); the Paule–Mandel estimator gives the same decisions at 5%.")


def s11():
    m = pd.read_csv(RES / "rev5_age_means.csv")
    m = m[(m.group == "MT")]
    if "version" in m:
        m = m[m.version == "with_age_at_freeze"]
    assert not m.duplicated(["year", "period", "bin"]).any()
    bins = ["0-20", "21-40", "41-60", "61-120", ">120"]
    rows = []
    for b in bins:
        r = [b.replace("-", "–").replace(">", "Over ")]
        for per in ("pre", "post"):
            for col, wt, k, dec in [("mean_limit_close", "n_days", 100, 1), ("mean_y_on_all_w", "n_events", 1, 2)]:
                for yy in ([2021, 2022, 2023, 2024, 2025], [2026]):
                    x = m[(m.bin == b) & (m.period == per) & m.year.isin(yy) & (m[wt] > 0)]
                    r.append(num((x[col] * x[wt]).sum() / x[wt].sum() * k, dec) if x[wt].sum() else "–")
        rows.append(r)
    cnt = []
    for b in bins:
        r = [b.replace("-", "–").replace(">", "Over ")]
        for per in ("pre", "post"):
            for yy in ([2021, 2022, 2023, 2024, 2025], [2026]):
                x = m[(m.bin == b) & (m.period == per) & m.year.isin(yy)]
                r.append(f"{int(x.n_days.sum()):,} / {int(x.n_events.sum()):,}")
        cnt.append(r)
    t = md_table("Table S11a. Limit closes and overnight continuation by time since the warning, treated stocks",
                 ["Trading days since warning", "Limit closes before, placebo", "Before, 2026", "Overnight before, placebo", "Before, 2026",
                  "Limit closes after, placebo", "After, 2026", "Overnight after, placebo", "After, 2026"], rows,
                 "Limit closes as % of stock-days; signed overnight return after large moves in %. Placebo columns pool 2021–2025. Cells with few "
                 "observations (Table S11c) are not informative. Before the event, days are counted from the start of the warning in force on that day. "
                 "From the event on, they are counted from the start of the warning in force on the freeze date and rise by one each trading day, whatever "
                 "happens to the warning later: stocks whose warning is removed or imposed again keep this count, and days without trading are "
                 "counted, so no information from after the freeze date is used. Warnings already in force when the announcement record begins are counted as over 120 days.")
    c5 = pd.read_csv(RES / "rev5_age_counts.csv")
    c5 = c5[(c5.year == 2026) & (c5.group == "MT")].iloc[0]
    d = pd.read_csv(RES / "rev5_age_ddd.csv")
    chk = d[(d.table == "summary") & (d.outcome == "limit_close") & (d.version == "with_age_bins")].iloc[0]
    rows = []
    for o, l in [("limit_close", "Closes at limit"), ("y_on_all_w", "Overnight after large move"), ("C1", "C1")]:
        for v, vl in [("baseline", "baseline"), ("with_age_at_freeze", "with controls")]:
            s = d[(d.table == "summary") & (d.outcome == o) & (d.version == v)].iloc[0]
            y = d[(d.table == "single-year") & (d.outcome == o) & (d.version == v) & (d.year.astype(str) == "2026")].iloc[0]
            rows.append([f"{l}, {vl}", fmt(y), num(s.placebo_mean), pnum(s.mean_p), f"{int(s.n_same_sign)} of 5", pnum(s.between_p)])
    return t + "\n\n" + md_table("Table S11b. Triple difference controlling for time since the warning",
                                 ["Outcome", "2026", "Placebo mean", "p (mean = 0)", "Same sign as 2026", "Prediction test p"], rows,
                                 "Controls: indicators for the bins of Table S11a, separately for main-board and growth-board warned stocks. "
                                 f"In 2026 the warning of {int(c5.n_interrupted)} of {int(c5.n_post_stocks)} treated stocks was interrupted after the event and {int(c5.n_reset_stocks)} was warned again; "
                                 f"restarting the count at a new warning gives {num(chk.b2026)} for limit closes (prediction test p = {pnum(chk.between_p)}). " + STARS) + "\n\n" + md_table(
        "Table S11c. Stock-days and large-move events by time since the warning, treated stocks",
        ["Trading days since warning", "Before, placebo", "Before, 2026", "After, placebo", "After, 2026"], cnt,
        "Stock-days / events behind the means of Table S11a.")


def s12():
    d = pd.read_csv(RES / "rev3_shenzhen.csv")
    rows = []
    for o, l in [("limit_close", "Closes at limit"), ("y_on_all_w", "Overnight after large move"), ("C1", "C1"), ("C1_up", "C1, upward moves"),
                 ("C1_dn", "C1, downward moves"), ("C2", "C2"), ("range_w", "Intraday range"), ("abs_ret_w", "Absolute return")]:
        x = d[d.outcome == o]
        s = x[x.table == "single-year"].copy()
        s["y"] = s.year.astype(int)
        s = s.set_index("y").coef
        b = x[x.table == "between-year"].iloc[0]
        loo = x[(x.table == "leave-one-out") & (x.year != "omitted none")].p
        rows.append([l] + [num(s[y]) for y in YEARS] + [pnum(b.p), f"{pnum(loo.min())} to {pnum(loo.max())}"])
    return md_table("Table S12. Shenzhen main board against ChiNext",
                    ["Outcome"] + [str(y) for y in YEARS] + ["Prediction test p", "Leave one year out: p"], rows,
                    "Triple-difference estimates using Shenzhen-listed stocks only, so that treated stocks and growth-board warned stocks share one exchange in every year. "
                    "p-values are not adjusted for multiple testing.")


def s13():
    rows = []
    for l, k in [("*ST stocks", "MT *ST only"), ("ST stocks", "MT ST only"), ("Limit frequency: lowest third", "MT tercile 1"),
                 ("Limit frequency: middle third", "MT tercile 2"), ("Limit frequency: highest third", "MT tercile 3")]:
        rows.append([l.replace("*", "\\*"), cell(f"Het {k}", "limit_close"), cell(f"Het {k}", "range_w"), cell(f"H3 het {k}", "y_on_w")])
    for l, k in [("Upward moves", "up"), ("Downward moves", "down")]:
        rows.append([l, "–", "–", cell(f"H3 het {k} events", "y_on_w")])
    return md_table("Table S13. Subgroups of treated stocks specified in the design note, 2026",
                    ["Treated stocks", "Closes at limit", "Intraday range", "Overnight after large move"], rows,
                    "Triple-difference estimates with the full comparison groups. Thirds are by the share of days at the limit before the reform. "
                    "The overnight column uses events with complete five-day windows, as specified there. " + STARS)


def s14():
    d = pd.read_csv(RES / "rev4_logvr_diff.csv")
    rows = []
    for v in ("warned_since_jan", "without_spring"):
        for k in (2, 3, 5, 10, 20):
            x = d[(d.variant == v) & (d.k == k) & (d.year.astype(str) == "placebo_mean")]
            z = d[(d.variant == v) & (d.k == k) & (d.year.astype(str) == "2026")]
            assert len(x) == len(z) == 1
            x, z = x.iloc[0], z.iloc[0]
            rows.append([f"{VL[v]}: {k}", num(x.full, 2), num(x.restricted, 2), num(x["diff"], 2), f"[{num(x.lo, 2)}, {num(x.hi, 2)}]",
                         f"[{num(x.pct_lo, 2)}, {num(x.pct_hi, 2)}]", pnum(x.t_p), f"{num(z['diff'], 2)} [{num(z.lo, 2)}, {num(z.hi, 2)}]"])
    a = md_table("Table S14a. Restricted sample minus full sample: effect on the log variance ratio",
                 ["Sample: horizon", "Full, placebo mean", "Restricted, placebo mean", "Difference", "95% interval", "Percentile interval", "t test p", "Difference in 2026"],
                 rows, "Both samples are recomputed in each of 1,999 bootstrap draws with the same stock weights and date blocks; the first interval is the "
                 "estimate plus or minus 1.96 bootstrap standard errors. The t test uses the five annual differences (4 degrees of freedom). In the sample "
                 "without spring a few draws (NUNDEF at most) leave a group empty and are dropped.")
    a = a.replace("NUNDEF", str(int(d.n_undefined.max())))
    s = pd.read_csv(RES / "rev4_logvr_length_summary.csv").set_index(["version", "variant", "k"])
    rows = []
    for ver, vl in [("minobs_40", "At least 40 observations (baseline)"), ("minobs_60", "At least 60"), ("minobs_80", "At least 80"), ("minobs_100", "At least 100"),
                    ("equal_windows", "Equal numbers before and after"), ("bias_corrected", "Corrected for simulated bias"),
                    ("short_history", "Histories cut to newly warned entry dates")]:
        for v in ("full", "warned_since_jan"):
            if (ver, v, 10) not in s.index:
                continue
            r = [f"{vl}; {VL[v][0].lower() + VL[v][1:]}"]
            for k in (5, 10, 20):
                m = s.loc[(ver, v, k)]
                r += [f"{num(m.placebo_mean, 2)} ({pnum(m.mean_p, 2)})", num(m.b2026, 2)]
            rows.append(r)
    w = pd.read_csv(RES / "rev4_newly_warned.csv")
    w = w[w.group == "MT+GT"].set_index("year")
    b = md_table("Table S14b. Length of the return history and the log variance-ratio effect",
                 ["Version; sample", "5 days: placebo mean (p)", "2026", "10 days: placebo mean (p)", "2026", "20 days: placebo mean (p)", "2026"], rows,
                 f"p-values test a zero mean over the five placebo years. Newly warned stocks have a median of {int(w.median_pre_obs.min())} to {int(w.median_pre_obs.max())} "
                 f"pre-event returns, continuously warned stocks {int(w.median_pre_obs_stable.min())} to {int(w.median_pre_obs_stable.max())}, so a minimum of 60 or more "
                 "also removes most newly warned stocks and cannot by itself separate length from entry. Equal numbers: the last n returns before and the first n after "
                 "the event, n being the smaller of the two counts. Simulated bias: mean effect in 500 replications in which each stock's returns are independent "
                 "draws from its own demeaned returns, with the actual pattern of missing days; serial dependence, volatility clustering and common shocks are not reproduced. Histories cut: the pre-event history of each continuously warned "
                 "stock starts on an entry date drawn from those of the newly warned stocks of the same year; average over 200 assignments.")
    return a + "\n\n" + b


HIST = """# Historical prediction test with random effects

Annual placebo estimates are modelled as $b_y = \\mu + u_y + e_y$ with $u_y \\sim N(0,\\tau^2)$ and $e_y \\sim N(0, s_y^2)$, where $s_y$ is the clustered standard error of year *y*. The between-year variance $\\tau^2$ is estimated by restricted maximum likelihood on the five placebo years; 2026 is not used. With weights $w_y = 1/(\\hat\\tau^2 + s_y^2)$, the mean is $\\hat\\mu = \\sum w_y b_y / \\sum w_y$ and $\\mathrm{Var}(\\hat\\mu) = 1/\\sum w_y$. The statistic for a new year is

$$t_{RE} = \\frac{b_{2026} - \\hat\\mu}{\\sqrt{\\hat\\tau^2 + \\mathrm{Var}(\\hat\\mu) + s_{2026}^2}}$$

so that the between-year variance, the error in the estimated mean and the sampling error of 2026 all enter. It is compared with a *t* distribution with *J* − 1 = 4 degrees of freedom, a small-sample approximation because the between-year variance is estimated from five years; we read the test as a sensitivity analysis. For limit closes p = P4; with *J* − 2 = 3 degrees of freedom p = P3, and with the Paule–Mandel estimator of $\\tau^2$ p = PM.

# Departures from the plans

- The event definition adds closes at the rounded 5% limit price to the 4.9% threshold of the design note.
- The main overnight sample drops the five-day condition of the design note (Table S1b compares the two).
- A rule written before the 2021–2023 estimates would have labelled 2024 a year-specific shock when an outcome did not recur and 2024 did not differ significantly from 2026. It is withdrawn, because failure to reject is not evidence of similarity.
- A later rule treated sample entry as a leading explanation of the variance-ratio pattern if, among stocks warned since January, the 10-day placebo mean was less than half its full-sample size or no longer differed from zero at 5%. Both conditions were met (−0.11, p = 0.33), but neither compares the two samples directly. The rule is replaced by the test in Table S14a, under which the attenuation is described as a pattern in the estimates.
- The placebo years 2021–2024, the restricted samples and Tables S3 to S7 and S9 to S14 other than the checks named in the design note were added after the first results were known."""


DECOMP = """# Decomposition of the overnight effect

**Notation.** Event *i* belongs to group *g* (MT, MC, GT, GC), class *c* (closes at the limit or not) and period *q* (before or after). Let $\\overline{y}_{gcq}$ be the mean signed overnight return in a cell. For a reference period *r*, write each observation in group *g* and class *c* as

$$W_i^r = \\overline{y}_{gcr}, \\qquad D_i^r = y_i - W_i^r, \\qquad y_i = W_i^r + D_i^r$$

$W_i^r$ varies within a group only because the class of events changes, so its triple difference is the composition term. $D_i^r$ is the deviation from the reference mean of the same class, so its triple difference is the within term. Let $p_{gq}$ be the share of events closing at the limit, *L* and *N* the limit-close and other classes, and 0 and 1 the periods before and after. In raw means, with *r* = before, the change in group *g* is the composition term $(p_{g1}-p_{g0})(\\overline{y}_{gL0}-\\overline{y}_{gN0})$ plus the within term $p_{g1}\\Delta\\overline{y}_{gL} + (1-p_{g1})\\Delta\\overline{y}_{gN}$:

$$\\Delta \\overline{y}_g = (p_{g1}-p_{g0})(\\overline{y}_{gL0}-\\overline{y}_{gN0}) + p_{g1}\\Delta\\overline{y}_{gL} + (1-p_{g1})\\Delta\\overline{y}_{gN}$$

With *r* = after it is

$$\\Delta \\overline{y}_g = (p_{g1}-p_{g0})(\\overline{y}_{gL1}-\\overline{y}_{gN1}) + p_{g0}\\Delta\\overline{y}_{gL} + (1-p_{g0})\\Delta\\overline{y}_{gN}$$ The triple difference of each term is (MT − MC) − (GT − GC).

**Algorithm.**

1. Take all large-move events of 2026 with a valid next opening price in the same period; winsorise the signed overnight return at the 1st and 99th percentiles.
2. Compute the 16 cell means by group, class and period.
3. For *r* = before and *r* = after, compute $W_i^r$ and $D_i^r$ for every event.
4. Estimate equation (1) of the paper with $y_i$, $W_i^r$ and $D_i^r$ as dependent variables. Because the regressors are the same, the coefficients on $W_i^r$ and $D_i^r$ add up exactly to the coefficient on $y_i$.
5. Report both reference periods and their average.
6. Repeat steps 2 to 5 in 1,999 bootstrap samples of stocks, drawn with replacement within each of the four groups, and take the 2.5th and 97.5th percentiles. A sample that left one of the 16 cells empty would have been dropped; none did, so all 1,999 are used.

The largest discrepancy between the total and the sum of the two parts is below $10^{-13}$."""


def hist():
    r = pd.read_csv(RES / "rev3_random_effects.csv")
    r = r[(r.variant == "full") & (r.outcome == "limit_close")].iloc[0]
    return HIST.replace("= P4", f"= {pnum(r.p_df4_reml)}").replace("= P3", f"= {pnum(r.p_df3_reml)}").replace("= PM", f"= {pnum(r.p_df4_pm)}")


if __name__ == "__main__":
    md = (f"---\ntitle: \"Supplementary material: {TITLE}\"\n---\n\n"
          + "\n\n".join([s1(), s2(), s3(), s4(), s5(), s6(), s8(), table_robustness(), s10(), s11(), s12(), s13(), s14(), hist(), DECOMP]) + "\n")
    build(md, "supplementary_anonymised.docx", double=False)
    print("supplement built")
