"""Build the anonymised supplementary material (Word) from the result tables."""
import pandas as pd

from build import (RES, STARS, TITLE, YEARS, between, build, cell, fmt, md_table, num, single, stars, table_robustness, versus_mean, Y)


def s1():
    a = pd.read_csv(RES / "rev2_attrition.csv")
    a = a[(a.group == "MT") & (a.year == 2026)].set_index(["quantity", "period"]).value
    rows = []
    for lab, q in [("Stock-days", "stock_days"), ("Large-move events", "events"), ("Of which closing at the limit", "limit_close_events"),
                   ("Stock-days dropped: fewer than five following trading days", "stock_days_dropped_no_t5"),
                   ("Events dropped for the same reason", "events_dropped_no_t5"),
                   ("Events with five following trading days", "events_with_t5_room"),
                   ("Events with complete five-day windows", "events_complete_window"),
                   ("Used in the decomposition (next day not an ex-date)", "a2_sample")]:
        rows.append([lab] + [f"{int(a[(q, p)]):,}" for p in ("pre", "post")])
    e = pd.read_csv(RES / "rev2_all_events.csv")
    t = md_table("Table S1. Treated observations in 2026", ["Quantity", "Before", "After"], rows,
                 "Main-board risk-warning stocks. The main estimates use all events with a valid next opening price in the same "
                 "period; later rows show the five-day sample of the design note. The five-day condition first drops the "
                 "last five trading days of each period; windows interrupted by a suspension are then incomplete.")
    rows = []
    for y in (2026, 2025, 2024):
        r = [str(y)]
        for smp in ("old window sample (H3)", "all events with valid next open"):
            x = e[(e.year == y) & (e["sample"] == smp) & e.outcome.str.startswith("y_on_w")].iloc[0]
            r.append(f"{num(x.estimate)}{stars(x.clust_p)} ({num(x.clust_se)})")
        rows.append(r)
    return t + "\n\n" + md_table("Table S1b. Overnight effect in the two event samples", ["Year", "Five-day sample", "All events"], rows, STARS)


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
    return md_table("Table S2. Placebo-year samples", ["Year", "Main-board warned stock-days", "Closes beyond 5% limit", "Main-board warned stocks",
                                                      "Growth-board warned stocks", "Size gap", "Price gap"], rows,
                    "Gaps are standardised mean differences between treated and matched main-board stocks.")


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
    return md_table("Table S3. Upward minus downward carry-over", ["Sample and measure", "2026", "2026 minus placebo mean", "Clustered p", "Between-year p"],
                    rows, "The outcome is the upward part of the measure minus its downward part, on the same stock-days. Standard errors in "
                    "parentheses. n.e.: not estimable, because no STAR risk-warning stock is available in some placebo years. The Shanghai "
                    "between-year test uses only the years that can be estimated.")


def s4():
    h = pd.read_csv(RES / "rev2_holm.csv")
    names = {"range_w": "Intraday range", "limit_close": "Closes at limit", "C1": "C1", "C2": "C2",
             "y_on_w": "Overnight after large move (five-day sample)", "A_C1": "Upward minus downward, C1", "A_C2": "Upward minus downward, C2"}
    rows = [[("Cross-year: " if r.family.startswith("cross") else "Direction: ") + names[r.outcome], num(r.coef), num(r.p_raw_clustered, 4),
             num(r.p_holm_clustered, 4)] for r in h.itertuples()]
    w = pd.read_csv(RES / "rev_holm.csv")
    wn = {"C1": "C1", "C2": "C2", "C3": "overnight share of variance", "abs_ret_w": "absolute return", "range_w": "intraday range",
          "rv_sqrt_w": "realised volatility", "log_turnover_w": "log turnover", "ln_amihud_w": "log Amihud ratio",
          "zero_range": "no price range", "touch_any": "touches limit", "limit_close": "closes at limit",
          "y_on_w": "overnight return (five-day sample)", "y_nd_w": "next-day return", "y_cum_w": "five-day return"}
    fam = {"P": "carry-over", "H1": "volatility", "H5": "trading", "H3": "continuation"}
    w = w[w.family.isin(fam)]
    rows += [[f"2026 {fam[r.family]}: {wn[r.label]}", num(r.coef), num(r.p_raw, 4), num(r.p_holm, 4)] for r in w.itertuples()]
    e = pd.read_csv(RES / "rev2_holm_earnings.csv")
    e = e[e.family.str.startswith("earnings main")]
    en = {"lead": "signed overnight return after the announcement", "limit": "limit close", "abs_ON0": "absolute overnight return",
          "abs_ID0": "absolute intraday return", "share": "share of the four-day absolute move"}
    rows += [["Earnings forecasts: " + en[r.outcome], num(r.coef), num(r.p_raw, 4), num(r.p_holm, 4)] for r in e.itertuples()]
    return md_table("Table S4. Raw and Holm-adjusted p-values", ["Family and outcome", "Estimate", "Raw p", "Adjusted p"], rows,
                    "Families: five cross-year contrasts (2026 minus placebo mean, full sample), two directional tests, four families of 2026 estimates and five outcomes of "
                    "the earnings-forecast test. The last compares main-board warned and non-warned stocks, July with January, 2026 with "
                    "2025; the share is the absolute move on the announcement day divided by the sum of absolute moves over four days.")


def s5():
    h = pd.read_csv(RES / "rev2_honest.csv")
    lab = [("y_on_w", "Overnight after large move"), ("C1", "C1"), ("C1_up", "C1, upward moves"), ("C2", "C2"), ("limit_close", "Closes at limit")]
    out = []
    for pre, title in [("a", "2026"), ("b", "2026 minus the placebo mean")]:
        rows = []
        for o, l in lab:
            x = h[h.series == f"{pre}|{o}"]
            r = [l]
            for m in (0, 0.25, 0.5, 1, 1.5):
                z = x[(x.kind == "relative_magnitudes") & (x.Mbar == m)].iloc[0]
                r.append(f"[{num(z.lb, 2)}, {num(z.ub, 2)}]")
            rows.append(r + [num(x[x.kind == "breakdown_Mbar"].value.iloc[0], 2)])
        out.append(md_table(f"Table S5{pre}. Sensitivity to non-parallel trends: {title}",
                            ["Outcome", "M = 0", "M = 0.25", "M = 0.5", "M = 1", "M = 1.5", "Breakdown"], rows,
                            "Robust 95% confidence sets for the average effect in July to December under the relative-magnitudes restriction: "
                            "M bounds post-reform violations of parallel trends relative to the largest violation between consecutive "
                            "pre-reform months. Monthly coefficients with June as reference; covariance clustered by stock. Breakdown: the "
                            "smallest M at which the set includes zero. Sets that are symmetric around zero have reached the edge of the search grid and are wider than shown."))
    return "\n\n".join(out)


def vr_text():
    d = pd.read_csv(RES / "rev2_between_logvr.csv")
    return "; ".join(f"{r.k} days {num(r.placebo_mean, 2)} (mean p {num(r.mean_p)}, between-year p {num(r.between_p)})" for r in d.itertuples())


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
    lv = pd.read_csv(RES / "rev2_logvr.csv")
    rows = []
    for k in (2, 3, 5, 10, 20):
        r = [str(k)]
        for y in YEARS:
            r.append(num(lv[(lv.year == y) & (lv.k == k)].logVR_effect.iloc[0], 2))
        z = lv[(lv.year == 2026) & (lv.k == k)].iloc[0]
        rows.append(r + [f"[{num(z['pointwise_lo_2.5'], 2)}, {num(z['pointwise_hi_97.5'], 2)}]",
                         f"[{num(z.joint_lo_maxt95, 2)}, {num(z.joint_hi_maxt95, 2)}]"])
    return t + "\n\n" + md_table("Table S7. Effect on the log variance ratio", ["Horizon"] + [str(y) for y in YEARS] + ["2026 pointwise", "2026 joint"], rows,
                                 "Effect on log k-day variance less the effect on log one-day variance. Intervals from 499 bootstrap draws. "
                                 "Placebo means and between-year p-values by horizon: " + vr_text() + ".")


def s8():
    rows = []
    for l, o in [("Realised volatility", "rv_sqrt_w"), ("Log turnover", "log_turnover_w"), ("Log Amihud ratio", "ln_amihud_w"),
                 ("No price range", "zero_range"), ("Touches limit", "touch_any")]:
        pl = "n.a." if o == "rv_sqrt_w" else cell("Placebo 2025 H5 (supplementary)" if o == "touch_any" else "Placebo 2025 H5", o)
        rows.append([l, cell("H1/H5 main", o), pl])
    return md_table("Table S8. Other volatility and trading outcomes", ["Outcome", "Reform 2026", "Placebo 2025"], rows,
                    "Triple-difference estimates. " + STARS)


if __name__ == "__main__":
    md = f"---\ntitle: \"Supplementary material: {TITLE}\"\n---\n\n" + "\n\n".join([s1(), s2(), s3(), s4(), s5(), s6(), s8(), table_robustness()]) + "\n"
    build(md, "supplementary_anonymised.docx", double=False)
    print("supplement built")
