"""Stage 14: year-by-year checks of the 2026 risk-warning price-limit reform against the 2024 and 2025 placebos.

Run from the repository root:  python3 code/14_years.py

Note on timing: these checks were added after the 2024 placebo result (results/rev_placebo2024_regressions.csv) had
been seen. The warned-since-January restriction, the 10 April exclusion, the pooled year contrasts and the monthly
DDD by year are therefore post-hoc robustness checks of the year pattern, not pre-specified tests.

Years and events
  2026  reform, event 6 Jul 2026, freeze 3 Jul 2026, limit_close from the panel (the limits that applied)
  2025  placebo, pseudo-event 7 Jul 2025, freeze 4 Jul 2025, limit_close with fixed pre-reform limits (05 fixed_limit_flags)
  2024  placebo, pseudo-event 8 Jul 2024, freeze 5 Jul 2024, limit_close with fixed pre-reform limits (11 fixed flags)

Outcomes
  y_on_w      event sample (05 h3_events, window_ok), winsorised signed overnight continuation
  C1, C2      A3 carry-over, as defined in 11_placebo2024.py carry() and 09_decomposition.py a3
  C1_up, C1_dn, C2_up, C2_dn   up / down split of C1 and C2 as in 09 a3 (up: ret > 0; dn: ret < 0, sign flipped)
  range_w, abs_ret_w, limit_close   H1 and H5 outcomes (05 prep / fixed_limit_flags)

Model A (05): y ~ st_main_post | code + mkt_date + tr_date (stock, board x date, status x date), CRV1 clustering by
stock code and date. The pooled year contrasts treat stock x year as the unit effect and cluster by stock code and date.

Samples
  all          every stock in the panel (the baseline single-year estimates)
  warned       treated stocks ST on every trading day from the first sample day of the year to the freeze date
               (with a row in January; the rule of 09 'warned since January' for 2026, applied per year);
               control stocks unchanged
  excl_apr10   10 April of the year to the pseudo-event date (2026: the reform date 6 Jul), both dates included

Outputs (results/)
  rev_years.csv          single-year estimates by year x sample, pooled year contrasts (2026 - 2025, 2026 - 2024,
                         2026 - mean(2024, 2025)) with the year coefficients of the pooled fits, and the
                         reproduction checks against regressions.csv, rev_carryover.csv and rev_placebo2024_regressions.csv
  rev_years_monthly.csv  monthly DDD of C2 and y_on_w for each year, reference June

Random draws: none. Estimation uses at most 2 threads (BLAS/OpenMP/numba set before numpy or pyfixest is imported).
"""
import os

# estimation uses at most 2 threads (set before numpy / pyfixest are imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "2"

import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyfixest as pf  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("analysis05", "05_analysis.py")
D9 = _load("decomp09", "09_decomposition.py")  # warned_codes() for the 2026 cross-check only

YEARS = (2024, 2025, 2026)
PLACEBO = (2024, 2025)
PANEL = {2024: DATA / "placebo2024" / "panel_2024.parquet", 2025: DATA / "panel_2025.parquet",
         2026: DATA / "panel_2026.parquet"}
EVENT = {2024: "2024-07-08", 2025: "2025-07-07", 2026: "2026-07-06"}
FREEZE = {2024: "2024-07-05", 2025: "2025-07-04", 2026: "2026-07-03"}
SAMPLE_START = {2024: "2024-01-02", 2025: "2025-01-06", 2026: "2026-01-05"}
VARIANTS = ("all", "warned", "excl_apr10")
OUT_DAY = ["range_w", "abs_ret_w", "limit_close", "C1", "C2", "C1_up", "C1_dn", "C2_up", "C2_dn"]  # stock-day outcomes
OUT_EVENT = ["y_on_w"]                                        # event-sample outcome
OUT_ALL = OUT_DAY + OUT_EVENT
MONTHS = [f"{m:02d}" for m in range(1, 13) if m != 6]        # reference month June
FE_UNIT = "unit + mkt_date + tr_date"

# register the 2024 placebo in the 05 dictionaries that prep() and h3_events() read
A.EVENT[2024] = EVENT[2024]
A.FREEZE[2024] = FREEZE[2024]
A.SAMPLE[2024] = (SAMPLE_START[2024], "2024-12-24")


# ------------------------------------------------------------------ data
def load_raw(year):
    d = pd.read_parquet(PANEL[year])
    d["code"] = d["code"].astype(str)
    d["date_s"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    return d


def carry(d):
    """A3 carry-over, copied from 11_placebo2024.py carry() (same definitions as 09 a3).
    ON(t+1) = 100 ln(open_{t+1} / close_t), kept only when t+1 is the next trading day, in the same period, and not an
    ex-date; ON winsorised at 1/99%. C1 = 1(event) sign(r_t) ON(t+1); C2 = sign(r_t) ON(t+1).
    Event = |simple return| >= 4.9% or close at the rounded 5% limit (non-ex-date)."""
    x = d.copy()
    x["cal"] = x["date_s"].map(A.CAL_IDX)
    look = x[["code", "cal", "open", "exdate", "date_s", "post"]].copy()
    look["cal"] = look["cal"] - 1
    look = look.rename(columns={"open": "open_1", "exdate": "exd_1", "date_s": "date_1", "post": "post_1"})
    x = x.merge(look, on=["code", "cal"], how="left")
    exd1 = x["exd_1"].fillna(True).astype(bool)
    ok = x["date_1"].notna() & (x["post_1"] == x["post"]) & (~exd1)
    on = 100 * np.log(x["open_1"] / x["close"])
    x["ON"] = np.where(ok, on, np.nan)
    x["ON_w"] = A.winsor(x["ON"])
    sgn = np.sign(x["ret"])
    simple = 100 * np.expm1(x["ret"] / 100)
    r5u, r5d = A.rounded_limits(x["prev_close"].values)
    ex = x["exdate"].fillna(False).astype(bool).values
    close = x["close"].values
    at_limit = (~ex) & ((close >= r5u - 1e-9) | (close <= r5d + 1e-9))
    event = ((simple.abs() >= 4.9).values | at_limit)
    x["C2"] = np.where(ok, sgn * x["ON_w"], np.nan)
    x["C1"] = np.where(ok, np.where(event, sgn * x["ON_w"], 0.0), np.nan)
    # up / down split as in 09 a3 (indicators cast to float before any sign; rows need a return)
    ok2 = ok & x["ret"].notna()
    up = (x["ret"] > 0).astype(float).values
    dn = (x["ret"] < 0).astype(float).values
    ev = event.astype(float)
    on_w = x["ON_w"].values
    x["C1_up"] = np.where(ok2, ev * up * on_w, np.nan)
    x["C1_dn"] = np.where(ok2, -ev * dn * on_w, np.nan)
    x["C2_up"] = np.where(ok2, up * on_w, np.nan)
    x["C2_dn"] = np.where(ok2, -dn * on_w, np.nan)
    return x.drop(columns=["open_1", "exd_1", "date_1", "post_1"])


def spell_table(path):
    s = pd.read_csv(path, dtype=str)
    out = {}
    for r in s.itertuples():
        out.setdefault(r.code, []).append((r.start, r.end))
    return out


SPELLS = {2024: spell_table(DATA / "placebo2024" / "st_spells_2024.csv"),
          2025: spell_table(DATA / "st_spells.csv"), 2026: spell_table(DATA / "st_spells.csv")}


def warned_codes(raw, year):
    """Warned treated stocks (MT, GT) for one year: ST on every day from the first sample day to the freeze date.
    2026: exactly the rule of 09 warned_codes() (status file; every status row ST, with a January row).
    2024 and 2025: no status file exists for these years in data/, so the rule is applied to the ST spells
    (st_spells files, adjacent spells merged when at most 4 calendar days apart) covering the whole window.
    On 2026 the spell rule gives a set that differs from 09's (see the cross-check printed by main())."""
    if year == 2026:
        return set(D9.warned_codes(2026))
    return warned_by_spells(raw, year)


def warned_by_spells(raw, year):
    st, fr = SAMPLE_START[year], FREEZE[year]
    treated = set(raw.loc[raw["group"].isin(["MT", "GT"]), "code"])
    out = set()
    for code in treated:
        iv = sorted((a, b) for a, b in SPELLS[year].get(code, []) if b >= st and a <= fr)
        merged = []
        for a, b in iv:
            if merged and (pd.Timestamp(a) - pd.Timestamp(merged[-1][1])).days <= 4:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        if any(a <= st and b >= fr for a, b in merged):
            out.add(code)
    return out


def build(year):
    """Return (raw, carry frame with all stock-days, event frame) for one year."""
    raw = load_raw(year)
    p = A.prep(raw, year, None)
    if year in PLACEBO:
        p = A.fixed_limit_flags(p)  # pre-reform limits throughout, as in 05 run_block_placebo and 11 analysis_2024
    E = A.h3_events(p)
    Ew = E[E["window_ok"]].copy()
    F = carry(p)
    return raw, F, Ew


def apply_variant(df, year, variant, raw_warned):
    if variant == "all":
        return df
    if variant == "warned":
        return df[(df["treated"] == 0) | df["code"].isin(raw_warned[year])]
    if variant == "excl_apr10":
        return df[~df["date_s"].between(f"{year}-04-10", EVENT[year])]
    raise ValueError(variant)


def frame_for(outcome, year, variant, F, Ew, warned):
    base = Ew if outcome in OUT_EVENT else F
    return apply_variant(base, year, variant, warned)


# ------------------------------------------------------------------ estimation helpers
def df_t(fit):
    """Degrees of freedom of the t reference used by pyfixest for inference (checked against fit.pvalue())."""
    return float(fit.variance_covariance.df_t)  # min over cluster dimensions of G - 1 (pyfixest CRV1)


def pooled_fit(years, outcome, frames):
    parts = []
    for y in years:
        fr = frames[y]
        parts.append(fr[[outcome, "code", "date_s", "mkt_date", "tr_date", "st_main_post"]].assign(year=y))
    d = pd.concat(parts, ignore_index=True)
    d["unit"] = d["code"] + "_" + d["year"].astype(str)
    dd = []
    for y in years:
        c = f"dd_{y}"
        d[c] = d["st_main_post"] * (d["year"] == y)
        dd.append(c)
    need = [outcome, "unit", "mkt_date", "tr_date", "code", "date_s"] + dd
    sub = d[need].dropna()
    fit = pf.feols(f"{outcome} ~ {' + '.join(dd)} | {FE_UNIT}", data=d.loc[sub.index],
                   vcov={"CRV1": "code+date_s"})
    return fit, sub


def contrast(fit, weights, sub):
    names = list(fit._coefnames)
    V = np.asarray(fit._vcov)
    b = fit.coef()
    c = np.zeros(len(names))
    for y, w in weights.items():
        c[names.index(f"dd_{y}")] = w
    est = float(c @ np.array([b[n] for n in names]))
    se = float(np.sqrt(c @ V @ c))
    t = est / se
    p = float(2 * stats.t.sf(abs(t), df_t(fit)))
    return est, se, t, p, int(fit._N), int(sub["code"].nunique()), int(sub["date_s"].nunique())


# ------------------------------------------------------------------ main pieces
def single_year(rows, frames_by):
    for year in YEARS:
        for variant in VARIANTS:
            for y in OUT_ALL:
                fr = frames_by[(year, variant)][y]
                A.run(rows, "single-year", f"Model A, {variant}, {year}", y, fr, ["st_main_post"],
                      year=year, variant=variant)


def pooled(rows, frames_by):
    contrasts = [("2026 minus 2025", (2025, 2026), {2026: 1, 2025: -1}),
                 ("2026 minus 2024", (2024, 2026), {2026: 1, 2024: -1}),
                 ("2026 minus mean(2024, 2025)", (2024, 2025, 2026), {2026: 1, 2025: -0.5, 2024: -0.5})]
    for variant in VARIANTS:
        for label, years, weights in contrasts:
            frames = {y: frames_by[(y, variant)] for y in years}
            for y in OUT_ALL:
                fr = {yy: frames[yy][y] for yy in years}
                fit, sub = pooled_fit(years, y, fr)
                est, se, t, p, N, ns, nd = contrast(fit, weights, sub)
                rows.append({"table": "pooled contrast", "spec": f"Model A, stock x year unit FE, {variant}, {label}",
                             "outcome": y, "term": label, "coef": est, "se": se, "t": t, "p": p, "N": N,
                             "n_stocks": ns, "n_dates": nd, "year": "pooled", "variant": variant})
                coef, cse, ctt, cpv = fit.coef(), fit.se(), fit.tstat(), fit.pvalue()
                for yy in years:
                    nm = f"dd_{yy}"
                    rows.append({"table": "pooled fit, year coefficient",
                                 "spec": f"pooled {','.join(map(str, years))}, {variant}",
                                 "outcome": y, "term": nm, "coef": float(coef[nm]), "se": float(cse[nm]),
                                 "t": float(ctt[nm]), "p": float(cpv[nm]), "N": N, "n_stocks": ns, "n_dates": nd,
                                 "year": "pooled", "variant": variant})


def monthly(rows, frames_by):
    for year in YEARS:
        for y in ("C2", "y_on_w"):
            d = frames_by[(year, "all")][y].copy()
            d["mo"] = d["date_s"].str[5:7]
            cols = []
            for m in MONTHS:
                c = f"mo_{m}"
                d[c] = d["treated"] * d["main"] * (d["mo"] == m).astype(int)
                cols.append(c)
            need = [y, "code", "date_s", "mkt_date", "tr_date"] + cols
            sub = d[need].dropna()
            fit = pf.feols(f"{y} ~ {' + '.join(cols)} | code + mkt_date + tr_date", data=d.loc[sub.index],
                           vcov={"CRV1": "code+date_s"})
            coef, se, tt, pv = fit.coef(), fit.se(), fit.tstat(), fit.pvalue()
            for m, c in zip(MONTHS, cols):
                rows.append({"year": year, "outcome": y, "month": f"{year}-{m}", "coef": float(coef[c]),
                             "se": float(se[c]), "t": float(tt[c]), "p": float(pv[c]), "N": int(fit._N),
                             "n_stocks": int(sub["code"].nunique()), "n_dates": int(sub["date_s"].nunique()),
                             "n_treated_main_rows": int(((d["treated"] * d["main"] == 1) & (d["mo"] == m))
                                                        .loc[sub.index].sum()),
                             "reference": "no"})
            rows.append({"year": year, "outcome": y, "month": f"{year}-06", "coef": 0.0, "se": np.nan,
                         "t": np.nan, "p": np.nan, "N": int(fit._N), "n_stocks": int(sub["code"].nunique()),
                         "n_dates": int(sub["date_s"].nunique()), "n_treated_main_rows": np.nan,
                         "reference": "yes"})


def reproduction(rows, single):
    """Single-year estimates at 'all' against the existing result files (same term, same outcome)."""
    targets = [
        ("regressions.csv", "H1/H5 main", "abs_ret_w", "abs_ret_w", 2026),
        ("regressions.csv", "H1/H5 main", "range_w", "range_w", 2026),
        ("regressions.csv", "H1/H5 main", "limit_close", "limit_close", 2026),
        ("regressions.csv", "H3", "y_on_w", "y_on_w", 2026),
        ("regressions.csv", "Placebo 2025 H1", "abs_ret_w", "abs_ret_w", 2025),
        ("regressions.csv", "Placebo 2025 H1", "range_w", "range_w", 2025),
        ("regressions.csv", "Placebo 2025 H5 (supplementary)", "limit_close", "limit_close", 2025),
        ("rev_carryover.csv", "A3 main", "c1", "C1", 2026),
        ("rev_carryover.csv", "A3 main", "c2", "C2", 2026),
        ("rev_carryover.csv", "A3 placebo 2025", "c1", "C1", 2025),
        ("rev_carryover.csv", "A3 placebo 2025", "c2", "C2", 2025),
        ("rev_carryover.csv", "A3 up/down", "c1_up", "C1_up", 2026),
        ("rev_carryover.csv", "A3 up/down", "c1_dn", "C1_dn", 2026),
        ("rev_carryover.csv", "A3 up/down", "c2_up", "C2_up", 2026),
        ("rev_carryover.csv", "A3 up/down", "c2_dn", "C2_dn", 2026),
        ("rev_placebo2024_regressions.csv", "Placebo 2024", "abs_ret_w", "abs_ret_w", 2024),
        ("rev_placebo2024_regressions.csv", "Placebo 2024", "range_w", "range_w", 2024),
        ("rev_placebo2024_regressions.csv", "Placebo 2024", "limit_close", "limit_close", 2024),
        ("rev_placebo2024_regressions.csv", "Placebo 2024", "C1", "C1", 2024),
        ("rev_placebo2024_regressions.csv", "Placebo 2024", "C2", "C2", 2024),
        ("rev_placebo2024_regressions.csv", "Placebo 2024", "y_on_w", "y_on_w", 2024),
    ]
    # the warned-since-January check in 09 (2026) is reproduced by the 'warned' sample
    targets_warned = [
        ("rev_carryover.csv", "A3 check: stocks warned since January", "c1", "C1", 2026),
        ("rev_carryover.csv", "A3 check: stocks warned since January", "c2", "C2", 2026),
    ]
    for ref_file, ref_table, ref_out, our_out, year in targets + targets_warned:
        variant = "warned" if ref_table.startswith("A3 check") else "all"
        ref = pd.read_csv(RESULTS / ref_file)
        r = ref[(ref["table"] == ref_table) & (ref["outcome"] == ref_out) & (ref["term"] == "st_main_post")]
        if len(r) != 1:
            raise SystemExit(f"reference row not unique: {ref_file} {ref_table} {ref_out} ({len(r)})")
        r = r.iloc[0]
        ours = single[(single["year"] == year) & (single["variant"] == variant) & (single["outcome"] == our_out)]
        ours = ours.iloc[0]
        rows.append({"table": "reproduction check", "spec": f"{ref_file} | {ref_table}", "outcome": our_out,
                     "term": "st_main_post", "coef": ours["coef"], "se": ours["se"], "p": ours["p"],
                     "N": ours["N"], "n_stocks": ours["n_stocks"], "n_dates": ours["n_dates"],
                     "year": year, "variant": variant,
                     "ref_coef": float(r["coef"]), "ref_se": float(r["se"]), "ref_p": float(r["p"]),
                     "ref_N": int(r["N"]), "diff_coef": float(ours["coef"] - r["coef"]),
                     "diff_se": float(ours["se"] - r["se"]), "match_coef_1e6": bool(abs(ours["coef"] - r["coef"]) < 1e-6),
                     "match_N": bool(int(ours["N"]) == int(r["N"]))})


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    raws, F, Ew, warned = {}, {}, {}, {}
    for year in YEARS:
        raws[year], F[year], Ew[year] = build(year)
        warned[year] = warned_codes(raws[year], year)
        print(f"{year}: rows {len(F[year])}, event rows {len(Ew[year])}, warned treated stocks {len(warned[year])}")

    # cross-check of the warned set for 2026 against 09 warned_codes() (status file)
    w09 = set(D9.warned_codes(2026))
    ws26 = warned_by_spells(raws[2026], 2026)
    print(f"warned 2026: used set {len(warned[2026])} (09 rule); spell rule {len(ws26)}; "
          f"spell rule vs 09: symmetric difference {len(ws26 ^ w09)} (only 09 {len(w09 - ws26)}, only spells {len(ws26 - w09)})")

    frames_by = {}
    for year in YEARS:
        for variant in VARIANTS:
            frames_by[(year, variant)] = {
                y: frame_for(y, year, variant, F[year], Ew[year], warned) for y in OUT_ALL}

    rows = []
    single_year(rows, frames_by)
    single = pd.DataFrame([r for r in rows if r["table"] == "single-year"])
    print(single[single["term"] == "st_main_post"][["year", "variant", "outcome", "coef", "se", "p", "N"]]
          .to_string(index=False))

    pooled(rows, frames_by)
    reproduction(rows, single)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "rev_years.csv", index=False)
    print(f"wrote {RESULTS / 'rev_years.csv'}: {len(out)} rows")

    mrows = []
    monthly(mrows, frames_by)
    mout = pd.DataFrame(mrows)
    mout.to_csv(RESULTS / "rev_years_monthly.csv", index=False)
    print(f"wrote {RESULTS / 'rev_years_monthly.csv'}: {len(mout)} rows")

    if A.ERRORS:
        print("model errors:", A.ERRORS, file=sys.stderr)


if __name__ == "__main__":
    main()
