"""Stage 18 (revision plan 2, B1, B2, B3, B5 outcome, B6 first bullet, B7): year-by-year checks of the 2026
risk-warning price-limit reform against every placebo year that passes the inclusion rule.

Run from the repository root:
    python3 code/18_years_all.py [--years 2024 2025] [--out results] [--validation results/rev2_inclusion.csv]
                                 [--B 499] [--skip-honest] [--logvr-only]

Placebo panels (same schema; construction as 11_placebo2024.py)
  2025        data/panel_2025.parquet                 pseudo-event 7 Jul 2025
  2024        data/placebo2024/panel_2024.parquet     pseudo-event 8 Jul 2024
  2021-2023   data/placebo{Y}/panel_{Y}.parquet       pseudo-events 12 Jul 2021, 11 Jul 2022, 10 Jul 2023
  Pseudo-event = the Monday falling on 6-12 July; freeze = last trading day before it; sample 1 Jan - 24 Dec.
  ST spells for the warned sets: data/st_spells.csv (2025), data/placebo{Y}/st_spells_{Y}.csv (2021-2024).

Inclusion rule (docs/revision_plan_2.md, B1), read from --validation, one row per placebo year, columns
  year, main_st_days, main_st_beyond_limit_days, growth_st_stocks_in_panel
  A year is used if main_st_beyond_limit_days / main_st_days < 0.005 and growth_st_stocks_in_panel >= 15.
  Years that fail, or have no validation row, are listed as not used in rev2_years.csv (table "inclusion").

Limits: true limits in every placebo year (fixed_limit_flags for limit_close; rounded 5% limits for the event
rule and C1/C2). The 2026 reform uses the limits in its panel, as in 14_years.py.

Samples (variants of the 2026 and placebo samples; the same definitions in every year)
  full              all stock-days of the sample
  without_spring    10 April to the freeze date (last trading day before the event) removed, both included
  warned_since_jan  treated stocks ST on every trading day from the first sample day to the freeze date kept;
                    other treated stocks removed; controls unchanged

Outcomes
  abs_ret_w, range_w, limit_close               stock-day, Model A
  C1, C2, C1_up, C1_dn, C2_up, C2_dn            A3 carry-over, stock-day (definitions of 14_years.py carry())
  A_C1 = C1_up - C1_dn, A_C2 = C2_up - C2_dn   directional asymmetry (B2), samples all / sh / sz
  y_on_w                                        H3 event sample, window_ok, winsorised signed overnight
  y_on_all_w                                    B5: all events with a valid next open (no five-day window)
  logVar_k{k}, k = 1, 2, 3, 5, 10, 20           stock x period ln Var of overlapping k-day sums (05 h2_long)

Models
  single-year   Model A: y ~ st_main_post | code + mkt_date + tr_date, CRV1 by code and date (stock-period
                outcomes: code + market x period + treated x period, CRV1 by code)
  pooled        stacked years, unit = stock x year; y ~ dd_year... | unit + mkt + tr, CRV1 as above; contrasts
                "2026 minus each year" (pairwise pooled fit) and "2026 minus mean of included placebo years"
                (pooled fit over all included years, weights 1 and -1/J)
  between-year  t = (b_2026 - mean)/(sd*sqrt(1+1/J)) on J-1 df; prediction interval; rank of 2026; reading rule
                (docs/revision_plan_2.md, B1). "Similar" for 2024 is not defined in the plan; here it means the same
                sign as 2026 and a difference from 2026 that is not significant at 5% (clustered SEs).
  monthly       June reference (1-3 July and up to the freeze date are folded into June, as in 10_eventstudy.py);
                two-way and stock-clustered SEs by year; 2026 minus mean from the pooled model clustered by stock
  HonestDiD     relative magnitudes, HonestDiD 0.2.6 (R_LIBS), target = July-December mean, five leads and six lags;
                (a) within 2026, (b) 2026 minus mean of included placebo years. Fixed Mbar grid 0, 0.25, 0.5, 1, 1.5
                plus breakdown Mbar.
  VR bootstrap  circular 20-date block bootstrap of the window sums within each period, with Exp(1) stock weights,
                B draws (seed 20260706); log VR(k) = log Var(k) - log Var(1) - log k, whose post-minus-pre
                difference-in-differences is the triple difference of lnVar_k minus that of lnVar_1.
  Holm          within: cross-year contrasts (2026 minus mean, full sample) for y_on_w, C1, C2, limit_close,
                range_w; directional tests A_C1, A_C2. Earnings outcomes of 13_earnings.py are not in this file.

Outputs (--out, default results/)
  rev2_years.csv        inclusion rows; single-year estimates; pooled contrasts (2026 minus each; 2026 minus mean)
  rev2_between.csv      between-year test, prediction interval, rank, reading rule, per outcome, variant and sample
  rev2_asymmetry.csv    B2 summary for A_C1 and A_C2 (all, Shanghai, Shenzhen), clustered and between-year
  rev2_monthly.csv      monthly coefficients by year (full sample) and 2026 minus mean (pooled, stock-clustered)
  rev2_honest.csv       HonestDiD relative magnitudes (a) within 2026, (b) 2026 minus mean
  rev2_logvr.csv        B6 log VR(k) effects, pointwise and joint (max-t) 95% intervals, all included years
  rev2_holm.csv         B7 Holm-adjusted p-values, cross-year and directional families

Threads: at most two (set before numpy and pyfixest are imported). No random draws other than the bootstraps.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "2"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyfixest as pf  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("analysis05", "05_analysis.py")
D9 = _load("decomp09", "09_decomposition.py")  # warned_codes(2026), as in 14_years.py

SEED = A.SEED
REFORM = 2026
PLACEBO_YEARS = (2021, 2022, 2023, 2024, 2025)
PANEL = {REFORM: DATA / "panel_2026.parquet", 2025: DATA / "panel_2025.parquet",
         2024: DATA / "placebo2024" / "panel_2024.parquet"}
PANEL.update({y: DATA / f"placebo{y}" / f"panel_{y}.parquet" for y in (2021, 2022, 2023)})
KNOWN_EVENT = {2024: "2024-07-08", 2025: "2025-07-07", 2026: "2026-07-06"}   # checked against the existing analyses
KNOWN_FREEZE = {2024: "2024-07-05", 2025: "2025-07-04", 2026: "2026-07-03"}
VAL_COLS = ["year", "main_st_days", "main_st_beyond_limit_days", "growth_st_stocks_in_panel"]
MAX_BEYOND_SHARE = 0.005
MIN_GROWTH_ST = 15
VARIANTS = ("full", "without_spring", "warned_since_jan")
SAMPLES = ("all", "sh", "sz")
DAY_OUT = ["abs_ret_w", "range_w", "limit_close", "C1", "C2", "C1_up", "C1_dn", "C2_up", "C2_dn"]
ASYM_OUT = ["A_C1", "A_C2"]
EVENT_OUT = ["y_on_w", "y_on_all_w"]
LNVAR_K = list(A.H2_KS)
LNVAR_OUT = [f"logVar_k{k}" for k in LNVAR_K]
ALL_OUT = DAY_OUT + ASYM_OUT + EVENT_OUT + LNVAR_OUT
MONTH_OUT = ["y_on_w", "C1", "C2", "C1_up", "limit_close"]
MONTHS = [f"{m:02d}" for m in range(1, 13) if m != 6]    # June is the reference
CL_DAY = ["code", "date_s"]
CL_VAR = ["code"]
BLOCK = 20
KEEP = ["code", "date_s", "year", "unit", "mkt_fe", "tr_fe", "st_main_post", "treated", "main", "post", "mo"]


# ------------------------------------------------------------------ calendar, panels, registration
def monday_in_july(y):
    """Monday falling on 6-12 July (the pseudo-event rule)."""
    for day in range(6, 13):
        t = pd.Timestamp(year=y, month=7, day=day)
        if t.weekday() == 0:
            return t.strftime("%Y-%m-%d")
    raise ValueError(y)


def load_raw(y):
    d = pd.read_parquet(PANEL[y])
    d["code"] = d["code"].astype(str)
    d["date_s"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    return d


def patch_calendar(raws):
    """The official calendar (data/trading_calendar.csv) starts in October 2021. Panel dates are added to the
    in-memory calendar used by 05_analysis.py; for 2024-2026 no date should be added (checked and printed)."""
    official = set(pd.read_csv(DATA / "trading_calendar.csv")["date"].astype(str))
    for y, d in raws.items():
        extra = set(d["date_s"]) - official
        print(f"calendar check {y}: {d['date_s'].nunique()} panel dates, {len(extra)} not in official calendar")
    panel_dates = set().union(*(set(d["date_s"]) for d in raws.values()))
    cal = sorted(official | panel_dates)
    A.CAL = cal
    A.CAL_IDX = {d: i for i, d in enumerate(cal)}


def register_year(y, d):
    ev = monday_in_july(y)
    if ev not in A.CAL_IDX:
        raise ValueError(f"{y}: pseudo-event {ev} is not a trading day in the calendar")
    fr = max(c for c in A.CAL if c < ev)
    if y in KNOWN_EVENT and (ev != KNOWN_EVENT[y] or fr != KNOWN_FREEZE[y]):
        raise ValueError(f"{y}: event/freeze {ev}/{fr} differ from the existing analyses")
    start = min(d["date_s"])
    A.EVENT[y] = ev
    A.FREEZE[y] = fr
    A.SAMPLE[y] = (start, f"{y}-12-24")
    return ev, fr, start


def month_key(date_s, y, freeze):
    """Calendar month; 1 July up to the freeze date are folded into the June reference (as in 10_eventstudy.py)."""
    m = date_s.str[5:7]
    return m.mask(date_s.between(f"{y}-07-01", freeze), "06")


# ------------------------------------------------------------------ inclusion rule
def inclusion(path, years):
    if not path.exists():
        raise SystemExit(f"the inclusion rule needs {path}, which does not exist yet; nothing was run")
    v = pd.read_csv(path)
    missing = [c for c in VAL_COLS if c not in v.columns]
    if missing:
        raise SystemExit(f"{path} lacks columns {missing}")
    rows, used = [], []
    for y in years:
        r = v[v["year"] == y]
        rec = {"table": "inclusion", "year": y}
        if len(r) != 1:
            rec.update(status="not used", reason=f"{len(r)} validation rows")
        else:
            days = float(r["main_st_days"].iloc[0])
            beyond = float(r["main_st_beyond_limit_days"].iloc[0])
            growth = float(r["growth_st_stocks_in_panel"].iloc[0])
            share = beyond / days if days > 0 else np.nan
            ok = bool(share < MAX_BEYOND_SHARE) and bool(growth >= MIN_GROWTH_ST)
            rec.update(main_st_days=days, beyond_share=share, growth_st_stocks=growth,
                       status="used" if ok else "failed",
                       reason=("beyond share {:.4f} < 0.005 and growth ST {:.0f} >= 15".format(share, growth) if ok
                               else "beyond share {:.4f}, growth ST {:.0f}: rule not met".format(share, growth)))
            if ok:
                used.append(y)
        rows.append(rec)
    return used, rows


# ------------------------------------------------------------------ carry-over (definitions of 14_years.py carry())
def carry(d):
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
    ok2 = ok & x["ret"].notna()
    up = (x["ret"] > 0).astype(float).values
    dn = (x["ret"] < 0).astype(float).values
    ev = event.astype(float)
    on_w = x["ON_w"].values
    x["C1_up"] = np.where(ok2, ev * up * on_w, np.nan)
    x["C1_dn"] = np.where(ok2, -ev * dn * on_w, np.nan)
    x["C2_up"] = np.where(ok2, up * on_w, np.nan)
    x["C2_dn"] = np.where(ok2, -dn * on_w, np.nan)
    x["A_C1"] = x["C1_up"] - x["C1_dn"]
    x["A_C2"] = x["C2_up"] - x["C2_dn"]
    return x.drop(columns=["open_1", "exd_1", "date_1", "post_1"])


def events(p, freeze):
    E = A.h3_events(p)
    E["y_on_all_w"] = np.nan
    # the next open must fall in the same period, so events on the last pre-reform day are not used
    ok = E["y_on"].notna() & (E["date_s"] != freeze)
    E.loc[ok, "y_on_all_w"] = A.winsor(E.loc[ok, "y_on"]).values
    return E


# ------------------------------------------------------------------ warned sets (14_years.py rule)
def spell_table(path):
    s = pd.read_csv(path, dtype=str)
    out = {}
    for r in s.itertuples():
        out.setdefault(r.code, []).append((r.start, r.end))
    return out


def warned_set(y, raw, freeze, start):
    if y == REFORM:
        return set(D9.warned_codes(2026))
    path = DATA / "st_spells.csv" if y == 2025 else DATA / f"placebo{y}" / f"st_spells_{y}.csv"
    if not path.exists():
        raise SystemExit(f"{y}: spell file {path} is needed for the warned-since-January sample")
    spells = spell_table(path)
    treated = set(raw.loc[raw["group"].isin(["MT", "GT"]), "code"])
    out = set()
    for code in treated:
        iv = sorted((a, b) for a, b in spells.get(code, []) if b >= start and a <= freeze)
        merged = []
        for a, b in iv:
            if merged and (pd.Timestamp(a) - pd.Timestamp(merged[-1][1])).days <= 4:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        if any(a <= start and b >= freeze for a, b in merged):
            out.add(code)
    return out


# ------------------------------------------------------------------ build one year
def build(y, raw):
    ev, fr, start = register_year(y, raw)
    warned = warned_set(y, raw, fr, start)
    p = A.prep(raw, y, None)
    if y != REFORM:
        p = A.fixed_limit_flags(p)
    F = carry(p)
    E = events(p, fr)
    keepp = ["code", "date_s", "ret", "group", "market", "treated", "main", "post", "exchange"]
    p = p[keepp].copy()
    F_cols = KEEP + ["exchange", "group"] + DAY_OUT + ASYM_OUT
    E_cols = KEEP + ["exchange", "window_ok"] + EVENT_OUT
    for df in (F, E):
        df["year"] = y
        df["unit"] = df["code"] + "_" + str(y)
        df["mkt_fe"] = df["mkt_date"]
        df["tr_fe"] = df["tr_date"]
        df["mo"] = month_key(df["date_s"], y, fr)
    F = F[F_cols].copy()
    E = E[E_cols].copy()
    print(f"{y}: event {ev}, freeze {fr}, sample from {start}; stock-days {len(F)}, events {len(E)}, "
          f"events with window {int(E['window_ok'].sum())}, warned treated stocks {len(warned)}")
    return {"year": y, "p": p, "F": F, "E": E, "warned": warned, "freeze": fr, "event": ev}


def mask(df, b, variant):
    if variant == "full":
        return df
    if variant == "without_spring":
        return df[~df["date_s"].between(f"{b['year']}-04-10", b["freeze"])]
    if variant == "warned_since_jan":
        return df[(df["treated"] == 0) | df["code"].isin(b["warned"])]
    raise ValueError(variant)


def variant_frames(b, variant):
    y = b["year"]
    p_v = mask(b["p"], b, variant)
    L = A.h2_long(p_v, "ret", y)
    L["year"] = y
    L["unit"] = L["code"] + "_" + str(y)
    L["mkt_fe"] = L["market"] + "_" + str(y) + "_" + L["post"].astype(str)
    L["tr_fe"] = L["treated"].astype(str) + "_" + str(y) + "_" + L["post"].astype(str)
    return {"F": mask(b["F"], b, variant), "E": mask(b["E"], b, variant), "L": L}


def get_frame(vfy, o, smp):
    """Estimation frame for one outcome and sample: outcome non-missing, stock/period identifiers, cluster."""
    if o in LNVAR_OUT:
        k = int(o[len("logVar_k"):])
        df = vfy["L"]
        df = df[(df["k"] == k) & df["lnvar"].notna()].copy()
        df[o] = df["lnvar"]
        cl = CL_VAR
        cols = [c for c in KEEP if c in df.columns] + [o]
        return df[list(dict.fromkeys(cols))], cl
    if o == "y_on_w":
        df = vfy["E"]
        df = df[df["window_ok"].astype(bool)]
        cl = CL_DAY
    elif o == "y_on_all_w":
        df = vfy["E"]
        cl = CL_DAY
    else:
        df = vfy["F"]
        cl = CL_DAY
    if smp != "all":
        df = df[df["exchange"] == smp]
    df = df[df[o].notna()]
    cols = [c for c in KEEP + ["exchange"] if c in df.columns] + [o]
    return df[list(dict.fromkeys(cols))].copy(), cl


# ------------------------------------------------------------------ estimation
def df_t(fit):
    return float(fit.variance_covariance.df_t)


def empty_cells(df):
    """Treated/control x main/growth x pre/post cells with no stock-day in the estimation frame. A missing cell
    makes the triple difference (and st_main_post) unidentified in that sample."""
    out = []
    for t in (1, 0):
        for m in (1, 0):
            for q in (0, 1):
                if not ((df["treated"] == t) & (df["main"] == m) & (df["post"] == q)).any():
                    out.append(f"treated={t},main={m},post={q}")
    return out


def fit_single(df, o, cl):
    extra = [c for c in ["date_s"] if c in df.columns]
    need = list(dict.fromkeys([o, "st_main_post", "code", "mkt_fe", "tr_fe"] + cl + extra))
    sub = df[need].dropna()
    fit = pf.feols(f"{o} ~ st_main_post | code + mkt_fe + tr_fe", data=df.loc[sub.index],
                   vcov={"CRV1": "+".join(cl)})
    coef, se, tt, pv = fit.coef(), fit.se(), fit.tstat(), fit.pvalue()
    return {"coef": float(coef["st_main_post"]), "se": float(se["st_main_post"]), "t": float(tt["st_main_post"]),
            "p": float(pv["st_main_post"]), "df": df_t(fit), "N": int(fit._N),
            "n_stocks": int(sub["code"].nunique()),
            "n_dates": int(sub["date_s"].nunique()) if "date_s" in sub.columns else np.nan}


def fit_pooled(frames, o, years, weights, cl):
    parts = []
    for y in years:
        cols = list(dict.fromkeys([o, "code", "unit", "mkt_fe", "tr_fe", "st_main_post", "year"] + cl))
        cols += [c for c in ["date_s"] if c in frames[y].columns and c not in cols]
        parts.append(frames[y][cols])
    d = pd.concat(parts, ignore_index=True)
    dd = []
    for y in years:
        c = f"dd_{y}"
        d[c] = d["st_main_post"] * (d["year"] == y)
        dd.append(c)
    need = list(dict.fromkeys([o, "unit", "mkt_fe", "tr_fe", "code", "year"] + cl + dd))
    sub = d[need].dropna()
    fit = pf.feols(f"{o} ~ {' + '.join(dd)} | unit + mkt_fe + tr_fe", data=d.loc[sub.index],
                   vcov={"CRV1": "+".join(cl)})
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
    return {"coef": est, "se": se, "t": t, "p": p, "df": df_t(fit), "N": int(fit._N),
            "n_stocks": int(sub["code"].nunique()),
            "n_dates": int(sub[["year", "date_s"]].drop_duplicates().shape[0]) if "date_s" in sub.columns
            else np.nan}


def safe(fn, *args, **kw):
    try:
        return fn(*args, **kw), ""
    except Exception as exc:  # noqa: BLE001 - recorded in the output, not hidden
        return None, repr(exc)[:300]


def estimate(bundles, years, placebo_used, full_cache):
    singles, pooled, errors, not_estimable = [], [], [], []
    for v in VARIANTS:
        VF = {}
        for y in years:
            if v == "full" and y in full_cache:
                VF[y] = full_cache[y]
            else:
                VF[y] = variant_frames(bundles[y], v)
                if v == "full":
                    full_cache[y] = VF[y]
        for o in ALL_OUT:
            for smp in (SAMPLES if o in ASYM_OUT else ("all",)):
                FR, CL = {}, {}
                for y in years:
                    FR[y], CL[y] = get_frame(VF[y], o, smp)
                cl = CL[years[0]]
                notest = {}
                for y in years:
                    cells = empty_cells(FR[y])
                    if cells:
                        notest[y] = cells
                        not_estimable.append({"table": "not estimable", "outcome": o, "sample": smp, "variant": v,
                                              "year": y, "reason": "empty cells: " + "; ".join(cells)})
                for y in years:
                    if y in notest:
                        continue
                    res, err = safe(fit_single, FR[y], o, cl)
                    if err:
                        errors.append({"table": "error", "outcome": o, "sample": smp, "variant": v, "year": y,
                                       "reason": err})
                        continue
                    singles.append({"variant": v, "sample": smp, "outcome": o, "year": y, **res})
                if not placebo_used:
                    continue
                for Y in placebo_used:
                    if Y in notest:
                        not_estimable.append({"table": "not estimable", "outcome": o, "sample": smp, "variant": v,
                                              "year": "pooled", "reason": f"contrast 2026 minus {Y}: {Y} not estimable"})
                        continue
                    res, err = safe(fit_pooled, FR, o, [Y, REFORM], {REFORM: 1.0, Y: -1.0}, cl)
                    lab = f"2026 minus {Y}"
                    if err:
                        errors.append({"table": "error", "outcome": o, "sample": smp, "variant": v,
                                       "year": "pooled", "reason": err})
                        continue
                    pooled.append({"variant": v, "sample": smp, "outcome": o, "contrast": lab,
                                   "years": f"{REFORM},{Y}", **res})
                if notest:
                    not_estimable.append({"table": "not estimable", "outcome": o, "sample": smp, "variant": v,
                                          "year": "pooled", "reason": "mean contrast: some year not estimable"})
                    continue
                w = {REFORM: 1.0} | {Y: -1.0 / len(placebo_used) for Y in placebo_used}
                yrs = [REFORM] + list(placebo_used)
                res, err = safe(fit_pooled, FR, o, yrs, w, cl)
                if err:
                    errors.append({"table": "error", "outcome": o, "sample": smp, "variant": v,
                                   "year": "pooled", "reason": err})
                    continue
                pooled.append({"variant": v, "sample": smp, "outcome": o,
                               "contrast": "2026 minus mean(placebo)", "years": ",".join(map(str, yrs)), **res})
        print(f"  variant {v} done", flush=True)
    single_cols = ["variant", "sample", "outcome", "year", "coef", "se", "t", "p", "df", "N", "n_stocks", "n_dates"]
    pooled_cols = ["variant", "sample", "outcome", "contrast", "years", "coef", "se", "t", "p", "df", "N",
                   "n_stocks", "n_dates"]
    return (pd.DataFrame(singles, columns=single_cols), pd.DataFrame(pooled, columns=pooled_cols), errors,
            not_estimable)


# ------------------------------------------------------------------ between-year test and reading rule
def between_row(v, smp, o, g, placebo_used):
    g = g.set_index("year")
    if REFORM not in g.index:
        return None
    b26, se26 = float(g.loc[REFORM, "coef"]), float(g.loc[REFORM, "se"])
    pl = [y for y in placebo_used if y in g.index]
    bp = g.loc[pl, "coef"].to_numpy(float)
    J = len(bp)
    row = {"variant": v, "sample": smp, "outcome": o, "b2026": b26, "se2026": se26, "J": J,
           "placebo_years": ",".join(map(str, pl))}
    if J < 2:
        row["reading"] = "not computed (fewer than two placebo years)"
        return row
    m, s = bp.mean(), bp.std(ddof=1)
    df = J - 1
    t = (b26 - m) / (s * np.sqrt(1 + 1 / J))
    p = 2 * stats.t.sf(abs(t), df)
    half = stats.t.ppf(0.975, df) * s * np.sqrt(1 + 1 / J)
    same = int((np.sign(bp) == np.sign(b26)).sum())
    need = 4 if J >= 5 else J - 1
    tm = m / (s / np.sqrt(J))
    pm = 2 * stats.t.sf(abs(tm), df)
    recurring = (same >= need) and (pm < 0.05)
    b24 = se24 = np.nan
    similar = False
    if 2024 in pl:
        b24 = float(g.loc[2024, "coef"])
        se24 = float(g.loc[2024, "se"])
        similar = bool(np.sign(b24) == np.sign(b26)) and bool(abs(b24 - b26) <= 1.96 * np.sqrt(se24**2 + se26**2))
    year_specific = similar and not recurring
    reform_specific = bool(p < 0.05)
    labels = [name for name, flag in (("recurring calendar pattern", recurring),
                                      ("year-specific shock (2024)", year_specific),
                                      ("reform-specific", reform_specific)) if flag]
    row.update({"placebo_mean": m, "placebo_sd": s, "t": t, "df": df, "p": p,
                "pi_lo": m - half, "pi_hi": m + half,
                "rank_desc": 1 + int((bp > b26).sum()), "rank_abs": 1 + int((np.abs(bp) > abs(b26)).sum()),
                "n_same_sign": same, "need_same_sign": need, "mean_t": tm, "mean_p": pm,
                "mean_sign_matches_2026": bool(np.sign(m) == np.sign(b26)),
                "recurring": recurring, "b2024": b24, "se2024": se24, "similar_2024": similar,
                "year_specific": year_specific, "reform_specific": reform_specific,
                "reading": "; ".join(labels) if labels else "none"})
    return row


def between_table(singles, placebo_used):
    rows = []
    for (v, smp, o), g in singles.groupby(["variant", "sample", "outcome"], sort=False):
        r = between_row(v, smp, o, g, placebo_used)
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ B6 log VR bootstrap
def nanvar_cols(X):
    with np.errstate(invalid="ignore"):
        m = np.isfinite(X)
        n = m.sum(axis=0)
        s = np.where(m, X, 0.0).sum(axis=0)
        mean = s / np.where(n > 0, n, 1)
        ss = np.where(m, (X - mean) ** 2, 0.0).sum(axis=0)
        var = ss / np.where(n - 1 > 0, n - 1, 1)
    return np.where((n > 1) & (var > 0), var, np.nan)


def nanlnvar(X):
    v = nanvar_cols(X)
    ok = np.isfinite(v)
    return np.where(ok, np.log(np.where(ok, v, 1.0)), np.nan)


def triple_w(delta, grp, w):
    ok = np.isfinite(delta) & (w > 0)

    def gm(g):
        m = ok & (grp == g)
        return np.sum(w[m] * delta[m]) / np.sum(w[m])

    return float((gm("MT") - gm("MC")) - (gm("GT") - gm("GC")))


def circ_blocks(n, L, rng):
    nb = -(-n // L)
    starts = rng.integers(0, n, size=nb)
    idx = (starts[:, None] + np.arange(L)[None, :]) % n
    return idx.ravel()[:n]


def lnvar_mats(p, y):
    piv = p.set_index(["date_s", "code"])["ret"].unstack("code")
    days = {q: A.year_days(y, q) for q in (0, 1)}
    pres = {q: piv.reindex(days[q]) for q in (0, 1)}
    qual = [c for c in piv.columns if all(pres[q][c].notna().sum() >= A.MIN_OBS for q in (0, 1))]
    S = {}
    for q in (0, 1):
        P = pres[q][qual]
        for k in LNVAR_K:
            S[(q, k)] = P.rolling(k, min_periods=k).sum().to_numpy(dtype=float)
    grp = p.groupby("code")["group"].first().reindex(qual).to_numpy()
    n = {q: len(days[q]) for q in (0, 1)}
    return S, grp, n


def vr_block(b, B):
    y = b["year"]
    S, grp, n = lnvar_mats(b["p"], y)
    rng = np.random.default_rng([SEED, y])
    ones = np.ones(len(grp))
    point = np.array([triple_w(nanlnvar(S[(1, k)]) - nanlnvar(S[(0, k)]), grp, ones) for k in LNVAR_K])
    draws = np.empty((B, len(LNVAR_K)))
    for i in range(B):
        w = rng.exponential(1.0, len(grp))
        idx = {q: circ_blocks(n[q], BLOCK, rng) for q in (0, 1)}
        for j, k in enumerate(LNVAR_K):
            delta = nanlnvar(S[(1, k)][idx[1]]) - nanlnvar(S[(0, k)][idx[0]])
            draws[i, j] = triple_w(delta, grp, w)
    eff = point[1:] - point[0]
    dv = draws[:, 1:] - draws[:, [0]]
    se = dv.std(axis=0, ddof=1)
    lo, hi = np.percentile(dv, [2.5, 97.5], axis=0)
    tmax = np.max(np.abs((dv - eff) / se), axis=1)
    crit = float(np.quantile(tmax, 0.95))
    rows = []
    for j, k in enumerate(LNVAR_K[1:]):
        rows.append({"year": y, "k": k, "logVR_effect": float(eff[j]), "boot_se": float(se[j]),
                     "pointwise_lo_2.5": float(lo[j]), "pointwise_hi_97.5": float(hi[j]),
                     "joint_lo_maxt95": float(eff[j] - crit * se[j]), "joint_hi_maxt95": float(eff[j] + crit * se[j]),
                     "maxt_crit": crit, "B": B, "n_stocks": int(len(grp)),
                     "n_days_pre": n[0], "n_days_post": n[1]})
    return rows


# ------------------------------------------------------------------ B3 monthly coefficients and HonestDiD
def monthly_single(df, o):
    d = df.copy()
    cols = []
    for m in MONTHS:
        c = f"mo_{m}"
        d[c] = (d["treated"] * d["main"] * (d["mo"] == m)).astype(int)
        cols.append(c)
    need = list(dict.fromkeys([o, "code", "date_s", "mkt_fe", "tr_fe"] + cols))
    sub = d[need].dropna()
    f2 = pf.feols(f"{o} ~ {' + '.join(cols)} | code + mkt_fe + tr_fe", data=d.loc[sub.index],
                  vcov={"CRV1": "code+date_s"})
    f1 = pf.feols(f"{o} ~ {' + '.join(cols)} | code + mkt_fe + tr_fe", data=d.loc[sub.index], vcov={"CRV1": "code"})
    names1 = list(f1._coefnames)
    ix1 = [names1.index(c) for c in cols]
    V1 = np.asarray(f1._vcov)[np.ix_(ix1, ix1)]
    tm = d.loc[sub.index]
    ntm = [int(((tm["treated"] * tm["main"] == 1) & (tm["mo"] == m)).sum()) for m in MONTHS]
    b2 = f2.coef()
    se2 = f2.se()
    p2 = f2.pvalue()
    return {"b": np.array([b2[c] for c in cols]), "se2": np.array([se2[c] for c in cols]),
            "p2": np.array([p2[c] for c in cols]), "V1": V1, "ntm": ntm, "N": int(f2._N),
            "n_stocks": int(sub["code"].nunique())}


def monthly_pooled(FR, o, years):
    parts = []
    for y in years:
        cols = [o, "code", "unit", "mkt_fe", "tr_fe", "treated", "main", "mo", "year"]
        parts.append(FR[y][list(dict.fromkeys(cols))])
    d = pd.concat(parts, ignore_index=True)
    cols = []
    for y in years:
        for m in MONTHS:
            c = f"mo_{y}_{m}"
            d[c] = (d["treated"] * d["main"] * (d["year"] == y) * (d["mo"] == m)).astype(int)
            cols.append(c)
    need = [o, "code", "unit", "mkt_fe", "tr_fe"] + cols
    sub = d[need].dropna()
    fit = pf.feols(f"{o} ~ {' + '.join(cols)} | unit + mkt_fe + tr_fe", data=d.loc[sub.index], vcov={"CRV1": "code"})
    names = list(fit._coefnames)
    ix = [names.index(c) for c in cols]
    b = np.array([fit.coef()[c] for c in cols])
    V = np.asarray(fit._vcov)[np.ix_(ix, ix)]
    placebo = [y for y in years if y != REFORM]
    T = np.zeros((len(MONTHS), len(cols)))
    for i, m in enumerate(MONTHS):
        T[i, cols.index(f"mo_{REFORM}_{m}")] = 1.0
        for y in placebo:
            T[i, cols.index(f"mo_{y}_{m}")] = -1.0 / len(placebo)
    cb = T @ b
    cV = T @ V @ T.T
    yr_coef = {y: np.array([b[cols.index(f"mo_{y}_{m}")] for m in MONTHS]) for y in years}
    return {"cb": cb, "cV": cV, "df": df_t(fit), "N": int(fit._N), "n_stocks": int(sub["code"].nunique()),
            "yr_coef": yr_coef}


R_HONEST = r"""
args <- commandArgs(trailingOnly = TRUE)
libs <- Sys.getenv("R_LIBS")
if (nzchar(libs)) .libPaths(c(strsplit(libs, ":", fixed = TRUE)[[1]], .libPaths()))
suppressPackageStartupMessages(library(HonestDiD))
if (as.character(packageVersion("HonestDiD")) != "0.2.6")
  stop("HonestDiD 0.2.6 required; found ", as.character(packageVersion("HonestDiD")))
N_PRE <- 5L
N_POST <- 6L
N <- N_PRE + N_POST
MBAR_FIX <- c(0, 0.25, 0.5, 1, 1.5)
MBAR_SCAN <- c(0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 32, 64)
N_BISECT <- 10L
inp <- read.csv(args[1], stringsAsFactors = FALSE)
covers_zero <- function(lb, ub) lb <= 0 && ub >= 0
l_vec <- matrix(rep(1 / N_POST, N_POST), ncol = 1)
rows <- list()
add <- function(...) rows[[length(rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)
for (s in unique(inp$series)) {
  d <- inp[inp$series == s, ]
  sb <- d[d$kind == "beta", ]
  sb <- sb[order(sb$i), ]
  b <- sb$value
  if (length(b) != N) stop("expected 11 coefficients for ", s)
  sg <- d[d$kind == "sigma", ]
  S <- matrix(0, N, N)
  S[cbind(sg$i, sg$j)] <- sg$value
  if (max(abs(S - t(S))) > 1e-10) stop("sigma not symmetric for ", s)
  ev <- eigen(S, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) < -1e-10 * max(abs(ev))) stop("sigma not positive semidefinite for ", s)
  rm_eval <- function(m) {
    r <- createSensitivityResults_relativeMagnitudes(betahat = b, sigma = S, numPrePeriods = N_PRE,
                                                     numPostPeriods = N_POST, Mbarvec = m, l_vec = l_vec)
    c(lb = r$lb[1], ub = r$ub[1], method = r$method[1])
  }
  for (m in MBAR_FIX) {
    v <- rm_eval(m)
    lb <- as.numeric(v["lb"])
    ub <- as.numeric(v["ub"])
    add(series = s, kind = "relative_magnitudes", Mbar = m, lb = lb, ub = ub,
        includes_zero = covers_zero(lb, ub), method = v["method"], value = NA_real_)
  }
  lo <- NA_real_
  hi <- NA_real_
  for (m in MBAR_SCAN) {
    v <- rm_eval(m)
    if (covers_zero(as.numeric(v["lb"]), as.numeric(v["ub"]))) { hi <- m; break }
    lo <- m
  }
  bd <- NA_real_
  if (!is.na(hi)) {
    if (hi == 0) {
      bd <- 0
    } else {
      a <- lo
      z <- hi
      for (k in seq_len(N_BISECT)) {
        mid <- (a + z) / 2
        v <- rm_eval(mid)
        if (covers_zero(as.numeric(v["lb"]), as.numeric(v["ub"]))) z <- mid else a <- mid
      }
      bd <- z
    }
  }
  add(series = s, kind = "breakdown_Mbar", Mbar = NA_real_, lb = NA_real_, ub = NA_real_,
      includes_zero = NA, method = "", value = bd)
}
res <- do.call(rbind, rows)
write.csv(res, args[2], row.names = FALSE)
cat("wrote", nrow(res), "rows\n")
"""


def honest(series):
    """series: name -> (beta vector of length 11, one-way covariance 11 x 11). Runs HonestDiD 0.2.6 through Rscript,
    two processes at a time (thread limit)."""
    from concurrent.futures import ThreadPoolExecutor
    if not os.environ.get("R_LIBS"):
        raise SystemExit("R_LIBS is not set: point it at the library holding HonestDiD 0.2.6")
    names = list(series)
    chunks = [names[0::2], names[1::2]]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        script = tdp / "honest.R"
        script.write_text(R_HONEST)

        def one(i, chunk):
            rows = []
            for name in chunk:
                b, S = series[name]
                for j, v in enumerate(b):
                    rows.append({"series": name, "kind": "beta", "i": j + 1, "j": 0, "value": float(v)})
                for j in range(len(b)):
                    for k in range(len(b)):
                        rows.append({"series": name, "kind": "sigma", "i": j + 1, "j": k + 1,
                                     "value": float(S[j, k])})
            inp = tdp / f"input_{i}.csv"
            outp = tdp / f"output_{i}.csv"
            pd.DataFrame(rows).to_csv(inp, index=False)
            subprocess.run(["Rscript", str(script), str(inp), str(outp)], check=True, env=os.environ)
            return pd.read_csv(outp)

        with ThreadPoolExecutor(max_workers=2) as ex:
            parts = list(ex.map(lambda ic: one(*ic), enumerate(chunks)))
        res = pd.concat(parts, ignore_index=True)
    res["part"] = res["series"].str.split("|").str[0]
    res["outcome"] = res["series"].str.split("|").str[1]
    return res


# ------------------------------------------------------------------ B7 Holm
def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="placebo years to consider (default: every placebo year whose panel exists)")
    ap.add_argument("--out", type=Path, default=ROOT / "results", help="output folder (default results/)")
    ap.add_argument("--validation", type=Path, default=ROOT / "results" / "rev2_inclusion.csv")
    ap.add_argument("--B", type=int, default=499, help="bootstrap draws for B6 (plan: 499)")
    ap.add_argument("--skip-honest", action="store_true", help="skip the HonestDiD step (B3)")
    ap.add_argument("--logvr-only", action="store_true", help="run only the B6 bootstrap, one year at a time")
    args = ap.parse_args()
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.years is None:
        cand = [y for y in PLACEBO_YEARS if PANEL[y].exists()]
    else:
        bad = [y for y in args.years if y not in PLACEBO_YEARS]
        if bad:
            raise SystemExit(f"--years must be placebo years in {PLACEBO_YEARS}; got {bad}")
        cand = sorted(set(args.years))
    missing = [y for y in cand if not PANEL[y].exists()]
    if missing:
        raise SystemExit(f"panels missing for {missing}")
    used, incl_rows = inclusion(args.validation, cand)
    for r in incl_rows:
        print(f"inclusion {r['year']}: {r['status']} ({r['reason']})")
    print(f"placebo years used: {used}")

    raws = {y: load_raw(y) for y in [REFORM] + used}
    patch_calendar(raws)
    if args.logvr_only:
        vrows = []
        for y in [REFORM] + used:
            vrows += vr_block(build(y, raws.pop(y)), args.B)
            print(f"log VR bootstrap {y} done in {time.time() - t0:.0f} s")
        pd.DataFrame(vrows).to_csv(args.out / "rev2_logvr.csv", index=False)
        return
    bundles = {}
    for y in [REFORM] + used:
        bundles[y] = build(y, raws[y])
    del raws
    years = [REFORM] + used
    print(f"built in {time.time() - t0:.0f} s")

    full_cache = {}
    singles, pooled, errors, not_est = estimate(bundles, years, used, full_cache)
    print(f"estimates done in {time.time() - t0:.0f} s; not estimable {len(not_est)}; errors {len(errors)}")

    # ---- B1 / B2 outputs
    years_rows = list(incl_rows)
    for r in singles.to_dict("records"):
        years_rows.append({"table": "single-year", "outcome": r["outcome"], "sample": r["sample"],
                           "variant": r["variant"], "year": r["year"], "contrast": "st_main_post",
                           "coef": r["coef"], "se": r["se"], "t": r["t"], "p": r["p"], "df": r["df"],
                           "N": r["N"], "n_stocks": r["n_stocks"], "n_dates": r["n_dates"],
                           "years_in_model": str(r["year"])})
    for r in pooled.to_dict("records"):
        years_rows.append({"table": "pooled contrast", "outcome": r["outcome"], "sample": r["sample"],
                           "variant": r["variant"], "year": "pooled", "contrast": r["contrast"],
                           "coef": r["coef"], "se": r["se"], "t": r["t"], "p": r["p"], "df": r["df"],
                           "N": r["N"], "n_stocks": r["n_stocks"], "n_dates": r["n_dates"],
                           "years_in_model": r["years"]})
    years_rows += not_est + errors
    pd.DataFrame(years_rows).to_csv(args.out / "rev2_years.csv", index=False)

    between = between_table(singles, used)
    between.to_csv(args.out / "rev2_between.csv", index=False)

    asym_rows = []
    for (v, smp, o), g in between.groupby(["variant", "sample", "outcome"]):
        if o not in ASYM_OUT:
            continue
        r = {"variant": v, "sample": smp, "outcome": o}
        for y in years:
            sel = singles[(singles["variant"] == v) & (singles["sample"] == smp) & (singles["outcome"] == o)
                          & (singles["year"] == y)]
            r[f"b_{y}"] = float(sel["coef"].iloc[0]) if len(sel) else np.nan
            r[f"se_{y}"] = float(sel["se"].iloc[0]) if len(sel) else np.nan
        pm = pooled[(pooled["variant"] == v) & (pooled["sample"] == smp) & (pooled["outcome"] == o)
                    & (pooled["contrast"] == "2026 minus mean(placebo)")]
        if len(pm):
            r.update(pooled_minus_mean=float(pm["coef"].iloc[0]), pooled_se=float(pm["se"].iloc[0]),
                     pooled_p=float(pm["p"].iloc[0]))
        r.update(between_minus_mean=float(g["b2026"].iloc[0] - g["placebo_mean"].iloc[0]) if "placebo_mean" in g
                 else np.nan, between_t=float(g["t"].iloc[0]) if "t" in g else np.nan,
                 between_p=float(g["p"].iloc[0]) if "p" in g else np.nan)
        r["claim_asymmetry"] = bool(v == "full" and smp == "all" and r.get("pooled_p", 1) < 0.05
                                    and r.get("between_p", 1) < 0.05)
        asym_rows.append(r)
    pd.DataFrame(asym_rows).to_csv(args.out / "rev2_asymmetry.csv", index=False)

    # ---- B3 monthly coefficients (full sample) and HonestDiD
    mrows, hser = [], {}
    for o in MONTH_OUT:
        FR, CL = {}, {}
        for y in years:
            FR[y], CL[y] = get_frame(full_cache[y], o, "all")
        for y in years:
            s = monthly_single(FR[y], o)
            for i, m in enumerate(MONTHS):
                mrows.append({"table": "monthly single-year", "outcome": o, "year": y, "month": f"{y}-{m}",
                              "coef": s["b"][i], "se_twoway": s["se2"][i], "se_oneway_stock": float(np.sqrt(s["V1"][i, i])),
                              "ci95_lo": s["b"][i] - 1.96 * s["se2"][i], "ci95_hi": s["b"][i] + 1.96 * s["se2"][i],
                              "p_twoway": s["p2"][i], "N": s["N"], "n_stocks": s["n_stocks"],
                              "n_treated_main_obs": s["ntm"][i], "reference": False})
            mrows.append({"table": "monthly single-year", "outcome": o, "year": y, "month": f"{y}-06",
                          "coef": 0.0, "se_twoway": np.nan, "se_oneway_stock": np.nan, "ci95_lo": np.nan,
                          "ci95_hi": np.nan, "p_twoway": np.nan, "N": s["N"], "n_stocks": s["n_stocks"],
                          "n_treated_main_obs": np.nan, "reference": True})
            if y == REFORM:
                hser[f"a|{o}"] = (s["b"], s["V1"])
        if used:
            pl = monthly_pooled(FR, o, years)
            for i, m in enumerate(MONTHS):
                se = float(np.sqrt(pl["cV"][i, i]))
                est = float(pl["cb"][i])
                mrows.append({"table": "2026 minus mean (pooled, stock-clustered)", "outcome": o, "year": "2026 minus mean",
                              "month": f"2026-{m}", "coef": est, "se_twoway": np.nan, "se_oneway_stock": se,
                              "ci95_lo": est - stats.t.ppf(0.975, pl["df"]) * se,
                              "ci95_hi": est + stats.t.ppf(0.975, pl["df"]) * se, "p_twoway": np.nan,
                              "N": pl["N"], "n_stocks": pl["n_stocks"], "n_treated_main_obs": np.nan,
                              "reference": False})
            hser[f"b|{o}"] = (pl["cb"], pl["cV"])
    pd.DataFrame(mrows).to_csv(args.out / "rev2_monthly.csv", index=False)

    # ---- B6 log VR bootstrap (full sample)
    vrows = []
    for y in years:
        vrows += vr_block(bundles[y], args.B)
    pd.DataFrame(vrows).to_csv(args.out / "rev2_logvr.csv", index=False)
    print(f"bootstrap done in {time.time() - t0:.0f} s")

    # ---- B7 Holm: cross-year family (full sample) and directional family
    hrows = []
    fam = {"cross-year (2026 minus mean, full sample)": ["y_on_w", "C1", "C2", "limit_close", "range_w"],
           "directional (A_C1, A_C2)": ["A_C1", "A_C2"]}
    for label, outs in fam.items():
        sel = pooled[(pooled["variant"] == "full") & (pooled["sample"] == "all")
                     & (pooled["contrast"] == "2026 minus mean(placebo)") & (pooled["outcome"].isin(outs))]
        if not len(sel):
            continue
        adj = holm(sel["p"].to_numpy())
        for (_, r), a in zip(sel.iterrows(), adj):
            bt = between[(between["variant"] == "full") & (between["sample"] == "all")
                         & (between["outcome"] == r["outcome"])]
            hrows.append({"family": label, "outcome": r["outcome"], "contrast": r["contrast"], "coef": r["coef"],
                          "p_raw_clustered": r["p"], "p_holm_clustered": a,
                          "p_between_year_unadjusted": float(bt["p"].iloc[0]) if len(bt) and "p" in bt else np.nan})
    pd.DataFrame(hrows).to_csv(args.out / "rev2_holm.csv", index=False)

    if args.skip_honest:
        print("HonestDiD skipped (--skip-honest)")
    else:
        hres = honest(hser)
        hres.to_csv(args.out / "rev2_honest.csv", index=False)
        print(f"HonestDiD done in {time.time() - t0:.0f} s")

    print(f"wrote outputs to {args.out} in {time.time() - t0:.0f} s")
    if errors:
        print(f"model errors: {len(errors)} (see table 'error' in rev2_years.csv)", file=sys.stderr)


if __name__ == "__main__":
    main()
