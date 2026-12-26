"""Stage 17: second-revision analyses B4 (decomposition on the regression scale), B5 (attrition and the all-events
overnight sample), B6 second bullet (variance in levels) and B7 (Holm adjustment, earnings family only), as written in
docs/revision_plan_2.md.

Run from the repository root:  python3 code/17_decomposition_fe.py

Modules are loaded by file path (names start with digits) and reused, not copied:
  05_analysis.py    prep, h3_events, run-style FE fits, winsor, rounded limits, fixed_limit_hits, h2_long constants
  09_decomposition.py  daily (2025, 2026), a1 attrition flow, stock_period_parts (variance parts), ddd_parts / cell
                    logic of the raw-mean decomposition
  14_years.py       load_raw and PANEL path for the 2024 placebo (data/placebo2024/panel_2024.parquet)
  12_robust.py      holm()
Not imported: 13_earnings.py (its import calls get_logger). Its output results/rev_earnings.csv is read instead, and
the Holm step uses those existing p-values without re-estimation.

Estimation: Model A FE (code + mkt_date + tr_date on events; code + mkt_post + tr_post on stock-periods), CRV1 clustering
by code and date (events) or by code (stock-periods). Bootstrap: stock-level multiplicities, B = 499, one draw set shared
by the raw-mean and the regression decomposition. Seed: 20260706. At most 2 threads.

Outputs (results/)
  rev2_decomposition_fe.csv  B4. Regression-scale decomposition of the overnight DDD (y_on_w): full-event regression,
                             composition / within by ordering V1 (pre means), V2 (post means), their average;
                             raw-mean version beside it; identity checks
  rev2_attrition.csv         B5. MT attrition flow, 2026 (main) with 2025 and 2024 placebos
  rev2_all_events.csv        B5. Overnight regression on the old window sample vs all events with a valid next open,
                             2026, 2025, 2024; sample-difference table
  rev2_variance_levels.csv   B6. V_ON, V_ID, 2 x Cov, V_CC in levels (Model A, stock x period), identity checks,
                             ratio-of-means share, 2026 / 2025 / 2024
  rev2_holm_earnings.csv     B7. Holm within the earnings family (5 main outcomes; check spec reported separately)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "2"

import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyfixest as pf  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("analysis05", "05_analysis.py")
D9 = _load("decomp09", "09_decomposition.py")
Y14 = _load("years14", "14_years.py")
H12 = _load("robust12", "12_robust.py")

# Register the 2024 placebo in every copy of 05 that prep(), h3_events(), year_days() and h2_long() read.
# (14_years.py does this only for its own copy.)
for _mod in (A, D9.A, Y14.A):
    _mod.EVENT[2024] = Y14.EVENT[2024]
    _mod.FREEZE[2024] = Y14.FREEZE[2024]
    _mod.SAMPLE[2024] = (Y14.SAMPLE_START[2024], "2024-12-24")

YEARS = (2026, 2025, 2024)
B_BOOT = 499
SEED = A.SEED
FE = ["code", "mkt_date", "tr_date"]
CRV_EV = {"CRV1": "code+date_s"}
GROUPS4 = ["MT", "MC", "GT", "GC"]
GIDX = {g: i for i, g in enumerate(GROUPS4)}
ALPHA_NOTE = "95% CI: pyfixest confint (t with CRV1 df) for regressions; percentile 2.5/97.5 for bootstrap"


# ------------------------------------------------------------------ data
def daily(year: int) -> pd.DataFrame:
    """Prepared stock-day frame with the cal index. 2025 and 2026 as in 09; 2024 with pre-reform limits throughout."""
    if year in (2025, 2026):
        return D9.daily(year)
    raw = A.fixed_limit_hits(Y14.load_raw(year))
    p = A.prep(raw, year, None)
    p["cal"] = p["date_s"].map(A.CAL_IDX).astype(int)
    return p


def fit_ev(d: pd.DataFrame, y: str, weights: str | None = None):
    """Model A on an event (or stock-day) frame: y ~ st_main_post | code + mkt_date + tr_date.
    Clustered by code and date (CRV1) unless weights are given (bootstrap point estimates only, iid)."""
    cols = [y, "st_main_post", "code", "mkt_date", "tr_date", "date_s"] + ([weights] if weights else [])
    sub = d[cols].dropna()
    dd = d.loc[sub.index]
    if weights:
        fit = pf.feols(f"{y} ~ st_main_post | code + mkt_date + tr_date", data=dd, weights=weights, vcov="iid")
    else:
        fit = pf.feols(f"{y} ~ st_main_post | code + mkt_date + tr_date", data=dd, vcov=CRV_EV)
    return fit, sub


def fit_row(fit, sub, term="st_main_post") -> dict:
    ci = fit.confint().loc[term].values
    return {"estimate": float(fit.coef()[term]), "clust_se": float(fit.se()[term]),
            "clust_p": float(fit.pvalue()[term]), "clust_ci_lo": float(ci[0]), "clust_ci_hi": float(ci[1]),
            "N": int(fit._N), "n_stocks": int(sub["code"].nunique()), "n_dates": int(sub["date_s"].nunique())}


# ------------------------------------------------------------------ B4 decomposition
def event_sample(E: pd.DataFrame) -> pd.DataFrame:
    """Decomposition sample exactly as 09 a2: window_ok, not an ex-date, valid overnight return."""
    S = E[E["window_ok"] & ~E["exdate"].astype(bool) & E["y_on"].notna()].copy()
    S["L"] = (S["limit_close"] == 1).astype(bool)
    S["gi"] = S["group"].map(GIDX).astype(int)
    S["yv"] = S["y_on_w"]
    S = S.reset_index(drop=True)
    return S


def cell_means_weighted(S: pd.DataFrame, wev: np.ndarray):
    """Weighted cell counts and means by (group, limit class, period). Returns ws, mean arrays of shape (4, 2, 2)
    indexed [group, L (0 = other, 1 = limit close), post]."""
    cell = S["gi"].values * 4 + S["L"].values.astype(int) * 2 + S["post"].values.astype(int)
    ws = np.bincount(cell, weights=wev, minlength=16)
    sy = np.bincount(cell, weights=wev * S["yv"].values, minlength=16)
    with np.errstate(all="ignore"):
        mu = (sy / ws).reshape(4, 2, 2)
    return ws.reshape(4, 2, 2), mu


def raw_ddd(ws: np.ndarray, mu: np.ndarray) -> dict:
    """Raw-mean DDD and its composition / within parts (09 ddd_parts) from cell counts and means."""
    nL = ws[:, 1, :]
    nN = ws[:, 0, :]
    mL = mu[:, 1, :]
    mN = mu[:, 0, :]
    return D9.ddd_parts(nL, nN, mL, mN)


def wmeans_per_row(S: pd.DataFrame, mu: np.ndarray, post: int) -> np.ndarray:
    return mu[S["gi"].values, S["L"].values.astype(int), post]


def decomposition(E: pd.DataFrame, p26: pd.DataFrame, rows: list, checks: list):
    S = event_sample(E)
    Wfull = E[E["window_ok"]].copy()
    ones = np.ones(len(S))
    _, mu_pt = cell_means_weighted(S, ones)
    S["W1"] = wmeans_per_row(S, mu_pt, 0)  # V1: pre-period cell means for every event
    S["W2"] = wmeans_per_row(S, mu_pt, 1)  # V2: post-period cell means for every event
    S["D1"] = S["yv"] - S["W1"]
    S["D2"] = S["yv"] - S["W2"]
    samp = "decomp_S (window_ok, not ex-date, y_on notna)"

    # ---- regression-scale point estimates on the exact sample (unweighted), clustered by code and date
    fits = {k: fit_ev(S, c) for k, c in [("total", "yv"), ("V1_comp", "W1"), ("V1_within", "D1"),
                                         ("V2_comp", "W2"), ("V2_within", "D2")]}
    pt = {k: fit_row(*v) for k, v in fits.items()}
    Ns = {k: v["N"] for k, v in pt.items()}
    checks.append({"table": "identity", "check": "N equal across total, W1, D1, W2, D2 regressions",
                   "value": float(len(set(Ns.values())) == 1), "detail": str(Ns)})
    for o in ("V1", "V2"):
        idv = pt["total"]["estimate"] - (pt[f"{o}_comp"]["estimate"] + pt[f"{o}_within"]["estimate"])
        checks.append({"table": "identity", "check": f"FE coef total - ({o} composition + {o} within), regression",
                       "value": float(idv), "detail": "should be 0 (linearity of OLS in the outcome)"})

    # ---- raw-mean point estimates (09 definitions) on the same sample
    ws1, mu1 = cell_means_weighted(S, ones)
    raw_pt = raw_ddd(ws1, mu1)
    for o, lab in (("V1", "V1 (pre means)"), ("V2", "V2 (post means)")):
        checks.append({"table": "identity", "check": f"raw-mean total - ({o} composition + {o} within)",
                       "value": float(raw_pt["total"] - (raw_pt[f"{o}_composition"] + raw_pt[f"{o}_within"])),
                       "detail": "exact identity on raw means"})
    r09 = pd.read_csv(RESULTS / "rev_decomposition.csv")
    ref = r09[(r09["table"] == "A2 DDD") & (r09["outcome"] == "y_on_w")]
    ref = dict(zip(ref["component"], ref["estimate"]))
    for k in ("total", "V1_composition", "V1_within", "V2_composition", "V2_within"):
        checks.append({"table": "check", "check": f"raw-mean point {k} minus results/rev_decomposition.csv",
                       "value": float(raw_pt[k] - ref[k]), "detail": "should be 0 (same sample, same definitions)"})

    # ---- stock bootstrap: multiplicities shared by the raw-mean and the regression versions
    rng = np.random.default_rng(SEED)
    universe = {g: sorted(p26.loc[p26["group"] == g, "code"].unique()) for g in GROUPS4}
    M = {}
    for g in GROUPS4:
        n = len(universe[g])
        idx = rng.integers(0, n, size=(B_BOOT, n))
        m = np.zeros((B_BOOT, n))
        np.add.at(m, (np.repeat(np.arange(B_BOOT), n), idx.ravel()), 1.0)
        M[g] = m
    pos = {g: pd.Series(np.arange(len(universe[g])), index=universe[g]) for g in GROUPS4}
    row_g, col_g = {}, {}
    for g in GROUPS4:
        mask = (S["group"] == g).values
        row_g[g] = np.where(mask)[0]
        col_g[g] = pos[g].loc[S.loc[mask, "code"]].values
    assert sum(len(v) for v in row_g.values()) == len(S)  # each stock sits in one group

    gi, Lv, postv = S["gi"].values, S["L"].values.astype(int), S["post"].values.astype(int)
    base = S[["yv", "st_main_post", "code", "mkt_date", "tr_date", "date_s"]].copy()
    keys = ["raw_total", "raw_V1c", "raw_V1w", "raw_V2c", "raw_V2w",
            "reg_total", "reg_V1c", "reg_V1w", "reg_V2c", "reg_V2w"]
    res = {k: [] for k in keys}
    nvalid = 0
    for b in range(B_BOOT):
        wev = np.zeros(len(S))
        for g in GROUPS4:
            wev[row_g[g]] = M[g][b, col_g[g]]
        ws, mu = cell_means_weighted(S, wev)
        if not np.all(ws > 0):  # empty group x class x period cell: undefined in this draw (09 rule)
            continue
        nvalid += 1
        rp = raw_ddd(ws, mu)
        res["raw_total"].append(rp["total"])
        res["raw_V1c"].append(rp["V1_composition"]); res["raw_V1w"].append(rp["V1_within"])
        res["raw_V2c"].append(rp["V2_composition"]); res["raw_V2w"].append(rp["V2_within"])
        keep = wev > 0
        Sb = base[keep].copy()
        Sb["wt"] = wev[keep]
        Sb["w1b"] = mu[gi[keep], Lv[keep], 0]
        Sb["w2b"] = mu[gi[keep], Lv[keep], 1]
        by = fit_ev(Sb, "yv", weights="wt")[0].coef()["st_main_post"]
        b1 = fit_ev(Sb, "w1b", weights="wt")[0].coef()["st_main_post"]
        b2 = fit_ev(Sb, "w2b", weights="wt")[0].coef()["st_main_post"]
        res["reg_total"].append(by)
        res["reg_V1c"].append(b1); res["reg_V1w"].append(by - b1)
        res["reg_V2c"].append(b2); res["reg_V2w"].append(by - b2)
    arr = {k: np.asarray(v) for k, v in res.items()}
    arr["raw_avgc"] = 0.5 * (arr["raw_V1c"] + arr["raw_V2c"])
    arr["raw_avgw"] = 0.5 * (arr["raw_V1w"] + arr["raw_V2w"])
    arr["reg_avgc"] = 0.5 * (arr["reg_V1c"] + arr["reg_V2c"])
    arr["reg_avgw"] = 0.5 * (arr["reg_V1w"] + arr["reg_V2w"])

    def bs(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return float(np.std(x, ddof=1)), float(lo), float(hi)

    def out(method, ordering, component, point, boot_arr, clust=None):
        se, lo, hi = bs(boot_arr)
        r = {"table": "decomposition", "method": method, "sample": samp, "outcome": "y_on_w",
             "ordering": ordering, "component": component, "estimate": float(point),
             "boot_se": se, "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_B": B_BOOT, "boot_valid_draws": len(boot_arr)}
        if clust is not None:
            r.update({k: clust[k] for k in ("clust_se", "clust_p", "clust_ci_lo", "clust_ci_hi", "N", "n_stocks",
                                            "n_dates")})
        rows.append(r)

    # FE regression
    out("FE regression", "none", "total", pt["total"]["estimate"], arr["reg_total"], pt["total"])
    out("FE regression", "V1 (pre means)", "composition", pt["V1_comp"]["estimate"], arr["reg_V1c"], pt["V1_comp"])
    out("FE regression", "V1 (pre means)", "within", pt["V1_within"]["estimate"], arr["reg_V1w"], pt["V1_within"])
    out("FE regression", "V2 (post means)", "composition", pt["V2_comp"]["estimate"], arr["reg_V2c"], pt["V2_comp"])
    out("FE regression", "V2 (post means)", "within", pt["V2_within"]["estimate"], arr["reg_V2w"], pt["V2_within"])
    out("FE regression", "avg(V1,V2)", "composition",
        0.5 * (pt["V1_comp"]["estimate"] + pt["V2_comp"]["estimate"]), arr["reg_avgc"])
    out("FE regression", "avg(V1,V2)", "within",
        0.5 * (pt["V1_within"]["estimate"] + pt["V2_within"]["estimate"]), arr["reg_avgw"])
    # raw means
    out("raw means", "none", "total", raw_pt["total"], arr["raw_total"])
    out("raw means", "V1 (pre means)", "composition", raw_pt["V1_composition"], arr["raw_V1c"])
    out("raw means", "V1 (pre means)", "within", raw_pt["V1_within"], arr["raw_V1w"])
    out("raw means", "V2 (post means)", "composition", raw_pt["V2_composition"], arr["raw_V2c"])
    out("raw means", "V2 (post means)", "within", raw_pt["V2_within"], arr["raw_V2w"])
    out("raw means", "avg(V1,V2)", "composition",
        0.5 * (raw_pt["V1_composition"] + raw_pt["V2_composition"]), arr["raw_avgc"])
    out("raw means", "avg(V1,V2)", "within",
        0.5 * (raw_pt["V1_within"] + raw_pt["V2_within"]), arr["raw_avgw"])
    checks.append({"table": "check", "check": "valid bootstrap draws (of B)", "value": float(nvalid),
                   "detail": f"B = {B_BOOT}; draws with an empty cell are dropped (same rule as 09)"})

    # full-event regression (H3 sample), beside the decomposition sample
    fw, sw = fit_ev(Wfull, "y_on_w")
    fr = fit_row(fw, sw)
    rows.append({"table": "decomposition", "method": "FE regression", "sample": "full_event (window_ok, H3)",
                 "outcome": "y_on_w", "ordering": "none", "component": "total", "estimate": fr["estimate"],
                 "clust_se": fr["clust_se"], "clust_p": fr["clust_p"], "clust_ci_lo": fr["clust_ci_lo"],
                 "clust_ci_hi": fr["clust_ci_hi"], "N": fr["N"], "n_stocks": fr["n_stocks"],
                 "n_dates": fr["n_dates"]})
    return S


# ------------------------------------------------------------------ B5 attrition
PLAN_STEP = {
    "stock_days": "1 stock-days in period",
    "stock_days_with_t5_room": "2 stock-days with five following trading days in period",
    "events": "3 events (all, in period)",
    "events_with_t5_room": "4 events with five following trading days in period",
    "events_complete_window": "5 complete windows (t+1..t+5 in same period)",
    "a2_sample": "6 valid overnight return (complete window, t+1 not ex-date)",
    "complete_window_valid_on_t1": "6a complete window with non-missing overnight return",
    "limit_close_events": "memo: limit-close events (all)",
    "limit_close_complete_window": "memo: limit-close events, complete window",
    "nonlimit_complete_window": "memo: other events, complete window",
    "stocks": "memo: stocks",
    "stocks_min40_days": "memo: stocks with at least 40 days",
    "event_share_with_room": "memo: events with room / stock-days with room",
}


def attrition(rows: list):
    for year in YEARS:
        p = daily(year)
        E = A.h3_events(p)
        flow: list = []
        D9.a1(year, p, E, flow)
        mt = [r for r in flow if r["group"] == "MT"]
        vals = {(r["period"], r["quantity"]): r["value"] for r in mt}
        for r in mt:
            rows.append({"year": year, "group": "MT", "period": r["period"], "step": PLAN_STEP.get(r["quantity"], r["quantity"]),
                         "quantity": r["quantity"], "value": r["value"], "plan_value": r["plan_value"]})
        for per in ("pre", "post"):
            d_days = vals[(per, "stock_days")] - vals[(per, "stock_days_with_t5_room")]
            d_ev = vals[(per, "events")] - vals[(per, "events_with_t5_room")]
            rows.append({"year": year, "group": "MT", "period": per,
                         "step": "drop: stock-days without five following trading days",
                         "quantity": "stock_days_dropped_no_t5", "value": float(d_days), "plan_value": np.nan})
            rows.append({"year": year, "group": "MT", "period": per,
                         "step": "drop: events without five following trading days",
                         "quantity": "events_dropped_no_t5", "value": float(d_ev), "plan_value": np.nan})


# ------------------------------------------------------------------ B5 all events
def all_events(rows: list, diff_rows: list):
    for year in YEARS:
        p = daily(year)
        E = A.h3_events(p)
        old = E[E["window_ok"] & E["y_on_w"].notna()].copy()            # 05 H3 sample
        new = E[E["y_on"].notna() & (E["post_1"] == E["post"])].copy()  # valid next open, same period as t
        new["y_on_w_all"] = A.winsor(new["y_on"])
        old_keys = set(zip(old["code"], old["cal"]))
        new_keys = set(zip(new["code"], new["cal"]))
        assert len(old_keys) == len(old) and len(new_keys) == len(new)
        missing = old_keys - new_keys
        added = new[[(c, k) not in old_keys for c, k in zip(new["code"], new["cal"])]]
        mm = old[["code", "cal", "y_on"]].merge(new[["code", "cal", "y_on"]], on=["code", "cal"],
                                                suffixes=("_o", "_n"))
        diff_rows.append({"year": year, "item": "events in old window sample (H3)", "value": len(old)})
        diff_rows.append({"year": year, "item": "events with valid next open, same period (all events)",
                          "value": len(new)})
        diff_rows.append({"year": year, "item": "old-sample events missing from new sample (should be 0)",
                          "value": len(missing)})
        diff_rows.append({"year": year, "item": "added events (new minus old)", "value": len(added)})
        diff_rows.append({"year": year, "item": "max |y_on old - y_on new| on common events (should be 0)",
                          "value": float((mm["y_on_o"] - mm["y_on_n"]).abs().max()) if len(mm) else np.nan})
        for g in ("MT", "MC", "GT", "GC"):
            for per, pv in (("pre", 0), ("post", 1)):
                for lc in (0, 1):
                    sel = (added["group"] == g) & (added["post"] == pv) & (added["limit_close"] == lc)
                    diff_rows.append({"year": year, "item": f"added: group {g}, {per}, limit_close={lc}",
                                      "value": int(sel.sum())})
        n_w_changed = int((old[["code", "cal", "y_on_w"]].merge(new[["code", "cal", "y_on_w_all"]],
                                                                 on=["code", "cal"])
                           .pipe(lambda m: (m["y_on_w"] - m["y_on_w_all"]).abs() > 1e-12)).sum())
        note_old = ("H3 sample: window_ok (t+1..t+5 present in the same period) and y_on_w notna; winsor 1/99 on "
                    "this sample")
        note_new = (f"all events with valid next open: y_on notna and t+1 in the same period, no t+2..t+5 "
                    f"requirement; keeps all {len(old)} old events and adds {len(added)}; raw y_on identical on "
                    f"common events; winsor 1/99 recomputed on this sample changes y_on_w for {n_w_changed} common "
                    f"events")
        # regressions: old sample, and all events (winsorised on the all-events sample, as in prep)
        for samp_name, frame, outcomes in (
            ("old window sample (H3)", old, [("y_on_w", "y_on_w"), ("y_on", "y_on")]),
            ("all events with valid next open", new, [("y_on_w_all", "y_on_w (winsor on this sample)"),
                                                      ("y_on", "y_on (raw)")]),
        ):
            for col, label in outcomes:
                fit, sub = fit_ev(frame, col)
                grp = frame.loc[sub.index, "group"]
                r = {"year": year, "sample": samp_name, "outcome": label, "term": "st_main_post",
                     "sample_note": note_old if samp_name.startswith("old") else note_new,
                     "N_events_input": int(frame[col].notna().sum()),
                     "n_MT": int((grp == "MT").sum()), "n_MC": int((grp == "MC").sum()),
                     "n_GT": int((grp == "GT").sum()), "n_GC": int((grp == "GC").sum())}
                r.update(fit_row(fit, sub))
                rows.append(r)


# ------------------------------------------------------------------ B6 variance levels
def var_levels(rows: list, desc: list, checks: list):
    for year in YEARS:
        p = daily(year)
        _, SP = D9.stock_period_parts(p, year)
        SP = SP.copy()
        SP["cov2"] = 2.0 * SP["cov"]
        err = float((SP["v_cc"] - (SP["v_on"] + SP["v_id"] + SP["cov2"])).abs().max())
        checks.append({"table": "identity", "check": f"{year}: max |V_CC - (V_ON + V_ID + 2 Cov)| stock-period",
                       "value": err, "detail": "should be about 1e-13"})
        # winsorised check (1/99 within sample) because levels are heavy-tailed
        for c in ["v_on", "v_id", "cov2", "v_cc"]:
            SP[f"{c}_w"] = A.winsor(SP[c])
            est = {}
        for c in ["v_on", "v_id", "cov2", "v_cc"]:
            d = SP.dropna(subset=[c, "st_main_post", "code", "mkt_post", "tr_post"])
            fit = pf.feols(f"{c} ~ st_main_post | code + mkt_post + tr_post", data=d, vcov={"CRV1": "code"})
            ci = fit.confint().loc["st_main_post"].values
            est[c] = fit.coef()["st_main_post"]
            rows.append({"year": year, "block": "levels, Model A (stock x period, FE code + mkt_post + tr_post, "
                         "CRV1 by code)", "outcome": c, "term": "st_main_post",
                         "estimate": float(fit.coef()["st_main_post"]), "clust_se": float(fit.se()["st_main_post"]),
                         "clust_p": float(fit.pvalue()["st_main_post"]), "clust_ci_lo": float(ci[0]),
                         "clust_ci_hi": float(ci[1]), "N": int(fit._N), "n_stocks": int(d["code"].nunique()),
                         "n_periods": 2, "N_input": len(d), "mean_all": float(d[c].mean()),
                         "p01": float(d[c].quantile(0.01)), "p99": float(d[c].quantile(0.99)),
                         "max": float(d[c].max())})
        # winsorised version of the same four outcomes (check; the identity does not hold for this block because
        # each component is winsorised separately)
        for c in ["v_on", "v_id", "cov2", "v_cc"]:
            d = SP.dropna(subset=[f"{c}_w", "st_main_post", "code", "mkt_post", "tr_post"])
            fit = pf.feols(f"{c}_w ~ st_main_post | code + mkt_post + tr_post", data=d, vcov={"CRV1": "code"})
            ci = fit.confint().loc["st_main_post"].values
            rows.append({"year": year, "block": "check: levels winsorised 1/99 within sample", "outcome": c,
                         "note": "each component winsorised separately: V_CC = V_ON + V_ID + 2Cov does not hold here",
                         "term": "st_main_post", "estimate": float(fit.coef()["st_main_post"]),
                         "clust_se": float(fit.se()["st_main_post"]), "clust_p": float(fit.pvalue()["st_main_post"]),
                         "clust_ci_lo": float(ci[0]), "clust_ci_hi": float(ci[1]), "N": int(fit._N),
                         "n_stocks": int(d["code"].nunique()), "n_periods": 2, "N_input": len(d),
                         "mean_all": float(d[f"{c}_w"].mean())})
        # additivity of the coefficients (same rows, same FE): V_CC = V_ON + V_ID + 2 Cov
        checks.append({"table": "identity", "check": f"{year}: coef V_CC - (V_ON + V_ID + 2 Cov), levels",
                       "value": float(est["v_cc"] - (est["v_on"] + est["v_id"] + est["cov2"])),
                       "detail": "should be 0 (same rows, linearity)"})
        # group x period means and ratio-of-means share
        for (g, post), s in SP.groupby(["group", "post"]):
            m = s[["v_on", "v_id", "cov2", "v_cc"]].mean()
            desc.append({"year": year, "group": g, "period": "post" if post else "pre", "n_stock_periods": len(s),
                         "mean_v_on": m["v_on"], "mean_v_id": m["v_id"], "mean_2cov": m["cov2"],
                         "mean_v_cc": m["v_cc"],
                         "share_ratio_of_means": m["v_on"] / (m["v_on"] + m["v_id"]),
                         "mean_c3_per_stock_period": float(s["c3"].mean())})


# ------------------------------------------------------------------ B7 Holm, earnings family
def holm_earnings(rows: list):
    re_ = pd.read_csv(RESULTS / "rev_earnings.csv")
    fams = {"earnings main (ST x Jul x 2026 | ST x year, ST x season, date)": re_["spec"].str.startswith("main:"),
            "earnings check (stock x year FE; EXPLORATORY family, reported separately)":
                re_["spec"].str.startswith("check:")}
    for fam, mask in fams.items():
        df = re_[mask].reset_index(drop=True)
        adj = H12.holm(df["p"].values)
        for i, r in df.iterrows():
            rows.append({"family": fam, "outcome": r["outcome"], "coef": r["coef"], "se": r["se"], "t": r["t"],
                         "p_raw": r["p"], "p_holm": adj[i], "m": len(df), "N": int(r["N"]),
                         "n_stocks": int(r["n_stocks"]), "n_dates": int(r["n_dates"])})


# ------------------------------------------------------------------ main
def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # B4
    dec_rows, dec_checks = [], []
    p26 = daily(2026)
    E26 = A.h3_events(p26)
    decomposition(E26, p26, dec_rows, dec_checks)
    dec = pd.DataFrame(dec_rows + [{"table": c["table"], "check": c["check"], "value": c["value"],
                                    "detail": c["detail"]} for c in dec_checks])
    dec.to_csv(RESULTS / "rev2_decomposition_fe.csv", index=False)
    print(f"wrote {RESULTS / 'rev2_decomposition_fe.csv'}: {len(dec)} rows")

    # B5 attrition
    att = []
    attrition(att)
    pd.DataFrame(att).to_csv(RESULTS / "rev2_attrition.csv", index=False)
    print(f"wrote {RESULTS / 'rev2_attrition.csv'}: {len(att)} rows")

    # B5 all events
    ae, aed = [], []
    all_events(ae, aed)
    ae_df = pd.DataFrame(ae)
    ae_df.to_csv(RESULTS / "rev2_all_events.csv", index=False)
    pd.DataFrame(aed).to_csv(RESULTS / "rev2_all_events_sample_difference.csv", index=False)
    print(f"wrote {RESULTS / 'rev2_all_events.csv'}: {len(ae_df)} rows")

    # B6 levels
    vl, vd, vc = [], [], []
    var_levels(vl, vd, vc)
    vdf = pd.DataFrame(vl)
    vdf = pd.concat([vdf, pd.DataFrame(vd).assign(block="descriptive: group x period means")], ignore_index=True)
    vdf = pd.concat([vdf, pd.DataFrame(vc).assign(block=lambda x: x["table"])], ignore_index=True)
    vdf.to_csv(RESULTS / "rev2_variance_levels.csv", index=False)
    print(f"wrote {RESULTS / 'rev2_variance_levels.csv'}: {len(vdf)} rows")

    # B7 Holm
    hol = []
    holm_earnings(hol)
    pd.DataFrame(hol).to_csv(RESULTS / "rev2_holm_earnings.csv", index=False)
    print(f"wrote {RESULTS / 'rev2_holm_earnings.csv'}: {len(hol)} rows")


if __name__ == "__main__":
    main()
