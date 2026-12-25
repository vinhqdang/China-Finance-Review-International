"""Stage 9: revision analyses A1-A4 of docs/revision_plan.md (decomposition, carry-over, variance decomposition).

Run from the repository root:  python3 code/09_decomposition.py

Reuses load_panel, prep, h3_events, run, winsor, h2_long, year_days and the constants of code/05_analysis.py
(imported by file path because the filename starts with a digit). Existing outputs are not touched.

Outputs (results/)
  rev_sample_flow.csv           A1 sample flow by group x period (plan values attached for MT 2026)
  rev_decomposition.csv         A2 composition / within decomposition of the overnight DDD (V1, V2, V3), cells, bootstrap
  rev_limit_close_ddd.csv       A2 Model A on limit-close events only
  rev_carryover.csv             A3 unconditional carry-over C1 (event-signed) and C2 (sign only), checks, 2025 placebo
  rev_variance_parts.csv        A4 variance-share regressions (C3 and secondary outcomes), descriptives, identity check
  rev_vr_acf.csv                A4 ln VR(k) and autocorrelation regressions, descriptives, code check against H2
  rev_variance_stockperiod.csv  A4 stock x period variance parts (input to the regressions above)

Conventions: ON = close-to-open log return x100 = ret - ID, ID = 100 log(close/open); ret is ex-date adjusted, so ON is
correct on ex-dates. Model A and clustering as in code/05_analysis.py (CRV1, stock and date; stock for A4).
Seed 20260706. Single-threaded BLAS/OpenMP capped at 2 threads.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"

_spec = importlib.util.spec_from_file_location("analysis05", ROOT / "code" / "05_analysis.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

GROUPS4 = ["MT", "MC", "GT", "GC"]  # order used for every (group, period) array; DDD = (MT-MC)-(GT-GC)
B_BOOT = 1999
ACF_LAGS = [1, 2, 5, 10]
VR_KS = [2, 3, 5, 10, 20]
DROP = A.DROP_WINDOW
PLAN_MT_2026 = {  # docs/revision_plan.md, section A1 (MT, 2026 matched sample)
    ("stock_days", "pre"): 11960, ("stock_days", "post"): 17314,
    ("events", "pre"): 2700, ("events", "post"): 2201,
    ("events_with_t5_room", "pre"): 2418, ("events_with_t5_room", "post"): 2074,
    ("events_complete_window", "pre"): 2354, ("events_complete_window", "post"): 2019,
    ("limit_close_events", "pre"): 2671, ("limit_close_events", "post"): 632,
    ("limit_close_complete_window", "pre"): 2328, ("limit_close_complete_window", "post"): 538,
    ("nonlimit_complete_window", "pre"): 26, ("nonlimit_complete_window", "post"): 1481,
}


def tri(x):
    """(MT - MC) - (GT - GC) along the last axis (group order MT, MC, GT, GC)."""
    return (x[..., 0] - x[..., 1]) - (x[..., 2] - x[..., 3])


def daily(year: int) -> pd.DataFrame:
    raw = A.load_panel(f"panel_{year}")
    if year == 2025:  # placebo year: pre-reform limits apply throughout
        raw = A.fixed_limit_hits(raw)
    p = A.prep(raw, year, None)
    p["cal"] = p["date_s"].map(A.CAL_IDX).astype(int)
    return p


def lead_frame(p: pd.DataFrame, h: int) -> pd.DataFrame:
    cols = ["ret", "exdate", "open", "close", "post", "date_s"]
    x = p[["code", "cal"] + cols].copy()
    x["cal"] = x["cal"] - h  # row of day t+h keyed to day t
    return x.rename(columns={c: f"{c}_{h}" for c in cols})


def with_leads(p: pd.DataFrame, h_max: int = 5) -> pd.DataFrame:
    """Attach t+1..t+h_max rows and window_all (all bars present in the same period)."""
    d = p.copy()
    for h in range(1, h_max + 1):
        d = d.merge(lead_frame(p, h), on=["code", "cal"], how="left")
    ok = pd.Series(True, index=d.index)
    for h in range(1, h_max + 1):
        ok &= d[f"date_s_{h}"].notna() & (d[f"post_{h}"] == d["post"])
    d["window_all"] = ok.astype(bool)
    return d


def add_events(D: pd.DataFrame, E: pd.DataFrame) -> pd.DataFrame:
    keys = E[["code", "cal"]].drop_duplicates().assign(event=1.0)
    D = D.merge(keys, on=["code", "cal"], how="left")
    D["event"] = D["event"].fillna(0.0)
    return D


# ------------------------------------------------------------------ A1
def a1(year, p, E, rows):
    last = {post: max(A.CAL_IDX[x] for x in A.year_days(year, post)) for post in (0, 1)}
    for g in GROUPS4:
        for post in (0, 1):
            per = "post" if post else "pre"
            dg = p[(p["group"] == g) & (p["post"] == post)]
            room = dg[dg["cal"] + 5 <= last[post]]
            eg = E[(E["group"] == g) & (E["post"] == post)]
            eroom = eg[eg["cal"] + 5 <= last[post]]
            ew = eg[eg["window_ok"]]
            lcw = int((ew["limit_close"] == 1).sum())
            vals = {
                "stock_days": len(dg),
                "stocks": dg["code"].nunique(),
                "stocks_min40_days": int((dg.groupby("code")["ret"].count() >= A.MIN_OBS).sum()),
                "stock_days_with_t5_room": len(room),
                "events": len(eg),
                "limit_close_events": int((eg["limit_close"] == 1).sum()),
                "events_with_t5_room": len(eroom),
                "event_share_with_room": len(eroom) / len(room) if len(room) else np.nan,
                "events_complete_window": len(ew),
                "limit_close_complete_window": lcw,
                "nonlimit_complete_window": len(ew) - lcw,
                "complete_window_valid_on_t1": int(ew["y_on"].notna().sum()),
                "a2_sample": int((ew["y_on"].notna() & ~ew["exdate"].astype(bool)).sum()),
            }
            for q, v in vals.items():
                rows.append({"year": year, "group": g, "period": per, "quantity": q, "value": float(v),
                             "plan_value": PLAN_MT_2026.get((q, per), np.nan) if (year == 2026 and g == "MT")
                             else np.nan})


# ------------------------------------------------------------------ A2
def cell_arrays(S: pd.DataFrame, col: str):
    nL, nN = np.zeros((4, 2)), np.zeros((4, 2))
    mL, mN = np.full((4, 2), np.nan), np.full((4, 2), np.nan)
    for i, g in enumerate(GROUPS4):
        for t in (0, 1):
            s = S[(S["group"] == g) & (S["post"] == t)]
            lv, nv = s.loc[s["L"], col], s.loc[~s["L"], col]
            nL[i, t], nN[i, t] = len(lv), len(nv)
            mL[i, t] = lv.mean() if len(lv) else np.nan
            mN[i, t] = nv.mean() if len(nv) else np.nan
    return nL, nN, mL, mN


def group_parts(nL, nN, mL, mN):
    """Per-group composition and within terms (shape (..., 4)) for V1 and V2, and totals."""
    with np.errstate(all="ignore"):
        p = nL / (nL + nN)
        mu = p * mL + (1 - p) * mN
        dp = p[..., 1] - p[..., 0]
        dL = mL[..., 1] - mL[..., 0]
        dN = mN[..., 1] - mN[..., 0]
        out = {
            "p_L_t0": p[..., 0], "p_L_t1": p[..., 1], "dmu": mu[..., 1] - mu[..., 0], "dp": dp,
            "V1_composition": dp * (mL[..., 0] - mN[..., 0]),
            "V1_within": p[..., 1] * dL + (1 - p[..., 1]) * dN,
            "V2_composition": dp * (mL[..., 1] - mN[..., 1]),
            "V2_within": p[..., 0] * dL + (1 - p[..., 0]) * dN,
        }
    return out


def ddd_parts(nL, nN, mL, mN):
    g = group_parts(nL, nN, mL, mN)
    out = {"total": tri(g["dmu"])}
    for v in ("V1", "V2"):
        out[f"{v}_composition"] = tri(g[f"{v}_composition"])
        out[f"{v}_within"] = tri(g[f"{v}_within"])
    for c in ("composition", "within"):
        out[f"V3_{c}"] = 0.5 * (out[f"V1_{c}"] + out[f"V2_{c}"])
    return out


def stock_sums(S: pd.DataFrame, col: str, universe: dict):
    """Per group: stock x [post0 L, post0 N, post1 L, post1 N] sums and counts (zeros for stocks without events)."""
    cidx = S["post"] * 2 + (~S["L"]).astype(int)
    G = S.assign(ci=cidx).groupby(["group", "code", "ci"])[col].agg(["sum", "count"]).reset_index()
    sums, cnts = {}, {}
    for g in GROUPS4:
        codes = universe[g]
        pos = pd.Series(np.arange(len(codes)), index=codes)
        sm, cn = np.zeros((len(codes), 4)), np.zeros((len(codes), 4))
        sub = G[G["group"] == g]
        r = pos.loc[sub["code"]].values
        sm[r, sub["ci"].values] = sub["sum"].values
        cn[r, sub["ci"].values] = sub["count"].values
        sums[g], cnts[g] = sm, cn
    return sums, cnts


def a2_bootstrap(S, col, universe, draws):
    sums, cnts = stock_sums(S, col, universe)
    B = next(iter(draws.values())).shape[0]
    cnt = np.stack([draws[g] @ cnts[g] for g in GROUPS4], axis=1)  # (B, 4 groups, 4 cells)
    sm = np.stack([draws[g] @ sums[g] for g in GROUPS4], axis=1)
    nL, nN = cnt[..., [0, 2]], cnt[..., [1, 3]]  # (B, 4, 2)
    sL, sN = sm[..., [0, 2]], sm[..., [1, 3]]
    with np.errstate(all="ignore"):
        mL, mN = sL / nL, sN / nN
    valid = np.all((nL > 0) & (nN > 0), axis=(1, 2))
    res = ddd_parts(nL[valid], nN[valid], mL[valid], mN[valid])
    return res, int(valid.sum()), int(B - valid.sum())


def a2(p, E, rows_dec, rows_L, rng):
    S = E[E["window_ok"] & ~E["exdate"].astype(bool) & E["y_on"].notna()].copy()
    S["L"] = (S["limit_close"] == 1)
    S["L"] = S["L"].astype(bool)
    universe = {g: sorted(p.loc[p["group"] == g, "code"].unique()) for g in GROUPS4}
    draws = {}
    for g in GROUPS4:
        n = len(universe[g])
        idx = rng.integers(0, n, size=(B_BOOT, n))
        M = np.zeros((B_BOOT, n))
        np.add.at(M, (np.repeat(np.arange(B_BOOT), n), idx.ravel()), 1.0)
        draws[g] = M
    for col in ["y_on_w", "y_on"]:
        nL, nN, mL, mN = cell_arrays(S, col)
        pt = ddd_parts(nL, nN, mL, mN)
        gp = group_parts(nL, nN, mL, mN)
        resid = max(abs(pt["total"] - (pt["V1_composition"] + pt["V1_within"])),
                    abs(pt["total"] - (pt["V2_composition"] + pt["V2_within"])))
        boot, n_ok, n_drop = a2_bootstrap(S, col, universe, draws)
        role = "winsorised (primary)" if col == "y_on_w" else "raw (check)"
        for i, g in enumerate(GROUPS4):
            for t, per in ((0, "pre"), (1, "post")):
                rows_dec.append({"table": "A2 cell", "outcome": col, "role": role, "group": g, "period": per,
                                 "n_L": nL[i, t], "n_N": nN[i, t], "p_L": nL[i, t] / (nL[i, t] + nN[i, t]),
                                 "mean_L": mL[i, t], "mean_N": mN[i, t],
                                 "mean_all": (nL[i, t] * mL[i, t] + nN[i, t] * mN[i, t]) / (nL[i, t] + nN[i, t])})
            for key in ("p_L_t0", "p_L_t1", "dp", "dmu", "V1_composition", "V1_within", "V2_composition",
                        "V2_within"):
                rows_dec.append({"table": "A2 group contribution", "outcome": col, "role": role, "group": g,
                                 "period": "change" if key.startswith(("dp", "dmu", "V")) else "level",
                                 "component": key, "estimate": gp[key][i]})
        for comp in ["total", "V1_composition", "V1_within", "V2_composition", "V2_within",
                     "V3_composition", "V3_within"]:
            ver = comp.split("_")[0] if comp.startswith("V") else "all"
            lo, hi = np.percentile(boot[comp], [2.5, 97.5])
            rows_dec.append({"table": "A2 DDD", "outcome": col, "role": role, "version": ver, "component": comp,
                             "estimate": pt[comp], "boot_se": float(np.std(boot[comp], ddof=1)),
                             "ci_lo_2.5": lo, "ci_hi_97.5": hi, "B": B_BOOT, "valid_draws": n_ok,
                             "dropped_empty_cell": n_drop})
        rows_dec.append({"table": "A2 check", "outcome": col, "role": role, "component": "max |total-(comp+within)|",
                         "estimate": resid})
    # Model A on limit-close events only (thin cells: GT has 42 pre, 47 post)
    SL = S[S["L"]]
    for y in ["y_on_w", "y_on"]:
        A.run(rows_L, "A2 Model A on limit-close events", "Model A, events closing at the applicable limit", y,
              SL, ["st_main_post"], n_dates=None, year=2026)
    return S


# ------------------------------------------------------------------ A3
def warned_codes(year: int = 2026) -> set:
    """Treated stocks ST on every row from 2026-01-05 to 2026-07-03 with a row in January (no ST exit or entry)."""
    st = pd.read_parquet(DATA / f"status_daily_{year}.parquet")
    st["code"] = st["code"].astype(str)
    st["date_s"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    w = st[(st["date_s"] >= A.PRE_LIMIT_WINDOW[0]) & (st["date_s"] <= A.PRE_LIMIT_WINDOW[1])
           & st["group"].isin(["MT", "GT"])]
    g = w.groupby("code").agg(n=("st_daily", "size"), st_n=("st_daily", "sum"),
                              jan=("date_s", lambda s: int((s <= "2026-01-31").sum())))
    return set(g[(g["n"] == g["st_n"]) & (g["jan"] > 0)].index)


def a3(year, p, E, rows, desc):
    D = add_events(with_leads(p), E)
    D["id1"] = 100 * np.log(D["close_1"] / D["open_1"])
    D["on1"] = D["ret_1"] - D["id1"]
    ok = (D["post_1"] == D["post"]) & ~D["exdate_1"].fillna(True).astype(bool) & D["on1"].notna() & D["ret"].notna()
    S = D[ok].copy()
    S["on1_w"] = A.winsor(S["on1"])
    S["sg"] = np.sign(S["ret"])
    S["c1"] = S["event"] * S["sg"] * S["on1_w"]
    S["c2"] = S["sg"] * S["on1_w"]
    S["c1_raw"] = S["event"] * S["sg"] * S["on1"]
    S["c2_raw"] = S["sg"] * S["on1"]
    # indicators are cast to float before any sign: pandas turns -(bool Series) into a logical NOT
    up = (S["ret"] > 0).astype(float)
    dn = (S["ret"] < 0).astype(float)
    S["c1_up"] = S["event"] * up * S["on1_w"]
    S["c1_dn"] = -S["event"] * dn * S["on1_w"]
    S["c2_up"] = up * S["on1_w"]
    S["c2_dn"] = -dn * S["on1_w"]
    assert np.allclose(S["c1"], S["c1_up"] + S["c1_dn"], atol=1e-12)
    assert np.allclose(S["c2"], S["c2_up"] + S["c2_dn"], atol=1e-12)
    S["event"] = S["event"].astype(float)
    spec = f"Model A, stock-days with bar on t+1 in same period, t+1 not ex-date, {year}"
    main = ["c1", "c2"]
    if year == 2026:
        for y in ["c1", "c2", "c1_raw", "c2_raw"]:
            A.run(rows, "A3 main" if y in main else "A3 raw check", spec, y, S, ["st_main_post"], year=year)
        for y in ["c1_up", "c1_dn", "c2_up", "c2_dn"]:
            A.run(rows, "A3 up/down", spec, y, S, ["st_main_post"], year=year)
        Sd = S[~S["date_s"].between(DROP[0], DROP[1])]
        for y in main:
            A.run(rows, "A3 check: drop 10 Apr-3 Jul", spec, y, Sd, ["st_main_post"], year=year)
        W = set(warned_codes(year))
        Sw = S[(~S["group"].isin(["MT", "GT"])) | S["code"].isin(W)]
        for y in main:
            A.run(rows, "A3 check: stocks warned since January", spec, y, Sw, ["st_main_post"], year=year)
        St = S[S["window_all"]]
        for y in main:
            A.run(rows, "A3 check: t+5 complete-window sample", spec, y, St, ["st_main_post"], year=year)
    else:
        for y in main:
            A.run(rows, "A3 placebo 2025", spec, y, S, ["st_main_post"], year=year)
    for (g, t), s in S.groupby(["group", "post"]):
        for q in ["c1", "c2", "event"]:
            desc.append({"table": "A3 descriptive", "spec": spec, "outcome": q, "term": "mean", "year": year,
                         "group": g, "period": "post" if t else "pre", "coef": float(s[q].mean()),
                         "N": int(len(s))})
    return S


# ------------------------------------------------------------------ A4
def stock_period_parts(p: pd.DataFrame, year: int) -> pd.DataFrame:
    x = p[["code", "post", "date_s", "ret", "open", "close"]].copy()
    x["id"] = 100 * np.log(x["close"] / x["open"])
    x["on"] = x["ret"] - x["id"]  # ON = r - ID, correct on ex-dates (ret is ex-adjusted)
    rec = []
    for (code, post), g in x.dropna(subset=["on", "id", "ret"]).groupby(["code", "post"]):
        n = len(g)
        if n < A.MIN_OBS:
            continue
        von, vid = g["on"].var(), g["id"].var()
        cov, vcc = g["on"].cov(g["id"]), g["ret"].var()
        rec.append({"code": code, "post": int(post), "n_days": n, "v_on": von, "v_id": vid, "cov": cov,
                    "v_cc": vcc, "identity_err": abs(von + vid + 2 * cov - vcc)})
    SP = pd.DataFrame(rec)
    SP["c3"] = SP["v_on"] / (SP["v_on"] + SP["v_id"])
    SP["cov_share"] = 2 * SP["cov"] / (SP["v_on"] + SP["v_id"])
    SP["ln_v_on"] = np.log(SP["v_on"].where(SP["v_on"] > 0))
    SP["ln_v_id"] = np.log(SP["v_id"].where(SP["v_id"] > 0))
    SP["ln_v_cc"] = np.log(SP["v_cc"].where(SP["v_cc"] > 0))
    info = p.groupby("code")[["group", "market", "treated", "main"]].first().reset_index()
    SP = SP.merge(info, on="code", how="left")
    SP["year"] = year
    SP["st_main_post"] = SP["treated"] * SP["main"] * SP["post"]
    SP["mkt_post"] = SP["market"] + "_" + SP["post"].astype(str)
    SP["tr_post"] = SP["treated"].astype(str) + "_" + SP["post"].astype(str)
    # VR(k) on the H2 construction (overlapping k-day sums, complete windows, both periods >= 40 days)
    L = A.h2_long(p, "ret", year)
    W = L.pivot_table(index=["code", "post"], columns="k", values="lnvar")
    for k in VR_KS:
        vr = (W[k] - W[1] - np.log(k)).rename(f"lnvr_k{k}").reset_index()
        SP = SP.merge(vr, on=["code", "post"], how="left")
    # autocorrelation of ret at lags 1, 2, 5, 10 within the period (trading-day lags)
    piv = p.set_index(["date_s", "code"])["ret"].unstack("code")
    acf = []
    for post in (0, 1):
        P = piv.reindex(A.year_days(year, post))
        D = P - P.mean()
        den = (D ** 2).sum()
        cols = {f"acf_lag{lag}": (D * D.shift(-lag)).sum() / den for lag in ACF_LAGS}
        frame = pd.DataFrame(cols)
        frame.index.name = "code"
        frame = frame.reset_index()
        frame["post"] = post
        acf.append(frame)
    SP = SP.merge(pd.concat(acf, ignore_index=True), on=["code", "post"], how="left")
    return L, SP


def sp_regs(rows, SP, year, outcomes, table, spec):
    for y in outcomes:
        A.run(rows, table, spec, y, SP, ["st_main_post"], fe=["code", "mkt_post", "tr_post"], cl=A.CL_CODE,
              n_dates=2, year=year)


def sp_desc(desc, SP, year, cols):
    for (g, t), s in SP.groupby(["group", "post"]):
        for c in cols:
            v = s[c].dropna()
            desc.append({"table": "A4 descriptive", "outcome": c, "term": "mean", "year": year, "group": g,
                         "period": "post" if t else "pre", "coef": float(v.mean()) if len(v) else np.nan,
                         "N": int(len(v))})


H2_CHECK_KS = [1, 2, 3, 5, 10, 20]


def code_check(rows_vr, code_rows, vr_rows):
    """ln VR(k) coefficient vs beta_k - beta_1 from the H2 ln var regressions (same construction, 2026)."""
    def coef(lst, outcome):
        return next(r["coef"] for r in lst if r["outcome"] == outcome and r["term"] == "st_main_post")

    def nobs(lst, outcome):
        return next(r["N"] for r in lst if r["outcome"] == outcome and r["term"] == "st_main_post")

    reg = pd.read_csv(RESULTS / "regressions.csv")
    for k in VR_KS:
        h2 = reg[(reg["table"] == "H2 main") & (reg["outcome"] == f"lnvar_k{k}") & (reg["term"] == "st_main_post")]
        bk, b1 = coef(code_rows, f"lnvar_k{k}"), coef(code_rows, "lnvar_k1")
        lnvr = coef(vr_rows, f"lnvr_k{k}")
        rows_vr.append({"table": "A4 code check", "outcome": f"lnvr_k{k}", "term": "beta_k - beta_1 (recomputed)",
                        "coef": bk - b1, "N": nobs(code_rows, f"lnvar_k{k}")})
        rows_vr.append({"table": "A4 code check", "outcome": f"lnvr_k{k}", "term": "ln VR regression coefficient",
                        "coef": lnvr, "N": nobs(vr_rows, f"lnvr_k{k}")})
        rows_vr.append({"table": "A4 code check", "outcome": f"lnvr_k{k}", "term": "difference (should be 0)",
                        "coef": lnvr - (bk - b1), "N": np.nan})
        rows_vr.append({"table": "A4 code check", "outcome": f"lnvar_k{k}", "term": "H2 main in regressions.csv",
                        "coef": float(h2["coef"].iloc[0]) if len(h2) else np.nan,
                        "N": int(h2["N"].iloc[0]) if len(h2) else np.nan})


def write(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / name, index=False)
    print(f"wrote {RESULTS / name}: {len(df)} rows")
    return df


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(A.SEED)
    p26, p25 = daily(2026), daily(2025)
    E26, E25 = A.h3_events(p26), A.h3_events(p25)

    # ---- A1
    flow = []
    a1(2026, p26, E26, flow)
    a1(2025, p25, E25, flow)
    fdf = write(flow, "rev_sample_flow.csv")
    chk = fdf[(fdf["plan_value"].notna())]
    mism = chk[chk["value"] != chk["plan_value"]]
    print("A1 MT 2026 vs plan: %d of %d quantities match" % (len(chk) - len(mism), len(chk)))
    if len(mism):
        print(mism.to_string(index=False))

    # ---- A2
    dec, lcl = [], []
    S2 = a2(p26, E26, dec, lcl, rng)
    write(dec, "rev_decomposition.csv")
    write(lcl, "rev_limit_close_ddd.csv")

    # ---- A3
    carry, desc3 = [], []
    a3(2026, p26, E26, carry, desc3)
    a3(2025, p25, E25, carry, desc3)
    write(carry + desc3, "rev_carryover.csv")

    # ---- A4
    parts, vr, dparts, dvr, code_rows, sp_frames = [], [], [], [], [], []
    for year, p in ((2026, p26), (2025, p25)):
        L, SP = stock_period_parts(p, year)
        spec = f"Model A on stock x period variance parts, {year}"
        tag = "" if year == 2026 else " (2025 placebo)"
        sp_regs(parts, SP, year, ["c3", "ln_v_on", "ln_v_id", "cov_share", "ln_v_cc"],
                "A4 variance share" + tag, spec)
        sp_regs(vr, SP, year, [f"lnvr_k{k}" for k in VR_KS] + [f"acf_lag{l}" for l in ACF_LAGS],
                "A4 ln VR and ACF" + tag, spec)
        sp_desc(dparts, SP, year, ["v_on", "v_id", "cov", "c3", "cov_share", "n_days"])
        sp_desc(dvr, SP, year, [f"lnvr_k{k}" for k in VR_KS] + [f"acf_lag{l}" for l in ACF_LAGS])
        for k in VR_KS:
            SP[f"vr_k{k}"] = np.exp(SP[f"lnvr_k{k}"])
        sp_desc(dvr, SP, year, [f"vr_k{k}" for k in VR_KS])
        parts.append({"table": "A4 identity check", "outcome": "v_cc - (v_on + v_id + 2cov)", "term": "max abs",
                      "year": year, "coef": float(SP["identity_err"].max())})
        if year == 2026:
            for k in H2_CHECK_KS:
                L2k = L[(L["k"] == k) & L["lnvar"].notna()].copy()
                L2k[f"lnvar_k{k}"] = L2k["lnvar"]
                A.run(code_rows, "A4 code check: H2 ln var", "Model A on ln var, same construction as H2 main",
                      f"lnvar_k{k}", L2k, ["st_main_post"], fe=["code", "mkt_post", "tr_post"], cl=A.CL_CODE,
                      n_dates=2, year=2026)
            code_check(vr, code_rows, vr)  # vr rows for 2026 come first; coef() picks the 2026 term
        sp_frames.append(SP.drop(columns=[c for c in SP.columns if c.startswith("vr_k")]))
    write(parts + dparts, "rev_variance_parts.csv")
    write(vr + dvr + code_rows, "rev_vr_acf.csv")
    sp_out = pd.concat(sp_frames, ignore_index=True)
    sp_out.to_csv(RESULTS / "rev_variance_stockperiod.csv", index=False)
    print(f"wrote {RESULTS / 'rev_variance_stockperiod.csv'}: {len(sp_out)} rows")

    if A.ERRORS:
        print("REGRESSION ERRORS:", A.ERRORS, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
