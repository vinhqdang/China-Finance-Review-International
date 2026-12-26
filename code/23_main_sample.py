"""Stage 23: third-revision preferred 2026 sample (docs/revision_plan_3.md, sections C1 and C8).

Run from the repository root:
    python3 code/23_main_sample.py --step decomp     (C1 decomposition, B = 1,999)
    python3 code/23_main_sample.py --step robust     (C1 robustness table and Holm H3 family)

Preferred sample ("all events"): events of 05's h3_events() with y_on not missing and t+1 in the same period
(post_1 == post). Outcome y_on_all_w = y_on winsorised at 1/99 on that sample. There is no window condition: an
ex-date on t+1 makes y_on missing. The five-day sample is the 05 H3 sample (window_ok, y_on_w).

Modules are loaded by file path and reused, not copied:
  05_analysis.py          prep, load_panel, h3_events, winsor, h2_long, h2_delta, stock_delta, SEED, constants
  09_decomposition.py     daily(2026) panel prep
  17_decomposition_fe.py  fit_ev, fit_row, cell_means_weighted, wmeans_per_row, raw_ddd, GIDX, GROUPS4
  12_robust.py            run_fe, perm_test, entropy_weights, wmean_var, holm, GROUPS
  06_exploratory.py       incumbents, restrict_incumbent (warned since January: ST on 2026-01-05 and 2026-07-03)
12_robust.py only runs its entropy, control and permutation blocks inside main(); those blocks are repeated here
line for line, and every reference value they produce is checked against the files on disk.

Outputs (results/)
  rev3_decomposition.csv  C1 decomposition of the overnight DDD on the preferred sample: FE regression and raw means,
                          composition / within by ordering V1, V2, avg; stock bootstrap with B = 1,999 draws
                          (same multiplicities scheme and seed as 17). Also: identity and re-run checks, five-day
                          re-run of the point estimates against rev2_decomposition_fe.csv, and rows with table
                          "cells" (events closing at the limit, other events and their means by group and period).
  rev3_robustness.csv     C1 robustness table on 2026. Each spec first reproduces its five-day estimate on file, then
                          reports the preferred sample.
  rev3_holm_2026.csv      rev_holm.csv with family H3 using y_on_all_w; other families copied unchanged.

Bootstrap of the decomposition: for each draw the regression coefficient of an outcome y on st_main_post with FE
(code, mkt_date, tr_date) and weights w equals <x~, w y> / <x~, w x~>, where x~ is st_main_post residualised on the
weighted FE (Frisch-Waugh-Lovell). The residualisation is done once per draw and reused for the three outcomes
(yv, W1, W2). Five draws are checked against pyfixest weighted fits before the bootstrap runs.

Seed 20260706. At most 2 threads, 2 processes.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "2"

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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
D17 = _load("decomp17", "17_decomposition_fe.py")
H12 = _load("robust12", "12_robust.py")
X06 = _load("expl06", "06_exploratory.py")

SEED = A.SEED
B_DECOMP = 1999
N_CHECK_DRAWS = 5
PROCS = 2
FE_MAIN = A.FE_MAIN
CL_PAIR = A.CL_PAIR
GROUPS4 = D17.GROUPS4
GIDX = D17.GIDX
DROP_W = A.DROP_WINDOW
PREF_NOTE = ("preferred: all events, y_on notna and t+1 in the same period (post_1 == post); y_on_all_w winsorised "
             "1/99 on the sample it is estimated on; no window condition")
TOL_REL = 1e-6


# ============================================================ preferred sample
def pref_sample(E: pd.DataFrame) -> pd.DataFrame:
    """Events with a valid overnight return and t+1 in the same period. Winsorised at 1/99 on this sample."""
    S = E[E["y_on"].notna() & (E["post_1"] == E["post"])].copy()
    S["y_on_all_w"] = A.winsor(S["y_on"])
    return S.reset_index(drop=True)


def five_day_decomp_sample(E: pd.DataFrame) -> pd.DataFrame:
    """17's decomposition sample (event_sample): window_ok, not an ex-date, y_on notna; outcome y_on_w."""
    S = E[E["window_ok"] & ~E["exdate"].astype(bool) & E["y_on"].notna()].copy()
    S["yv"] = S["y_on_w"]
    return S.reset_index(drop=True)


def prep_decomp(S: pd.DataFrame) -> pd.DataFrame:
    S = S.reset_index(drop=True).copy()
    S["L"] = (S["limit_close"] == 1).astype(bool)
    S["gi"] = S["group"].map(GIDX).astype(int)
    return S


# ============================================================ C1 decomposition
def point_block(S: pd.DataFrame):
    """Regression-scale (FE, unweighted, CRV1 code+date, 17's fit_ev) and raw-mean points on S (column yv)."""
    ones = np.ones(len(S))
    _, mu = D17.cell_means_weighted(S, ones)
    S = S.copy()
    S["W1"] = D17.wmeans_per_row(S, mu, 0)
    S["W2"] = D17.wmeans_per_row(S, mu, 1)
    S["D1"] = S["yv"] - S["W1"]
    S["D2"] = S["yv"] - S["W2"]
    fits = {k: D17.fit_ev(S, c) for k, c in [("total", "yv"), ("V1_comp", "W1"), ("V1_within", "D1"),
                                             ("V2_comp", "W2"), ("V2_within", "D2")]}
    pt = {k: D17.fit_row(*v) for k, v in fits.items()}
    ws1, mu1 = D17.cell_means_weighted(S, ones)
    raw = D17.raw_ddd(ws1, mu1)
    return S, pt, raw


def wdemean(x: np.ndarray, w: np.ndarray, factors: list, sizes: list, tol: float = 1e-12, maxit: int = 20000):
    """Residual of x after weighted projection on the FE factors (alternating projections, Gauss-Seidel sweeps)."""
    x = np.asarray(x, dtype=float).copy()
    sws = [np.bincount(c, weights=w, minlength=n) for c, n in zip(factors, sizes)]
    for it in range(1, maxit + 1):
        x_old = x.copy()
        for c, n, sw in zip(factors, sizes, sws):
            m = np.bincount(c, weights=w * x, minlength=n) / np.where(sw > 0, sw, 1.0)
            x = x - m[c]
        if np.max(np.abs(x - x_old)) < tol:
            return x
    raise RuntimeError(f"weighted demeaning did not converge in {maxit} sweeps")


CTX: dict = {}


def boot_setup(S: pd.DataFrame, p_universe: pd.DataFrame, B: int, seed: int) -> dict:
    """Stock multiplicities exactly as 17: one draw set per group (MT, MC, GT, GC), universe from the 2026 panel."""
    rng = np.random.default_rng(seed)
    universe = {g: sorted(p_universe.loc[p_universe["group"] == g, "code"].unique()) for g in GROUPS4}
    M = {}
    for g in GROUPS4:
        n = len(universe[g])
        idx = rng.integers(0, n, size=(B, n))
        m = np.zeros((B, n))
        np.add.at(m, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
        M[g] = m
    pos = {g: pd.Series(np.arange(len(universe[g])), index=universe[g]) for g in GROUPS4}
    row_g, col_g = {}, {}
    for g in GROUPS4:
        mask = (S["group"] == g).values
        row_g[g] = np.where(mask)[0]
        col_g[g] = pos[g].loc[S.loc[mask, "code"]].values
    assert sum(len(v) for v in row_g.values()) == len(S)
    code_id, _ = pd.factorize(S["code"])
    mkt_id, _ = pd.factorize(S["mkt_date"])
    tr_id, _ = pd.factorize(S["tr_date"])
    sizes = [int(code_id.max()) + 1, int(mkt_id.max()) + 1, int(tr_id.max()) + 1]
    return {"S": S, "M": M, "row_g": row_g, "col_g": col_g, "n": len(S), "yv": S["yv"].to_numpy(float),
            "x": S["st_main_post"].to_numpy(float), "gi": S["gi"].to_numpy(int),
            "Lint": S["L"].to_numpy().astype(int), "code_id": code_id, "mkt_id": mkt_id, "tr_id": tr_id,
            "sizes": sizes}


def draw_stats(b: int, C: dict):
    """One stock-bootstrap draw. Returns None when a group x class x period cell is empty (as 17)."""
    S = C["S"]
    wev = np.zeros(C["n"])
    for g in GROUPS4:
        wev[C["row_g"][g]] = C["M"][g][b, C["col_g"][g]]
    ws, mu = D17.cell_means_weighted(S, wev)
    if not np.all(ws > 0):
        return None
    rp = D17.raw_ddd(ws, mu)
    keep = np.nonzero(wev > 0)[0]
    w = wev[keep]
    gi, Lv = C["gi"][keep], C["Lint"][keep]
    w1 = mu[gi, Lv, 0]
    w2 = mu[gi, Lv, 1]
    fac = [C["code_id"][keep], C["mkt_id"][keep], C["tr_id"][keep]]
    xr = wdemean(C["x"][keep], w, fac, C["sizes"])
    den = np.sum(w * xr * xr)
    total = np.sum(w * xr * C["yv"][keep]) / den
    v1c = np.sum(w * xr * w1) / den
    v2c = np.sum(w * xr * w2) / den
    reg = {"total": total, "V1c": v1c, "V1w": total - v1c, "V2c": v2c, "V2w": total - v2c}
    return rp, reg, (keep, w, w1, w2)


def verify_draws(C: dict, n: int) -> dict:
    """Frisch-Waugh draws against pyfixest weighted fits (17's fit_ev with weights, iid)."""
    S = C["S"]
    diffs = []
    for b in range(n):
        r = draw_stats(b, C)
        if r is None:
            continue
        _, reg, (keep, w, w1, w2) = r
        Sb = S.iloc[keep][["yv", "st_main_post", "code", "mkt_date", "tr_date", "date_s"]].copy()
        Sb["wt"] = w
        Sb["w1b"] = w1
        Sb["w2b"] = w2
        by = D17.fit_ev(Sb, "yv", weights="wt")[0].coef()["st_main_post"]
        b1 = D17.fit_ev(Sb, "w1b", weights="wt")[0].coef()["st_main_post"]
        b2 = D17.fit_ev(Sb, "w2b", weights="wt")[0].coef()["st_main_post"]
        diffs.append({"draw": b, "total": abs(by - reg["total"]), "V1c": abs(b1 - reg["V1c"]),
                      "V2c": abs(b2 - reg["V2c"])})
    return {"draws": diffs, "max_abs_diff": max(max(d["total"], d["V1c"], d["V2c"]) for d in diffs)}


def _one(b: int):
    r = draw_stats(b, CTX["C"])
    if r is None:
        return None
    rp, reg, _ = r
    return {"raw_total": rp["total"], "raw_V1c": rp["V1_composition"], "raw_V1w": rp["V1_within"],
            "raw_V2c": rp["V2_composition"], "raw_V2w": rp["V2_within"],
            "reg_total": reg["total"], "reg_V1c": reg["V1c"], "reg_V1w": reg["V1w"],
            "reg_V2c": reg["V2c"], "reg_V2w": reg["V2w"]}


def _chunk(bs):
    return {b: _one(b) for b in bs}


def run_bootstrap(C: dict, B: int, procs: int, log) -> dict:
    """Serial timing of the first 20 draws, then the rest in a pool of `procs` forked processes."""
    CTX["C"] = C
    t0 = time.time()
    res = {b: _one(b) for b in range(min(20, B))}
    t20 = time.time() - t0
    log(f"  20 draws serial in {t20:.1f} s; projected for B = {B}: {t20 / 20 * B / 60:.1f} min serial")
    rest = list(range(20, B))
    chunks = [rest[i::procs * 8] for i in range(procs * 8)]
    chunks = [c for c in chunks if c]
    if chunks:
        with ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("fork")) as ex:
            for out in ex.map(_chunk, chunks):
                res.update(out)
    log(f"  bootstrap finished in {time.time() - t0:.1f} s")
    return res


def bs_summary(res: dict, B: int) -> tuple:
    keys = ["raw_total", "raw_V1c", "raw_V1w", "raw_V2c", "raw_V2w", "reg_total", "reg_V1c", "reg_V1w", "reg_V2c",
            "reg_V2w"]
    valid = [res[b] for b in range(B) if res[b] is not None]
    arr = {k: np.asarray([v[k] for v in valid]) for k in keys}
    arr["raw_avgc"] = 0.5 * (arr["raw_V1c"] + arr["raw_V2c"])
    arr["raw_avgw"] = 0.5 * (arr["raw_V1w"] + arr["raw_V2w"])
    arr["reg_avgc"] = 0.5 * (arr["reg_V1c"] + arr["reg_V2c"])
    arr["reg_avgw"] = 0.5 * (arr["reg_V1w"] + arr["reg_V2w"])
    return arr, len(valid)


def decomp_rows(S, pt, raw, arr, nvalid, B, sample, outcome, rows):
    """Writes rows in 17's layout: FE regression and raw means by ordering and component, with bootstrap percentiles."""

    def bs(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return float(np.std(x, ddof=1)), float(lo), float(hi)

    def out(method, ordering, component, point, boot_arr, clust=None):
        se, lo, hi = bs(boot_arr)
        r = {"table": "decomposition", "method": method, "sample": sample, "outcome": outcome, "ordering": ordering,
             "component": component, "estimate": float(point), "boot_se": se, "boot_ci_lo": lo, "boot_ci_hi": hi,
             "boot_B": B, "boot_valid_draws": nvalid}
        if clust is not None:
            r.update({k: clust[k] for k in ("clust_se", "clust_p", "clust_ci_lo", "clust_ci_hi", "N", "n_stocks",
                                            "n_dates")})
        rows.append(r)

    out("FE regression", "none", "total", pt["total"]["estimate"], arr["reg_total"], pt["total"])
    out("FE regression", "V1 (pre means)", "composition", pt["V1_comp"]["estimate"], arr["reg_V1c"], pt["V1_comp"])
    out("FE regression", "V1 (pre means)", "within", pt["V1_within"]["estimate"], arr["reg_V1w"], pt["V1_within"])
    out("FE regression", "V2 (post means)", "composition", pt["V2_comp"]["estimate"], arr["reg_V2c"], pt["V2_comp"])
    out("FE regression", "V2 (post means)", "within", pt["V2_within"]["estimate"], arr["reg_V2w"], pt["V2_within"])
    out("FE regression", "avg(V1,V2)", "composition",
        0.5 * (pt["V1_comp"]["estimate"] + pt["V2_comp"]["estimate"]), arr["reg_avgc"])
    out("FE regression", "avg(V1,V2)", "within",
        0.5 * (pt["V1_within"]["estimate"] + pt["V2_within"]["estimate"]), arr["reg_avgw"])
    out("raw means", "none", "total", raw["total"], arr["raw_total"])
    out("raw means", "V1 (pre means)", "composition", raw["V1_composition"], arr["raw_V1c"])
    out("raw means", "V1 (pre means)", "within", raw["V1_within"], arr["raw_V1w"])
    out("raw means", "V2 (post means)", "composition", raw["V2_composition"], arr["raw_V2c"])
    out("raw means", "V2 (post means)", "within", raw["V2_within"], arr["raw_V2w"])
    out("raw means", "avg(V1,V2)", "composition", 0.5 * (raw["V1_composition"] + raw["V2_composition"]),
        arr["raw_avgc"])
    out("raw means", "avg(V1,V2)", "within", 0.5 * (raw["V1_within"] + raw["V2_within"]), arr["raw_avgw"])


def point_dict(pt, raw) -> dict:
    """Point estimates keyed by (method, ordering, component), for the five-day comparison with rev2."""
    d = {("FE regression", "none", "total"): pt["total"]["estimate"],
         ("FE regression", "V1 (pre means)", "composition"): pt["V1_comp"]["estimate"],
         ("FE regression", "V1 (pre means)", "within"): pt["V1_within"]["estimate"],
         ("FE regression", "V2 (post means)", "composition"): pt["V2_comp"]["estimate"],
         ("FE regression", "V2 (post means)", "within"): pt["V2_within"]["estimate"],
         ("FE regression", "avg(V1,V2)", "composition"): 0.5 * (pt["V1_comp"]["estimate"] + pt["V2_comp"]["estimate"]),
         ("FE regression", "avg(V1,V2)", "within"): 0.5 * (pt["V1_within"]["estimate"] + pt["V2_within"]["estimate"]),
         ("raw means", "none", "total"): raw["total"],
         ("raw means", "V1 (pre means)", "composition"): raw["V1_composition"],
         ("raw means", "V1 (pre means)", "within"): raw["V1_within"],
         ("raw means", "V2 (post means)", "composition"): raw["V2_composition"],
         ("raw means", "V2 (post means)", "within"): raw["V2_within"],
         ("raw means", "avg(V1,V2)", "composition"): 0.5 * (raw["V1_composition"] + raw["V2_composition"]),
         ("raw means", "avg(V1,V2)", "within"): 0.5 * (raw["V1_within"] + raw["V2_within"])}
    return d


def cells_rows(S: pd.DataFrame, sample: str, outcome: str) -> list:
    rows = []
    for g in GROUPS4:
        for post, per in ((0, "pre"), (1, "post")):
            s = S[(S["group"] == g) & (S["post"] == post)]
            lim, oth = s[s["L"]], s[~s["L"]]
            rows.append({"table": "cells", "method": "count and mean by group, period", "sample": sample,
                         "outcome": outcome, "ordering": per, "component": g,
                         "n_limit_close": len(lim), "n_other": len(oth),
                         "mean_limit_close": float(lim["yv"].mean()) if len(lim) else np.nan,
                         "mean_other": float(oth["yv"].mean()) if len(oth) else np.nan,
                         "mean_all": float(s["yv"].mean()) if len(s) else np.nan})
    return rows


def identity_checks(pt, raw, checks: list, label: str):
    for o in ("V1", "V2"):
        checks.append({"table": "identity", "check": f"{label}: FE total - ({o} composition + {o} within)",
                       "value": pt["total"]["estimate"] - (pt[f"{o}_comp"]["estimate"] + pt[f"{o}_within"]["estimate"]),
                       "detail": "should be 0 (1e-10)"})
        checks.append({"table": "identity", "check": f"{label}: raw total - ({o} composition + {o} within)",
                       "value": raw["total"] - (raw[f"{o}_composition"] + raw[f"{o}_within"]),
                       "detail": "should be 0 (1e-10)"})


def decomp_main():
    log = lambda s: print(s, flush=True)  # noqa: E731
    rows, checks, cells = [], [], []
    p26 = D9.daily(2026)
    E26 = A.h3_events(p26)
    rev2 = pd.read_csv(RESULTS / "rev2_decomposition_fe.csv")
    rev2 = rev2[(rev2["table"] == "decomposition") & rev2["sample"].str.startswith("decomp_S")]
    ref_all = pd.read_csv(RESULTS / "rev2_all_events.csv")
    ref_base = ref_all[(ref_all["year"] == 2026) & (ref_all["sample"] == "all events with valid next open")
                       & (ref_all["outcome"].str.startswith("y_on_w"))].iloc[0]

    # ---- five-day re-run, point estimates only (reproduces rev2_decomposition_fe.csv)
    log("== five-day re-run (point estimates)")
    S5, pt5, raw5 = point_block(prep_decomp(five_day_decomp_sample(E26)))
    pd5 = point_dict(pt5, raw5)
    max_d = 0.0
    for _, r in rev2.dropna(subset=["estimate"]).iterrows():
        key = (r["method"], r["ordering"], r["component"])
        if key not in pd5:
            continue
        d = abs(pd5[key] - r["estimate"])
        max_d = max(max_d, d)
        rows.append({"table": "five_day_rerun", "method": r["method"], "sample": "decomp_S five-day (point only)",
                     "outcome": "y_on_w", "ordering": r["ordering"], "component": r["component"],
                     "estimate": pd5[key], "N": pt5["total"]["N"] if r["method"] == "FE regression" else np.nan,
                     "check": "abs diff vs rev2_decomposition_fe.csv", "value": d})
    checks.append({"table": "check", "check": "five-day re-run point estimates: max abs diff vs rev2_decomposition_fe.csv",
                   "value": max_d, "detail": f"tolerance 1e-8; rows compared: {len(pd5)}"})
    log(f"  max abs diff vs rev2 point estimates: {max_d:.3e}")
    log(f"  five-day N {pt5['total']['N']}")

    # ---- preferred sample
    log("== preferred sample")
    P = pref_sample(E26)
    P["yv"] = P["y_on_all_w"]
    n_exd = int((P["exdate"].astype(bool)).sum())
    checks.append({"table": "check", "check": "preferred sample: events with ex-date on day t (y_on notna)",
                   "value": float(n_exd), "detail": "reported; the sample has no separate ex-date filter"})
    Sp, ptp, rawp = point_block(prep_decomp(P))
    base = ptp["total"]
    checks.append({"table": "check", "check": "preferred total minus baseline Model A (rev2_all_events.csv, y_on_w "
                   "winsor on this sample, 2026)", "value": base["estimate"] - ref_base["estimate"],
                   "detail": "should be 0 (1e-8)"})
    checks.append({"table": "check", "check": "preferred total N minus rev2_all_events.csv N",
                   "value": float(base["N"] - ref_base["N"]), "detail": "should be 0"})
    assert abs(base["estimate"] - ref_base["estimate"]) < 1e-8, "baseline mismatch"
    assert int(base["N"]) == int(ref_base["N"]), "baseline N mismatch"
    log(f"  baseline total {base['estimate']:.12f} (csv {ref_base['estimate']:.12f}); N {base['N']}")
    log(f"  stock-level check: {len(Sp)} events, {Sp['code'].nunique()} stocks")
    identity_checks(ptp, rawp, checks, "preferred")
    checks.append({"table": "identity", "check": "preferred: N equal across total, V1 and V2 regressions",
                   "value": float(len({ptp[k]["N"] for k in ptp}) == 1), "detail": str(
                       {k: ptp[k]["N"] for k in ptp})})

    # ---- verify the Frisch-Waugh bootstrap on five draws
    log("== verify FWL bootstrap against pyfixest weighted fits (5 draws)")
    C = boot_setup(Sp, p26, B_DECOMP, SEED)
    ver = verify_draws(C, N_CHECK_DRAWS)
    checks.append({"table": "check", "check": f"FWL bootstrap vs pyfixest weighted fit, {N_CHECK_DRAWS} draws: "
                   "max abs diff (total, V1 comp, V2 comp)", "value": ver["max_abs_diff"],
                   "detail": "tolerance 1e-6"})
    log(f"  max abs diff over {N_CHECK_DRAWS} draws: {ver['max_abs_diff']:.3e}")
    assert ver["max_abs_diff"] < 1e-6, "FWL bootstrap does not match pyfixest"

    # ---- bootstrap
    log(f"== bootstrap B = {B_DECOMP}")
    res = run_bootstrap(C, B_DECOMP, PROCS, log)
    arr, nvalid = bs_summary(res, B_DECOMP)
    checks.append({"table": "check", "check": "valid bootstrap draws (of B)", "value": float(nvalid),
                   "detail": f"B = {B_DECOMP}; draws with an empty group x class x period cell are dropped (17 rule)"})
    log(f"  valid draws {nvalid} of {B_DECOMP}")

    sample_p = "preferred all events (y_on notna, t+1 same period; no window condition)"
    decomp_rows(Sp, ptp, rawp, arr, nvalid, B_DECOMP, sample_p, "y_on_all_w", rows)
    rows.append({"table": "decomposition", "method": "FE regression", "sample": sample_p, "outcome": "y_on_all_w",
                 "ordering": "none", "component": "total (baseline Model A)", "estimate": base["estimate"],
                 "clust_se": base["clust_se"], "clust_p": base["clust_p"], "clust_ci_lo": base["clust_ci_lo"],
                 "clust_ci_hi": base["clust_ci_hi"], "N": base["N"], "n_stocks": base["n_stocks"],
                 "n_dates": base["n_dates"]})
    cells += cells_rows(Sp, sample_p, "y_on_all_w")

    out = pd.DataFrame(rows + [{"table": c["table"], "check": c["check"], "value": c["value"], "detail": c["detail"]}
                               for c in checks] + cells)
    cols = ["table", "method", "sample", "outcome", "ordering", "component", "estimate", "boot_se", "boot_ci_lo",
            "boot_ci_hi", "boot_B", "boot_valid_draws", "clust_se", "clust_p", "clust_ci_lo", "clust_ci_hi", "N",
            "n_stocks", "n_dates", "check", "value", "detail", "n_limit_close", "n_other", "mean_limit_close",
            "mean_other", "mean_all", "estimate"]
    cols = list(dict.fromkeys(cols))
    out = out.reindex(columns=cols)
    out.to_csv(RESULTS / "rev3_decomposition.csv", index=False)
    log(f"wrote {RESULTS / 'rev3_decomposition.csv'}: {len(out)} rows")


# ============================================================ C1 robustness and Holm
REG = pd.read_csv(RESULTS / "regressions.csv")
EXPL = pd.read_csv(RESULTS / "exploratory_incumbent_regressions.csv")
CTRL = pd.read_csv(RESULTS / "rev_controls.csv")
EXC = pd.read_csv(RESULTS / "rev_exchange.csv")
EBAL = pd.read_csv(RESULTS / "rev_ebal.csv")
PERMREF = pd.read_csv(RESULTS / "rev_permutation.csv")
RHOLM = pd.read_csv(RESULTS / "rev_holm.csv")
UNWIN = REG  # table "H3 check: unwinsorised" lives in regressions.csv (05 writes all rows there)


def get_ref(df: pd.DataFrame, term: str, **conds):
    m = df["term"] == term if "term" in df.columns else pd.Series(True, index=df.index)
    for k, v in conds.items():
        m = m & (df[k] == v)
    r = df[m]
    assert len(r) == 1, (conds, term, len(r))
    return float(r["coef"].iloc[0]), float(r["se"].iloc[0]), str(r["p"].iloc[0]) if "p" in r.columns else ""


def check_text(file: str, label: str, ref: float, got: float):
    diff = abs(got - ref)
    rel = diff / max(abs(ref), 1e-300)
    ok = rel < TOL_REL
    return (f"five-day reproduction of {file} [{label}]: file coef {ref:.15g}; re-run {got:.15g}; "
            f"abs diff {diff:.2e}; rel {rel:.2e}; {'PASS' if ok else 'FAIL'}"), ok


def robust_row(spec, outcome, r, note):
    return {"spec": spec, "outcome": outcome, "term": r["term"], "coef": r["coef"], "se": r["se"], "p": r["p"],
            "N": r["N"], "n_stocks": r["n_stocks"], "note": note}


def emit_five(rows, spec, five, five_y, terms, fe, cl, refs: dict, label: str, weights=None, desc=""):
    """Five-day reproduction of the file estimate (or of a documented equivalent)."""
    res = H12.run_fe(five, five_y, terms, fe, cl, weights=weights)
    oks = []
    for r in res:
        if r["term"] in refs:
            ref, file_label = refs[r["term"]]
            text, ok = check_text(file_label[0], file_label[1], ref, r["coef"])
            oks.append(ok)
        else:
            text = "no file counterpart for this term"
        rows.append(robust_row(spec, label, r, f"{desc}; {text}"))
    return all(oks) if oks else None


def emit_pref(rows, spec, pref, pref_y, terms, fe, cl, desc, weights=None):
    res = H12.run_fe(pref, pref_y, terms, fe, cl, weights=weights)
    for r in res:
        rows.append(robust_row(spec, pref_y, r, desc))
    return res


def drop_t5(E):
    def inw(s):
        return (s >= DROP_W[0]) & (s <= DROP_W[1])
    m = inw(E["date_s"])
    for h in range(1, 6):
        m = m | inw(E[f"date_{h}"])
    return E[~m]


def drop_t01(E):
    def inw(s):
        return (s >= DROP_W[0]) & (s <= DROP_W[1])
    return E[~(inw(E["date_s"]) | inw(E["date_1"]))]


def entropy_weight_map(pfull: pd.DataFrame, log) -> dict:
    """12_robust.py, section A7 entropy balancing (main and growth), same code."""
    G = pd.read_csv(DATA / "groups_2026.csv", dtype={"code": str})
    Gp = G[G["eligible"].astype(bool) & G["group"].isin(H12.GROUPS)].copy()
    feats4 = ["lnmv", "lnprice", "lnturn", "lnhl"]
    wmap = {}
    for mk, (t, c) in {"main": ("MT", "MC"), "growth": ("GT", "GC")}.items():
        T = Gp[Gp["group"] == t].dropna(subset=feats4)
        Cc = Gp[Gp["group"] == c].dropna(subset=feats4)
        X4 = Cc[feats4].to_numpy(float)
        X6 = np.column_stack([X4, X4[:, 0] ** 2, X4[:, 1] ** 2])
        t4 = T[feats4].mean().to_numpy(float)
        t6 = np.r_[t4, (T["lnmv"] ** 2).mean(), (T["lnprice"] ** 2).mean()]
        w6, d6 = H12.entropy_weights(X6, t6)
        vT0 = T[feats4].var(ddof=0).to_numpy(float)

        def wstats4(w_):
            m_ = (w_[:, None] * X4).sum(0) / w_.sum()
            v_ = np.array([H12.wmean_var(X4[:, j], w_)[1] for j in range(4)])
            return m_, v_

        m6w, v6w = wstats4(w6)
        smd6 = (t4 - m6w) / np.sqrt((vT0 + v6w) / 2)
        if d6["max_gap_in_sd_units"] < 1e-4 and np.max(np.abs(smd6)) <= 0.01:
            w, used = w6, "means + variances"
        else:
            w, _ = H12.entropy_weights(X4, t4)
            used = "means only"
        for code, wi in zip(Cc["code"], w):
            wmap[code] = float(wi)
        log(f"  entropy {mk}: {used}")
    return wmap


def permutation_block(p26, E26w, P, log):
    """12_robust.py A10 permutation. Same RNG stream: the five-day y_on_w block in rev_permutation.csv is the
    fourth-from-last label group, so the stream is advanced over the earlier labels identically, and the preferred
    outcome starts from the same state."""
    B = H12.B_PERM
    SCOPES = [("ALL", ["sh", "sz"]), ("SH", ["sh"]), ("SZ", ["sz"])]
    info = p26.groupby("code")[["group", "exchange"]].first().rename(columns={"exchange": "exch"})
    rv_outs = ["abs_ret_w", "range_w", "rv_sqrt_w", "log_turnover_w", "ln_amihud_w", "zero_range", "touch_any",
               "limit_close"]
    L26 = A.h2_long(p26, "ret", 2026)
    pre = [(y, A.stock_delta(p26, y)) for y in rv_outs]
    pre.append(("lnvar_k1 (H2)", A.h2_delta(L26, ks=[1])[0][1]))
    rng = np.random.default_rng(SEED)
    for lab, dl in pre:
        for scope, exch in SCOPES:
            H12.perm_test(dl, info, exch, B, rng, lab, scope)
    snap = copy.deepcopy(rng.bit_generator.state)
    out5, outP = [], []
    d5 = A.stock_delta(E26w, "y_on_w")
    rng5 = np.random.default_rng(SEED)
    rng5.bit_generator.state = copy.deepcopy(snap)
    for scope, exch in SCOPES:
        out5.append(H12.perm_test(d5, info, exch, B, rng5, "y_on_w", scope))
    dP = A.stock_delta(P, "y_on_all_w")
    rngP = np.random.default_rng(SEED)
    rngP.bit_generator.state = copy.deepcopy(snap)
    for scope, exch in SCOPES:
        outP.append(H12.perm_test(dP, info, exch, B, rngP, "y_on_all_w", scope))
    return out5, outP


def robust_main():
    log = lambda s: print(s, flush=True)  # noqa: E731
    rows: list = []

    rv = pd.read_parquet(DATA / "rv_daily_2026.parquet")
    rv["code"] = rv["code"].astype(str)
    rv["date_s"] = pd.to_datetime(rv["date"]).dt.strftime("%Y-%m-%d")
    rv["rv_sqrt"] = np.sqrt(rv["rv_off"])
    rv = rv[["code", "date_s", "rv_sqrt"]].drop_duplicates(["code", "date_s"])
    p26 = A.prep(A.load_panel("panel_2026"), 2026, rv)
    E26 = A.h3_events(p26)
    E5 = E26[E26["window_ok"]].copy()
    P = pref_sample(E26)
    log(f"five-day sample {len(E5)} events; preferred {len(P)} events, {P['code'].nunique()} stocks")

    # ---- baseline: check against rev2_all_events.csv (winsor on the all-events sample)
    rev2 = pd.read_csv(RESULTS / "rev2_all_events.csv")
    ref_base = rev2[(rev2["year"] == 2026) & (rev2["sample"] == "all events with valid next open")
                    & (rev2["outcome"].str.startswith("y_on_w"))].iloc[0]
    b_chk = H12.run_fe(P, "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR)[0]
    assert abs(b_chk["coef"] - ref_base["estimate"]) < 1e-8, (b_chk["coef"], ref_base["estimate"])
    assert abs(b_chk["se"] - ref_base["clust_se"]) < 1e-8 and int(b_chk["N"]) == int(ref_base["N"])
    log(f"baseline: coef {b_chk['coef']:.12f} se {b_chk['se']:.12f} N {b_chk['N']} (csv {ref_base['estimate']:.12f}; "
        f"N {int(ref_base['N'])}) OK")

    # ---- baseline (spec 1)
    spec = "baseline"
    e = emit_five(rows, spec, E5, "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
                  {"st_main_post": (get_ref(REG, "st_main_post", table="H3", outcome="y_on_w")[0],
                                    ("regressions.csv", "H3 y_on_w"))},
                  "y_on_w (five-day check)", desc="five-day sample (05 H3)")
    emit_pref(rows, spec, P, "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR, PREF_NOTE)

    # ---- drop anticipation
    spec = "drop anticipation (t or t+1 outside 2026-04-10..07-03)"
    ref_t5 = get_ref(REG, "st_main_post", table="H3 val a: drop anticipation", outcome="y_on_w")[0]
    emit_five(rows, spec, drop_t5(E5), "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              {"st_main_post": (ref_t5, ("regressions.csv", "H3 val a, t..t+5 rule"))},
              "y_on_w (five-day check, t..t+5 rule as on file)", desc="t..t+5 rule as in 05 val a")
    emit_five(rows, spec, drop_t01(E5), "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR, {},
              "y_on_w (five-day, t or t+1 rule; no file counterpart)", desc="t or t+1 rule (specified)")
    emit_pref(rows, spec, drop_t01(P), "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              PREF_NOTE + "; t or t+1 outside window")

    # ---- all unmatched controls (own panel; re-winsorised on its own sample as in 05 val b)
    spec = "all unmatched controls (panel_full_2026)"
    pfull = A.prep(A.load_panel("panel_full_2026"), 2026, None)
    Ef = A.h3_events(pfull)
    Ef5 = Ef[Ef["window_ok"]].copy()
    Pf = pref_sample(Ef)
    emit_five(rows, spec, Ef5, "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              {"st_main_post": (get_ref(REG, "st_main_post", table="H3 val b: full controls", outcome="y_on_w")[0],
                                ("regressions.csv", "H3 val b"))},
              "y_on_w (five-day check)", desc="panel_full_2026, winsor on its own window sample (05 val b)")
    emit_pref(rows, spec, Pf, "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              PREF_NOTE + "; panel_full_2026, winsorised on its own preferred sample")

    # ---- MT vs MC and MT vs GT (subsets keep baseline winsorised values)
    spec = "MT vs MC (main board; code + date FE)"
    dmc5 = E5[(E5["market"] == "MAIN") & E5["group"].isin(["MT", "MC"])]
    dmcP = P[(P["market"] == "MAIN") & P["group"].isin(["MT", "MC"])]
    emit_five(rows, spec, dmc5, "y_on_w", ["treated_post"], ["code", "date_s"], ["code", "date_s"],
              {"treated_post": (get_ref(REG, "treated_post", table="H3 val c: MT vs MC", outcome="y_on_w")[0],
                                ("regressions.csv", "H3 val c"))},
              "y_on_w (five-day check)", desc="main board, MT vs MC")
    emit_pref(rows, spec, dmcP, "y_on_all_w", ["treated_post"], ["code", "date_s"], ["code", "date_s"],
              PREF_NOTE + "; main board MT and MC")

    spec = "MT vs GT (ST stocks; code + date FE)"
    dgt5 = E5[E5["group"].isin(["MT", "GT"])]
    dgtP = P[P["group"].isin(["MT", "GT"])]
    emit_five(rows, spec, dgt5, "y_on_w", ["main_post"], ["code", "date_s"], ["code", "date_s"],
              {"main_post": (get_ref(REG, "main_post", table="H3 val d: MT vs GT", outcome="y_on_w")[0],
                             ("regressions.csv", "H3 val d"))},
              "y_on_w (five-day check)", desc="ST stocks, MT vs GT")
    emit_pref(rows, spec, dgtP, "y_on_all_w", ["main_post"], ["code", "date_s"], ["code", "date_s"],
              PREF_NOTE + "; ST stocks MT and GT")

    # ---- clean window (05 val f)
    spec = "clean window (no ST status change in 2026)"
    status = pd.read_parquet(DATA / "status_daily_2026.parquet")
    status["code"] = status["code"].astype(str)
    status["date_s"] = pd.to_datetime(status["date"]).dt.strftime("%Y-%m-%d")
    st = status[(status["date_s"] >= A.SAMPLE[2026][0]) & (status["date_s"] <= A.SAMPLE[2026][1])]
    nun = st.groupby("code")["st_daily"].nunique()
    changed = set(nun[nun > 1].index)
    emit_five(rows, spec, E5[~E5["code"].isin(changed)], "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              {"st_main_post": (get_ref(REG, "st_main_post", table="H3 val f: clean window", outcome="y_on_w")[0],
                                ("regressions.csv", "H3 val f"))},
              "y_on_w (five-day check)", desc="drop stocks with ST change in 2026")
    emit_pref(rows, spec, P[~P["code"].isin(changed)], "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              PREF_NOTE + "; stocks with a status change dropped")

    # ---- not winsorised
    spec = "not winsorised"
    emit_five(rows, spec, E5, "y_on", ["st_main_post"], FE_MAIN, CL_PAIR,
              {"st_main_post": (get_ref(UNWIN, "st_main_post", table="H3 check: unwinsorised", outcome="y_on")[0],
                                ("regressions.csv", "H3 check: unwinsorised y_on"))},
              "y_on (five-day check)", desc="five-day sample, raw y_on")
    emit_pref(rows, spec, P, "y_on", ["st_main_post"], FE_MAIN, CL_PAIR, PREF_NOTE + "; raw y_on, not winsorised")

    # ---- warned since January (06 incumbent sample)
    spec = "warned since January (incumbent ST on 2026-01-05 and 2026-07-03)"
    st_pool26 = set(p26.loc[p26["group"].isin(["MT", "GT"]), "code"])
    inc26 = X06.incumbents("2026-01-05", "2026-07-03", st_pool26)
    Ei = A.h3_events(X06.restrict_incumbent(p26, inc26))
    Ei5 = Ei[Ei["window_ok"]].copy()
    Pi = X06.restrict_incumbent(P, inc26)
    emit_five(rows, spec, Ei5, "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              {"st_main_post": (get_ref(EXPL, "st_main_post", table="Incumbent H3", outcome="y_on_w",
                                        sample="incumbent 2026")[0],
                                ("exploratory_incumbent_regressions.csv", "Incumbent H3 y_on_w"))},
              "y_on_w (five-day check)", desc="incumbent ST sample, 06 definition; winsor on its own sample")
    emit_pref(rows, spec, Pi, "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              PREF_NOTE + "; incumbent subset (controls unchanged)")

    # ---- size and price controls
    spec = "size and price controls"
    pre = p26[p26["post"] == 0].groupby("code").agg(lnmv_pre=("log_float_mv", "mean"),
                                                    lnprice_pre=("lnclose", "mean"))

    def add_ctrl(dd):
        dd = dd.join(pre, on="code")
        dd["lnmv_pre_post"] = dd["lnmv_pre"] * dd["post"]
        dd["lnprice_pre_post"] = dd["lnprice_pre"] * dd["post"]
        return dd

    ctrl_terms = ["st_main_post", "lnmv_pre_post", "lnprice_pre_post"]
    ctrl_spec = "Model A + pre-mean ln float MV x Post + pre-mean ln price x Post"
    refs = {}
    for t in ctrl_terms:
        refs[t] = (get_ref(CTRL, t, outcome="y_on_w", spec=ctrl_spec)[0], ("rev_controls.csv", f"y_on_w {t}"))
    emit_five(rows, spec, add_ctrl(E5), "y_on_w", ctrl_terms, FE_MAIN, CL_PAIR, refs, "y_on_w (five-day check)",
              desc="pre-reform mean ln float MV and ln price, each x Post")
    emit_pref(rows, spec, add_ctrl(P), "y_on_all_w", ctrl_terms, FE_MAIN, CL_PAIR,
              PREF_NOTE + "; pre-reform mean ln float MV and ln price x Post")

    # ---- Shanghai only, Shenzhen only
    for scope, exch, lab in [("SH", "sh", "Shanghai only"), ("SZ", "sz", "Shenzhen only")]:
        spec = f"{lab} (exchange = {exch})"
        ref = get_ref(EXC, "st_main_post", scope=scope, outcome="y_on_w")[0]
        emit_five(rows, spec, E5[E5["exchange"] == exch], "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
                  {"st_main_post": (ref, ("rev_exchange.csv", f"{scope} y_on_w"))}, "y_on_w (five-day check)",
                  desc=f"{lab}, all groups of that exchange")
        emit_pref(rows, spec, P[P["exchange"] == exch], "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR,
                  PREF_NOTE + f"; {lab.lower()}")

    # ---- entropy balancing
    spec = "entropy balancing (eligible pool, entropy weights)"
    log("== entropy balancing weights")
    wmap = entropy_weight_map(pfull, log)
    G = pd.read_csv(DATA / "groups_2026.csv", dtype={"code": str})
    Gp = G[G["eligible"].astype(bool) & G["group"].isin(H12.GROUPS)]
    pool = pfull[pfull["code"].isin(set(Gp["code"]))].copy()
    pool["ebw"] = pool["code"].map(wmap).fillna(1.0)
    pool.loc[pool["treated"] == 1, "ebw"] = 1.0
    Epool = A.h3_events(pool)
    Epool5 = Epool[Epool["window_ok"]].copy()
    Ppool = pref_sample(Epool)
    eb_ref = get_ref(EBAL, "st_main_post", section="regression", outcome="y_on_w", weights="entropy")[0]
    emit_five(rows, spec, Epool5, "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              {"st_main_post": (eb_ref, ("rev_ebal.csv", "regression y_on_w entropy"))},
              "y_on_w (five-day check)", weights="ebw", desc="eligible pool, entropy weights (12 A7)")
    emit_pref(rows, spec, Ppool, "y_on_all_w", ["st_main_post"], FE_MAIN, CL_PAIR,
              PREF_NOTE + "; eligible pool, entropy weights; pool winsorised on its own preferred sample", weights="ebw")

    # ---- permutation of the board label within exchange
    spec = "permutation of board label within exchange (B = 9,999)"
    log("== permutation (stream replayed from rev_permutation.csv)")
    out5, outP = permutation_block(p26, E26[E26["window_ok"]], P, log)
    for r5, rp in zip(out5, outP):
        scope = r5["scope"]
        ref = PERMREF[(PERMREF["scope"] == scope) & (PERMREF["label"] == "y_on_w")].iloc[0]
        d_obs = abs(r5["observed_adjusted"] - ref["observed_adjusted"])
        d_p = abs(r5["p_two_sided"] - ref["p_two_sided"])
        ok = d_obs / abs(ref["observed_adjusted"]) < TOL_REL and d_p == 0
        rows.append({"spec": f"{spec}; scope {scope}", "outcome": "y_on_w (five-day check)",
                     "term": "adjusted mean change, MT minus GT", "coef": r5["observed_adjusted"],
                     "se": r5["perm_sd"], "p": r5["p_two_sided"], "N": np.nan,
                     "n_stocks": r5["n_MT"] + r5["n_GT"],
                     "note": (f"five-day reproduction of rev_permutation.csv [{scope} y_on_w]: file observed "
                              f"{ref['observed_adjusted']:.15g}, p {ref['p_two_sided']}; re-run observed "
                              f"{r5['observed_adjusted']:.15g}, p {r5['p_two_sided']}; "
                              f"{'PASS' if ok else 'FAIL'}; draws {r5['B']}; n_MT {r5['n_MT']}; n_GT {r5['n_GT']}")})
        rows.append({"spec": f"{spec}; scope {scope}", "outcome": "y_on_all_w",
                     "term": "adjusted mean change, MT minus GT", "coef": rp["observed_adjusted"],
                     "se": rp["perm_sd"], "p": rp["p_two_sided"], "N": np.nan,
                     "n_stocks": rp["n_MT"] + rp["n_GT"],
                     "note": (f"permutation within exchange, same draws and stream position as rev_permutation.csv; "
                              f"draws {rp['B']}; n_MT {rp['n_MT']}; n_GT {rp['n_GT']}; null centre "
                              f"{rp['null_expectation_E0']:.6g}; two-sided p = (1 + #|perm - E0| >= |obs - E0|)/(1 + B)")})

    out = pd.DataFrame(rows, columns=["spec", "outcome", "term", "coef", "se", "p", "N", "n_stocks", "note"])
    out.to_csv(RESULTS / "rev3_robustness.csv", index=False)
    log(f"wrote {RESULTS / 'rev3_robustness.csv'}: {len(out)} rows")
    fails = out[out["note"].str.contains("FAIL", na=False)]
    log(f"five-day checks failing: {len(fails)}")

    # ---- Holm: rev_holm.csv with family H3 on y_on_all_w
    pref_base = out[(out["spec"] == "baseline") & (out["outcome"] == "y_on_all_w") & (out["term"] == "st_main_post")]
    assert len(pref_base) == 1
    h3_old = RHOLM[RHOLM["family"] == "H3"].copy()
    keep = h3_old[h3_old["label"].isin(["y_nd_w", "y_cum_w"])]
    fam = pd.concat([pd.DataFrame([{"family": "H3", "label": "y_on_all_w",
                                    "source": "rev3_robustness.csv baseline, preferred sample (y_on_all_w)",
                                    "coef": float(pref_base["coef"].iloc[0]), "se": float(pref_base["se"].iloc[0]),
                                    "p_raw": float(pref_base["p"].iloc[0])}]),
                     keep[["family", "label", "source", "coef", "se", "p_raw"]]], ignore_index=True)
    fam["p_holm"] = H12.holm(fam["p_raw"].values)
    fam["m"] = len(fam)
    rest = RHOLM[RHOLM["family"] != "H3"].copy()
    hol = pd.concat([rest, fam[["family", "label", "source", "coef", "se", "p_raw", "p_holm", "m"]]],
                    ignore_index=True)
    order = list(dict.fromkeys(RHOLM["family"].tolist()))
    hol["_ord"] = hol["family"].map({f: i for i, f in enumerate(order)})
    hol = hol.assign(_seq=range(len(hol))).sort_values(["_ord", "_seq"]).drop(columns=["_ord", "_seq"])
    hol.to_csv(RESULTS / "rev3_holm_2026.csv", index=False)
    log("H3 family:")
    log(fam[["label", "coef", "p_raw", "p_holm", "m"]].to_string(index=False))
    log(f"wrote {RESULTS / 'rev3_holm_2026.csv'}: {len(hol)} rows")


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["decomp", "robust"], required=True)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.step == "decomp":
        decomp_main()
    else:
        robust_main()


if __name__ == "__main__":
    sys.exit(main())
