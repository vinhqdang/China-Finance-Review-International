"""Stage 12: revision plan sections A7 (exchange, controls, entropy balancing, balance), A8 (H2 inference),
A10 (Holm, permutation, liquidity). Also computes the family-P outcomes C1, C2 (A3) and C3 (A4) needed for the Holm
adjustment, from the definitions in docs/revision_plan.md. Their own result files (rev_carryover, rev_variance_parts)
are not written here.

Run from the repository root:  python3 code/12_robust.py
Loads code/05_analysis.py by file path (its name starts with a digit) and reuses its prep(), h3_events(), h2_long(),
h2_delta(), h4_triggers(), winsor(), triple(), stock_delta(), year_days(), constants and CRV1 conventions.

Outputs (results/)
  rev_exchange.csv      A7 Model A by exchange (Shanghai, Shenzhen) and for the whole matched sample, with A10 permutation p
  rev_controls.csv      A7 Model A plus pre-reform mean ln float value and ln price, each x Post
  rev_ebal.csv          A7 entropy-balanced Model A (eligible pool), unweighted and weighted, plus weight diagnostics
  rev_balance.csv       A7 balance before matching, after matching, after weighting
  rev_h2_blockboot.csv  A8 circular block bootstrap of the H2 contrasts, time-only and two-way, block lengths 20/10/30
  rev_h2_minobs.csv     A8 minimum-days thresholds 40/60/80, and non-overlapping-window variant (point only)
  rev_holm.csv          A10 Holm adjustment within P (C1, C2, C3) and within H1, H2 slopes, H3, H4, H5
  rev_permutation.csv   A10 permutation with same-board control adjustment, within-exchange label permutation, B = 9,999
  rev_liquidity.csv     A10 zero-return indicator, Poisson on winsorised Amihud keeping zeros, locked days

Conventions: resampling p-values are (1 + #)/(1 + B) (revision plan, common rules). Seed 20260706.
Set OMP_NUM_THREADS / OPENBLAS_NUM_THREADS to 2 before running (at most two threads).
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import optimize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

_spec = importlib.util.spec_from_file_location("an05", ROOT / "code" / "05_analysis.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

SEED = an.SEED
FE_MAIN = an.FE_MAIN          # code, mkt_date, tr_date
CL_PAIR = an.CL_PAIR          # code, date_s
CL_CODE = an.CL_CODE
MIN_OBS = an.MIN_OBS          # 40
B_BOOT = 999                  # A8 bootstrap draws
B_PERM = 9999                 # A10 permutation draws
KS_BOOT = [1, 10, 20]         # k used by the H2 contrasts
GROUPS = ["MT", "MC", "GT", "GC"]
BOARD = {"MT": "main", "MC": "main", "GT": "growth", "GC": "growth"}
RESULTS.mkdir(parents=True, exist_ok=True)


# ============================================================ generic helpers
def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        adj[i] = running
    return adj


def run_fe(d: pd.DataFrame, y: str, terms, fe=FE_MAIN, cl=CL_PAIR, weights: str | None = None) -> list[dict]:
    """Model with CRV1 clustering; returns one dict per term (coef, se, p, N, n_stocks, n_dates)."""
    need = list(dict.fromkeys([y] + list(terms) + list(fe) + list(cl) + ["code"] + ([weights] if weights else [])))
    sub = d[need].dropna()
    kw = {"data": sub, "vcov": {"CRV1": "+".join(cl)}}
    if weights:
        kw["weights"] = weights
    fit = pf.feols(f"{y} ~ {' + '.join(terms)} | {' + '.join(fe)}", **kw)
    coef, se, pv = fit.coef(), fit.se(), fit.pvalue()
    n_dates = int(sub["date_s"].nunique()) if "date_s" in sub.columns else np.nan
    return [{"term": t, "coef": float(coef[t]), "se": float(se[t]), "p": float(pv[t]), "N": int(fit._N),
             "n_stocks": int(sub["code"].nunique()), "n_dates": n_dates} for t in terms]


def nanvar_cols(A: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Column-wise variance ignoring NaN; NaN where fewer than two values."""
    m = np.isfinite(A)
    n = m.sum(axis=0)
    s = np.where(m, A, 0.0).sum(axis=0)
    mean = s / np.where(n > 0, n, 1)
    ss = np.where(m, (A - mean) ** 2, 0.0).sum(axis=0)
    var = ss / np.where(n - ddof > 0, n - ddof, 1)
    return np.where((n > ddof) & (var > 0), var, np.nan)


def nanlnvar(A: np.ndarray) -> np.ndarray:
    v = nanvar_cols(A)
    return np.where(np.isfinite(v), np.log(np.where(np.isfinite(v), v, 1.0)), np.nan)


def triple_w(delta: np.ndarray, grp: np.ndarray, w: np.ndarray) -> float:
    """(MT - MC) - (GT - GC) of (weighted) group means of stock-level changes; NaN deltas dropped."""
    ok = np.isfinite(delta) & (w > 0)

    def gm(g):
        m = ok & (grp == g)
        return np.sum(w[m] * delta[m]) / np.sum(w[m])

    return float((gm("MT") - gm("MC")) - (gm("GT") - gm("GC")))


def circ_blocks(n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap index of length n: blocks of L consecutive positions, wrapping at the end."""
    nb = -(-n // L)
    starts = rng.integers(0, n, size=nb)
    idx = (starts[:, None] + np.arange(L)[None, :]) % n
    return idx.ravel()[:n]


def pct_p(c: np.ndarray, B: int) -> float:
    """Two-sided resampling p = 2 min(P*(c<=0), P*(c>=0)) with (1+#)/(1+B), capped at 1."""
    return float(min(1.0, 2 * min((1 + np.sum(c <= 0)) / (1 + B), (1 + np.sum(c >= 0)) / (1 + B))))


# ============================================================ C1, C2 (A3) and C3 (A4)
def carry_frame(d: pd.DataFrame) -> pd.DataFrame:
    """A3 sample: stock-days with a bar on the next trading day in the same period, t+1 not an ex-date.
    ON(t+1) = 100 ln(open_{t+1} / close_t), winsorised 1/99% within d. C1 = 1(event) sign(r_t) ON; C2 = sign(r_t) ON.
    Event = the H3 primary rule (an.h3_events): |simple return| >= 4.9% or close at/through the rounded 5% limit."""
    x = d.copy().reset_index(drop=True)
    x["cal"] = x["date_s"].map(an.CAL_IDX).astype(int)
    nx = x[["code", "cal", "open", "exdate", "post", "date_s"]].copy()
    nx["cal"] = nx["cal"] - 1
    nx = nx.rename(columns={"open": "open_n", "exdate": "exd_n", "post": "post_n", "date_s": "date_n"})
    y = x.merge(nx, on=["code", "cal"], how="left")
    ex_n = y["exd_n"].fillna(True).astype(bool)
    ok = y["date_n"].notna() & (y["post_n"] == y["post"]) & (~ex_n) & y["open_n"].notna() & (y["close"] > 0)
    y = y.loc[ok].copy()
    y["ON_raw"] = 100 * np.log(y["open_n"] / y["close"])
    y["ON"] = an.winsor(y["ON_raw"])
    ev = an.h3_events(d)[["code", "date_s"]].drop_duplicates()
    ev["event"] = 1
    y = y.merge(ev, on=["code", "date_s"], how="left")
    y["event"] = y["event"].fillna(0).astype(float)
    sgn = np.sign(y["ret"])
    y["sgn"] = sgn
    y["C1"] = y["event"] * sgn * y["ON"]
    y["C2"] = sgn * y["ON"]
    y["C1_raw"] = y["event"] * sgn * y["ON_raw"]
    y["C2_raw"] = sgn * y["ON_raw"]
    y = y[y["ret"].notna()].reset_index(drop=True)
    return y


def stock_period_variance(d: pd.DataFrame) -> pd.DataFrame:
    """A4: per stock x period (>= 40 days with valid ON and ID): V_ON, V_ID, 2Cov and C3 = V_ON/(V_ON+V_ID).
    ID = 100 ln(close/open); ON_t = r_t - ID_t (correct on ex-dates since r_t is the qfq return)."""
    x = d.copy()
    x["ID"] = 100 * np.log(x["close"] / x["open"])
    x["ONd"] = x["ret"] - x["ID"]
    x = x.dropna(subset=["ret", "ID", "ONd"])
    rows = []
    for (c, p), g in x.groupby(["code", "post"]):
        if len(g) < MIN_OBS:
            continue
        vo = g["ONd"].var(ddof=1)
        vi = g["ID"].var(ddof=1)
        cv = np.cov(g["ONd"].to_numpy(), g["ID"].to_numpy(), ddof=1)[0, 1]
        rows.append({"code": c, "post": int(p), "n_days": len(g), "V_ON": vo, "V_ID": vi, "cov": cv,
                     "C3": vo / (vo + vi)})
    return pd.DataFrame(rows)


# ============================================================ A7 entropy balancing
def entropy_weights(X: np.ndarray, target: np.ndarray):
    """Hainmueller (2012) entropy balancing: weights on controls X (n x K) so that weighted means equal target (K).
    Solved by the convex dual on standardised features. Weights are scaled to mean 1 over controls."""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / sd
    tg = (target - mu) / sd
    K = X.shape[1]

    def f(lam):
        a = Z @ lam
        mx = a.max()
        e = np.exp(a - mx)
        s = e.sum()
        val = mx + np.log(s) - lam @ tg
        grad = (e[:, None] * Z).sum(axis=0) / s - tg
        return val, grad

    res = optimize.minimize(f, np.zeros(K), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
    a = Z @ res.x
    w = np.exp(a - a.max())
    w = w / w.sum() * len(w)
    wm = (w[:, None] * X).sum(axis=0) / w.sum()
    max_gap_sd = float(np.max(np.abs(wm - target) / sd))
    return w, {"converged": bool(res.success), "max_gap_in_sd_units": max_gap_sd}


def wmean_var(x: np.ndarray, w: np.ndarray):
    sw = w.sum()
    m = (w * x).sum() / sw
    v = (w * (x - m) ** 2).sum() / sw
    return m, v, sw ** 2 / (w ** 2).sum()


# ============================================================ permutation (A10)
def perm_test(delta: pd.Series, info: pd.DataFrame, scope_exch, B: int, rng, label: str, scope: str) -> dict:
    """Board-label permutation with same-board control adjustment.
    Each ST stock's change is reduced by the mean change of the controls in its own (exchange, board) cell.
    MT/GT labels are then permuted among ST stocks within exchange, keeping the counts per exchange.
    Statistic: mean adjusted change of permuted MT minus that of permuted GT (equal weight per stock).
    Reports the legacy triple (unadjusted, as in 05) for reference."""
    d = info.join(delta.rename("delta"), how="inner").dropna(subset=["delta"])
    d = d[d["exch"].isin(scope_exch)].copy()
    d["board"] = d["group"].map(BOARD)
    ctrl = d[d["group"].isin(["MC", "GC"])]
    cm = ctrl.groupby(["exch", "board"])["delta"].mean()
    st = d[d["group"].isin(["MT", "GT"])].copy()
    key = pd.MultiIndex.from_arrays([st["exch"], st["board"]])
    st["adj"] = st["delta"].to_numpy() - cm.reindex(key).to_numpy()
    st = st.dropna(subset=["adj"])
    adj = st["adj"].to_numpy()
    is_mt = (st["group"] == "MT").to_numpy()
    n_mt, n_tot = int(is_mt.sum()), len(adj)
    obs = adj[is_mt].mean() - adj[~is_mt].mean()
    legacy = an.triple(d["delta"], d["group"])
    pos = {e: np.where(st["exch"].to_numpy() == e)[0] for e in scope_exch}
    n_mt_e = {e: int(is_mt[idx].sum()) for e, idx in pos.items()}
    total = adj.sum()
    # Exact null expectation. Within-exchange shuffling keeps each exchange's MT count, so the expected statistic is
    # sum_e m_e (n_MT,e / n_MT - n_GT,e / n_GT), with m_e the exchange mean. It is zero for a single exchange but not
    # for the pooled scope, where MT and GT differ in exchange mix. The test is centred on it.
    m_e = {e: adj[idx].mean() for e, idx in pos.items()}
    n_gt_e = {e: len(idx) - n_mt_e[e] for e, idx in pos.items()}
    E0 = float(sum(m_e[e] * (n_mt_e[e] / n_mt - n_gt_e[e] / (n_tot - n_mt)) for e in pos))
    stats_ = np.empty(B)
    for b in range(B):
        s_mt = 0.0
        for e, idx in pos.items():
            perm = rng.permutation(len(idx))
            s_mt += adj[idx[perm[: n_mt_e[e]]]].sum()
        stats_[b] = s_mt / n_mt - (total - s_mt) / (n_tot - n_mt)
    p = (1 + np.sum(np.abs(stats_ - E0) >= abs(obs - E0) - 1e-12)) / (1 + B)
    return {"scope": scope, "label": label, "n_MT": n_mt, "n_GT": n_tot - n_mt, "n_MT_by_exch": str(n_mt_e),
            "observed_adjusted": float(obs), "null_expectation_E0": E0,
            "legacy_triple_unadjusted": float(legacy),
            "p_two_sided": float(p), "B": B, "perm_mean": float(stats_.mean()), "perm_sd": float(stats_.std(ddof=1)),
            "perm_2.5": float(np.percentile(stats_, 2.5)), "perm_97.5": float(np.percentile(stats_, 97.5))}


def stock_delta(d: pd.DataFrame, y: str) -> pd.Series:
    return an.stock_delta(d, y)


# ============================================================ A8 H2 sets and bootstrap
def h2_set(d: pd.DataFrame, year: int, min_obs: int) -> dict:
    """Windows of k daily returns (k in KS_BOOT) within each period. Same stock rule as 05 (both periods >= min_obs)."""
    piv = d.set_index(["date_s", "code"])["ret"].unstack("code")
    days = {p: an.year_days(year, p) for p in (0, 1)}
    pres = {p: piv.reindex(days[p]) for p in (0, 1)}
    qual = [c for c in piv.columns if all(pres[p][c].notna().sum() >= min_obs for p in (0, 1))]
    S, raw = {}, {}
    for p in (0, 1):
        P = pres[p][qual]
        raw[p] = P.to_numpy(dtype=float)
        for k in KS_BOOT:
            S[(p, k)] = P.rolling(k, min_periods=k).sum().to_numpy(dtype=float)
    grp = d.groupby("code")["group"].first().reindex(qual).to_numpy()
    return {"qual": qual, "S": S, "raw": raw, "grp": grp, "n": {p: len(days[p]) for p in (0, 1)}, "year": year,
            "min_obs": min_obs}


def h2_point(s: dict) -> np.ndarray:
    """Triple difference of stock-level post-minus-pre ln variance for k in KS_BOOT (unweighted, as 05)."""
    w = np.ones(len(s["qual"]))
    out = []
    for k in KS_BOOT:
        delta = nanlnvar(s["S"][(1, k)]) - nanlnvar(s["S"][(0, k)])
        out.append(triple_w(delta, s["grp"], w))
    return np.array(out)


def contrast_vec(T: np.ndarray) -> dict:
    return {"k1-k10": T[..., 0] - T[..., 1], "k1-k20": T[..., 0] - T[..., 2]}


def boot_joint(sets: dict, L: int, B: int, design: str, rng) -> dict:
    """Joint block bootstrap over both years. Date blocks are drawn independently per year and period, common to
    all k. Two-way design: stock weights Exp(1), shared across years by stock code, applied to group means."""
    union = sorted(set().union(*[set(s["qual"]) for s in sets.values()]))
    upos = {c: i for i, c in enumerate(union)}
    pos = {y: np.array([upos[c] for c in s["qual"]]) for y, s in sets.items()}
    out = {y: np.empty((B, len(KS_BOOT))) for y in sets}
    for b in range(B):
        wu = rng.exponential(1.0, len(union)) if design == "two_way" else np.ones(len(union))
        for y, s in sets.items():
            w = wu[pos[y]]
            idx = {p: circ_blocks(s["n"][p], L, rng) for p in (0, 1)}
            for j, k in enumerate(KS_BOOT):
                delta = nanlnvar(s["S"][(1, k)][idx[1]]) - nanlnvar(s["S"][(0, k)][idx[0]])
                out[y][b, j] = triple_w(delta, s["grp"], w)
    return out


def summarise_contrasts(T0: dict, Tb: dict, B: int) -> list[dict]:
    """T0: year -> point triples (3,). Tb: year -> (B,3) bootstrap triples. Returns contrast rows."""
    pts = {y: contrast_vec(T0[y]) for y in T0}
    bs = {y: contrast_vec(Tb[y]) for y in Tb}
    rows = []
    labels = []
    for y in ["2026", "2025"]:
        for c in ["k1-k10", "k1-k20"]:
            labels.append((f"{y} {c}", pts[y][c], bs[y][c]))
    for c, kk in [("k1-k10", "k10"), ("k1-k20", "k20")]:
        labels.append((f"diff 2026 minus 2025, {kk}", pts["2026"][c] - pts["2025"][c], bs["2026"][c] - bs["2025"][c]))
    for lab, point, cb in labels:
        lo, hi = np.percentile(cb, [2.5, 97.5])
        rows.append({"contrast": lab, "point": float(point), "boot_se": float(cb.std(ddof=1)),
                     "ci_lo_2.5": float(lo), "ci_hi_97.5": float(hi), "boot_p_two_sided": pct_p(cb, B), "B": B})
    return rows


def group_counts(s: dict) -> dict:
    return {f"n_{g}": int(np.sum(s["grp"] == g)) for g in GROUPS} | {"n_stocks": len(s["qual"])}


def nonoverlap_lnvar(A: np.ndarray, k: int) -> np.ndarray:
    """Non-overlapping k-day sums, for every offset o in 0..k-1; variance per offset, averaged over offsets, log."""
    n, N = A.shape
    vs = []
    for o in range(k):
        m = (n - o) // k
        if m < 2:
            continue
        blk = A[o: o + m * k].reshape(m, k, N).sum(axis=1)
        vs.append(nanvar_cols(blk))
    v = np.nanmean(np.array(vs), axis=0)
    return np.where(np.isfinite(v) & (v > 0), np.log(np.where(np.isfinite(v) & (v > 0), v, 1.0)), np.nan)


# ============================================================ main
def main():
    rng = np.random.default_rng(SEED)
    print("== loading panels")
    rv = pd.read_parquet(DATA / "rv_daily_2026.parquet")
    rv["code"] = rv["code"].astype(str)
    rv["date_s"] = pd.to_datetime(rv["date"]).dt.strftime("%Y-%m-%d")
    rv["rv_sqrt"] = np.sqrt(rv["rv_off"])
    rv = rv[["code", "date_s", "rv_sqrt"]].drop_duplicates(["code", "date_s"])
    p26 = an.prep(an.load_panel("panel_2026"), 2026, rv)
    p25 = an.prep(an.load_panel("panel_2025"), 2025, None)
    pfull = an.prep(an.load_panel("panel_full_2026"), 2026, None)
    intr = pd.read_parquet(DATA / "intraday_2026.parquet")
    intr["code"] = intr["code"].astype(str)
    G = pd.read_csv(DATA / "groups_2026.csv", dtype={"code": str})
    info = p26.groupby("code")[["group", "exchange"]].first().rename(columns={"exchange": "exch"})

    # ---------------- baseline checks against results/regressions.csv
    reg_old = pd.read_csv(RESULTS / "regressions.csv")
    print("== baseline reproduction (coef: recomputed vs results/regressions.csv)")
    for y in ["abs_ret_w", "range_w", "rv_sqrt_w", "log_turnover_w", "ln_amihud_w", "zero_range", "touch_any",
              "limit_close"]:
        new = run_fe(p26, y, ["st_main_post"], FE_MAIN, CL_PAIR)[0]
        old = reg_old[(reg_old.table == "H1/H5 main") & (reg_old.outcome == y) & (reg_old.term == "st_main_post")]
        print(f"  {y:15s} new {new['coef']:.6f}  old {old['coef'].iloc[0]:.6f}  N {new['N']} vs {int(old['N'].iloc[0])}")
    E26 = an.h3_events(p26)
    E26w = E26[E26["window_ok"]].copy()
    new = run_fe(E26w, "y_on_w", ["st_main_post"], FE_MAIN, CL_PAIR)[0]
    old = reg_old[(reg_old.table == "H3") & (reg_old.outcome == "y_on_w") & (reg_old.term == "st_main_post")]
    print(f"  {'y_on_w (H3)':15s} new {new['coef']:.6f}  old {old['coef'].iloc[0]:.6f}  N {new['N']} vs {int(old['N'].iloc[0])}")

    L26 = an.h2_long(p26, "ret", 2026)
    l1 = L26[(L26["k"] == 1) & L26["lnvar"].notna()].copy()
    new = run_fe(l1, "lnvar", ["st_main_post"], ["code", "mkt_post", "tr_post"], ["code"])[0]
    old = reg_old[(reg_old.table == "H2 main") & (reg_old.outcome == "lnvar_k1") & (reg_old.term == "st_main_post")]
    print(f"  {'lnvar_k1 (H2)':15s} new {new['coef']:.6f}  old {old['coef'].iloc[0]:.6f}  N {new['N']} vs {int(old['N'].iloc[0])}")

    # ---------------- family P: C1, C2 (A3), C3 (A4)
    print("== family P: C1, C2 (A3), C3 (A4)")
    C26 = carry_frame(p26)
    c_rows = []
    for y in ["C1", "C2"]:
        r = run_fe(C26, y, ["st_main_post"], FE_MAIN, CL_PAIR)[0]
        c_rows.append({"family": "P", "label": y, "source": "computed (A3, Model A, CRV1 code+date)", **r})
        print(f"  {y}: coef {r['coef']:.6f} se {r['se']:.6f} p {r['p']:.6g} N {r['N']} stocks {r['n_stocks']}")
    print(f"  A3 sample: stock-days {len(C26)}, by period/group:",
          C26.groupby(["group", "post"]).size().to_dict(), " events:", int(C26["event"].sum()))
    V26 = stock_period_variance(p26)
    code_info = p26.groupby("code")[["treated", "main", "market"]].first()
    V26 = V26.join(code_info, on="code")
    V26["st_main_post"] = V26["treated"] * V26["main"] * V26["post"]
    V26["mkt_post"] = V26["market"] + "_" + V26["post"].astype(str)
    V26["tr_post"] = V26["treated"].astype(str) + "_" + V26["post"].astype(str)
    r3 = run_fe(V26, "C3", ["st_main_post"], ["code", "mkt_post", "tr_post"], ["code"])[0]
    r3["n_dates"] = np.nan
    c_rows.append({"family": "P", "label": "C3", "source": "computed (A4, stock x period Model with stock, board x period, "
                   "status x period FE, CRV1 code)", **r3})
    print(f"  C3: coef {r3['coef']:.6f} se {r3['se']:.6f} p {r3['p']:.6g} N {r3['N']} stocks {r3['n_stocks']}"
          f" (stock-periods {len(V26)})")
    P_rows = pd.DataFrame(c_rows)

    # ---------------- permutation and deltas for A10 (also used by A7)
    print("== A10 permutation (B = 9,999)")
    rv_outs = ["abs_ret_w", "range_w", "rv_sqrt_w", "log_turnover_w", "ln_amihud_w", "zero_range", "touch_any",
               "limit_close"]
    deltas = {}
    for y in rv_outs:
        deltas[y] = stock_delta(p26, y)
    deltas["lnvar_k1 (H2)"] = nanlnvar_delta_k1(L26)
    E_w = E26w
    for y in ["y_on_w", "y_nd_w", "y_cum_w"]:
        deltas[y] = stock_delta(E_w, y)
    F = an.h4_triggers(intr, p26, level=True, exclude=True)
    Fr = F[F["kept"] & F["reach"].notna()].copy()
    deltas["reach (H4)"] = stock_delta(Fr, "reach")
    deltas["C1"] = stock_delta(C26, "C1")
    deltas["C2"] = stock_delta(C26, "C2")
    perm_rows = []
    for lab, dl in deltas.items():
        for scope, exch in [("ALL", ["sh", "sz"]), ("SH", ["sh"]), ("SZ", ["sz"])]:
            r = perm_test(dl, info, exch, B_PERM, rng, lab, scope)
            perm_rows.append(r)
            print(f"  {lab:16s} {scope:3s} adj obs {r['observed_adjusted']:+.5f} p {r['p_two_sided']:.4f} "
                  f"(nMT {r['n_MT']}, nGT {r['n_GT']}; legacy triple {r['legacy_triple_unadjusted']:+.5f})")
    PERM = pd.DataFrame(perm_rows)
    PERM.to_csv(RESULTS / "rev_permutation.csv", index=False)

    perm_p = {(r.label, r.scope): r.p_two_sided for r in PERM.itertuples()}

    # ---------------- A7: exchange
    print("== A7 exchange")
    ex_rows = []
    labels_ex = {"ALL": "whole matched sample", "SH": "Shanghai main (MT) vs STAR (GT)",
                 "SZ": "Shenzhen main (MT) vs ChiNext (GT)"}
    for scope in ["ALL", "SH", "SZ"]:
        ex_key = None if scope == "ALL" else scope.lower()
        sub = p26 if ex_key is None else p26[p26["exchange"] == ex_key]
        sE = E26w if ex_key is None else E26w[E26w["exchange"] == ex_key]
        sC = C26 if ex_key is None else C26[C26["exchange"] == ex_key]
        ng = sub.drop_duplicates("code").groupby("group").size().to_dict()
        for y, frame, lab in [("y_on_w", sE, "y_on_w"), ("C1", sC, "C1"), ("C2", sC, "C2"), ("range_w", sub, "range_w")]:
            r = run_fe(frame, y, ["st_main_post"], FE_MAIN, CL_PAIR)[0]
            ex_rows.append({"scope": scope, "scope_label": labels_ex[scope], "outcome": lab, **r,
                            "n_MT": ng.get("MT", 0), "n_GT": ng.get("GT", 0), "n_MC": ng.get("MC", 0),
                            "n_GC": ng.get("GC", 0),
                            "perm_p_A10": perm_p.get((y if y != "range_w" else "range_w", scope), np.nan)})
            print(f"  {scope:3s} {lab:8s} coef {r['coef']:+.5f} se {r['se']:.5f} p {r['p']:.4f} N {r['N']} "
                  f"perm p {perm_p.get((lab, scope), np.nan):.4f}")
    pd.DataFrame(ex_rows).to_csv(RESULTS / "rev_exchange.csv", index=False)

    # ---------------- A7: controls
    print("== A7 controls (pre-reform mean ln float value and ln price, x Post)")
    pre = p26[p26["post"] == 0].groupby("code").agg(lnmv_pre=("log_float_mv", "mean"), lnprice_pre=("lnclose", "mean"))

    def add_ctrl(dd):
        dd = dd.join(pre, on="code")
        dd["lnmv_pre_post"] = dd["lnmv_pre"] * dd["post"]
        dd["lnprice_pre_post"] = dd["lnprice_pre"] * dd["post"]
        return dd

    ctrl_frames = {"y_on_w": add_ctrl(E26w), "C1": add_ctrl(C26), "C2": add_ctrl(C26), "range_w": add_ctrl(p26)}
    ct_rows = []
    for y, dd in ctrl_frames.items():
        base = run_fe(dd, y, ["st_main_post"], FE_MAIN, CL_PAIR)[0]
        full = run_fe(dd, y, ["st_main_post", "lnmv_pre_post", "lnprice_pre_post"], FE_MAIN, CL_PAIR)
        ct_rows.append({"outcome": y, "spec": "Model A (baseline)", **base})
        for r in full:
            ct_rows.append({"outcome": y, "spec": "Model A + pre-mean ln float MV x Post + pre-mean ln price x Post",
                            **r})
        print(f"  {y:8s} baseline {base['coef']:+.5f}; with controls ST x Main x Post {full[0]['coef']:+.5f} "
              f"(p {full[0]['p']:.4f})")
    pd.DataFrame(ct_rows).to_csv(RESULTS / "rev_controls.csv", index=False)

    # ---------------- A7: entropy balancing on the full eligible pool
    print("== A7 entropy balancing")
    Gp = G[G["eligible"].astype(bool) & G["group"].isin(GROUPS)].copy()
    feats4 = ["lnmv", "lnprice", "lnturn", "lnhl"]
    wmap = {}
    diag_rows = []
    bal_rows = []
    for mk, (t, c) in {"main": ("MT", "MC"), "growth": ("GT", "GC")}.items():
        T = Gp[Gp["group"] == t].dropna(subset=feats4)
        Cc = Gp[Gp["group"] == c].dropna(subset=feats4)
        X4 = Cc[feats4].to_numpy(float)
        X6 = np.column_stack([X4, X4[:, 0] ** 2, X4[:, 1] ** 2])
        t4 = T[feats4].mean().to_numpy(float)
        t6 = np.r_[t4, (T["lnmv"] ** 2).mean(), (T["lnprice"] ** 2).mean()]
        w6, d6 = entropy_weights(X6, t6)
        # population (divisor n) moments throughout: the entropy constraints target E[x^2] - E[x]^2 of the treated
        vT0 = T[feats4].var(ddof=0).to_numpy(float)

        def wstats4(w_):
            m_ = (w_[:, None] * X4).sum(0) / w_.sum()
            v_ = np.array([wmean_var(X4[:, j], w_)[1] for j in range(4)])
            return m_, v_

        m6w, v6w = wstats4(w6)
        smd6 = (t4 - m6w) / np.sqrt((vT0 + v6w) / 2)
        # feasibility is judged on the constraint gap (BFGS may report precision loss with an exact fit)
        if d6["max_gap_in_sd_units"] < 1e-4 and np.max(np.abs(smd6)) <= 0.01:
            w, spec, dd_ = w6, "means + variances of lnmv and lnprice", d6
        else:
            w4, d4 = entropy_weights(X4, t4)
            w, spec, dd_ = w4, "means only (full constraints failed |SMD| <= 0.01 or convergence)", d4
        m_c, v_c = wstats4(w)
        smd = (t4 - m_c) / np.sqrt((vT0 + v_c) / 2)
        vr = v_c / vT0
        for code, wi in zip(Cc["code"], w):
            wmap[code] = float(wi)
        diag_rows.append({"market": mk, "treated_group": t, "control_group": c, "spec": spec,
                          "full_constraints_gap_sd_units": d6["max_gap_in_sd_units"],
                          "full_constraints_max_abs_SMD_4vars": float(np.max(np.abs(smd6))),
                          "converged": dd_["converged"], "max_gap_sd_units": dd_["max_gap_in_sd_units"],
                          "max_abs_SMD_after_weighting_4vars": float(np.max(np.abs(smd))),
                          "VR_lnmv": float(vr[0]), "VR_lnprice": float(vr[1]),
                          "ESS_controls": float(wmean_var(np.ones(len(w)), w)[2]), "n_treated": len(T),
                          "n_controls": len(Cc), "max_weight": float(w.max()), "min_weight": float(w.min())})
        print(f"  {mk}: {spec}; max|SMD| after weighting {np.max(np.abs(smd)):.4f}; "
              f"ESS {wmean_var(np.ones(len(w)), w)[2]:.1f} of {len(w)}; VR lnmv {vr[0]:.3f} lnprice {vr[1]:.3f}")

        # balance table rows
        def bal(stage, Cdf, weights, dist):
            for f in feats4:
                xT = T[f].to_numpy(float)
                xC = Cdf[f].to_numpy(float)
                wC = weights
                mT, vT = xT.mean(), xT.var(ddof=0)  # population moments, as the entropy target
                mC, vC, ess = wmean_var(xC, wC)
                out = float(np.mean((xT < xC.min()) | (xT > xC.max())))
                bal_rows.append({"market": mk, "stage": stage, "feature": f, "n_treated": len(xT),
                                 "n_control": len(xC), "mean_treated": mT, "mean_control": mC,
                                 "SMD": (mT - mC) / np.sqrt((vT + vC) / 2), "variance_ratio_C_over_T": vC / vT,
                                 "share_treated_outside_control_support": out, "ESS_control": ess,
                                 "match_distance_mean": dist[0], "match_distance_median": dist[1],
                                 "match_distance_max": dist[2], "weights_spec": spec if stage == "after_weighting"
                                 else ""})

        bal("before_matching", Cc, np.ones(len(Cc)), (np.nan, np.nan, np.nan))
        Cm = Cc[Cc["matched"].astype(bool)]
        dist = G.loc[G["code"].isin(Cm["code"]), "distance"].astype(float)
        bal("after_matching", Cm, np.ones(len(Cm)), (dist.mean(), dist.median(), dist.max()))
        bal("after_weighting", Cc, w, (np.nan, np.nan, np.nan))

    pd.DataFrame(bal_rows).to_csv(RESULTS / "rev_balance.csv", index=False)
    DIAG = pd.DataFrame(diag_rows)

    pool_codes = set(Gp["code"])
    pool = pfull[pfull["code"].isin(pool_codes)].copy()
    pool["ebw"] = pool["code"].map(wmap).fillna(1.0)
    pool.loc[pool["treated"] == 1, "ebw"] = 1.0
    pool["range_w"] = an.winsor(pool["range"])
    Epool = an.h3_events(pool)
    Epoolw = Epool[Epool["window_ok"]].copy()
    Cpool = carry_frame(pool)
    eb_rows = []
    for y, frame in [("y_on_w", Epoolw), ("C1", Cpool), ("C2", Cpool), ("range_w", pool)]:
        r0 = run_fe(frame, y, ["st_main_post"], FE_MAIN, CL_PAIR)[0]
        r1 = run_fe(frame, y, ["st_main_post"], FE_MAIN, CL_PAIR, weights="ebw")[0]
        eb_rows.append({"section": "regression", "outcome": y, "sample": "eligible pool", "weights": "none", **r0})
        eb_rows.append({"section": "regression", "outcome": y, "sample": "eligible pool", "weights": "entropy", **r1})
        print(f"  {y:8s} pool unweighted {r0['coef']:+.5f} (p {r0['p']:.4f}, N {r0['N']}); "
              f"entropy-weighted {r1['coef']:+.5f} (p {r1['p']:.4f}, N {r1['N']})")
    EB = pd.concat([pd.DataFrame(eb_rows), DIAG.assign(section="weights_diagnostic")], ignore_index=True)
    EB.to_csv(RESULTS / "rev_ebal.csv", index=False)

    # ---------------- A8: H2 inference
    print("== A8 H2 block bootstrap")
    s26 = h2_set(p26, 2026, MIN_OBS)
    s25 = h2_set(p25, 2025, MIN_OBS)
    T0 = {"2026": h2_point(s26), "2025": h2_point(s25)}
    print("  point triples 2026 (k1,k10,k20):", np.round(T0["2026"], 6), " 2025:", np.round(T0["2025"], 6))
    bb_rows = []
    for L in [20, 10, 30]:
        for design in ["time_only", "two_way"]:
            Tb = boot_joint({"2026": s26, "2025": s25}, L, B_BOOT, design, rng)
            Tpt = {"2026": T0["2026"], "2025": T0["2025"]}
            summ = summarise_contrasts(Tpt, Tb, B_BOOT)
            for r in summ:
                bb_rows.append({"design": design, "block_len": L, "primary": L == 20, "min_days": MIN_OBS,
                                "n_stocks_2026": len(s26["qual"]), "n_stocks_2025": len(s25["qual"]),
                                "stocks_2026_by_group": str(group_counts(s26)), "stocks_2025_by_group": str(
                                    group_counts(s25)), **r})
            print(f"  L={L} {design}: " + "; ".join(f"{r['contrast']} {r['point']:+.4f} CI "
                                                    f"[{r['ci_lo_2.5']:+.3f},{r['ci_hi_97.5']:+.3f}] p {r['boot_p_two_sided']:.3f}"
                                                    for r in summ))
    pd.DataFrame(bb_rows).to_csv(RESULTS / "rev_h2_blockboot.csv", index=False)

    # ---------------- A8: minimum days and non-overlapping windows
    print("== A8 minimum days and non-overlapping windows")
    mo_rows = []
    for md in [40, 60, 80]:
        a = h2_set(p26, 2026, md)
        b_ = h2_set(p25, 2025, md)
        Tp = {"2026": h2_point(a), "2025": h2_point(b_)}
        Tb = boot_joint({"2026": a, "2025": b_}, 20, B_BOOT, "time_only", rng)
        for r in summarise_contrasts(Tp, Tb, B_BOOT):
            mo_rows.append({"check": "min_days", "min_days": md, "method": "block bootstrap time-only L=20",
                            "n_stocks_2026": len(a["qual"]), "n_stocks_2025": len(b_["qual"]),
                            "stocks_2026_by_group": str(group_counts(a)), "stocks_2025_by_group": str(group_counts(b_)),
                            **r})
        print(f"  min_days {md}: n 2026 {len(a['qual'])} ({group_counts(a)}); 2025 {len(b_['qual'])} "
              f"({group_counts(b_)}) points " + ", ".join(f"{k}" for k in
                                                          [f"{r['contrast']} {r['point']:+.4f}" for r in
                                                           summarise_contrasts(Tp, Tb, B_BOOT)][:2]))
    # non-overlapping windows averaged over all offsets, k = 5, 10 (point only; k = 1 is the daily variance)
    no_rows = []
    for sset, yr in [(s26, "2026"), (s25, "2025")]:
        grp = sset["grp"]
        w = np.ones(len(sset["qual"]))
        tri = {}
        for k in [1, 5, 10]:
            lv = {}
            for p in (0, 1):
                if k == 1:
                    lv[p] = nanlnvar(sset["raw"][p])
                else:
                    lv[p] = nonoverlap_lnvar(sset["raw"][p], k)
            tri[k] = triple_w(lv[1] - lv[0], grp, w)
        for k in [5, 10]:
            no_rows.append({"check": "nonoverlap_avg_offsets", "min_days": MIN_OBS, "year": yr,
                            "contrast": f"k1-k{k}", "point": tri[1] - tri[k], "method": "point only (no bootstrap)",
                            "n_stocks": len(sset["qual"]), "stocks_by_group": str(group_counts(sset))})
    # the same for the primary k = 1 and 10/20 contrasts is already in rev_h2_blockboot.csv
    mo = pd.DataFrame(mo_rows)
    mo = pd.concat([mo, pd.DataFrame(no_rows)], ignore_index=True)
    mo.to_csv(RESULTS / "rev_h2_minobs.csv", index=False)
    for r in no_rows:
        print(f"  nonoverlap {r['year']} {r['contrast']}: point {r['point']:+.4f}")

    # ---------------- A10: Holm families
    print("== A10 Holm")
    h_rows = []
    P_adj = holm(P_rows["p"].values)
    for i, r in enumerate(P_rows.itertuples()):
        h_rows.append({"family": "P", "label": r.label, "source": r.source, "coef": r.coef, "se": r.se,
                       "p_raw": r.p, "p_holm": P_adj[i], "m": len(P_rows)})
    fam = {
        "H1": (reg_old[(reg_old.table == "H1/H5 main") & (reg_old.term == "st_main_post")
                       & reg_old.outcome.isin(["abs_ret_w", "range_w", "rv_sqrt_w"])],
               "regressions.csv H1/H5 main"),
        "H5": (reg_old[(reg_old.table == "H1/H5 main") & (reg_old.term == "st_main_post")
                       & reg_old.outcome.isin(["log_turnover_w", "ln_amihud_w", "zero_range", "touch_any",
                                               "limit_close"])],
               "regressions.csv H1/H5 main"),
        "H3": (reg_old[(reg_old.table == "H3") & (reg_old.term == "st_main_post")],
               "regressions.csv H3"),
        "H4": (reg_old[(reg_old.table == "H4") & (reg_old.term == "st_main_post")], "regressions.csv H4"),
    }
    for f, (dfx, src) in fam.items():
        padj = holm(dfx["p"].values)
        for i, r in enumerate(dfx.itertuples()):
            h_rows.append({"family": f, "label": r.outcome, "source": src, "coef": r.coef, "se": r.se,
                           "p_raw": r.p, "p_holm": padj[i], "m": len(dfx)})
    h2b = pd.read_csv(RESULTS / "h2_bootstrap.csv")
    h2b = h2b[h2b["label"] == "H2 main (returns)"]
    padj = holm(h2b["boot_p_two_sided"].values)
    for i, r in enumerate(h2b.itertuples()):
        h_rows.append({"family": "H2 slopes", "label": r.contrast, "source": "h2_bootstrap.csv (05, uncentred "
                       "percentile p without +1)", "coef": r.coef, "se": r.boot_se, "p_raw": r.boot_p_two_sided,
                       "p_holm": padj[i], "m": len(h2b)})
    HO = pd.DataFrame(h_rows)
    HO.to_csv(RESULTS / "rev_holm.csv", index=False)
    print(HO[["family", "label", "coef", "p_raw", "p_holm"]].to_string(index=False))

    # ---------------- A10: liquidity
    print("== A10 liquidity")
    p26 = p26.copy()
    p26["zero_ret"] = np.where(p26["ret"].notna(), (p26["ret"] == 0).astype(float), np.nan)
    p26["amihud_w_nz"] = an.winsor(p26["amihud"])
    ex = p26["exdate"].astype(bool)
    p26["locked"] = (((p26["high"] == p26["low"]) & ((p26["high"] == p26["limit_up"]) | (p26["high"] == p26["limit_dn"])))
                     .astype(float).where(~ex))
    liq = []
    r = run_fe(p26, "zero_ret", ["st_main_post"], FE_MAIN, CL_PAIR)[0]
    liq.append({"outcome": "zero_ret (indicator, ret == 0)", "method": "Model A (LPM)", **r})
    print(f"  zero_ret: coef {r['coef']:+.5f} se {r['se']:.5f} p {r['p']:.4g} N {r['N']}")
    pz = pf.fepois("amihud_w_nz ~ st_main_post | code + mkt_date + tr_date", data=p26.dropna(
        subset=["amihud_w_nz", "st_main_post", "code", "mkt_date", "tr_date", "date_s"]),
        vcov={"CRV1": "code+date_s"})
    liq.append({"outcome": "amihud_w_nz (winsorised Amihud, zeros kept)", "method": "Poisson (fepois), Model A FE",
                "term": "st_main_post", "coef": float(pz.coef()["st_main_post"]),
                "se": float(pz.se()["st_main_post"]), "p": float(pz.pvalue()["st_main_post"]), "N": int(pz._N),
                "n_stocks": int(p26["code"].nunique()), "n_dates": int(p26["date_s"].nunique())})
    print(f"  amihud Poisson: coef {liq[-1]['coef']:+.5f} se {liq[-1]['se']:.5f} p {liq[-1]['p']:.4g} N {liq[-1]['N']}")
    r = run_fe(p26, "locked", ["st_main_post"], FE_MAIN, CL_PAIR)[0]
    liq.append({"outcome": "locked (high = low = limit price)", "method": "Model A (LPM)", **r})
    print(f"  locked: coef {r['coef']:+.5f} se {r['se']:.5f} p {r['p']:.4g} N {r['N']}")
    print(f"  zero-return days in matched panel: {int((p26['ret'] == 0).sum())}; amihud==0: "
          f"{int((p26['amihud'] == 0).sum())}; locked days (non-ex-date): {int(p26['locked'].sum())}; "
          f"zero-range days: {int(p26['zero_range'].sum())}")
    pd.DataFrame(liq).to_csv(RESULTS / "rev_liquidity.csv", index=False)
    print("== done")


def nanlnvar_delta_k1(L26: pd.DataFrame) -> pd.Series:
    """Stock-level post-minus-pre change of ln var for k = 1 (as 05's h2_delta, used for the permutation)."""
    delta, _ = an.h2_delta(L26, ks=[1])
    return delta[1]


if __name__ == "__main__":
    sys.exit(main())
