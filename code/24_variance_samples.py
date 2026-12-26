"""Stage 24 (revision plan 4, D1 paired comparison, D2 length of the return history, D3 wider Holm family).

Run from the repository root, one step per call (each step can be rerun on its own):
    python3 code/24_variance_samples.py --step paired
    python3 code/24_variance_samples.py --step length [--part minobs|equal|short|bias]   (default: all four parts)
    python3 code/24_variance_samples.py --step holm

Steps and outputs (results/)
  paired   rev4_logvr_diff.csv            D1: restricted minus full log VR effect, same draws (B = 1999), years 2021-2026
                                          and the placebo mean; bootstrap interval, percentile interval, sign share, and
                                          a paired t test on the five annual differences (placebo mean row only)
  length   rev4_logvr_length.csv          D2: annual log VR effects by version and variant (bias rows add sim_mean,
                                          sim_mc_se, corrected; short-history rows add assign_sd)
           rev4_logvr_length_summary.csv  D2: b2026, placebo mean, t test of the mean, same-sign count, between-year test
           rev4_newly_warned.csv          D2: newly warned stocks by year and group, and their pre-event observations
  holm     rev4_holm15.csv               D3: Holm adjustment over the 15 cross-year prediction p-values

Samples, definitions and seed as in 18_years_all.py and 22_years_sensitivity.py. The stage 18 and stage 22 modules are
loaded by file path and their functions (panel loading, calendar, build, mask, circular blocks, nanlnvar, triple
difference, Holm and the between-year test) are reused here. Placebo years 2021-2025; reform 2026.

Estimation choices (plan 4, D1-D2; literal readings)
  restricted samples: the stock list of each restricted sample is a subset of the full list (asserted); the same
    exponential weights are indexed into the restricted list; the same circular block indices apply to both periods.
  without_spring: the pre-event matrix keeps the full pre-event calendar with NaN from 10 April, so the drawn row
    indices refer to the same dates in every sample.
  newly warned: MT or GT stocks in the full qualifying list that are not in the continuously warned set b["warned"].
    Entry date: first pre-event date with a non-missing return. n_all: all MT or GT stocks of the group in the full
    qualifying list (newly warned plus continuously warned).
  short history: returns before the drawn entry date are set to NaN before k-day sums are formed, the 40-observation
    rule is applied afterwards, and each continuously warned stock draws its entry date independently, with
    replacement, from the pooled entry dates of the newly warned stocks of the same year.
  equal windows: each stock keeps its last n valid pre-event and first n valid post-event returns, n = min of the two
    counts; k-day sums are formed as before (a window with a missing day is not formed).
  bias: each stock's demeaned returns (both periods pooled) are resampled iid with replacement at the observed
    non-missing positions; 500 replications; the effect is the triple difference of log variances at k minus at k = 1,
    with unit weights.
"""
import argparse
import importlib.util
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M22 = _load("stage22_for_24", "22_years_sensitivity.py")   # main() is guarded; import has no side effects
Y18 = M22.Y18
A = Y18.A

SEED = Y18.SEED
BLOCK = Y18.BLOCK
LNVAR_K = list(Y18.LNVAR_K)                 # [1, 2, 3, 5, 10, 20]
KS = list(M22.KS_LOGVR)                     # [2, 3, 5, 10, 20]
REFORM = M22.REFORM
PLACEBO = list(M22.PLACEBO)                 # 2021-2025
YEARS_ALL = sorted([REFORM] + PLACEBO)      # 2021-2026
VARS3 = list(M22.VARS3)                     # full, without_spring, warned_since_jan
RESTRICTED = ["without_spring", "warned_since_jan"]
B_PAIRED = M22.B_LOGVR                      # 1999
B_BIAS = 500
N_ASSIGN = 200
MINOBS = [40, 60, 80, 100]
GROUPS = ["MT", "MC", "GT", "GC"]
LEN_VERSIONS = {"minobs": ["minobs_40", "minobs_60", "minobs_80", "minobs_100"],
                "equal": ["equal_windows"],
                "short": ["short_history"],
                "bias": ["bias_corrected"]}
VERSION_ORDER = sum(LEN_VERSIONS.values(), [])
LEN_COLS = ["version", "variant", "year", "k", "effect", "n_MT", "n_MC", "n_GT", "n_GC",
            "sim_mean", "sim_mc_se", "corrected", "assign_sd"]
TOL = 1e-9


def save(df, name):
    path = RESULTS / name
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({len(df)} rows)", flush=True)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("check ok:", msg, flush=True)


# ------------------------------------------------------------------ data
def setup_calendar():
    """Calendar as in 22_years_sensitivity.py step_logvr (panel dates added to the official calendar)."""
    light = {}
    for y in YEARS_ALL:
        d = Y18.load_raw(y)
        light[y] = pd.DataFrame({"date_s": d["date_s"].unique()})
        del d
    Y18.patch_calendar(light)


def load_built(y):
    raw = Y18.load_raw(y)
    b = Y18.build(y, raw)
    del raw
    return b


def prep(p, y):
    """Pre- and post-event return matrices on the full calendar of each period (rows = dates, NaN if missing)."""
    piv = p.set_index(["date_s", "code"])["ret"].unstack("code")
    days = {q: A.year_days(y, q) for q in (0, 1)}
    pres = {q: piv.reindex(days[q]) for q in (0, 1)}
    grp = p.groupby("code")["group"].first()
    return {"pres": pres, "days": days, "grp": grp, "cols": list(piv.columns)}


def keep_last(X, n):
    v = X.notna().to_numpy()
    rc = np.cumsum(v[::-1], axis=0)[::-1]
    return X.where(v & (rc <= n[None, :]))


def keep_first(X, n):
    v = X.notna().to_numpy()
    cs = np.cumsum(v, axis=0)
    return X.where(v & (cs <= n[None, :]))


def sample_mats(base, min_obs=40, entry=None, equal=False):
    """Stage 18 lnvar_mats, generalised: minimum observations per period, short-history entry dates (code -> date, returns
    before it set to NaN before any k-day sum), and equal windows. Returns S[(q, k)] (rows = days of period q, columns =
    qualifying stocks), the group of each column, the calendar length of each period, the column codes and the
    return matrices P[q] after these modifications."""
    pres = {q: base["pres"][q].copy() for q in (0, 1)}
    if entry:
        dates0 = np.asarray(base["days"][0])
        for c, e in entry.items():
            if c in pres[0].columns:
                pres[0].loc[dates0 < e, c] = np.nan
    cnt0, cnt1 = pres[0].notna().sum(), pres[1].notna().sum()
    qual = [c for c in base["cols"] if cnt0[c] >= min_obs and cnt1[c] >= min_obs]
    P = {q: pres[q][qual] for q in (0, 1)}
    if equal:
        n_c = np.minimum(P[0].notna().sum().to_numpy(), P[1].notna().sum().to_numpy())
        P[0] = keep_last(P[0], n_c)
        P[1] = keep_first(P[1], n_c)
    S = {}
    for q in (0, 1):
        for k in LNVAR_K:
            S[(q, k)] = P[q].rolling(k, min_periods=k).sum().to_numpy(dtype=float)
    grp = base["grp"].reindex(qual).to_numpy()
    n = {q: len(base["days"][q]) for q in (0, 1)}
    return {"S": S, "grp": grp, "n": n, "qual": qual, "P": P}


def counts(grp):
    return {f"n_{g}": int(np.sum(grp == g)) for g in GROUPS}


def log_vr_effects(S, grp):
    """Log VR effects for KS: triple difference of log variances at k minus at k = 1, unit weights."""
    ones = np.ones(len(grp))
    tri = {k: Y18.triple_w(Y18.nanlnvar(S[(1, k)]) - Y18.nanlnvar(S[(0, k)]), grp, ones) for k in LNVAR_K}
    return np.array([tri[k] - tri[1] for k in KS])


def eff_draw(S, idx, grp, w):
    """One bootstrap draw, as vr_block in 18_years_all.py: effect at each k in KS for the given weights and blocks."""
    tri = {}
    for k in LNVAR_K:
        delta = Y18.nanlnvar(S[(1, k)][idx[1]]) - Y18.nanlnvar(S[(0, k)][idx[0]])
        tri[k] = Y18.triple_w(delta, grp, w)
    return np.array([tri[k] - tri[1] for k in KS])


# ------------------------------------------------------------------ cumulative-sum k-sums (bias step)
def ksum(Z, k):
    """k-day sums of consecutive rows through cumulative sums; a window containing a NaN is NaN. Row i holds the window
    ending at row i (the first k-1 rows are NaN), as pandas rolling(k, min_periods=k).sum()."""
    T, m = Z.shape
    v = np.isfinite(Z)
    C = np.zeros((T + 1, m))
    C[1:] = np.cumsum(np.where(v, Z, 0.0), axis=0)
    Cn = np.zeros((T + 1, m), dtype=np.int64)
    Cn[1:] = np.cumsum(v, axis=0)
    W = C[k:] - C[:-k]
    cnt = Cn[k:] - Cn[:-k]
    out = np.full((T, m), np.nan)
    out[k - 1:] = np.where(cnt == k, W, np.nan)
    return out


def effects_from_R(R0, R1, grp):
    """Log VR effects for KS from return matrices (NaN = missing), by cumulative sums."""
    tri = {}
    for k in LNVAR_K:
        tri[k] = Y18.triple_w(Y18.nanlnvar(ksum(R1, k)) - Y18.nanlnvar(ksum(R0, k)), grp, np.ones(len(grp)))
    return np.array([tri[k] - tri[1] for k in KS])


def check_ksum(P, S):
    """The cumulative-sum k-sums must equal the pandas rolling sums of stage 18 on real data (NaN pattern and values)."""
    worst = 0.0
    for q in (0, 1):
        R = P[q].to_numpy(float)
        for k in LNVAR_K:
            mine = ksum(R, k)
            ref = S[(q, k)]
            check(np.array_equal(np.isfinite(mine), np.isfinite(ref)), f"k-sum NaN pattern period {q} k={k}")
            fin = np.isfinite(ref)
            worst = max(worst, float(np.max(np.abs(mine[fin] - ref[fin]))) if fin.any() else 0.0)
    check(worst < TOL, f"k-sums equal lnvar_mats windows on real data (max abs diff {worst:.2e})")


# ------------------------------------------------------------------ D1: paired comparison
def step_paired():
    t0 = time.time()
    setup_calendar()
    rev3 = pd.read_csv(RESULTS / "rev3_logvr.csv")
    draws, points = {}, {}
    for y in YEARS_ALL:
        b = load_built(y)
        p = b["p"]
        base = {"full": prep(p, y)}
        for v in RESTRICTED:
            base[v] = prep(Y18.mask(p, b, v), y)
        F = sample_mats(base["full"])
        mats = {"full": F}
        for v in RESTRICTED:
            mats[v] = sample_mats(base[v])
        # the full-sample matrices are the stage 18 matrices
        S_ref, grp_ref, n_ref = Y18.lnvar_mats(p, y)
        worst = max(float(np.nanmax(np.abs(F["S"][key] - S_ref[key]))) for key in S_ref
                    if np.isfinite(S_ref[key]).any())
        check(np.array_equal(F["grp"], grp_ref) and F["n"] == n_ref and
              all(np.array_equal(np.isfinite(F["S"][key]), np.isfinite(S_ref[key])) for key in S_ref),
              f"{y}: full-sample matrices equal lnvar_mats (NaN pattern, groups, lengths); max abs diff {worst:.2e}")
        del p, b, S_ref
        qpos = {c: i for i, c in enumerate(F["qual"])}
        posv = {}
        for v in RESTRICTED:
            qv = mats[v]["qual"]
            check(all(c in qpos for c in qv), f"{y} {v}: stock list is a subset of the full list ({len(qv)} stocks)")
            posv[v] = np.array([qpos[c] for c in qv], dtype=np.int64)
            check(np.array_equal(mats[v]["grp"], F["grp"][posv[v]]), f"{y} {v}: groups match the full list")
        n = F["n"]
        rng = np.random.default_rng([SEED, y])
        D = {v: np.empty((B_PAIRED, len(KS))) for v in VARS3}
        for i in range(B_PAIRED):
            w = rng.exponential(1.0, len(F["grp"]))
            idx = {q: Y18.circ_blocks(n[q], BLOCK, rng) for q in (0, 1)}
            D["full"][i] = eff_draw(F["S"], idx, F["grp"], w)
            for v in RESTRICTED:
                D[v][i] = eff_draw(mats[v]["S"], idx, mats[v]["grp"], w[posv[v]])
        draws[y] = D
        points[y] = {v: log_vr_effects(mats[v]["S"], mats[v]["grp"]) for v in VARS3}
        se_full = D["full"].std(axis=0, ddof=1)
        r3 = rev3[(rev3["variant"] == "full") & (rev3["year"] == y)].set_index("k").loc[KS]
        check(np.max(np.abs(se_full - r3["boot_se"].to_numpy(float))) < TOL,
              f"{y}: full-sample bootstrap SEs equal rev3_logvr.csv")
        for v in VARS3:
            r3v = rev3[(rev3["variant"] == v) & (rev3["year"] == y)].set_index("k").loc[KS]
            d = np.max(np.abs(points[y][v] - r3v["logVR_effect"].to_numpy(float)))
            check(d < TOL, f"{y} {v}: point estimates equal rev3_logvr.csv (max diff {d:.2e})")
        print(f"{y} done at {time.time() - t0:.0f} s", flush=True)

    rows = []
    for v in RESTRICTED:
        Dd = {y: draws[y][v] - draws[y]["full"] for y in YEARS_ALL}
        for y in YEARS_ALL:
            for ki, k in enumerate(KS):
                full = points[y]["full"][ki]
                rest = points[y][v][ki]
                rows.append(pack_row(v, y, k, full, rest, Dd[y][:, ki], t_p=np.nan))
        for ki, k in enumerate(KS):
            fulls = np.array([points[y]["full"][ki] for y in PLACEBO])
            rests = np.array([points[y][v][ki] for y in PLACEBO])
            Dm = np.mean([Dd[y][:, ki] for y in PLACEBO], axis=0)
            t_p = stats.ttest_1samp(rests - fulls, 0.0).pvalue
            rows.append(pack_row(v, "placebo_mean", k, fulls.mean(), rests.mean(), Dm, t_p=t_p))
    df = pd.DataFrame(rows)
    save(df, "rev4_logvr_diff.csv")
    print(f"paired step done in {time.time() - t0:.0f} s", flush=True)


def pack_row(variant, year, k, full, restricted, dr, t_p):
    """dr: B draws of restricted minus full. A draw is undefined when a group has no finite log variance in the
    resampled series (possible when the sample has a gap); undefined draws are dropped and counted in n_undefined."""
    ok = np.isfinite(dr)
    dr = dr[ok]
    se = float(np.std(dr, ddof=1))
    diff = restricted - full
    lo_pct, hi_pct = np.percentile(dr, [2.5, 97.5])
    return {"variant": variant, "year": year, "k": k, "full": full, "restricted": restricted, "diff": diff,
            "boot_se": se, "lo": diff - 1.96 * se, "hi": diff + 1.96 * se, "pct_lo": lo_pct, "pct_hi": hi_pct,
            "share_boot_le0": float(np.mean(dr <= 0)), "t_p": t_p, "B": B_PAIRED,
            "n_undefined": int((~ok).sum())}


# ------------------------------------------------------------------ D2: length of the return history
def newly_warned(base, full, warned, y):
    """Newly warned stocks of a year (MT or GT in the full qualifying list, not in the continuously warned set)."""
    qual = full["qual"]
    grp = dict(zip(qual, full["grp"]))
    treated_grp = {"MT", "GT"}
    check(all(grp[c] in treated_grp for c in qual if c in warned), f"{y}: continuously warned stocks are MT or GT")
    pre = base["pres"][0][qual]
    v = pre.notna().to_numpy()
    nobs = pd.Series(v.sum(axis=0), index=qual)
    dates0 = np.asarray(base["days"][0])
    entry = pd.Series(dates0[np.argmax(v, axis=0)], index=qual)
    treated = [c for c in qual if grp[c] in treated_grp]
    stable = [c for c in treated if c in warned]
    new = [c for c in treated if c not in warned]
    rows = []
    for g in ["MT", "GT", "MT+GT"]:
        sel = (lambda c: True) if g == "MT+GT" else (lambda c, g=g: grp[c] == g)
        gn = [c for c in new if sel(c)]
        gs = [c for c in stable if sel(c)]
        ga = gn + gs
        q = nobs[gn].to_numpy(float) if gn else np.array([np.nan])
        rows.append({"year": y, "group": g, "n_new": len(gn), "n_all": len(ga),
                     "median_pre_obs": float(np.nanmedian(q)), "p10_pre_obs": float(np.nanquantile(q, 0.1)),
                     "p90_pre_obs": float(np.nanquantile(q, 0.9)),
                     "median_pre_obs_stable": float(np.median(nobs[gs])) if gs else np.nan})
        print(f"newly warned {y} {g}: new {len(gn)} of {len(ga)} treated in qualifying list; pre-event obs "
              f"median {rows[-1]['median_pre_obs']:.0f}, p10 {rows[-1]['p10_pre_obs']:.0f}, "
              f"p90 {rows[-1]['p90_pre_obs']:.0f}", flush=True)
    pool = entry[new].to_numpy(dtype=object)
    return rows, pool, stable, entry


def summary_rows(ann):
    out = []
    for (ver, var, k), g in ann.groupby(["version", "variant", "k"], sort=False):
        g = g.copy()
        val = g["corrected"] if ver.startswith("bias") else g["effect"]
        g["val"] = val.to_numpy(float)
        g = g.set_index("year")
        b26 = float(g.loc[REFORM, "val"])
        pl = g.loc[PLACEBO, "val"].to_numpy(float)
        J = len(pl)
        m, s = pl.mean(), pl.std(ddof=1)
        mean_p = 2 * stats.t.sf(abs(m / (s / np.sqrt(J))), J - 1)
        same = int((np.sign(pl) == np.sign(b26)).sum())
        between_p = 2 * stats.t.sf(abs((b26 - m) / (s * np.sqrt(1 + 1 / J))), J - 1)
        out.append({"version": ver, "variant": var, "k": k, "b2026": b26, "placebo_mean": m,
                    "mean_p": mean_p, "n_same_sign": same, "between_p": between_p})
    return pd.DataFrame(out)


def ann_block(version, variant, y, grp, eff, **extra):
    rec = []
    c = counts(grp)
    for ki, k in enumerate(KS):
        r = {"version": version, "variant": variant, "year": y, "k": k, "effect": float(eff[ki]), **c,
             "sim_mean": np.nan, "sim_mc_se": np.nan, "corrected": np.nan, "assign_sd": np.nan}
        for key, arr in extra.items():
            r[key] = float(arr[ki])
        rec.append(r)
    return rec


def simulate_bias(P, grp, rng, B):
    """Resample each stock's demeaned returns (both periods pooled) iid with replacement at its observed non-missing
    positions. Returns B x len(KS) effects."""
    R0, R1 = P[0].to_numpy(float), P[1].to_numpy(float)
    RR = np.vstack([R0, R1])
    V = np.isfinite(RR)
    nc = V.sum(axis=0)
    mu = np.where(V, RR, 0.0).sum(axis=0) / nc
    D = np.where(V, RR - mu, np.nan)
    order = np.argsort(~V, axis=0, kind="stable")
    E = np.take_along_axis(D, order, axis=0)       # valid demeaned values first in each column
    T0 = R0.shape[0]
    sims = np.empty((B, len(KS)))
    for i in range(B):
        r = np.floor(rng.random(RR.shape) * nc[None, :]).astype(np.int64)
        Z = np.where(V, np.take_along_axis(E, r, axis=0), np.nan)
        Z0, Z1 = Z[:T0], Z[T0:]
        tri = {}
        for k in LNVAR_K:
            tri[k] = Y18.triple_w(Y18.nanlnvar(ksum(Z1, k)) - Y18.nanlnvar(ksum(Z0, k)), grp,
                                  np.ones(len(grp)))
        sims[i] = [tri[k] - tri[1] for k in KS]
    return sims


def step_length(parts):
    t0 = time.time()
    setup_calendar()
    versions_run = [v for p_ in parts for v in LEN_VERSIONS[p_]]
    ann_new, nw_rows = [], []
    for y in YEARS_ALL:
        b = load_built(y)
        p = b["p"]
        warned = set(b["warned"])
        base_full = prep(p, y)
        base_wj = prep(Y18.mask(p, b, "warned_since_jan"), y)
        full = sample_mats(base_full)
        del p, b
        nw, pool, stable, entry = newly_warned(base_full, full, warned, y)
        nw_rows += nw
        check(len(pool) > 0, f"{y}: there are newly warned stocks to draw entry dates from ({len(pool)})")
        base_by_var = {"full": base_full, "warned_since_jan": base_wj}

        if "minobs" in parts:
            for mo in MINOBS:
                for v in ["full", "warned_since_jan"]:
                    m = sample_mats(base_by_var[v], min_obs=mo)
                    ann_new += ann_block(f"minobs_{mo}", v, y, m["grp"], log_vr_effects(m["S"], m["grp"]))
            print(f"{y} minimum observations done at {time.time() - t0:.0f} s", flush=True)

        if "equal" in parts:
            for v in ["full", "warned_since_jan"]:
                m = sample_mats(base_by_var[v], equal=True)
                ann_new += ann_block("equal_windows", v, y, m["grp"], log_vr_effects(m["S"], m["grp"]))
                nmin = int(min(m["P"][0].notna().sum().min(), m["P"][1].notna().sum().min()))
                check(nmin >= Y18.A.MIN_OBS, f"{y} equal windows {v}: every stock has n >= {Y18.A.MIN_OBS} "
                                             f"(smallest {nmin})")
            print(f"{y} equal windows done at {time.time() - t0:.0f} s", flush=True)

        if "short" in parts:
            codes_s = [c for c in base_wj["cols"] if c in warned]
            nominal = sample_mats(base_wj)
            nominal_set = set(nominal["qual"])
            rng = np.random.default_rng([SEED, y, 1])
            effs, cnts, drops, kept_stable, shortened = [], [], [], [], []
            first_valid = pd.Series(np.asarray(base_wj["days"][0])[np.argmax(
                base_wj["pres"][0][codes_s].notna().to_numpy(), axis=0)], index=codes_s)
            for a in range(N_ASSIGN):
                j = rng.integers(0, len(pool), size=len(codes_s))
                entry_map = {c: pool[jj] for c, jj in zip(codes_s, j)}
                m = sample_mats(base_wj, entry=entry_map)
                effs.append(log_vr_effects(m["S"], m["grp"]))
                cnts.append(counts(m["grp"]))
                qa = set(m["qual"])
                drops.append(sum(1 for c in codes_s if c in nominal_set and c not in qa))
                kept_stable.append(sum(1 for c in codes_s if c in qa))
                shortened.append(sum(1 for c in codes_s if entry_map[c] > first_valid[c]))
            effs = np.array(effs)
            print(f"{y} short history: stable warned stocks {len(codes_s)}; nominal qualifying "
                  f"{sum(1 for c in codes_s if c in nominal_set)}; stocks dropped by the 40-observation rule per "
                  f"assignment: mean {np.mean(drops):.2f}, min {min(drops)}, max {max(drops)}; histories actually "
                  f"shortened: mean {np.mean(shortened):.1f} of {len(codes_s)}", flush=True)
            mean_cnt = {g: float(np.mean([c_[f"n_{g}"] for c_ in cnts])) for g in GROUPS}
            sd = effs.std(axis=0, ddof=1)
            for ki, k in enumerate(KS):
                ann_new.append({"version": "short_history", "variant": "warned_since_jan", "year": y, "k": k,
                                "effect": float(effs[:, ki].mean()), **{f"n_{g}": mean_cnt[g] for g in GROUPS},
                                "sim_mean": np.nan, "sim_mc_se": np.nan, "corrected": np.nan,
                                "assign_sd": float(sd[ki])})
            print(f"{y} short history done at {time.time() - t0:.0f} s", flush=True)

        if "bias" in parts:
            for v, tag in [("full", 2), ("warned_since_jan", 3)]:
                m = sample_mats(base_by_var[v])
                P = m["P"]
                check_ksum(P, m["S"])
                eff = log_vr_effects(m["S"], m["grp"])
                check(np.max(np.abs(effects_from_R(P[0].to_numpy(float), P[1].to_numpy(float), m["grp"]) - eff))
                      < TOL, f"{y} {v}: effects from cumulative sums equal the stage 18 point estimates")
                sims = simulate_bias(P, m["grp"], np.random.default_rng([SEED, y, tag]), B_BIAS)
                sm = sims.mean(axis=0)
                se = sims.std(axis=0, ddof=1) / np.sqrt(B_BIAS)
                recs = ann_block("bias_corrected", v, y, m["grp"], eff)
                for ki, r in enumerate(recs):
                    r["sim_mean"], r["sim_mc_se"] = float(sm[ki]), float(se[ki])
                    r["corrected"] = float(eff[ki] - sm[ki])
                ann_new += recs
                print(f"{y} {v} bias: sim mean {np.round(sm, 4).tolist()}", flush=True)
            print(f"{y} bias done at {time.time() - t0:.0f} s", flush=True)
        del base_full, base_wj, full
    new_df = pd.DataFrame(ann_new, columns=LEN_COLS)
    path = RESULTS / "rev4_logvr_length.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["version"].isin(versions_run)]
        new_df = pd.concat([old, new_df], ignore_index=True)
    new_df["_o"] = new_df["version"].map({v: i for i, v in enumerate(VERSION_ORDER)})
    new_df = new_df.sort_values(["_o", "variant", "year", "k"], kind="stable").drop(columns="_o")
    new_df = new_df[LEN_COLS]
    save(new_df, "rev4_logvr_length.csv")
    summ = summary_rows(new_df)
    save(summ, "rev4_logvr_length_summary.csv")
    save(pd.DataFrame(nw_rows), "rev4_newly_warned.csv")
    print(f"length step ({', '.join(parts)}) done in {time.time() - t0:.0f} s", flush=True)
    return new_df


def check_length_against_rev3():
    """Summary of the minimum-observation version 40 must equal rev3_between_logvr.csv (same estimates, same formulas)."""
    summ = pd.read_csv(RESULTS / "rev4_logvr_length_summary.csv")
    base = summ[summ["version"] == "minobs_40"]
    r3 = pd.read_csv(RESULTS / "rev3_between_logvr.csv")
    for _, r in r3.iterrows():
        mine = base[(base["variant"] == r["variant"]) & (base["k"] == r["k"])]
        if len(mine) != 1 or r["variant"] not in set(VARS3):
            continue
        mine = mine.iloc[0]
        d = max(abs(mine["b2026"] - r["b2026"]), abs(mine["placebo_mean"] - r["placebo_mean"]),
                abs(mine["mean_p"] - r["mean_p"]), abs(mine["between_p"] - r["between_p"]))
        check(d < TOL and int(mine["n_same_sign"]) == int(r["n_same_sign"]),
              f"minobs_40 summary equals rev3_between_logvr ({r['variant']}, k={int(r['k'])}, diff {d:.1e})")


# ------------------------------------------------------------------ D3: holm over 15 prediction p-values
def step_holm():
    r = pd.read_csv(RESULTS / "rev3_holm_between.csv")
    c = r[r["family"].str.startswith("cross-year")].copy().reset_index(drop=True)
    check(len(c) == 15, f"15 cross-year prediction p-values in rev3_holm_between.csv (found {len(c)})")
    c["p_holm_within"] = np.nan
    for v in VARS3:
        idx = c["variant"] == v
        c.loc[idx, "p_holm_within"] = Y18.holm(c.loc[idx, "p_between"].to_numpy(float))
    c["p_holm_15"] = Y18.holm(c["p_between"].to_numpy(float))
    d = np.max(np.abs(c["p_holm_within"].to_numpy(float) - c["p_between_holm"].to_numpy(float)))
    check(d < TOL, f"within-variant Holm equals the rev3 Holm column (max diff {d:.1e})")
    out = pd.DataFrame({"variant": c["variant"], "outcome": c["outcome"], "p_raw": c["p_between"],
                        "p_holm_within": c["p_holm_within"], "p_holm_15": c["p_holm_15"]})
    save(out, "rev4_holm15.csv")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step", required=True, choices=["paired", "length", "holm"])
    ap.add_argument("--part", default="all", choices=["all", "minobs", "equal", "short", "bias"],
                    help="with --step length: which part to run (default all); outputs for the other parts are kept")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.step == "paired":
        step_paired()
    elif args.step == "length":
        parts = list(LEN_VERSIONS) if args.part == "all" else [args.part]
        step_length(parts)
        if "minobs" in parts:
            check_length_against_rev3()
    elif args.step == "holm":
        step_holm()
    print(f"step {args.step} finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
