"""Stage 22 (revision plan 3, C1 counts, C2, C3, C5, C6, C7, C8 log VR): sensitivity and composition checks for the
year-by-year analysis of stage 18. All estimation functions are loaded from 18_years_all.py by file path and reused.

Run from the repository root, one step per call (each step can be rerun on its own):
    python3 code/22_years_sensitivity.py --step between
    python3 code/22_years_sensitivity.py --step honest      (needs R_LIBS with HonestDiD 0.2.6 and R3_WORK, a work folder)
    python3 code/22_years_sensitivity.py --step logvr
    python3 code/22_years_sensitivity.py --step age
    python3 code/22_years_sensitivity.py --step exchange

Steps and outputs (results/)
  between    rev3_loo.csv               leave-one-placebo-year-out tests (no refit; reads rev2_years.csv)
             rev3_random_effects.csv    random-effects mean and prediction test (REML and Paule-Mandel tau^2)
             rev3_holm_between.csv      Holm adjustment of the between-year and pooled contrasts
  honest     rev3_honest.csv            HonestDiD relative magnitudes, adaptive grid, stock and two-way covariances
  logvr      rev3_logvr.csv             log VR(k) effects with B = 1999 block bootstrap, every year and variant
             rev3_between_logvr.csv     between-year and leave-one-out tests for the log VR effects
  age        rev3_age_means.csv         means by warning-age bin, before and after the event (MT and GT)
             rev3_age_ddd.csv           DDD with age-bin controls for warned stocks, every year
  exchange   rev3_exchange_counts.csv   warned stocks by group, exchange and market, every year
             rev3_shenzhen.csv          Shenzhen-only estimates, pooled contrast, between-year and leave-one-out
             rev3_event_n.csv           N by group and period for the overnight regression, every year

Samples and definitions as in 18_years_all.py unless stated. Placebo years 2021-2025; reform 2026.
Threads: at most two (set before numpy and pyfixest are imported). Working files for HonestDiD go to the folder in
the environment variable R3_WORK; the R library path is read from R_LIBS and is never written here.
"""
import argparse
import bisect
import importlib.util
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "2"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyfixest as pf  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import brentq, minimize_scalar  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Y18 = _load("years18", "18_years_all.py")
A = Y18.A

REFORM = 2026
PLACEBO = [2021, 2022, 2023, 2024, 2025]
YEARS = [REFORM] + PLACEBO
VARS3 = ["full", "without_spring", "warned_since_jan"]
OUT_BETWEEN = ["limit_close", "y_on_all_w", "C1", "C1_up", "C1_dn", "C2", "range_w", "abs_ret_w", "A_C1", "A_C2"]
FAMILY_CROSS = ["y_on_all_w", "C1", "C2", "limit_close", "range_w"]
FAMILY_DIR = ["A_C1", "A_C2"]
CONTRAST = "2026 minus mean(placebo)"
HON_OUT = ["y_on_all_w", "C1", "C2", "C1_up", "limit_close"]
SZ_OUT = ["limit_close", "y_on_all_w", "C1", "C1_up", "C1_dn", "C2", "range_w", "abs_ret_w"]
KS_LOGVR = [2, 3, 5, 10, 20]
B_LOGVR = 1999
SPRING_START = "04-10"
MONTHS = Y18.MONTHS
N_PRE, N_POST = 5, 6
CENSORED, AMBIG = 9999, -1
TOL_CHECK = 1e-6


def save(df, name):
    path = RESULTS / name
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({len(df)} rows)", flush=True)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("check ok:", msg, flush=True)


def load_rev2_years():
    v = pd.read_csv(RESULTS / "rev2_years.csv", low_memory=False)
    return v


def singles_of(v, variant, sample, outcome):
    s = v[(v["table"] == "single-year") & (v["variant"] == variant) & (v["sample"] == sample)
          & (v["outcome"] == outcome)].copy()
    s["year"] = s["year"].astype(int)
    s = s.set_index("year")
    missing = [y for y in YEARS if y not in s.index]
    if missing:
        raise SystemExit(f"rev2_years lacks single-year rows for {variant} {sample} {outcome}: {missing}")
    return s


# ------------------------------------------------------------------ leave-one-out and random effects (C2)
def loo_rows(variant, sample, outcome, g):
    """g: DataFrame indexed by year with coef and se. Each omitted placebo year gives J = 4, df = 3."""
    b26 = float(g.loc[REFORM, "coef"])
    rows = []
    for omit in ["none"] + PLACEBO:
        keep = [y for y in PLACEBO if omit == "none" or y != omit]
        bp = g.loc[keep, "coef"].to_numpy(float)
        J = len(bp)
        m, s = bp.mean(), bp.std(ddof=1)
        df = J - 1
        t = (b26 - m) / (s * np.sqrt(1 + 1 / J))
        rows.append({"variant": variant, "sample": sample, "outcome": outcome, "omitted": str(omit), "J": J,
                     "placebo_mean": m, "placebo_sd": s, "t": t, "df": df, "p": 2 * stats.t.sf(abs(t), df)})
    return rows


def reml_nll(tau2, b, v):
    """Negative restricted log-likelihood (mean-only model, constants dropped) of b_y ~ N(mu, tau2 + v_y)."""
    var = tau2 + v
    w = 1.0 / var
    mu = np.sum(w * b) / np.sum(w)
    return 0.5 * (np.sum(np.log(var)) + np.log(np.sum(w)) + np.sum(w * (b - mu) ** 2))


def reml_tau2(b, v):
    U = 100.0 * (np.var(b, ddof=1) + np.max(v)) + 1e-6
    res = minimize_scalar(lambda t: reml_nll(t, b, v), bounds=(0.0, U), method="bounded",
                          options={"xatol": 1e-12, "maxiter": 2000})
    grid = np.concatenate([[0.0], np.geomspace(1e-10 * U, U, 20001)])
    vals = np.array([reml_nll(t, b, v) for t in grid])
    gi = int(np.argmin(vals))
    best = float(res.x) if res.fun <= vals[gi] else float(grid[gi])
    check(abs(reml_nll(best, b, v) - min(res.fun, vals[gi])) < 1e-8, "REML optimiser agrees with grid search")
    return best


def pm_tau2(b, v):
    J = len(b)

    def Q(t2):
        w = 1.0 / (t2 + v)
        mu = np.sum(w * b) / np.sum(w)
        return np.sum(w * (b - mu) ** 2) - (J - 1)

    if Q(0.0) <= 0:
        return 0.0
    U = 1.0
    while Q(U) > 0:
        U *= 2.0
        if U > 1e12:
            raise RuntimeError("Paule-Mandel root not bracketed")
    return float(brentq(Q, 0.0, U, xtol=1e-14))


def re_summary(b, se, b26, se26, tau2):
    v = se ** 2
    w = 1.0 / (tau2 + v)
    mu = float(np.sum(w * b) / np.sum(w))
    se_mu = float(np.sqrt(1.0 / np.sum(w)))
    pred_se = float(np.sqrt(tau2 + se_mu ** 2 + se26 ** 2))
    t = (b26 - mu) / pred_se
    J = len(b)
    return {"mu": mu, "se_mu": se_mu, "pred_se": pred_se, "t": t,
            "p_df4": float(2 * stats.t.sf(abs(t), J - 1)), "p_df3": float(2 * stats.t.sf(abs(t), J - 2))}


# ------------------------------------------------------------------ step: between
def step_between():
    v = load_rev2_years()
    pooled = v[(v["table"] == "pooled contrast") & (v["sample"] == "all") & (v["contrast"] == CONTRAST)]
    b2 = pd.read_csv(RESULTS / "rev2_between.csv")
    loo_all, re_all, between_p = [], [], {}
    for variant in VARS3:
        for o in OUT_BETWEEN:
            s = singles_of(v, variant, "all", o)
            g = s[["coef", "se"]].reset_index()
            loo = loo_rows(variant, "all", o, g.set_index("year"))
            loo_all += loo
            none = loo[0]
            between_p[(variant, o)] = none
            # validation against the rev2 between-year table
            r2 = b2[(b2["variant"] == variant) & (b2["sample"] == "all") & (b2["outcome"] == o)]
            if len(r2) == 1:
                check(abs(float(r2["p"].iloc[0]) - none["p"]) < 1e-9 and
                      abs(float(r2["placebo_mean"].iloc[0]) - none["placebo_mean"]) < 1e-9,
                      f"between p and placebo mean reproduce rev2_between ({variant}, {o})")
            else:
                print(f"note: rev2_between has {len(r2)} rows for {variant} {o}; not compared", flush=True)
            # random effects
            b = g.loc[g["year"].isin(PLACEBO), "coef"].to_numpy(float)
            se = g.loc[g["year"].isin(PLACEBO), "se"].to_numpy(float)
            b26 = float(g.loc[g["year"] == REFORM, "coef"].iloc[0])
            se26 = float(g.loc[g["year"] == REFORM, "se"].iloc[0])
            v_ = se ** 2
            t_reml = reml_tau2(b, v_)
            t_pm = pm_tau2(b, v_)
            rr = {"variant": variant, "sample": "all", "outcome": o, "J": len(b), "b2026": b26, "se2026": se26,
                  "tau2_reml": t_reml, "tau2_pm": t_pm}
            for tag, tau2 in (("reml", t_reml), ("pm", t_pm)):
                for key, val in re_summary(b, se, b26, se26, tau2).items():
                    rr[f"{key}_{tag}"] = val
            re_all.append(rr)
    loo_df = pd.DataFrame(loo_all)
    save(loo_df, "rev3_loo.csv")
    save(pd.DataFrame(re_all), "rev3_random_effects.csv")

    # Holm adjustment in the families of the plan (between-year p, and the clustered pooled p)
    hol = []
    fams = [("cross-year (y_on_all_w, C1, C2, limit_close, range_w)", FAMILY_CROSS, VARS3),
            ("directional (A_C1, A_C2)", FAMILY_DIR, ["full"])]
    for label, outs, variants in fams:
        for variant in variants:
            p_b = np.array([between_p[(variant, o)]["p"] for o in outs])
            diffs = [between_p[(variant, o)]["placebo_mean"] for o in outs]
            b26s = []
            for o in outs:
                s = singles_of(v, variant, "all", o)
                b26s.append(float(s.loc[REFORM, "coef"]))
            pp = []
            for o in outs:
                row = pooled[(pooled["variant"] == variant) & (pooled["outcome"] == o)]
                if len(row) != 1:
                    raise SystemExit(f"pooled contrast rows for {variant} {o}: {len(row)}")
                pp.append(float(row["p"].iloc[0]))
            pp = np.array(pp)
            h_b = Y18.holm(p_b)
            h_p = Y18.holm(pp)
            for i, o in enumerate(outs):
                hol.append({"family": label, "variant": variant, "outcome": o,
                            "diff": b26s[i] - diffs[i], "p_between": p_b[i], "p_between_holm": h_b[i],
                            "pooled_coef": float(pooled[(pooled["variant"] == variant)
                                                        & (pooled["outcome"] == o)]["coef"].iloc[0]),
                            "p_pooled_contrast": pp[i], "p_pooled_holm": h_p[i],
                            "family_size": len(outs)})
    save(pd.DataFrame(hol), "rev3_holm_between.csv")
    print("between step done", flush=True)


# ------------------------------------------------------------------ bundles (used by several steps)
def load_bundles(years=YEARS):
    raws = {y: Y18.load_raw(y) for y in years}
    Y18.patch_calendar(raws)
    out = {}
    for y in years:
        out[y] = Y18.build(y, raws.pop(y))
    return out


# ------------------------------------------------------------------ step: honest (C5)
def mon_single_cov(df, o):
    """Month coefficients of one year (as 18.monthly_single) with one-way (code) and two-way (code, date) CRV1."""
    d = df.copy()
    cols = []
    for m in MONTHS:
        c = f"mo_{m}"
        d[c] = (d["treated"] * d["main"] * (d["mo"] == m)).astype(int)
        cols.append(c)
    need = list(dict.fromkeys([o, "code", "date_s", "mkt_fe", "tr_fe"] + cols))
    sub = d[need].dropna()
    dd = d.loc[sub.index]
    f2 = pf.feols(f"{o} ~ {' + '.join(cols)} | code + mkt_fe + tr_fe", data=dd, vcov={"CRV1": "code+date_s"})
    f1 = pf.feols(f"{o} ~ {' + '.join(cols)} | code + mkt_fe + tr_fe", data=dd, vcov={"CRV1": "code"})
    out = {}
    for tag, f in (("one", f1), ("two", f2)):
        names = list(f._coefnames)
        ix = [names.index(c) for c in cols]
        out[tag] = np.asarray(f._vcov)[np.ix_(ix, ix)]
    b = np.array([f2.coef()[c] for c in cols])
    return b, out["one"], out["two"]


def mon_pooled_cov(FR, o, years):
    """Stacked model of 18.monthly_pooled (unit, market-date and treated-date fixed effects, month-by-year cells for
    treated main-board stock-days). Built from integer codes and int8 dummies to keep the peak memory low; the
    regression and the clustering are those of 18.monthly_pooled, with CRV1 by code (one-way) and by code and date
    (two-way)."""
    lens = [len(FR[y]) for y in years]
    cat = {}
    for c in ["code", "date_s", "unit", "mkt_fe", "tr_fe"]:
        allv = pd.concat([FR[y][c] for y in years], ignore_index=True)
        cat[c] = pd.factorize(allv)[0].astype(np.int64)
        del allv
    d = pd.DataFrame({"y": np.concatenate([FR[y][o].to_numpy(float) for y in years]),
                      "code": cat["code"], "date": cat["date_s"], "unit": cat["unit"],
                      "mkt": cat["mkt_fe"], "tr": cat["tr_fe"]})
    tm = np.concatenate([(FR[y]["treated"].to_numpy() * FR[y]["main"].to_numpy()) for y in years])
    mo = np.concatenate([FR[y]["mo"].to_numpy() for y in years])
    yr = np.concatenate([np.full(n, y) for n, y in zip(lens, years)])
    cols = []
    for y in years:
        for m in MONTHS:
            c = f"mo_{y}_{m}"
            d[c] = ((tm == 1) & (yr == y) & (mo == m)).astype(np.int8)
            cols.append(c)
    del tm, mo, yr
    ok = np.isfinite(d["y"].to_numpy())
    if not ok.all():
        raise ValueError(f"{o}: missing outcome in the pooled frame")
    f2 = pf.feols(f"y ~ {' + '.join(cols)} | unit + mkt + tr", data=d, vcov={"CRV1": "code+date"})
    names = list(f2._coefnames)
    ix = [names.index(c) for c in cols]
    V2 = np.asarray(f2._vcov)[np.ix_(ix, ix)]
    b = np.array([f2.coef()[c] for c in cols])
    N = int(f2._N)
    del f2
    f1 = pf.feols(f"y ~ {' + '.join(cols)} | unit + mkt + tr", data=d, vcov={"CRV1": "code"})
    names1 = list(f1._coefnames)
    ix1 = [names1.index(c) for c in cols]
    V1 = np.asarray(f1._vcov)[np.ix_(ix1, ix1)]
    del f1, d
    T = np.zeros((len(MONTHS), len(cols)))
    placebo = [y for y in years if y != REFORM]
    for i, m in enumerate(MONTHS):
        T[i, cols.index(f"mo_{REFORM}_{m}")] = 1.0
        for y in placebo:
            T[i, cols.index(f"mo_{y}_{m}")] = -1.0 / len(placebo)
    print(f"  pooled {o}: N {N}, cells {len(cols)}", flush=True)
    return T @ b, T @ V1 @ T.T, T @ V2 @ T.T


def psd_clip(S):
    S = (S + S.T) / 2
    ev, U = np.linalg.eigh(S)
    mx = np.max(np.abs(ev))
    min_eig = float(ev.min())
    adjusted = bool(min_eig < -1e-10 * mx)
    if adjusted:
        ev = np.clip(ev, 0.0, None)
        S = (U * ev) @ U.T
        S = (S + S.T) / 2
    return S, min_eig, adjusted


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
NPTS <- 1000L
NPTS_FINE <- 2000L
MAX_DOUB <- 8L
l_vec <- matrix(rep(1 / N_POST, N_POST), ncol = 1)
inp <- read.csv(args[1], stringsAsFactors = FALSE)
ci_pts <- function(b, S, m, glb, gub, npts) {
  r <- tryCatch(createSensitivityResults_relativeMagnitudes(betahat = b, sigma = S, numPrePeriods = N_PRE,
                  numPostPeriods = N_POST, Mbarvec = m, l_vec = l_vec, gridPoints = npts,
                  grid.lb = glb, grid.ub = gub), error = function(e) NULL)
  if (is.null(r)) return(c(NA_real_, NA_real_))
  lb <- r$lb[1]
  ub <- r$ub[1]
  if (!is.finite(lb) || !is.finite(ub)) return(c(NA_real_, NA_real_))
  c(lb, ub)
}
edge_of <- function(ci, glb, gub, step) {
  is.na(ci[1]) || is.na(ci[2]) || (ci[1] - glb < 2 * step) || (gub - ci[2] < 2 * step)
}
adapt <- function(b, S, m, est, sdt, fine) {
  H <- max(20 * sdt, 1.5 * abs(est))
  nd <- 0L
  repeat {
    glb <- est - H
    gub <- est + H
    step <- (gub - glb) / (NPTS - 1)
    ci <- ci_pts(b, S, m, glb, gub, NPTS)
    edge <- edge_of(ci, glb, gub, step)
    if (!edge || nd >= MAX_DOUB) break
    H <- 2 * H
    nd <- nd + 1L
  }
  lb2 <- NA_real_
  ub2 <- NA_real_
  edge2 <- FALSE
  if (fine) {
    step2 <- (gub - glb) / (NPTS_FINE - 1)
    ci2 <- ci_pts(b, S, m, glb, gub, NPTS_FINE)
    lb2 <- ci2[1]
    ub2 <- ci2[2]
    edge2 <- edge_of(ci2, glb, gub, step2)
  }
  list(lb = ci[1], ub = ci[2], glb = glb, gub = gub, step = step, nd = nd, lb2 = lb2, ub2 = ub2,
       edge = edge || edge2, fine_done = fine)
}
covers <- function(a) !is.na(a$lb) && !is.na(a$ub) && a$lb <= 0 && a$ub >= 0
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
  ev <- eigen(S, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) < -1e-10 * max(abs(ev))) stop("sigma not positive semidefinite for ", s)
  post <- (N_PRE + 1L):N
  est <- sum(l_vec * b[post])
  sdt <- sqrt(as.numeric(t(l_vec) %*% S[post, post] %*% l_vec))
  fine <- as.integer(d$fine[1]) == 1L
  for (m in MBAR_FIX) {
    a <- adapt(b, S, m, est, sdt, fine)
    add(series = s, kind = "relative_magnitudes", Mbar = m, lb = a$lb, ub = a$ub, grid_lb = a$glb,
        grid_ub = a$gub, step = a$step, doublings = a$nd, lb_2000 = a$lb2, ub_2000 = a$ub2,
        at_edge = a$edge, fine_done = a$fine_done, value = NA_real_)
  }
  lo <- NA_real_
  hi <- NA_real_
  for (m in MBAR_SCAN) {
    a <- adapt(b, S, m, est, sdt, FALSE)
    if (covers(a)) { hi <- m; break }
    lo <- m
  }
  bd <- NA_real_
  if (!is.na(hi)) {
    if (hi == 0) {
      bd <- 0
    } else {
      aa <- lo
      zz <- hi
      for (k in seq_len(N_BISECT)) {
        mid <- (aa + zz) / 2
        a <- adapt(b, S, mid, est, sdt, FALSE)
        if (covers(a)) zz <- mid else aa <- mid
      }
      bd <- zz
    }
  }
  add(series = s, kind = "breakdown_Mbar", Mbar = NA_real_, lb = NA_real_, ub = NA_real_, grid_lb = NA_real_,
      grid_ub = NA_real_, step = NA_real_, doublings = NA_integer_, lb_2000 = NA_real_, ub_2000 = NA_real_,
      at_edge = NA, fine_done = NA, value = bd)
  cat("done", s, "\n")
}
res <- do.call(rbind, rows)
write.csv(res, args[2], row.names = FALSE)
cat("wrote", nrow(res), "rows\n")
"""


def pretrend_tests(series, n_pre=5):
    """Joint chi-square test of the pre-event monthly coefficients (January to May; June is the reference)."""
    rows = []
    for name, (b, S) in series.items():
        part, outcome, cov = name.split("|")
        bb, V = np.asarray(b)[:n_pre], np.asarray(S)[:n_pre, :n_pre]
        w = float(bb @ np.linalg.solve(V, bb))
        rows.append({"series": part, "outcome": outcome, "cov": cov, "n_pre": n_pre, "wald": w,
                     "p": float(stats.chi2.sf(w, n_pre))})
    return pd.DataFrame(rows)


def step_honest(fine_twoway):
    work = os.environ.get("R3_WORK")
    if not work or not os.environ.get("R_LIBS"):
        raise SystemExit("honest needs R3_WORK (work folder) and R_LIBS (library holding HonestDiD 0.2.6)")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bund = load_bundles(YEARS)
    print(f"bundles built in {time.time() - t0:.0f} s", flush=True)
    series, meta = {}, []
    for o in HON_OUT:
        FR = {y: Y18.get_frame({"F": bund[y]["F"], "E": bund[y]["E"]}, o, "all")[0] for y in YEARS}
        b_a, V1a, V2a = mon_single_cov(FR[REFORM], o)
        # validation: single-year coefficients and stock covariance equal 18.monthly_single
        ref = Y18.monthly_single(FR[REFORM], o)
        check(np.max(np.abs(ref["b"] - b_a)) < 1e-10 and np.max(np.abs(ref["V1"] - V1a)) < 1e-10,
              f"{o}: single-year months and stock covariance equal 18.monthly_single")
        cb, cV1, cV2 = mon_pooled_cov(FR, o, YEARS)
        for part, (bb, V1, V2) in {"a": (b_a, V1a, V2a), "b": (cb, cV1, cV2)}.items():
            S1, mn1, adj1 = psd_clip(V1)
            S2, mn2, adj2 = psd_clip(V2)
            series[f"{part}|{o}|stock"] = (bb, S1)
            series[f"{part}|{o}|twoway"] = (bb, S2)
            meta.append({"series": f"{part}|{o}|stock", "min_eig_raw": mn1, "psd_adjusted": adj1})
            meta.append({"series": f"{part}|{o}|twoway", "min_eig_raw": mn2, "psd_adjusted": adj2})
        del FR
    save(pretrend_tests(series), "rev3_pretrend.csv")
    meta = pd.DataFrame(meta)
    names = list(series)
    # two processes, each with its own input and output; the 2000-point rerun is off for two-way series if asked
    chunks = [names[0::2], names[1::2]]
    script = work / "honest_adapt.R"
    script.write_text(R_HONEST)

    def run_one(i, chunk):
        rows = []
        for name in chunk:
            bb, S = series[name]
            fine = 0 if (not fine_twoway and name.endswith("|twoway")) else 1
            for j, val in enumerate(bb):
                rows.append({"series": name, "kind": "beta", "i": j + 1, "j": 0, "value": float(val), "fine": fine})
            for j in range(len(bb)):
                for k in range(len(bb)):
                    rows.append({"series": name, "kind": "sigma", "i": j + 1, "j": k + 1,
                                 "value": float(S[j, k]), "fine": fine})
        inp = work / f"honest_in_{i}.csv"
        outp = work / f"honest_out_{i}.csv"
        pd.DataFrame(rows).to_csv(inp, index=False)
        subprocess.run(["Rscript", str(script), str(inp), str(outp)], check=True, env=os.environ)
        return pd.read_csv(outp)

    t1 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        parts = list(ex.map(lambda ic: run_one(*ic), enumerate(chunks)))
    print(f"HonestDiD runs done in {time.time() - t1:.0f} s", flush=True)
    res = pd.concat(parts, ignore_index=True)
    spl = res["series"].str.split("|", expand=True)
    res["series_part"] = spl[0]
    res["outcome"] = spl[1]
    res["cov"] = spl[2]
    res = res.merge(meta, on="series", how="left")
    res["includes_zero"] = (res["lb"] <= 0) & (res["ub"] >= 0)
    cols = ["series_part", "outcome", "cov", "kind", "Mbar", "lb", "ub", "includes_zero", "grid_lb", "grid_ub",
            "step", "doublings", "lb_2000", "ub_2000", "at_edge", "fine_done", "value", "psd_adjusted",
            "min_eig_raw"]
    res = res[cols].rename(columns={"series_part": "series"})
    save(res, "rev3_honest.csv")
    return res


def check_honest_against_rev2(res):
    """Breakdowns must agree within 0.02. Bounds at Mbar 0-0.5 must agree within 0.02 unless the rev2 bound is clipped
    at the edge of its fixed grid (the same value repeats at a larger Mbar); clipped bounds are listed, not asserted."""
    r2 = pd.read_csv(RESULTS / "rev2_honest.csv")
    worst, clipped = 0.0, []
    for part in ["a", "b"]:
        for o in ["C1", "C2", "C1_up", "limit_close"]:
            key = f"{part}|{o}"
            old = r2[r2["series"] == key]
            new = res[(res["series"] == part) & (res["outcome"] == o) & (res["cov"] == "stock")]
            rel = old[old["kind"] == "relative_magnitudes"]
            for m in [0.0, 0.25, 0.5]:
                ob = rel[rel["Mbar"] == m].iloc[0]
                nb = new[(new["kind"] == "relative_magnitudes") & (new["Mbar"] == m)].iloc[0]
                for side in ["lb", "ub"]:
                    rep = int((rel[side].round(8) == round(float(ob[side]), 8)).sum()) > 1
                    d = abs(float(ob[side]) - float(nb[side]))
                    if rep:
                        clipped.append(f"{key} Mbar={m} {side}: rev2 {float(ob[side]):.5f} clipped at grid edge; "
                                       f"new {float(nb[side]):.5f}")
                    else:
                        worst = max(worst, d)
                        check(d <= 0.02, f"{key} Mbar={m} {side}: matches rev2 (diff {d:.4f})")
            obd = float(old[old["kind"] == "breakdown_Mbar"]["value"].iloc[0])
            nbd = float(new[new["kind"] == "breakdown_Mbar"]["value"].iloc[0])
            check(abs(obd - nbd) <= 0.02, f"{key}: breakdown matches rev2 ({obd:.4f} vs {nbd:.4f})")
    for c in clipped:
        print("rev2 grid-edge clipped (not asserted):", c, flush=True)
    print("largest unclipped bound discrepancy vs rev2 (Mbar 0-0.5):", round(worst, 5), flush=True)


# ------------------------------------------------------------------ step: logvr (C8)
class PreTruncated:
    """Within this block, the pre-period days of the reform year end on the last day before 10 April (the calendar
    for the 'without_spring' variant). Restores 05_analysis.year_days on exit."""

    def __init__(self, year, active):
        self.year, self.active = year, active

    def __enter__(self):
        self.orig = A.year_days
        if self.active:
            orig, y = self.orig, self.year
            cut = f"{y}-{SPRING_START}"

            def patched(year, post):
                days = orig(year, post)
                if int(post) == 0 and year == y:
                    days = [x for x in days if x < cut]
                return days

            A.year_days = patched
        return self

    def __exit__(self, *exc):
        A.year_days = self.orig
        return False


def vr_for(b, variant):
    p_v = Y18.mask(b["p"], b, variant)
    with PreTruncated(b["year"], variant == "without_spring"):
        rows = Y18.vr_block({"year": b["year"], "p": p_v}, B_LOGVR)
    for r in rows:
        r["variant"] = variant
    return rows


def step_logvr():
    t0 = time.time()
    rows = []
    raws = {y: Y18.load_raw(y) for y in YEARS}
    Y18.patch_calendar(raws)
    for y in YEARS:
        b = Y18.build(y, raws.pop(y))
        for variant in VARS3:
            rows += vr_for(b, variant)
            print(f"logVR {y} {variant} done at {time.time() - t0:.0f} s", flush=True)
        del b
    df = pd.DataFrame(rows)
    cols = ["variant", "year", "k", "logVR_effect", "boot_se", "pointwise_lo_2.5", "pointwise_hi_97.5",
            "joint_lo_maxt95", "joint_hi_maxt95", "maxt_crit", "B", "n_stocks", "n_days_pre", "n_days_post"]
    df = df[cols]
    save(df, "rev3_logvr.csv")
    # validation: full variant equals rev2_logvr; variants equal the difference of single-year logVar coefficients
    r2 = pd.read_csv(RESULTS / "rev2_logvr.csv")
    for _, r in r2.iterrows():
        mine = df[(df["variant"] == "full") & (df["year"] == r["year"]) & (df["k"] == r["k"])]
        check(len(mine) == 1 and abs(float(mine["logVR_effect"].iloc[0]) - float(r["logVR_effect"])) < 1e-10,
              f"full point estimate equals rev2_logvr ({int(r['year'])}, k={int(r['k'])})")
    v = load_rev2_years()
    worst = 0.0
    for variant in VARS3:
        for y in YEARS:
            s = v[(v["table"] == "single-year") & (v["variant"] == variant) & (v["sample"] == "all")
                  & (v["year"].astype(str) == str(y))]
            c1 = s[s["outcome"] == "logVar_k1"]
            for k in KS_LOGVR:
                ck = s[s["outcome"] == f"logVar_k{k}"]
                if len(c1) != 1 or len(ck) != 1:
                    raise SystemExit(f"rev2_years lacks logVar rows for {variant} {y} k={k}")
                diff = float(ck["coef"].iloc[0]) - float(c1["coef"].iloc[0])
                mine = df[(df["variant"] == variant) & (df["year"] == y) & (df["k"] == k)]
                d = abs(float(mine["logVR_effect"].iloc[0]) - diff)
                worst = max(worst, d)
                check(d < TOL_CHECK, f"{variant} {y} k={k}: logVR equals single-year logVar difference "
                                     f"(|diff| {d:.2e})")
    print("largest discrepancy, logVR vs single-year difference:", f"{worst:.3e}", flush=True)
    # between-year tests for the log VR effects
    out = []
    for variant in VARS3:
        for k in KS_LOGVR:
            g = df[(df["variant"] == variant) & (df["k"] == k)].rename(columns={"logVR_effect": "coef",
                                                                              "boot_se": "se"})
            g = g[["year", "coef", "se"]]
            br = Y18.between_row(variant, "all", f"logVR_k{k}", g, PLACEBO)
            gi = g.set_index("year")
            loo = {}
            for omit in PLACEBO:
                keep = [y for y in PLACEBO if y != omit]
                bp = gi.loc[keep, "coef"].to_numpy(float)
                J = len(bp)
                m, s_ = bp.mean(), bp.std(ddof=1)
                t = (float(gi.loc[REFORM, "coef"]) - m) / (s_ * np.sqrt(1 + 1 / J))
                loo[f"loo_p_omit{omit}"] = 2 * stats.t.sf(abs(t), J - 1)
            rec = {"variant": variant, "k": k, "b2026": br["b2026"], "placebo_mean": br["placebo_mean"],
                   "placebo_sd": br["placebo_sd"], "mean_p": br["mean_p"], "n_same_sign": br["n_same_sign"],
                   "recurring": br["recurring"], "between_p": br["p"]}
            rec.update(loo)
            out.append(rec)
    bl = pd.DataFrame(out)
    b2 = pd.read_csv(RESULTS / "rev2_between_logvr.csv")
    for _, r in b2.iterrows():
        mine = bl[(bl["variant"] == "full") & (bl["k"] == r["k"])]
        check(abs(float(mine["between_p"].iloc[0]) - float(r["between_p"])) < 1e-9 and
              abs(float(mine["placebo_mean"].iloc[0]) - float(r["placebo_mean"])) < 1e-9,
              f"between-year log VR test reproduces rev2_between_logvr (k={int(r['k'])})")
    save(bl, "rev3_between_logvr.csv")
    print(f"logvr step done in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ step: age (C6b)
def merged_spells(path):
    s = pd.read_csv(path, dtype=str)
    begin = s["start"].min()
    out = {}
    for code, g in s.groupby("code"):
        iv = sorted(zip(g["start"], g["end"]))
        merged = []
        for a, b in iv:
            if merged and (pd.Timestamp(a) - pd.Timestamp(merged[-1][1])).days <= 4:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        out[code] = merged
    return out, begin


def spell_file(y):
    return DATA / "st_spells.csv" if y in (2025, 2026) else DATA / f"placebo{y}" / f"st_spells_{y}.csv"


AGE_CAL = None
AGE_IDX = None


def age_calendar():
    """Calendar used only for the warning age: the 2020 weekdays that are trading days (the spell files begin on
    2 January 2020, before the panel calendar) followed by the patched calendar of stage 18."""
    excl = set(["2020-01-01", "2020-01-24"] + [f"2020-01-{d:02d}" for d in range(27, 32)]
               + ["2020-04-06", "2020-05-01", "2020-05-04", "2020-05-05", "2020-06-25", "2020-06-26",
                  "2020-10-01", "2020-10-02", "2020-10-05", "2020-10-06", "2020-10-07", "2020-10-08"])
    d20 = [d.strftime("%Y-%m-%d") for d in pd.date_range("2020-01-01", "2020-12-31", freq="B")]
    d20 = [d for d in d20 if d not in excl]
    if len(d20) != 243:
        raise AssertionError(f"2020 trading-day list has {len(d20)} days, expected 243")
    cal = sorted(set(d20) | set(A.CAL))
    return cal, {d: i for i, d in enumerate(cal)}


def age_of(iv, d, ev, begin):
    """Trading days since the start of the current spell (index in the patched calendar), or a sentinel:
    CENSORED for a spell starting at the first date of the spell file, or for a spell starting before the calendar
    when at least 120 trading days are verifiable (idx(d) >= 120 gives age >= 121); AMBIG when the calendar does not
    verify it; NaN when the date is not warned."""
    cal, idx = AGE_CAL, AGE_IDX
    hit = None
    for a, b in iv:
        if a <= d <= b:
            hit = a
            break
    if hit is None:
        if d < ev:
            return np.nan
        starts = [a for a, _ in iv if a <= d]
        if not starts:
            return np.nan
        hit = starts[-1]
    if hit == begin:
        return CENSORED
    i_d = idx[d]
    if hit < cal[0]:
        return CENSORED if i_d >= 120 else AMBIG
    return float(i_d - bisect.bisect_left(cal, hit))


def bin_label(a):
    if np.isnan(a):
        return "undefined"
    if a == AMBIG:
        return "ambiguous"
    if a == CENSORED or a > 120:
        return ">120"
    if a <= 20:
        return "0-20"
    if a <= 40:
        return "21-40"
    if a <= 60:
        return "41-60"
    return "61-120"


BIN_ORDER = ["0-20", "21-40", "41-60", "61-120", ">120", "ambiguous", "undefined"]
BIN_DUMMY = ["0-20", "21-40", "41-60", "61-120"]


def age_table(bund, y):
    """Warning-age bin for every MT/GT stock-day of the year's panel (full sample), keyed by code and date."""
    ev = bund["event"]
    spells, begin = merged_spells(spell_file(y))
    b = bund["p"]
    t = b[b["group"].isin(["MT", "GT"])][["code", "date_s", "group"]].drop_duplicates(["code", "date_s"])
    ages = np.empty(len(t))
    for i, (code, d) in enumerate(zip(t["code"].to_numpy(), t["date_s"].to_numpy())):
        ages[i] = age_of(spells.get(code, []), d, ev, begin)
    out = t.copy()
    out["age"] = ages
    out["age_bin"] = [bin_label(a) for a in ages]
    out["year"] = y
    return out, begin


def step_age():
    t0 = time.time()
    global AGE_CAL, AGE_IDX
    bund = load_bundles(YEARS)
    print(f"bundles built in {time.time() - t0:.0f} s", flush=True)
    AGE_CAL, AGE_IDX = age_calendar()
    means, ages_all, info = [], [], []
    for y in YEARS:
        b = bund[y]
        ag, begin = age_table(b, y)
        check(int((ag["age_bin"] == "ambiguous").sum()) == 0, f"{y}: no stock-day is ambiguous after the 2020 calendar")
        info.append({"year": y, "spell_file_begin": begin, "treated_stock_days": len(ag),
                     "undefined": int((ag["age_bin"] == "undefined").sum()),
                     "ambiguous": int((ag["age_bin"] == "ambiguous").sum()),
                     "censored_gt120": int((ag["age_bin"] == ">120").sum())})
        ages_all.append(ag)
        F, E = b["F"], b["E"]
        ev = b["event"]
        Fm = F.merge(ag[["code", "date_s", "age_bin"]], on=["code", "date_s"], how="left")
        Em = E.merge(ag[["code", "date_s", "age_bin"]], on=["code", "date_s"], how="left")
        Fm = Fm[Fm["treated"] == 1]
        Em = Em[Em["treated"] == 1]
        for grp in ["MT", "GT"]:
            gF = Fm[(Fm["main"] == (1 if grp == "MT" else 0))]
            gE = Em[(Em["main"] == (1 if grp == "MT" else 0))]
            gF = gF[gF["limit_close"].notna()]
            gE = gE[gE["y_on_all_w"].notna()]
            gF = gF.assign(period=np.where(gF["date_s"] < ev, "pre", "post"))
            gE = gE.assign(period=np.where(gE["date_s"] < ev, "pre", "post"))
            for per in ["pre", "post"]:
                for bn in BIN_ORDER:
                    fx = gF[(gF["period"] == per) & (gF["age_bin"] == bn)]
                    ex = gE[(gE["period"] == per) & (gE["age_bin"] == bn)]
                    if len(fx) == 0 and len(ex) == 0:
                        continue
                    means.append({"year": y, "period": per, "bin": bn, "group": grp, "n_days": len(fx),
                                  "mean_limit_close": float(fx["limit_close"].mean()) if len(fx) else np.nan,
                                  "n_events": len(ex),
                                  "mean_y_on_all_w": float(ex["y_on_all_w"].mean()) if len(ex) else np.nan})
        # keep the merged frames only for the regression step below
        del Fm, Em
    info = pd.DataFrame(info)
    print(info.to_string(index=False), flush=True)
    save(pd.DataFrame(means), "rev3_age_means.csv")

    # ---- DDD with age-bin controls for warned stocks (full sample), every year
    v = load_rev2_years()
    out = []
    outs = ["limit_close", "y_on_all_w", "C1"]
    base_fits, aug_fits = {}, {}
    for o in outs:
        base_fits[o], aug_fits[o] = {}, {}
        for y in YEARS:
            b = bund[y]
            ag = ages_all[YEARS.index(y)]
            vf = {"F": b["F"], "E": b["E"]}
            df, cl = Y18.get_frame(vf, o, "all")
            df = df.merge(ag[["code", "date_s", "age_bin", "age"]], on=["code", "date_s"], how="left")
            df = df.reset_index(drop=True)
            base = Y18.fit_single(df, o, cl)
            base["n_input"] = int(df[[o, "st_main_post", "code", "mkt_fe", "tr_fe"] + cl].dropna().shape[0])
            base_fits[o][y] = base
            # validation against rev2_years (full sample, all, single-year)
            r2 = singles_of(v, "full", "all", o).loc[y]
            check(abs(base["coef"] - float(r2["coef"])) < 1e-8 and base["N"] == int(r2["N"]),
                  f"age step baseline {o} {y} equals rev2_years (coef {base['coef']:.6f})")
            for g in ["MT", "GT"]:
                for bn in BIN_DUMMY:
                    col = f"ab_{g}_{bn.replace('-', '_')}"
                    grpmask = (df["treated"] == 1) & ((df["main"] == 1) if g == "MT" else (df["main"] == 0))
                    df[col] = (grpmask & (df["age_bin"] == bn)).astype(int)
            extra = [f"ab_{g}_{bn.replace('-', '_')}" for g in ["MT", "GT"] for bn in BIN_DUMMY]
            aug = fit_single_extra(df, o, cl, extra)
            aug_fits[o][y] = aug
            for term, (c, se_, p_) in aug["terms"].items():
                out.append({"table": "age coefficient", "outcome": o, "version": "with_age_bins", "year": y,
                            "term": term, "coef": c, "se": se_, "p": p_, "N": aug["N"], "n_input": aug["n_input"]})
        del df
    for o in outs:
        for version, fits in (("baseline", base_fits[o]), ("with_age_bins", aug_fits[o])):
            for y in YEARS:
                f = fits[y]
                out.append({"table": "single-year", "outcome": o, "version": version, "year": y, "term": "st_main_post",
                            "coef": f["coef"], "se": f["se"], "p": f["p"], "N": f["N"], "n_input": f.get("n_input", np.nan)})
    # summaries: placebo mean, mean test, sign count, between-year test (18.between_row)
    summ = []
    for o in outs:
        g_base = pd.DataFrame([{"year": y, "coef": base_fits[o][y]["coef"], "se": base_fits[o][y]["se"]}
                               for y in YEARS])
        g_aug = pd.DataFrame([{"year": y, "coef": aug_fits[o][y]["coef"], "se": aug_fits[o][y]["se"]}
                              for y in YEARS])
        rb = Y18.between_row("full", "all", o, g_base, PLACEBO)
        ra = Y18.between_row("full", "all", o, g_aug, PLACEBO)
        for version, r in (("baseline", rb), ("with_age_bins", ra)):
            summ.append({"table": "summary", "outcome": o, "version": version, "year": "summary", "term": "",
                         "coef": np.nan, "se": np.nan, "p": np.nan, "N": np.nan, "n_input": np.nan,
                         "b2026": r["b2026"], "placebo_mean": r["placebo_mean"], "placebo_sd": r["placebo_sd"],
                         "mean_p": r["mean_p"], "n_same_sign": r["n_same_sign"], "recurring": r["recurring"],
                         "between_p": r["p"], "between_t": r["t"],
                         "change_placebo_mean_vs_baseline": r["placebo_mean"] - rb["placebo_mean"]
                         if version == "with_age_bins" else 0.0,
                         "change_b2026_vs_baseline": r["b2026"] - rb["b2026"]
                         if version == "with_age_bins" else 0.0})
    save(pd.concat([pd.DataFrame(out), pd.DataFrame(summ)], ignore_index=True), "rev3_age_ddd.csv")
    save(info, "rev3_age_undefined_counts.csv")
    print(f"age step done in {time.time() - t0:.0f} s", flush=True)


def fit_single_extra(df, o, cl, extra):
    need = list(dict.fromkeys([o, "st_main_post", "code", "mkt_fe", "tr_fe"] + cl + extra))
    sub = df[need].dropna()
    dd = df.loc[sub.index]
    fit = pf.feols(f"{o} ~ st_main_post + {' + '.join(extra)} | code + mkt_fe + tr_fe", data=dd,
                   vcov={"CRV1": "+".join(cl)})
    coef, se, pv = fit.coef(), fit.se(), fit.pvalue()
    terms = {e: (float(coef[e]), float(se[e]), float(pv[e])) for e in extra if e in coef.index}
    return {"coef": float(coef["st_main_post"]), "se": float(se["st_main_post"]),
            "p": float(pv["st_main_post"]), "N": int(fit._N), "n_input": int(len(sub)), "terms": terms}


# ------------------------------------------------------------------ step: exchange (C7) and event counts
def step_exchange():
    t0 = time.time()
    counts = []
    raws = {y: Y18.load_raw(y) for y in YEARS}
    for y in YEARS:
        d = raws[y]
        d = d[d["group"].isin(["MT", "GT"])]
        g = d.groupby(["group", "exchange", "market"])["code"].nunique().reset_index(name="n_stocks")
        g.insert(0, "year", y)
        counts.append(g)
    cnt = pd.concat(counts, ignore_index=True)
    save(cnt, "rev3_exchange_counts.csv")
    Y18.patch_calendar(raws)
    bund = {y: Y18.build(y, raws.pop(y)) for y in YEARS}
    del raws
    v = load_rev2_years()
    # validation: the exchange-by-market counts add up to the number of distinct codes of each group in the panel
    # (a code belongs to one exchange and one market, so the sums must be equal)
    for y in YEARS:
        tot = cnt[cnt["year"] == y].groupby("group")["n_stocks"].sum()
        p_all = bund[y]["p"]
        raw_tot = p_all[p_all["group"].isin(["MT", "GT"])].groupby("group")["code"].nunique()
        for gname in ["MT", "GT"]:
            check(int(tot.get(gname, 0)) == int(raw_tot.get(gname, 0)),
                  f"{y} {gname}: exchange and market counts sum to the number of warned codes")

    rows = []
    loo_rows_all = []
    ev_rows = []
    for o in SZ_OUT:
        FR, CL = {}, {}
        for y in YEARS:
            FR[y], CL[y] = Y18.get_frame({"F": bund[y]["F"], "E": bund[y]["E"]}, o, "sz")
        cl = CL[REFORM]
        singles = []
        for y in YEARS:
            cells = Y18.empty_cells(FR[y])
            if cells:
                rows.append({"table": "not estimable", "outcome": o, "sample": "sz", "year": y, "reason": "; ".join(cells)})
                break
            res = Y18.fit_single(FR[y], o, cl)
            singles.append({"year": y, "coef": res["coef"], "se": res["se"], "p": res["p"], "N": res["N"],
                            "n_stocks": res["n_stocks"], "n_dates": res["n_dates"]})
            rows.append({"table": "single-year", "outcome": o, "sample": "sz", "year": y, "contrast": "st_main_post",
                         "coef": res["coef"], "se": res["se"], "p": res["p"], "df": res["df"], "N": res["N"],
                         "n_stocks": res["n_stocks"], "n_dates": res["n_dates"]})
        if len(singles) != len(YEARS):
            continue
        pooled = Y18.fit_pooled(FR, o, YEARS, {REFORM: 1.0} | {y: -1.0 / len(PLACEBO) for y in PLACEBO}, cl)
        rows.append({"table": "pooled contrast", "outcome": o, "sample": "sz", "year": "pooled",
                     "contrast": CONTRAST, "coef": pooled["coef"], "se": pooled["se"], "p": pooled["p"],
                     "df": pooled["df"], "N": pooled["N"], "n_stocks": pooled["n_stocks"],
                     "n_dates": pooled["n_dates"]})
        g = pd.DataFrame(singles).set_index("year")
        br = Y18.between_row("full", "sz", o, g.reset_index(), PLACEBO)
        rows.append({"table": "between-year", "outcome": o, "sample": "sz", "year": "between",
                     "contrast": "2026 vs placebo years", "coef": br["b2026"], "se": br["se2026"],
                     "p": br["p"], "t": br["t"], "df": br["df"], "placebo_mean": br["placebo_mean"],
                     "placebo_sd": br["placebo_sd"], "mean_p": br["mean_p"], "n_same_sign": br["n_same_sign"],
                     "recurring": br["recurring"]})
        loo = loo_rows("full", "sz", o, g)
        for r in loo:
            rows.append({"table": "leave-one-out", "outcome": o, "sample": "sz", "year": "omitted " + r["omitted"],
                         "contrast": "2026 minus mean", "coef": np.nan, "t": r["t"], "p": r["p"], "df": r["df"],
                         "placebo_mean": r["placebo_mean"], "placebo_sd": r["placebo_sd"], "J": r["J"]})
        print(f"shenzhen {o} done at {time.time() - t0:.0f} s", flush=True)
    rev = pd.DataFrame(rows)
    save(rev, "rev3_shenzhen.csv")

    # validation of the sz single-year rows: full-sample baseline already validated in step age; here the sz
    # sample must be a subset of the all sample, so N(sz) < N(all) for every year
    for o in ["limit_close", "y_on_all_w"]:
        full_all = singles_of(v, "full", "all", o)
        sz_rows = rev[(rev["table"] == "single-year") & (rev["outcome"] == o)]
        for _, r in sz_rows.iterrows():
            check(int(r["N"]) < int(full_all.loc[int(r["year"]), "N"]),
                  f"Shenzhen N below all-exchange N ({o} {int(r['year'])})")

    # event counts for the overnight regression (y_on_all_w), every year
    ev_rows = []
    for y in YEARS:
        b = bund[y]
        df, cl = Y18.get_frame({"F": b["F"], "E": b["E"]}, "y_on_all_w", "all")
        ev = b["event"]
        for grp in ["MT", "MC", "GT", "GC"]:
            for per in ["pre", "post"]:
                sel = df[(df["treated"] == (1 if grp in ("MT", "GT") else 0))
                         & (df["main"] == (1 if grp in ("MT", "MC") else 0))
                         & ((df["date_s"] >= ev) if per == "post" else (df["date_s"] < ev))]
                ev_rows.append({"table": "events", "year": y, "group": grp, "period": per,
                                "n_events": len(sel), "n_stocks": int(sel["code"].nunique()),
                                "n_dates": int(sel["date_s"].nunique()), "n_input": np.nan, "n_used": np.nan})
        fr = singles_of(v, "full", "all", "y_on_all_w").loc[y]
        res = Y18.fit_single(df, "y_on_all_w", cl)
        check(int(res["N"]) == int(fr["N"]), f"event N used equals rev2_years ({y})")
        n_in = int(df[["y_on_all_w", "st_main_post", "code", "mkt_fe", "tr_fe", "date_s"]].dropna().shape[0])
        ev_rows.append({"table": "regression", "year": y, "group": "all", "period": "all",
                        "n_events": len(df), "n_stocks": int(df["code"].nunique()),
                        "n_dates": int(df["date_s"].nunique()), "n_input": n_in, "n_used": int(res["N"])})
    save(pd.DataFrame(ev_rows), "rev3_event_n.csv")
    print(f"exchange step done in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step", required=True, choices=["between", "honest", "logvr", "age", "exchange"])
    ap.add_argument("--fine-twoway", choices=["yes", "no"], default="yes",
                    help="run the 2000-point rerun for the two-way series (default yes)")
    ap.add_argument("--check-honest", action="store_true",
                    help="with --step honest: only compare the existing results/rev3_honest.csv with rev2")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.step == "between":
        step_between()
    elif args.step == "honest" and args.check_honest:
        check_honest_against_rev2(pd.read_csv(RESULTS / "rev3_honest.csv"))
    elif args.step == "honest":
        res = step_honest(fine_twoway=args.fine_twoway == "yes")
        check_honest_against_rev2(res)
    elif args.step == "logvr":
        step_logvr()
    elif args.step == "age":
        step_age()
    elif args.step == "exchange":
        step_exchange()
    print(f"step {args.step} finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
