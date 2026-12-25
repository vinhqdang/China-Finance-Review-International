"""Stage 5: hypothesis tests, validity checks, heterogeneity and descriptives for the ST price-limit reform.

Run from the repository root:  python3 code/05_analysis.py

Inputs (data/): panel_2026.parquet (matched sample), panel_full_2026.parquet (all main and growth stocks),
panel_2025.parquet (placebo year), rv_daily_2026.parquet, intraday_2026.parquet, trading_calendar.csv.

Outputs (results/)
  regressions.csv         every FE regression (H1, H3, H4, H5, H2 triple differences, heterogeneity, validity),
                          one row per coefficient; columns table, spec, outcome, term, coef, se, t, p, N, n_stocks,
                          n_dates, n_input, singletons_dropped, plus the sample label and any extra keys
  h2_variance.csv         stock x period ln var_k (input to the H2 regressions and bootstrap)
  h2_bootstrap.csv        stock-level bootstrap contrasts for H2 (coef, bootstrap se, percentile CI, bootstrap p)
  h3_events.csv           H3 event counts by group x period x direction (total and inside the window)
  h4_triggers.csv         H4 trigger counts and raw reach rates by group x period x direction
  event_study.csv         weekly STxMainxweek coefficients (reference week 2026-06-29)
  event_study_wald.csv    joint Wald test that all pre-event lead coefficients are zero
  permutation.csv         permutation of the MT/GT label among ST stocks (1,000 draws)
  descriptives.csv        group x period means and sd of the H1 and H5 outcomes
  sample_counts.csv       sample sizes, exclusions and event / trigger counts
  daily_means.csv         date x group means of abs_ret, range, log_turnover (raw values, for figures)
  clean_window_counts.csv stocks dropped by the clean-window rule, by group
  h2_bootstrap_placebo_2025.csv  placebo H2 bootstrap contrasts
  het_tercile_cutoffs.csv MT tercile cut-offs of the pre-period limit-close share
  analysis_errors.csv     only written if a regression failed (none is expected)

Sample rule applied in prep() (design, research_design.md, Groups): treated stocks (MT, GT) count on pre-event days
only when the stock was ST that day (st_daily == 1). Post-event days are kept for all treated stocks (ITT).

Conventions (see docs/research_design.md and docs/implementation_spec.md)
  Treated = ST group (MT, GT); main = market MAIN; post = date >= event date (2026-07-06, placebo 2025-07-07).
  Group OTHER is excluded everywhere. Model A: y ~ treated x main x post | code + main^date + treated^date,
  CRV1 clustering by code and date (pyfixest).
  Continuous outcomes are winsorised at 1/99% within year on the regression sample; *_unw versions are the raw values.
  Random seed 20260706 for the bootstrap and the permutation test.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 20260706
N_BOOT = 2000
N_PERM = 1000
GROUPS = ["MT", "MC", "GT", "GC"]
EVENT = {2026: "2026-07-06", 2025: "2025-07-07"}
FREEZE = {2026: "2026-07-03", 2025: "2025-07-04"}
SAMPLE = {2026: ("2026-01-05", "2026-12-24"), 2025: ("2025-01-06", "2025-12-24")}
H2_KS = [1, 2, 3, 5, 10, 20]
MIN_OBS = 40
FE_MAIN = ["code", "mkt_date", "tr_date"]
CL_PAIR = ["code", "date_s"]  # two-way clustering by stock and date
CL_CODE = ["code"]
REF_WEEK = "2026-06-29"
DROP_WINDOW = ("2026-04-10", "2026-07-03")
PRE_LIMIT_WINDOW = ("2026-01-05", "2026-07-03")

H1_OUT = ["abs_ret_w", "range_w", "rv_sqrt_w"]
H5_OUT = ["log_turnover_w", "ln_amihud_w", "zero_range", "touch_any", "limit_close"]
DESC_OUT = ["abs_ret", "abs_ret_w", "range", "range_w", "rv_sqrt", "rv_sqrt_w", "log_turnover", "log_turnover_w",
            "ln_amihud", "ln_amihud_w", "zero_range", "touch_any", "limit_close"]

CAL = sorted(pd.read_csv(DATA / "trading_calendar.csv")["date"].astype(str).tolist())
CAL_IDX = {d: i for i, d in enumerate(CAL)}

ERRORS: list[dict] = []


# ------------------------------------------------------------------ helpers
def winsor(s: pd.Series) -> pd.Series:
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    return s.clip(lo, hi)


def wald_chi2(b: np.ndarray, V: np.ndarray) -> float:
    """b' V^-1 b, using the pseudo-inverse when V is singular."""
    try:
        return float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        return float(b @ np.linalg.pinv(V) @ b)


def triple(delta: pd.Series, grp: pd.Series) -> float:
    """(MT - MC) - (GT - GC) of group means of a stock-level change."""
    ok = delta.notna()
    m = delta[ok].groupby(grp[ok]).mean()
    return float((m["MT"] - m["MC"]) - (m["GT"] - m["GC"]))


def stock_delta(d: pd.DataFrame, y: str) -> pd.Series:
    """Stock-level post-minus-pre mean change of y (stocks with both periods)."""
    m = d.groupby(["code", "post"])[y].mean().unstack("post")
    if 0 not in m or 1 not in m:
        return pd.Series(dtype=float)
    return (m[1] - m[0]).dropna()


def load_panel(name: str) -> pd.DataFrame:
    d = pd.read_parquet(DATA / f"{name}.parquet")
    d["code"] = d["code"].astype(str)
    d["date_s"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    return d


def st_rule_mask(raw: pd.DataFrame, year: int) -> pd.Series:
    """True for stock-days to DROP under the design rule 'ST stock-days before the event count only when the stock
    was already ST that day': treated stocks (MT, GT) before the event on a day they were not ST."""
    return raw["group"].isin(["MT", "GT"]) & (raw["date_s"] < EVENT[year]) & (raw["st_daily"] == 0)


def prep(raw: pd.DataFrame, year: int, rv: pd.DataFrame | None = None) -> pd.DataFrame:
    """Restrict to MT/MC/GT/GC, apply the pre-event ST-day rule, and build regressors and outcomes.
    Winsorisation is within the regression sample of each year."""
    d = raw[raw["group"].isin(GROUPS)].copy()
    if st_rule_mask(d, year).any():  # the panels are built with the rule in 03_panel.py; fail loudly otherwise
        raise ValueError("panel not rule-adjusted: rerun code/03_panel.py")
    ev = EVENT[year]
    d["main"] = (d["market"] == "MAIN").astype(int)
    d["treated"] = d["group"].isin(["MT", "GT"]).astype(int)
    d["post"] = (d["date_s"] >= ev).astype(int)
    d["st_main_post"] = d["treated"] * d["main"] * d["post"]
    d["treated_post"] = d["treated"] * d["post"]
    d["main_post"] = d["main"] * d["post"]
    d["mkt_date"] = d["market"] + "_" + d["date_s"]
    d["tr_date"] = d["treated"].astype(str) + "_" + d["date_s"]
    d["mkt_post"] = d["market"] + "_" + d["post"].astype(str)
    d["tr_post"] = d["treated"].astype(str) + "_" + d["post"].astype(str)
    d["year"] = year
    if rv is not None:
        d = d.merge(rv[["code", "date_s", "rv_sqrt"]], on=["code", "date_s"], how="left")
    else:
        d["rv_sqrt"] = np.nan
    d["abs_ret"] = d["ret"].abs()
    d["abs_ret_w"] = winsor(d["abs_ret"])
    d["range_w"] = winsor(d["range"])
    d["rv_sqrt_w"] = winsor(d["rv_sqrt"])
    d["log_turnover_w"] = winsor(d["log_turnover"])
    amh = d["amihud"].where(d["amihud"] > 0)  # amihud == 0 (zero |ret|) dropped before the log
    d["ln_amihud"] = np.log(amh)
    d["ln_amihud_w"] = np.log(winsor(amh))
    d["up_ret_w"] = winsor(d["ret"].clip(lower=0))
    d["dn_ret_w"] = winsor((-d["ret"]).clip(lower=0))
    ex = d["exdate"].astype(bool)
    d["zero_range"] = d["zero_range"].astype(float)
    d["touch_any"] = ((d["touch_up"] == 1) | (d["touch_dn"] == 1)).astype(float).where(~ex)
    d["limit_close"] = ((d["hit_up"] == 1) | (d["hit_dn"] == 1)).astype(float).where(~ex)
    d["lnclose"] = np.log(d["close"])
    return d


def record(rows, table, spec, outcome, fit, sub, terms, n_input, n_dates=None, **extra):
    coef, se, tt, pv = fit.coef(), fit.se(), fit.tstat(), fit.pvalue()
    n_dates = int(sub["date_s"].nunique()) if n_dates is None else n_dates
    for t in terms:
        if t not in coef.index:
            continue
        rows.append({"table": table, "spec": spec, "outcome": outcome, "term": t,
                     "coef": float(coef[t]), "se": float(se[t]), "t": float(tt[t]), "p": float(pv[t]),
                     "N": int(fit._N), "n_stocks": int(sub["code"].nunique()), "n_dates": n_dates,
                     "n_input": int(n_input), "singletons_dropped": int(n_input - fit._N), **extra})


def run(rows, table, spec, outcome, d, terms, fe=FE_MAIN, cl=CL_PAIR, n_dates=None, **extra):
    """Fit outcome ~ terms | fe with CRV1 clustering on cl; append one row per term. Returns fit or None."""
    need = list(dict.fromkeys([outcome] + list(terms) + list(fe) + list(cl) + ["code"]))
    sub = d[need].dropna()
    n_input = len(sub)
    cl_str = "+".join(cl)
    try:
        fit = pf.feols(f"{outcome} ~ {' + '.join(terms)} | {' + '.join(fe)}", data=d.loc[sub.index],
                       vcov={"CRV1": cl_str})
        record(rows, table, spec, outcome, fit, d.loc[sub.index], terms, n_input, n_dates=n_dates, **extra)
        return fit
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        ERRORS.append({"table": table, "spec": spec, "outcome": outcome, "error": repr(exc)[:300]})
        print("FAILED:", table, spec, outcome, exc, file=sys.stderr)
        return None


# ------------------------------------------------------------------ H2
def year_days(year: int, post: int) -> list[str]:
    s, e = SAMPLE[year]
    ev = EVENT[year]
    return [x for x in CAL if s <= x <= e and ((x >= ev) == bool(post))]


def h2_long(d: pd.DataFrame, ycol: str, year: int, ks=H2_KS) -> pd.DataFrame:
    """ln var of overlapping k-day sums per stock x period.

    Windows are built on the trading calendar within each period (a window containing a missing trading day, or
    crossing the event date, is not formed). Stocks are kept only if both periods have >= MIN_OBS daily returns;
    the same stock set is used for every k.
    """
    piv = d.set_index(["date_s", "code"])[ycol].unstack("code")
    pres = {p: piv.reindex(year_days(year, p)) for p in (0, 1)}
    qual = [c for c in piv.columns if all(pres[p][c].notna().sum() >= MIN_OBS for p in (0, 1))]
    recs = []
    for p in (0, 1):
        P = pres[p][qual]
        nobs = P.notna().sum()
        for k in ks:
            S = P.rolling(k, min_periods=k).sum()
            var = S.var(ddof=1)
            nwin = S.notna().sum()
            for c in qual:
                recs.append({"code": c, "post": p, "k": k, "lnvar": float(np.log(var[c])) if var[c] > 0 else np.nan,
                             "nobs": int(nobs[c]), "nwin": int(nwin[c])})
    L = pd.DataFrame(recs)
    info = d.groupby("code")[["group", "market", "treated", "main"]].first()
    L = L.join(info, on="code")
    L["st_main_post"] = L["treated"] * L["main"] * L["post"]
    L["mkt_post"] = L["market"] + "_" + L["post"].astype(str)
    L["tr_post"] = L["treated"].astype(str) + "_" + L["post"].astype(str)
    L["date_s"] = np.where(L["post"] == 1, "post", "pre")
    return L


def h2_regs(rows, L: pd.DataFrame, table: str, spec: str, ks=H2_KS, **extra):
    for k in ks:
        Lk = L[(L["k"] == k) & L["lnvar"].notna()].copy()
        Lk[f"lnvar_k{k}"] = Lk["lnvar"]
        run(rows, table, spec, f"lnvar_k{k}", Lk, ["st_main_post"], fe=["code", "mkt_post", "tr_post"],
            cl=CL_CODE, n_dates=2, k=k, **extra)


def h2_delta(L: pd.DataFrame, ks=H2_KS):
    """Stock-level post-minus-pre change of ln var by k, and the group of each stock."""
    w = L.pivot_table(index=["code", "k"], columns="post", values="lnvar")
    out = {}
    for k in ks:
        dk = (w.xs(k, level="k")[1] - w.xs(k, level="k")[0]).dropna()
        out[k] = dk
    delta = pd.DataFrame(out)
    grp = L.groupby("code")["group"].first()
    return delta, grp


def bootstrap_contrasts(delta: pd.DataFrame, grp: pd.Series, pairs, rng, B=N_BOOT, label=""):
    """Stock-level bootstrap within group (MT, MC, GT, GC). Returns one row per contrast."""
    delta = delta.dropna()
    grp = grp.loc[delta.index]
    D = delta.values
    ks = list(delta.columns)
    gi = {g: np.where(grp.values == g)[0] for g in GROUPS}
    point = {k: triple(delta[k], grp) for k in ks}
    means = {}
    for g in GROUPS:
        draws = rng.integers(0, len(gi[g]), size=(B, len(gi[g])))
        means[g] = D[gi[g]][draws].mean(axis=1)  # (B, K)
    tri = (means["MT"] - means["MC"]) - (means["GT"] - means["GC"])
    out = []
    for k1, k2 in pairs:
        i1, i2 = ks.index(k1), ks.index(k2)
        c_hat = point[k1] - point[k2]
        c_b = tri[:, i1] - tri[:, i2]
        lo, hi = np.percentile(c_b, [2.5, 97.5])
        p = min(1.0, 2 * min((c_b <= 0).mean(), (c_b >= 0).mean()))
        out.append({"label": label, "contrast": f"k{k1} - k{k2}", "coef": c_hat, "boot_se": float(c_b.std(ddof=1)),
                    "ci_lo_2.5": lo, "ci_hi_97.5": hi, "boot_p_two_sided": p, "B": B,
                    "n_stocks": int(len(delta)), "n_MT": len(gi["MT"]), "n_MC": len(gi["MC"]),
                    "n_GT": len(gi["GT"]), "n_GC": len(gi["GC"]),
                    "triple_point_k1": point[k1], "triple_point_k2": point[k2]})
    return out


# ------------------------------------------------------------------ H3
def rounded_limits(prev):
    """Limit prices at 5% from prev close, rounded half up to the cent (NaN-safe)."""
    pc = np.round(np.asarray(prev, dtype=float) * 100)
    return np.floor((pc * 105 + 50) / 100) / 100, np.floor((pc * 95 + 50) / 100) / 100


def h3_events(d: pd.DataFrame, rule: str = "level"):
    """Event days and outcomes on the calendar window t+1..t+5 inside the same period.
    rule="level" (PRIMARY): |close-to-close| >= 4.9% OR close at/through the rounded 5% limit price (non-ex-date rows).
    rule="old": |close-to-close| >= 4.9% only (variant)."""
    x = d.copy()
    x["cal"] = x["date_s"].map(CAL_IDX).astype(int)
    x["simple_pct"] = 100 * np.expm1(x["ret"] / 100)
    big = x["simple_pct"].abs() >= 4.9
    if rule == "level":
        r5u, r5d = rounded_limits(x["prev_close"].values)
        ex = x["exdate"].fillna(False).astype(bool).values
        close = x["close"].values
        cl = (~ex) & ((close >= r5u - 1e-9) | (close <= r5d + 1e-9))
        sel = big.values | cl
    elif rule == "old":
        sel = big.values
    else:
        raise ValueError(rule)
    ev = x[sel].copy().reset_index(drop=True)
    look = x[["code", "cal", "ret", "exdate", "open", "date_s", "post"]].copy()
    for h in range(1, 6):
        m = look.copy()
        m["cal"] = m["cal"] - h  # row at day t+h keyed to day t
        m = m.rename(columns={"ret": f"ret_{h}", "exdate": f"exd_{h}", "open": f"open_{h}",
                              "date_s": f"date_{h}", "post": f"post_{h}"})
        ev = ev.merge(m, on=["code", "cal"], how="left")
    ok = np.ones(len(ev), dtype=bool)
    for h in range(1, 6):
        ok &= ev[f"date_{h}"].notna().values & (ev[f"post_{h}"].values == ev["post"].values)
    ev["window_ok"] = ok
    s = np.sign(ev["ret"])
    ev["cum5"] = ev[[f"ret_{h}" for h in range(1, 6)]].sum(axis=1, min_count=5)
    ev["y_nd"] = s * ev["ret_1"]
    ev["y_cum"] = s * ev["cum5"]
    ev["overnight"] = 100 * np.log(ev["open_1"] / ev["close"])
    ev["y_on"] = s * ev["overnight"]
    ex1 = ev["exd_1"].fillna(True).astype(bool)
    ev.loc[ex1, "y_on"] = np.nan  # overnight from raw open_{t+1} vs close_t is invalid when t+1 is an ex-date
    ev["direction"] = np.where(ev["simple_pct"] > 0, "up", "down")
    ev["period"] = np.where(ev["post"] == 1, "post", "pre")
    ev["rule"] = rule
    # main H3 outcomes are winsorised at 1/99% within year on the window-ok sample; raw kept as a check
    ok = ev["window_ok"]
    for c in ["y_on", "y_nd", "y_cum"]:
        ev[c + "_w"] = np.nan
        ev.loc[ok, c + "_w"] = winsor(ev.loc[ok, c]).values
    return ev


def h4_levels(prev, level: bool):
    prev = np.asarray(prev, dtype=float)
    if not level:
        return prev * 1.049, prev * 0.951
    r5u, r5d = rounded_limits(prev)
    return np.minimum(prev * 1.049, r5u), np.maximum(prev * 0.951, r5d)


def h4_triggers(intr: pd.DataFrame, d: pd.DataFrame, level: bool = True, exclude: bool = True):
    """First 30-min bar with |move| in [3.0%, 4.5%] (not the last bar). Reach = a LATER bar reaches the level.
    level=True: symmetric level min(prev*1.049, rounded 5%) up / max(prev*0.951, rounded -5%) down.
    level=False: 4.9% of prev close (original code). exclude=True drops triggers whose level was already reached
    by the trigger bar (high/low of bars up to and including the trigger bar). All triggers are returned;
    column `kept` marks the analysis sample."""
    p = d[["code", "date_s", "prev_close", "exdate", "group", "market", "treated", "main", "post",
           "st_main_post", "treated_post", "main_post", "mkt_date", "tr_date"]].copy()
    p["exdate"] = p["exdate"].astype(bool)
    ib = intr.rename(columns={"date": "date_s"})
    ib["code"] = ib["code"].astype(str)
    ib = ib.merge(p, on=["code", "date_s"], how="inner")
    ib = ib[~ib["exdate"]].sort_values(["code", "date_s", "datetime"]).reset_index(drop=True)
    ib["dk"] = ib["code"] + "|" + ib["date_s"]
    g = ib.groupby("dk")
    ib["bar"] = g.cumcount()
    ib["is_last"] = ib["bar"] == g["bar"].transform("max")
    ib["mv"] = 100 * (ib["close"] / ib["prev_close"] - 1)
    ib["trig"] = (~ib["is_last"]) & ib["mv"].abs().between(3.0, 4.5)
    tbar = ib.loc[ib["trig"]].groupby("dk")["bar"].min()
    ib["tbar"] = ib["dk"].map(tbar)
    ib["is_first"] = ib["trig"] & (ib["bar"] == ib["tbar"])
    ib["hi_pre"] = g["high"].cummax()   # running high of the day through the current bar
    ib["lo_pre"] = g["low"].cummin()
    rev = ib.iloc[::-1].groupby("dk")
    ib["hi_suf"] = rev["high"].cummax()  # max high over the bar and all later bars of the day
    ib["lo_suf"] = rev["low"].cummin()
    ib["hi_after"] = ib.groupby("dk")["hi_suf"].shift(-1)  # strictly later bars
    ib["lo_after"] = ib.groupby("dk")["lo_suf"].shift(-1)
    ib["lvl_up"], ib["lvl_dn"] = h4_levels(ib["prev_close"].values, level)
    f = ib.loc[ib["is_first"]].copy()
    f["up"] = f["mv"] > 0
    pre = np.where(f["up"], f["hi_pre"] >= f["lvl_up"] - 1e-9, f["lo_pre"] <= f["lvl_dn"] + 1e-9)
    f["pre_reached"] = pre
    f["kept"] = (~f["pre_reached"]) if exclude else True
    reach_up = f["hi_after"] >= f["lvl_up"] - 1e-9
    reach_dn = f["lo_after"] <= f["lvl_dn"] + 1e-9
    f["reach"] = np.where(f["up"], reach_up, reach_dn).astype(float)
    f.loc[f["hi_after"].isna(), "reach"] = np.nan
    f["direction"] = np.where(f["up"], "up", "down")
    f["period"] = np.where(f["post"] == 1, "post", "pre")
    f["trig_time"] = f["datetime"].dt.strftime("%H:%M")
    return f


# ------------------------------------------------------------------ event study
def event_study(rows, waldrows, d, outcomes, table):
    d = d.copy()
    dt = pd.to_datetime(d["date_s"])
    d["wk"] = (dt - pd.to_timedelta(dt.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    weeks = sorted(d["wk"].unique())
    cols = []
    for w in weeks:
        if w == REF_WEEK:
            continue
        c = "wk_" + w.replace("-", "")
        d[c] = d["treated"] * d["main"] * (d["wk"] == w).astype(int)
        cols.append((c, w))
    leads = [c for c, w in cols if w < REF_WEEK]
    for y in outcomes:
        need = list(dict.fromkeys([y] + [c for c, _ in cols] + FE_MAIN + CL_PAIR))
        sub = d[need].dropna()
        try:
            fit = pf.feols(f"{y} ~ {' + '.join(c for c, _ in cols)} | {' + '.join(FE_MAIN)}",
                           data=d.loc[sub.index], vcov={"CRV1": "+".join(CL_PAIR)})
        except Exception as exc:  # noqa: BLE001
            ERRORS.append({"table": table, "spec": "event study", "outcome": y, "error": repr(exc)[:300]})
            continue
        coef, se, pv = fit.coef(), fit.se(), fit.pvalue()
        for c, w in cols:
            rows.append({"table": table, "outcome": y, "week_start": w, "period": "pre" if w < "2026-07-06" else "post",
                         "coef": float(coef[c]) if c in coef.index else np.nan,
                         "se": float(se[c]) if c in se.index else np.nan,
                         "p": float(pv[c]) if c in pv.index else np.nan, "N": int(fit._N),
                         "n_stocks": int(sub["code"].nunique())})
        rows.append({"table": table, "outcome": y, "week_start": REF_WEEK, "period": "pre (reference)",
                     "coef": 0.0, "se": np.nan, "p": np.nan, "N": int(fit._N), "n_stocks": int(sub["code"].nunique())})
        names = list(fit._coefnames)
        V = np.asarray(fit._vcov)
        idx = [names.index(c) for c in leads]
        b = np.array([coef[c] for c in leads])
        # The two-way CRV1 covariance (code + date) is not guaranteed positive semidefinite; negative
        # eigenvalues make a Wald statistic meaningless. Primary: negative eigenvalues clipped to zero.
        # Also: one-way clustering by stock, which is positive semidefinite.
        w_eig, Q = np.linalg.eigh(V)
        n_neg = int((w_eig < 0).sum())
        Vp = (Q * np.clip(w_eig, 0, None)) @ Q.T
        chi2_2w = wald_chi2(b, Vp[np.ix_(idx, idx)])
        fit1 = pf.feols(f"{y} ~ {' + '.join(c for c, _ in cols)} | {' + '.join(FE_MAIN)}",
                        data=d.loc[sub.index], vcov={"CRV1": "code"})
        V1 = np.asarray(fit1._vcov)
        names1 = list(fit1._coefnames)
        idx1 = [names1.index(c) for c in leads]
        b1 = np.array([fit1.coef()[c] for c in leads])
        chi2_1w = wald_chi2(b1, V1[np.ix_(idx1, idx1)])
        waldrows.append({"table": table, "outcome": y, "n_lead_weeks": len(leads),
                         "twoway_neg_eigs": n_neg, "chi2_twoway_psd": chi2_2w,
                         "p_twoway_psd": float(stats.chi2.sf(chi2_2w, len(leads))),
                         "chi2_oneway_code": chi2_1w, "p_oneway_code": float(stats.chi2.sf(chi2_1w, len(leads))),
                         "df": len(leads)})


# ------------------------------------------------------------------ permutation
def permutation(d: pd.DataFrame, delta: pd.Series, label: str, rng, B=N_PERM):
    """Permute MT/GT labels among ST stocks (sizes kept). Statistic: triple difference of stock-level changes."""
    grp = d.groupby("code")["group"].first()
    delta = delta.dropna()
    grp = grp.loc[delta.index]
    obs = triple(delta, grp)
    st = delta[grp.isin(["MT", "GT"])]
    n_mt = int((grp[st.index] == "MT").sum())
    vals = st.values
    mc = delta[grp == "MC"].mean()
    gc = delta[grp == "GC"].mean()
    stats_ = np.empty(B)
    for b in range(B):
        perm = rng.permutation(len(vals))
        m_mt = vals[perm[:n_mt]].mean()
        m_gt = vals[perm[n_mt:]].mean()
        stats_[b] = (m_mt - mc) - (m_gt - gc)
    p = float(np.mean(np.abs(stats_) >= abs(obs)))
    return {"label": label, "observed": obs, "p_two_sided": p, "B": B, "n_MT": n_mt,
            "n_GT": len(vals) - n_mt, "n_MC": int((grp == "MC").sum()), "n_GC": int((grp == "GC").sum()),
            "perm_mean": float(stats_.mean()), "perm_sd": float(stats_.std(ddof=1)),
            "perm_2.5": float(np.percentile(stats_, 2.5)), "perm_97.5": float(np.percentile(stats_, 97.5))}


# ------------------------------------------------------------------ main
def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---- inputs
    rv = pd.read_parquet(DATA / "rv_daily_2026.parquet")
    rv["code"] = rv["code"].astype(str)
    rv["date_s"] = pd.to_datetime(rv["date"]).dt.strftime("%Y-%m-%d")
    rv["rv_sqrt"] = np.sqrt(rv["rv_off"])  # daytime realised volatility (overnight move excluded), percent
    rv = rv[["code", "date_s", "rv_sqrt"]].drop_duplicates(["code", "date_s"])
    intr = pd.read_parquet(DATA / "intraday_2026.parquet")
    intr["code"] = intr["code"].astype(str)

    raw26 = load_panel("panel_2026")
    raw25 = load_panel("panel_2025")
    rawfull = load_panel("panel_full_2026")
    # unfiltered daily status and returns (all rows of panel_full before the ST-day rule), for the market mean
    # and the clean-window status-change definition
    status = pd.read_parquet(DATA / "status_daily_2026.parquet")
    status["code"] = status["code"].astype(str)
    status["date_s"] = pd.to_datetime(status["date"]).dt.strftime("%Y-%m-%d")
    # non-ST market mean for the exploratory H2 variant (all main and growth stocks with st_daily == 0)
    nonst = status[status["st_daily"] == 0].groupby(["market", "date_s"])["ret"].mean().rename("mkt_ret").reset_index()

    p26 = prep(raw26, 2026, rv)
    p25 = prep(raw25, 2025, None)
    pfull = prep(rawfull, 2026, None)
    p26 = p26.merge(nonst, on=["market", "date_s"], how="left")
    p26["ret_adj"] = p26["ret"] - p26["mkt_ret"]
    p26["abs_ret_adj"] = p26["ret_adj"].abs()
    print(f"panel_2026 {len(p26)} rows, {p26.code.nunique()} stocks; panel_2025 {len(p25)}; full {len(pfull)}")

    rows: list[dict] = []
    ev_rows: list[dict] = []

    # ================================================================ H1 and H5 (Model A)
    for y in H1_OUT + H5_OUT:
        run(rows, "H1/H5 main", "Model A", y, p26, ["st_main_post"])

    # ================================================================ H2
    L26 = h2_long(p26, "ret", 2026)
    L26.to_csv(RESULTS / "h2_variance.csv", index=False)
    h2_regs(rows, L26, "H2 main", "Model A on ln var (stock x period)")
    delta26, grp26 = h2_delta(L26)
    boot = bootstrap_contrasts(delta26, grp26, [(1, 10), (1, 20)], rng, label="H2 main (returns)")
    # exploratory: market-adjusted returns (same-board, same-date mean of non-ST stocks)
    L26a = h2_long(p26, "ret_adj", 2026)
    h2_regs(rows, L26a, "H2 exploratory", "Model A on ln var, market-adjusted returns (EXPLORATORY)")
    delta26a, grp26a = h2_delta(L26a)
    boot += bootstrap_contrasts(delta26a, grp26a, [(1, 10), (1, 20)], rng,
                                label="H2 exploratory market-adjusted (EXPLORATORY)")
    pd.DataFrame(boot).to_csv(RESULTS / "h2_bootstrap.csv", index=False)
    print(pd.DataFrame(boot)[["label", "contrast", "coef", "boot_se", "ci_lo_2.5", "ci_hi_97.5", "boot_p_two_sided"]])

    # ================================================================ H3
    E26 = h3_events(p26)
    ev_counts = (E26.groupby(["group", "period", "direction"])
                 .agg(events_total=("code", "size"), events_in_window=("window_ok", "sum"),
                      overnight_valid=("y_on", lambda s: int(s.notna().sum())),
                      nextday_valid=("y_nd", lambda s: int(s.notna().sum())))
                 .reset_index())
    ev_counts.to_csv(RESULTS / "h3_events.csv", index=False)
    E26w = E26[E26["window_ok"]].copy()
    E26old = h3_events(p26, rule="old")
    E26oldw = E26old[E26old["window_ok"]].copy()
    for y in ["y_on_w", "y_nd_w", "y_cum_w"]:
        run(rows, "H3 variant: old selection", "Model A, selection |close-to-close|>=4.9% only", y, E26oldw,
            ["st_main_post"])
    for y in ["y_on_w", "y_nd_w", "y_cum_w"]:
        run(rows, "H3", "Model A on event sample (winsorised outcome)", y, E26w, ["st_main_post"])
        run(rows, "H3 exploratory", "Model A + code + main^post + treated^post FE (EXPLORATORY)", y, E26w,
            ["st_main_post"], fe=["code", "mkt_post", "tr_post"])

    # ================================================================ H4
    F26 = h4_block(rows, p26, intr, status, rng)
    F26 = F26[F26["kept"]]

    # ================================================================ placebo (2025)
    run_block_placebo(rows, p25)

    # ================================================================ heterogeneity
    het(rows, p26, L26)

    # ================================================================ validity
    validity(rows, p26, pfull, status, rng, L26)
    h3_validity(rows, p26, pfull, status, rng, E26)

    # ================================================================ outputs
    if ERRORS:
        pd.DataFrame(ERRORS).to_csv(RESULTS / "analysis_errors.csv", index=False)
    reg = pd.DataFrame(rows)
    reg.to_csv(RESULTS / "regressions.csv", index=False)
    descriptives(p26)
    audit = pd.read_csv(RESULTS / "st_rule_drops.csv")  # written by 03_panel.py when the rule is applied
    drops = [{"sample": f"{r.sample} {r.year}", "group": r.group, "period": "pre",
              "quantity": "st_rule_dropped_stock_days", "value": int(r.st_rule_dropped_stock_days)}
             for r in audit.itertuples()]
    sample_counts(p26, p25, pfull, E26, F26, L26, drops)
    daily_means(p26)
    print(f"regressions.csv rows: {len(reg)}; errors: {len(ERRORS)}")


def fixed_limit_hits(d: pd.DataFrame) -> pd.DataFrame:
    """Placebo years: close-at-limit flags hit_up / hit_dn under the pre-reform limits (MT 5%)."""
    d = d.copy()
    pct = np.where(d["group"].eq("MT"), 5, np.where(d["market"].eq("MAIN"), 10, 20))
    pc = np.round(d["prev_close"].values * 100).astype(np.int64)
    ex = d["exdate"].astype(bool).values
    for col, sign in (("hit_up", 1), ("hit_dn", -1)):
        lim = (pc * (100 + sign * pct) + 50) // 100 / 100.0
        d[col] = np.where(ex, np.nan, (np.abs(d["close"].values - lim) < 1e-9).astype(float))
    return d


def fixed_limit_flags(d: pd.DataFrame) -> pd.DataFrame:
    """Placebo-only supplement: touch and limit-close flags with the pre-reform limits throughout
    (MT 5%, MC 10%, growth 20%). No limit change happened in 2025, so the pseudo-event rule in the panel
    (MT 10% after 2025-07-07) would mechanically move these two outcomes."""
    d = d.copy()
    pct = np.where(d["group"].eq("MT"), 5, np.where(d["market"].eq("MAIN"), 10, 20))
    pc = np.round(d["prev_close"].values * 100).astype(np.int64)
    up = (pc * (100 + pct) + 50) // 100 / 100.0
    dn = (pc * (100 - pct) + 50) // 100 / 100.0
    ex = d["exdate"].astype(bool).values
    t_up = (d["high"].values >= up - 1e-9)
    t_dn = (d["low"].values <= dn + 1e-9)
    h_up = np.abs(d["close"].values - up) < 1e-9
    h_dn = np.abs(d["close"].values - dn) < 1e-9
    d["touch_any"] = np.where(ex, np.nan, (t_up | t_dn).astype(float))
    d["limit_close"] = np.where(ex, np.nan, (h_up | h_dn).astype(float))
    return d


def run_block_placebo(rows, p25):
    for y in ["abs_ret_w", "range_w"]:
        run(rows, "Placebo 2025 H1", "Model A, pseudo-event 2025-07-07", y, p25, ["st_main_post"])
    for y in [o for o in H5_OUT if o not in ("touch_any", "limit_close")]:
        run(rows, "Placebo 2025 H5", "Model A, pseudo-event 2025-07-07", y, p25, ["st_main_post"])
    p25f = fixed_limit_flags(p25)
    for y in ["touch_any", "limit_close"]:
        run(rows, "Placebo 2025 H5 (supplementary)", "Model A, limits 5% MT throughout (no pseudo limit change)",
            y, p25f, ["st_main_post"])
    L25 = h2_long(p25, "ret", 2025)
    h2_regs(rows, L25, "Placebo 2025 H2", "Model A on ln var, pseudo-event 2025-07-07")
    d25, g25 = h2_delta(L25)
    pb = bootstrap_contrasts(d25, g25, [(1, 10), (1, 20)], np.random.default_rng(SEED), label="Placebo 2025 H2")
    pd.DataFrame(pb).to_csv(RESULTS / "h2_bootstrap_placebo_2025.csv", index=False)
    E25 = h3_events(p25)
    E25w = E25[E25["window_ok"]]
    for y in ["y_on_w", "y_nd_w", "y_cum_w"]:
        run(rows, "Placebo 2025 H3", "Model A on event sample, pseudo-event (winsorised outcome)", y, E25w,
            ["st_main_post"])


def het(rows, p26, L26):
    # MT restricted to *ST, or to ST (day-level stype column; controls unchanged)
    for label, keep in (("*ST only", "*ST"), ("ST only", "ST")):
        d = p26[~((p26["group"] == "MT") & (p26["stype"] != keep))]
        tab = f"Het MT {label}"
        for y in H1_OUT + ["log_turnover_w", "ln_amihud_w", "zero_range", "touch_any", "limit_close"]:
            run(rows, tab, "Model A, MT restricted", y, d, ["st_main_post"], het="stype", stype_kept=keep)
        # H2 k=1 and k=10 with stock-level stype at the freeze date
        fz = p26[p26["date_s"] == FREEZE[2026]].set_index("code")["stype"]
        mt_codes = set(p26.loc[p26["group"] == "MT", "code"])
        keep_codes = {c for c in mt_codes if fz.get(c) == keep}
        Lk = L26[(L26["group"] != "MT") | (L26["code"].isin(keep_codes))]
        h2_regs(rows, Lk, tab + " H2", "Model A on ln var, MT restricted (freeze-date stype)",
                ks=[1, 10], het="stype_freeze", stype_kept=keep)
    # MT terciles of pre-period share of days closing at the limit (hit_up or hit_dn), 2026-01-05..07-03
    pre = p26[(p26["date_s"] >= PRE_LIMIT_WINDOW[0]) & (p26["date_s"] <= PRE_LIMIT_WINDOW[1])]
    share = pre.groupby("code")["limit_close"].mean()
    mt_share = share[share.index.isin(p26.loc[p26["group"] == "MT", "code"]) & share.notna()]
    terc = pd.qcut(mt_share.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    cut = mt_share.groupby(terc.values).agg(["min", "max", "size"])
    cut.index.name = "tercile"
    cut.to_csv(RESULTS / "het_tercile_cutoffs.csv")
    for t in (1, 2, 3):
        codes = set(terc[terc == t].index)
        d = p26[(p26["group"] != "MT") | (p26["code"].isin(codes))]
        tab = f"Het MT tercile {t}"
        for y in H1_OUT + ["log_turnover_w", "ln_amihud_w", "zero_range", "touch_any", "limit_close"]:
            run(rows, tab, "Model A, MT tercile of pre-period limit-close share", y, d, ["st_main_post"],
                tercile=t, n_mt_in_tercile=len(codes))
        Lt = L26[(L26["group"] != "MT") | (L26["code"].isin(codes))]
        h2_regs(rows, Lt, tab + " H2", "Model A on ln var, MT tercile", ks=[1, 10], tercile=t)
    # up versus down (winsorised max(ret,0) and max(-ret,0)); H1 only, the sign split needs a return outcome
    for y in ["up_ret_w", "dn_ret_w"]:
        run(rows, "Het up/down", "Model A, up or down return", y, p26, ["st_main_post"])


def validity(rows, p26, pfull, status, rng, L26):
    # (a) weekly event study, H1 and H5 outcomes
    ev_rows, wald_rows = [], []
    event_study(ev_rows, wald_rows, p26, H1_OUT + H5_OUT, "Event study 2026")
    pd.DataFrame(ev_rows).to_csv(RESULTS / "event_study.csv", index=False)
    pd.DataFrame(wald_rows).to_csv(RESULTS / "event_study_wald.csv", index=False)

    # (b) placebo year 2025 is run in run_block_placebo

    # (c) drop 10 Apr to 3 Jul 2026 (anticipation window)
    d = p26[~((p26["date_s"] >= DROP_WINDOW[0]) & (p26["date_s"] <= DROP_WINDOW[1]))]
    for y in H1_OUT + H5_OUT:
        run(rows, "Val c: drop anticipation", "Model A, drop 2026-04-10..07-03", y, d, ["st_main_post"])

    # (d) full unmatched controls panel (OTHER excluded)
    for y in ["abs_ret_w", "range_w"] + H5_OUT:
        run(rows, "Val d: full controls", "Model A, panel_full_2026", y, pfull, ["st_main_post"])
    Lfull = h2_long(pfull, "ret", 2026)
    h2_regs(rows, Lfull, "Val d: full controls H2", "Model A on ln var, panel_full_2026", ks=[1, 10, 20])

    # (e) double differences
    dmc = p26[(p26["market"] == "MAIN") & (p26["group"].isin(["MT", "MC"]))]
    dgt = p26[p26["group"].isin(["MT", "GT"])]
    for y in H1_OUT + H5_OUT:
        run(rows, "Val e: MT vs MC", "DiD, treated x post | code + date (main board)", y, dmc,
            ["treated_post"], fe=["code", "date_s"])
        run(rows, "Val e: MT vs GT", "DiD, main x post | code + date (ST stocks)", y, dgt,
            ["main_post"], fe=["code", "date_s"])

    # (f) permutation, stock-level post-minus-pre changes, H1 and H5 outcomes and H2 k=1
    perm = []
    for y in H1_OUT + H5_OUT:
        perm.append(permutation(p26, stock_delta(p26, y), y, rng))
    delta1 = h2_delta(L26, ks=[1])[0][1]
    perm.append(permutation(p26, delta1, "lnvar_k1 (H2)", rng))
    pd.DataFrame(perm).to_csv(RESULTS / "permutation.csv", index=False)

    # (g) clean window: drop stocks whose ST status (st_daily) changed within 2026-01-05..2026-12-24
    w = status[(status["date_s"] >= SAMPLE[2026][0]) & (status["date_s"] <= SAMPLE[2026][1])]
    nun = w.groupby("code")["st_daily"].nunique()
    changed = set(nun[nun > 1].index)
    d = p26[~p26["code"].isin(changed)]
    for y in H1_OUT + H5_OUT:
        run(rows, "Val g: clean window", "Model A, drop stocks with ST change in window", y, d, ["st_main_post"])
    Lc = L26[~L26["code"].isin(changed)]
    h2_regs(rows, Lc, "Val g: clean window H2", "Model A on ln var, clean window", ks=[1, 10])
    pd.DataFrame([{"n_changed_codes": len(changed),
                   "changed_by_group": p26[p26["code"].isin(changed)].groupby("group")["code"].nunique().to_dict()}]
                 ).to_csv(RESULTS / "clean_window_counts.csv", index=False)

    # (h) unwinsorised outcomes
    for y, raw in [("abs_ret", "abs_ret"), ("range", "range"), ("rv_sqrt", "rv_sqrt"),
                   ("log_turnover", "log_turnover"), ("ln_amihud", "ln_amihud")]:
        run(rows, "Val h: unwinsorised", "Model A, raw (not winsorised)", raw, p26, ["st_main_post"])

    # (i) EXPLORATORY: pre-period size and price controls x post
    pre = p26[p26["post"] == 0]
    pm = pre.groupby("code").agg(lnmv_pre=("log_float_mv", "mean"), lnprice_pre=("lnclose", "mean"))
    d = p26.join(pm, on="code")
    d["lnmv_pre_post"] = d["lnmv_pre"] * d["post"]
    d["lnprice_pre_post"] = d["lnprice_pre"] * d["post"]
    for y in H1_OUT + H5_OUT:
        run(rows, "EXPLORATORY size/price", "Model A + pre-mean ln float MV x post + pre-mean ln price x post",
            y, d, ["st_main_post", "lnmv_pre_post", "lnprice_pre_post"])


def descriptives(p26):
    rows = []
    for (g, post), x in p26.groupby(["group", "post"]):
        for y in DESC_OUT:
            v = x[y].dropna()
            rows.append({"group": g, "period": "post" if post else "pre", "outcome": y,
                         "n_stockdays": len(v), "n_stocks": int(x.loc[v.index, "code"].nunique()),
                         "mean": v.mean(), "sd": v.std(ddof=1)})
    pd.DataFrame(rows).to_csv(RESULTS / "descriptives.csv", index=False)


def sample_counts(p26, p25, pfull, E26, F26, L26, drops=()):
    out = list(drops)
    for name, d in [("panel_2026 (matched)", p26), ("panel_2025 (placebo)", p25),
                    ("panel_full_2026 (MT/MC/GT/GC only)", pfull)]:
        for (g, post), x in d.groupby(["group", "post"]):
            out.append({"sample": name, "group": g, "period": "post" if post else "pre",
                        "quantity": "stock_days", "value": len(x)})
            out.append({"sample": name, "group": g, "period": "post" if post else "pre",
                        "quantity": "stocks", "value": int(x["code"].nunique())})
    for (g, post), x in p26.groupby(["group", "post"]):
        per = "post" if post else "pre"
        out += [
            {"sample": "panel_2026 (matched)", "group": g, "period": per, "quantity": "amihud_zero_dropped",
             "value": int((x["amihud"] == 0).sum())},
            {"sample": "panel_2026 (matched)", "group": g, "period": per, "quantity": "ex_date_days",
             "value": int(x["exdate"].astype(bool).sum())},
            {"sample": "panel_2026 (matched)", "group": g, "period": per, "quantity": "rv_sqrt_missing",
             "value": int(x["rv_sqrt"].isna().sum())},
        ]
    out.append({"sample": "panel_2026 (matched)", "group": "all", "period": "all", "quantity": "amihud_zero_dropped_total",
                "value": int((p26["amihud"] == 0).sum())})
    out.append({"sample": "panel_2026 (matched)", "group": "all", "period": "all", "quantity": "amihud_zero_share",
                "value": float((p26["amihud"] == 0).mean())})
    for (g, per), x in E26.groupby(["group", "period"]):
        out.append({"sample": "H3 events (|ret| >= 4.9%)", "group": g, "period": per, "quantity": "events_total",
                    "value": len(x)})
        out.append({"sample": "H3 events (|ret| >= 4.9%)", "group": g, "period": per, "quantity": "events_in_window",
                    "value": int(x["window_ok"].sum())})
    for (g, per), x in F26.groupby(["group", "period"]):
        out.append({"sample": "H4 triggers", "group": g, "period": per, "quantity": "triggers", "value": len(x)})
        out.append({"sample": "H4 triggers", "group": g, "period": per, "quantity": "reach_defined",
                    "value": int(x["reach"].notna().sum())})
    for g, x in L26.groupby("group"):
        out.append({"sample": "H2 stocks (both periods >= 40 days)", "group": g, "period": "all",
                    "quantity": "stocks", "value": int(x["code"].nunique())})
    pd.DataFrame(out).to_csv(RESULTS / "sample_counts.csv", index=False)


def daily_means(p26):
    dm = (p26.groupby(["date_s", "group"])
          .agg(n=("code", "size"), abs_ret=("abs_ret", "mean"), range=("range", "mean"),
               log_turnover=("log_turnover", "mean"))
          .reset_index().rename(columns={"date_s": "date"}))
    dm.to_csv(RESULTS / "daily_means.csv", index=False)


# ------------------------------------------------------------------ H3 validity (pre-specified checks) and exploratory splits
H3_OUT = ["y_on_w", "y_nd_w", "y_cum_w"]


def mt_tercile_codes(p26: pd.DataFrame) -> dict:
    """MT stocks split into terciles of the pre-period share of days closing at the limit (2026-01-05..07-03)."""
    pre = p26[(p26["date_s"] >= PRE_LIMIT_WINDOW[0]) & (p26["date_s"] <= PRE_LIMIT_WINDOW[1])]
    share = pre.groupby("code")["limit_close"].mean()
    mt_share = share[share.index.isin(p26.loc[p26["group"] == "MT", "code"]) & share.notna()]
    terc = pd.qcut(mt_share.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    return {t: set(terc[terc == t].index) for t in (1, 2, 3)}


def monthly_event_study(rows, waldrows, w, outcome, table, ref="06"):
    """STxMainxmonth dummies, reference June 2026; same FE and two-way clustering as Model A."""
    d = w.copy()
    d["mo"] = d["date_s"].str[5:7]
    cols = []
    for m in sorted(d["mo"].unique()):
        if m == ref:
            continue
        c = "mo_" + m
        d[c] = d["treated"] * d["main"] * (d["mo"] == m).astype(int)
        cols.append((c, m))
    leads = [c for c, m in cols if m < ref]
    need = list(dict.fromkeys([outcome] + [c for c, _ in cols] + FE_MAIN + CL_PAIR))
    sub = d[need].dropna()
    rhs = " + ".join(c for c, _ in cols)
    fit = pf.feols(f"{outcome} ~ {rhs} | {' + '.join(FE_MAIN)}", data=d.loc[sub.index],
                   vcov={"CRV1": "+".join(CL_PAIR)})
    fit1 = pf.feols(f"{outcome} ~ {rhs} | {' + '.join(FE_MAIN)}", data=d.loc[sub.index], vcov={"CRV1": "code"})
    coef, se, pv = fit.coef(), fit.se(), fit.pvalue()
    out = []
    for c, m in cols:
        out.append({"table": table, "outcome": outcome, "month": f"2026-{m}", "coef": float(coef[c]),
                    "se": float(se[c]), "p": float(pv[c]), "N": int(fit._N), "n_stocks": int(sub["code"].nunique()),
                    "n_events_treated_main": int(((d["treated"] * d["main"] == 1) & (d["mo"] == m)).loc[sub.index].sum())})
    out.append({"table": table, "outcome": outcome, "month": f"2026-{ref} (reference)", "coef": 0.0, "se": np.nan,
                "p": np.nan, "N": int(fit._N), "n_stocks": int(sub["code"].nunique()), "n_events_treated_main": np.nan})
    names = list(fit._coefnames)
    V = np.asarray(fit._vcov)
    w_eig, Q = np.linalg.eigh(V)
    Vp = (Q * np.clip(w_eig, 0, None)) @ Q.T
    idx = [names.index(c) for c in leads]
    b = np.array([coef[c] for c in leads])
    names1 = list(fit1._coefnames)
    V1 = np.asarray(fit1._vcov)
    idx1 = [names1.index(c) for c in leads]
    b1 = np.array([fit1.coef()[c] for c in leads])
    chi2_2 = wald_chi2(b, Vp[np.ix_(idx, idx)])
    chi2_1 = wald_chi2(b1, V1[np.ix_(idx1, idx1)])
    waldrows.append({"table": table, "outcome": outcome, "n_lead_months": len(leads),
                     "twoway_neg_eigs": int((w_eig < 0).sum()), "chi2_twoway_psd": chi2_2,
                     "p_twoway_psd": float(stats.chi2.sf(chi2_2, len(leads))), "chi2_oneway_code": chi2_1,
                     "p_oneway_code": float(stats.chi2.sf(chi2_1, len(leads))), "df": len(leads)})
    return out


def weekly_average_test(p26):
    """EXPLORATORY: average of weekly range_w coefficients, Jul-Aug vs Sep-Dec 2026 (weeks starting 2026-07-06..12-21;
    the week starting 2026-08-31 is counted in Jul-Aug). Refits the weekly STxMainxweek event study on the matched
    panel (same FE and clustering as event_study) and tests the averages with the CRV1 covariance (two-way, negative
    eigenvalues clipped) and the one-way code-clustered covariance."""
    x = p26.copy()
    dt = pd.to_datetime(x["date_s"])
    x["wk"] = (dt - pd.to_timedelta(dt.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    weeks = sorted(w for w in x["wk"].unique() if w != REF_WEEK)
    cols = {w: "wk_" + w.replace("-", "") for w in weeks}
    for w in weeks:
        x[cols[w]] = x["treated"] * x["main"] * (x["wk"] == w).astype(int)
    need = list(dict.fromkeys(["range_w"] + list(cols.values()) + FE_MAIN + CL_PAIR))
    sub = x[need].dropna()
    rhs = " + ".join(cols.values())
    fit = pf.feols(f"range_w ~ {rhs} | {' + '.join(FE_MAIN)}", data=x.loc[sub.index],
                   vcov={"CRV1": "+".join(CL_PAIR)})
    fit1 = pf.feols(f"range_w ~ {rhs} | {' + '.join(FE_MAIN)}", data=x.loc[sub.index], vcov={"CRV1": "code"})
    names, names1 = list(fit._coefnames), list(fit1._coefnames)
    coef = fit.coef()
    b = np.array([coef[nm] for nm in names])
    V = np.asarray(fit._vcov)
    w_eig, Q = np.linalg.eigh(V)
    Vp = (Q * np.clip(w_eig, 0, None)) @ Q.T
    V1 = np.asarray(fit1._vcov)

    def vec(nms, plus, minus):
        c = np.zeros(len(nms))
        for w in plus:
            c[nms.index(cols[w])] += 1 / len(plus)
        for w in minus:
            c[nms.index(cols[w])] -= 1 / len(minus)
        return c

    ja = [w for w in weeks if "2026-07-01" <= w <= "2026-08-31"]
    sd = [w for w in weeks if w >= "2026-09-01"]
    es = pd.read_csv(RESULTS / "event_study.csv")
    es = es[es["outcome"] == "range_w"].set_index("week_start")["coef"]
    out = []
    for lab, plus, minus in [("post weeks Jul-Aug 2026", ja, []), ("post weeks Sep-Dec 2026", sd, []),
                             ("difference Sep-Dec minus Jul-Aug", sd, ja)]:
        c = vec(names, plus, minus)
        c1 = vec(names1, plus, minus)
        est = float(c @ b)
        var = float(c @ Vp @ c)
        chi2 = est ** 2 / var if var > 0 else np.nan
        var1 = float(c1 @ V1 @ c1)
        chi2_1 = est ** 2 / var1 if var1 > 0 else np.nan
        csv_mean = float(es.loc[plus].mean() - (es.loc[minus].mean() if minus else 0.0))
        out.append({"window": lab, "n_weeks": len(plus) if not minus else np.nan, "mean_weekly_coef": est,
                    "se": np.sqrt(var), "p": float(stats.chi2.sf(chi2, 1)) if np.isfinite(chi2) else np.nan,
                    "se_oneway_code": np.sqrt(var1), "p_oneway_code": float(stats.chi2.sf(chi2_1, 1)) if np.isfinite(chi2_1) else np.nan,
                    "mean_in_event_study_csv": csv_mean, "twoway_neg_eigs": int((w_eig < 0).sum()),
                    "label": "EXPLORATORY"})
    return pd.DataFrame(out)


def h3_validity(rows, p26, pfull, status, rng, E26):
    start = len(rows)
    w = E26[E26["window_ok"]].copy()
    perm_rows, es_rows, es_wald, extra_counts = [], [], [], []

    # (0) unwinsorised outcomes (check against the winsorised main specification)
    for y in ["y_on", "y_nd", "y_cum"]:
        run(rows, "H3 check: unwinsorised", "Model A, raw outcome (not winsorised)", y, w, ["st_main_post"])

    # (a) drop 10 Apr - 3 Jul 2026: events whose day t or any of t+1..t+5 falls in the window
    def in_drop(col):
        return (w[col] >= DROP_WINDOW[0]) & (w[col] <= DROP_WINDOW[1])
    drop = in_drop("date_s")
    for h in range(1, 6):
        drop |= in_drop(f"date_{h}")
    wa = w[~drop]
    for y in H3_OUT:
        run(rows, "H3 val a: drop anticipation", "Model A, events with t..t+5 outside 2026-04-10..07-03", y, wa,
            ["st_main_post"])

    # (b) full unmatched controls (panel_full_2026, OTHER excluded); winsorised on its own window-ok sample
    wf = h3_events(pfull)
    wf = wf[wf["window_ok"]]
    for y in H3_OUT:
        run(rows, "H3 val b: full controls", "Model A, panel_full_2026", y, wf, ["st_main_post"])

    # (c) MT vs MC (main board) and (d) MT vs GT (ST stocks only) double differences
    dmc = w[(w["market"] == "MAIN") & w["group"].isin(["MT", "MC"])]
    dgt = w[w["group"].isin(["MT", "GT"])]
    for y in H3_OUT:
        run(rows, "H3 val c: MT vs MC", "DiD, treated x post | code + date (main board)", y, dmc, ["treated_post"],
            fe=["code", "date_s"])
        run(rows, "H3 val d: MT vs GT", "DiD, main x post | code + date (ST stocks)", y, dgt, ["main_post"],
            fe=["code", "date_s"])

    # (e) permutation of MT/GT labels among ST stocks, stock-level post-minus-pre mean changes, 1,000 draws
    for y in H3_OUT:
        perm_rows.append(permutation(w, stock_delta(w, y), y, rng))
    pd.DataFrame(perm_rows).to_csv(RESULTS / "h3_permutation.csv", index=False)

    # (f) clean window: drop stocks whose st_daily changed within 2026-01-05..12-24 (status from unfiltered file)
    st = status[(status["date_s"] >= SAMPLE[2026][0]) & (status["date_s"] <= SAMPLE[2026][1])]
    nun = st.groupby("code")["st_daily"].nunique()
    changed = set(nun[nun > 1].index)
    wc = w[~w["code"].isin(changed)]
    for y in H3_OUT:
        run(rows, "H3 val f: clean window", "Model A, drop stocks with ST change in window", y, wc, ["st_main_post"])

    # (h) heterogeneity: MT *ST vs ST (event-day stype; controls unchanged)
    for label, keep in (("*ST only", "*ST"), ("ST only", "ST")):
        d = w[~((w["group"] == "MT") & (w["stype"] != keep))]
        for y in H3_OUT:
            run(rows, f"H3 het MT {label}", "Model A, MT restricted to event-day stype", y, d, ["st_main_post"],
                stype_kept=keep)
    # heterogeneity: MT terciles of pre-period limit-close share (controls unchanged)
    for t, codes in mt_tercile_codes(p26).items():
        d = w[(w["group"] != "MT") | w["code"].isin(codes)]
        for y in H3_OUT:
            run(rows, f"H3 het MT tercile {t}", "Model A, MT tercile of pre-period limit-close share", y, d,
                ["st_main_post"], tercile=t)
    # heterogeneity: up versus down events
    for dirn in ("up", "down"):
        d = w[w["direction"] == dirn]
        for y in H3_OUT:
            run(rows, f"H3 het {dirn} events", "Model A on events of one direction (sign-coded outcome)", y, d,
                ["st_main_post"], direction=dirn)

    # monthly event study for y_on, reference June 2026, pre-lead test Jan-May
    es_rows += monthly_event_study(rows, es_wald, w, "y_on_w", "H3 event study (monthly)")
    pd.DataFrame(es_rows).to_csv(RESULTS / "h3_event_study_monthly.csv", index=False)
    pd.DataFrame(es_wald).to_csv(RESULTS / "h3_event_study_monthly_wald.csv", index=False)

    # EXPLORATORY: y_on excluding events that closed at the applicable limit, and limit-closing events only
    lc = ((w["hit_up"] == 1) | (w["hit_dn"] == 1))
    for y in ["y_on_w"]:
        run(rows, "H3 explor: excl limit-close events", "EXPLORATORY Model A, events not closing at applicable limit",
            y, w[~lc], ["st_main_post"])
        run(rows, "H3 explor: limit-close events only", "EXPLORATORY Model A, events closing at applicable limit",
            y, w[lc], ["st_main_post"])

    # event counts behind the validity checks
    cnt = (w.assign(limit_close_day=lc.astype(int))
           .groupby(["group", "period", "direction", "limit_close_day"]).size().rename("events").reset_index())
    cnt.to_csv(RESULTS / "h3_validity_counts.csv", index=False)

    # EXPLORATORY: average weekly event-study coefficient of range_w, July-August vs September-December
    avg = weekly_average_test(p26)
    avg.to_csv(RESULTS / "exploratory_range_weekly_averages.csv", index=False)

    pd.DataFrame(rows[start:]).to_csv(RESULTS / "h3_validity.csv", index=False)


# ------------------------------------------------------------------ H4 block: primary, variants, validity
H4_VARIANTS = [
    ("H4", "primary", True, True, "H4 primary: symmetric level + already-reached exclusion"),
    ("H4 variant a", "a_original", False, False, "original: 4.9% of prev close, no exclusion"),
    ("H4 variant b", "b_level_no_exclusion", True, False, "symmetric level, no exclusion"),
    ("H4 variant c", "c_exclusion_no_rounding", False, True, "4.9% level with exclusion, no rounding fix"),
]


def h4_block(rows, p26, intr, status, rng):
    """Returns the PRIMARY trigger frame restricted to the analysis sample (kept)."""
    start = len(rows)
    frames, cnt = {}, []
    for table, name, lvl, exc, desc in H4_VARIANTS:
        Fv = h4_triggers(intr, p26, level=lvl, exclude=exc)
        frames[name] = Fv
        K = Fv[Fv["kept"]]
        Kr = K[K["reach"].notna()].copy()
        run(rows, table, f"Model A (LPM) on trigger sample: {desc}", "reach", Kr, ["st_main_post"])
        run(rows, table + " trigger-bar FE" if table != "H4" else "H4 exploratory",
            f"Model A + trigger-bar FE (EXPLORATORY): {desc}", "reach", Kr, ["st_main_post"],
            fe=FE_MAIN + ["trig_time"])
        g = Fv.groupby(["group", "period", "direction"])
        t = g.agg(triggers_all=("reach", "size"), pre_reached_dropped=("pre_reached", "sum"),
                  kept=("kept", "sum")).reset_index()
        r = (Kr.groupby(["group", "period", "direction"])
             .agg(reach_n=("reach", "count"), reach_rate=("reach", "mean")).reset_index())
        t = t.merge(r, on=["group", "period", "direction"], how="left")
        t.insert(0, "variant", name)
        cnt.append(t)
    pd.concat(cnt).to_csv(RESULTS / "h4_variant_counts.csv", index=False)
    F = frames["primary"]
    F[F["kept"]].groupby(["group", "period", "direction"]).agg(
        triggers=("reach", "size"), reach_rate=("reach", "mean"), reach_n=("reach", "count")
    ).reset_index().to_csv(RESULTS / "h4_triggers.csv", index=False)
    Fr = F[F["kept"] & F["reach"].notna()].copy()

    # (a) drop anticipation: trigger date in 2026-04-10..07-03 removed
    da = Fr[~((Fr["date_s"] >= DROP_WINDOW[0]) & (Fr["date_s"] <= DROP_WINDOW[1]))]
    run(rows, "H4 val a: drop anticipation", "Model A, triggers outside 2026-04-10..07-03", "reach", da,
        ["st_main_post"])
    # MT vs MC (main board) and MT vs GT (ST stocks)
    dmc = Fr[(Fr["market"] == "MAIN") & Fr["group"].isin(["MT", "MC"])]
    run(rows, "H4 val MT vs MC", "DiD, treated x post | code + date (main board)", "reach", dmc, ["treated_post"],
        fe=["code", "date_s"])
    dgt = Fr[Fr["group"].isin(["MT", "GT"])]
    run(rows, "H4 val MT vs GT", "DiD, main x post | code + date (ST stocks)", "reach", dgt, ["main_post"],
        fe=["code", "date_s"])
    # clean window (same rule as H3)
    st = status[(status["date_s"] >= SAMPLE[2026][0]) & (status["date_s"] <= SAMPLE[2026][1])]
    nun = st.groupby("code")["st_daily"].nunique()
    changed = set(nun[nun > 1].index)
    run(rows, "H4 val clean window", "Model A, drop stocks with ST change in window", "reach",
        Fr[~Fr["code"].isin(changed)], ["st_main_post"])
    # permutation of MT/GT labels, stock-level post-minus-pre mean change of reach
    perm = permutation(Fr, stock_delta(Fr, "reach"), "reach", rng)
    pd.DataFrame([perm]).to_csv(RESULTS / "h4_permutation.csv", index=False)
    pd.DataFrame(rows[start:]).to_csv(RESULTS / "h4_validity.csv", index=False)
    return F


if __name__ == "__main__":
    main()
