"""Stage 10 (revision plan A5): monthly event studies, pre-trend and July-August vs September-December tests,
and HonestDiD sensitivity for the ST price-limit reform (2026 matched sample).

Run from the repository root:
    R_LIBS=<dir with HonestDiD 0.2.6> python3 code/10_eventstudy.py

Installing the R side (once, outside the repository; R 4.3.3 as in docs/revision_plan.md):
    export R_LIBS=<dir>
    Rscript -e 'options(repos=c(CRAN="https://packagemanager.posit.co/cran/2025-03-01"));
                install.packages("remotes", lib=Sys.getenv("R_LIBS"))'
    Rscript -e 'remotes::install_version("HonestDiD", version="0.2.6", lib=Sys.getenv("R_LIBS"),
                repos="https://packagemanager.posit.co/cran/2025-03-01")'
The snapshot of 1 March 2025 resolves CVXR to 1.0.15, the version used for the results. The current HonestDiD
release does not run on the synthetic check input, so the pinned version is required; the script checks it.
R_LIBS is read by code/10_honest.R (colon-separated library paths).

Inputs: code/05_analysis.py (imported by path: load_panel, prep, h3_events, rounded_limits, winsor, wald_chi2,
CAL_IDX, FE_MAIN, CL_PAIR), data/panel_2026.parquet, data/rv_daily_2026.parquet.

Specification (A5, fixed in docs/revision_plan.md)
  * Model: outcome ~ treated x main x month dummies | code + main x date + treated x date. The months are
    Jan-Dec 2026; the reference is June, which includes 1-3 July (the last pre-reform days). Five pre (Jan-May)
    and six post (Jul-Dec) coefficients. Two-way CRV1 (stock and date) as the reported SE and the figure
    intervals (95%); one-way CRV1 by stock for the covariance used in tests and HonestDiD.
  * Outcomes: y_on_w (H3 event sample, window_ok, month of event date); C1 and C2 (A3 definitions on all
    stock-days with a valid ON(t+1)); |r| (abs_ret_w), range (range_w), RV (rv_sqrt_w), limit close.
    C1 = 1(event) * sign(r_t) * ON(t+1), C2 = sign(r_t) * ON(t+1), ON winsorised at 1/99% first. The event
    indicator uses the primary H3 rule ("level") in code/05_analysis.py.
  * Pre-trend tests: joint Wald on the five lead coefficients with one-way, two-way raw and two-way
    eigenvalue-clipped covariance matrices.
  * mean(Jul-Aug) = mean(Sep-Dec): contrast on the monthly coefficients, z test with the one-way and clipped
    two-way covariances.
  * HonestDiD (Rambachan and Roth, 2023): code/10_honest.R, relative magnitudes (Mbar = 0 to 2, widened up to 64
    only when an interval has not yet covered zero; breakdown Mbar by bisection) and smoothness
    (M = 0 to 0.5 SE(target) in five steps); targets July-December mean and July alone.

Options: --plot-only redraws the figures from results/rev_event_monthly.csv without re-estimating.

Outputs (results/)
  rev_event_monthly.csv        monthly coefficients, SEs, 95% intervals, p-values, N (one row per month per outcome)
  rev_event_monthly_vcov.csv   11 x 11 covariance matrices per outcome (one-way, two-way raw, two-way clipped)
  rev_event_tests.csv          pre-trend Wald tests; mean(Jul-Aug) vs mean(Sep-Dec) contrast
  rev_honest_input.csv         HonestDiD input written for code/10_honest.R (beta and one-way covariance)
  rev_honest.csv               HonestDiD output (written by code/10_honest.R)
  rev_fig_event_<name>.png     event-study figures, 300 dpi
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"  # at most two threads

import importlib.util  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyfixest as pf  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("analysis05", ROOT / "code" / "05_analysis.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

REF = "06"
MONTHS = [f"{m:02d}" for m in range(1, 13)]
COEF_MONTHS = [m for m in MONTHS if m != REF]          # 11 coefficients: Jan-May, Jul-Dec
PRE = [m for m in COEF_MONTHS if m < REF]               # 5
POST = [m for m in COEF_MONTHS if m > REF]              # 6
JUL_AUG = ["07", "08"]
SEP_DEC = ["09", "10", "11", "12"]
MONTH_LABEL = {m: pd.Timestamp(2026, int(m), 1).strftime("%b") for m in MONTHS}

# name, kind, label for axis, file stub
OUTCOMES = [
    ("y_on_w", "event", "Overnight carry-over, event days (signed, %)", "y_on_w"),
    ("c1", "day", "C1: event-day carry-over (signed, %)", "c1"),
    ("c2", "day", "C2: signed overnight return (%)", "c2"),
    ("abs_ret_w", "day", "|daily return| (%)", "abs_ret"),
    ("range_w", "day", "Intraday range (%)", "range"),
    ("rv_sqrt_w", "day", "Daytime realised volatility (%)", "rv"),
    ("limit_close", "day", "Closes at the price limit (probability)", "limit_close"),
]

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e3e3e3"


# ------------------------------------------------------------------ data
def load_inputs():
    rv = pd.read_parquet(an.DATA / "rv_daily_2026.parquet")
    rv["code"] = rv["code"].astype(str)
    rv["date_s"] = pd.to_datetime(rv["date"]).dt.strftime("%Y-%m-%d")
    rv["rv_sqrt"] = np.sqrt(rv["rv_off"])
    rv = rv[["code", "date_s", "rv_sqrt"]].drop_duplicates(["code", "date_s"])
    raw26 = an.load_panel("panel_2026")
    p26 = an.prep(raw26, 2026, rv)
    return p26


def month_label(date_s: pd.Series) -> pd.Series:
    """Calendar month; 1-3 July are folded into the June reference."""
    m = date_s.str[5:7]
    return m.where(~date_s.between("2026-07-01", "2026-07-03"), REF)


def add_c_outcomes(p26: pd.DataFrame) -> pd.DataFrame:
    """C1, C2 (A3) on all stock-days with a valid ON(t+1): same period, t+1 bar present, t+1 not an ex-date."""
    p = p26.copy()
    p["cal"] = p["date_s"].map(an.CAL_IDX)
    if p["cal"].isna().any():
        raise ValueError("panel dates not on the trading calendar")
    nxt = p[["code", "cal", "open", "exdate", "post", "date_s"]].copy()
    nxt["cal"] = nxt["cal"] - 1
    nxt = nxt.rename(columns={"open": "open_1", "exdate": "exd_1", "post": "post_1", "date_s": "date_1"})
    if p.duplicated(["code", "cal"]).any():
        raise ValueError("duplicate stock-days in panel")
    m = p[["code", "cal"]].merge(nxt, on=["code", "cal"], how="left")  # order preserved
    for c in ["open_1", "exd_1", "post_1", "date_1"]:
        p[c] = m[c].values
    ex1 = p["exd_1"].fillna(True).astype(bool)
    valid = p["date_1"].notna() & (p["post_1"] == p["post"]) & (~ex1)
    on = 100 * np.log(p["open_1"] / p["close"])
    valid &= on.notna() & np.isfinite(on)
    on_w = pd.Series(np.nan, index=p.index)
    on_w[valid] = an.winsor(on[valid]).values
    p["on_valid"] = valid.astype(int)
    p["on_w"] = on_w

    # event indicator: primary H3 selection rule ("level"), evaluated on every stock-day
    simple = 100 * np.expm1(p["ret"] / 100)
    big = (simple.abs() >= 4.9).values
    r5u, r5d = an.rounded_limits(p["prev_close"].values)
    ex = p["exdate"].fillna(False).astype(bool).values
    close = p["close"].values
    at_limit = (~ex) & ((close >= r5u - 1e-9) | (close <= r5d + 1e-9))
    event = big | at_limit
    p["event"] = event.astype(int)

    sign = np.sign(p["ret"])
    c2 = sign * on_w
    p["c2"] = c2.where(valid)
    p["c1"] = (p["event"] * c2).where(valid)
    p["mo"] = month_label(p["date_s"])
    return p


def check_against_plan(p: pd.DataFrame, E26: pd.DataFrame):
    mt = p[p["group"] == "MT"]
    n_pre = int(((mt["on_valid"] == 1) & (mt["post"] == 0)).sum())
    n_post = int(((mt["on_valid"] == 1) & (mt["post"] == 1)).sum())
    print(f"MT valid C-sample stock-days: pre {n_pre}, post {n_post} (revision plan: 11,773 / 17,133)")
    n_ev = int(p["event"].sum())
    print(f"event stock-days: {n_ev}; h3_events rows: {len(E26)} (must match)")
    if n_ev != len(E26):
        raise ValueError("event selection does not match h3_events")


def event_sample(p_raw: pd.DataFrame) -> pd.DataFrame:
    E = an.h3_events(p_raw)
    E = E[E["window_ok"]].copy()
    E["mo"] = month_label(E["date_s"])
    return E


# ------------------------------------------------------------------ regression
def monthly_fit(d: pd.DataFrame, y: str):
    d = d.copy()
    cols = []
    for m in COEF_MONTHS:
        c = f"mo_{m}"
        d[c] = (d["treated"] * d["main"] * (d["mo"] == m)).astype(int)
        if d[c].sum() == 0:
            raise ValueError(f"{y}: no treated x main observations in month {m}")
        cols.append(c)
    rhs = " + ".join(cols)
    need = list(dict.fromkeys([y] + cols + an.FE_MAIN + an.CL_PAIR))
    sub = d[need].dropna()
    fit2 = pf.feols(f"{y} ~ {rhs} | {' + '.join(an.FE_MAIN)}", data=d.loc[sub.index],
                    vcov={"CRV1": "+".join(an.CL_PAIR)})
    fit1 = pf.feols(f"{y} ~ {rhs} | {' + '.join(an.FE_MAIN)}", data=d.loc[sub.index], vcov={"CRV1": "code"})
    names = list(fit2._coefnames)
    order = [names.index(c) for c in cols]
    b = np.asarray(fit2.coef())[order]
    se2 = np.asarray(fit2.se())[order]
    p2 = np.asarray(fit2.pvalue())[order]
    V2 = np.asarray(fit2._vcov)[np.ix_(order, order)]
    names1 = list(fit1._coefnames)
    order1 = [names1.index(c) for c in cols]
    V1 = np.asarray(fit1._vcov)[np.ix_(order1, order1)]
    tm = d.loc[sub.index]
    n_tm = {m: int(((tm["treated"] * tm["main"] == 1) & (tm["mo"] == m)).sum()) for m in COEF_MONTHS}
    return {"b": b, "se2": se2, "p2": p2, "V2": V2, "V1": V1, "N": int(fit2._N),
            "n_stocks": int(sub["code"].nunique()), "n_tm": n_tm}


def psd_clip(V: np.ndarray):
    w, Q = np.linalg.eigh(V)
    neg = int((w < 0).sum())
    return (Q * np.clip(w, 0, None)) @ Q.T, neg


def wald(b, V):
    chi2 = an.wald_chi2(b, V)
    return chi2, float(stats.chi2.sf(chi2, len(b)))


def contrast(b, V, w):
    est = float(w @ b)
    var = float(w @ V @ w)
    if var <= 0:
        return est, np.nan, np.nan, np.nan
    se = np.sqrt(var)
    z = est / se
    return est, se, z, float(2 * stats.norm.sf(abs(z)))


def idx(months):
    return [COEF_MONTHS.index(m) for m in months]


# ------------------------------------------------------------------ main steps
def run_monthly(samples):
    monthly, vcov_rows, test_rows, fits = [], [], [], {}
    for name, kind, label, stub in OUTCOMES:
        d = samples[name]["data"]
        y = samples[name]["y"]
        f = monthly_fit(d, y)
        fits[name] = f
        b, V1 = f["b"], f["V1"]
        V2c, neg = psd_clip(f["V2"])
        for i, m in enumerate(COEF_MONTHS):
            monthly.append({"outcome": name, "month": f"2026-{m}", "label": MONTH_LABEL[m], "is_reference": False,
                            "coef": b[i], "se_twoway": f["se2"][i], "ci95_lo": b[i] - 1.96 * f["se2"][i],
                            "ci95_hi": b[i] + 1.96 * f["se2"][i], "p_twoway": f["p2"][i],
                            "se_oneway_stock": float(np.sqrt(V1[i, i])), "N": f["N"], "n_stocks": f["n_stocks"],
                            "n_treated_main_obs": f["n_tm"][m], "sample": samples[name]["sample"]})
        monthly.append({"outcome": name, "month": f"2026-{REF}", "label": MONTH_LABEL[REF] + " (ref.)",
                        "is_reference": True, "coef": 0.0, "se_twoway": np.nan, "ci95_lo": np.nan,
                        "ci95_hi": np.nan, "p_twoway": np.nan, "se_oneway_stock": np.nan, "N": f["N"],
                        "n_stocks": f["n_stocks"], "n_treated_main_obs": np.nan,
                        "sample": samples[name]["sample"]})
        for i, mi in enumerate(COEF_MONTHS):
            for j, mj in enumerate(COEF_MONTHS):
                vcov_rows.append({"outcome": name, "row_month": f"2026-{mi}", "col_month": f"2026-{mj}",
                                  "cov_oneway_stock": f["V1"][i, j], "cov_twoway_raw": f["V2"][i, j],
                                  "cov_twoway_psd": V2c[i, j]})
        # pre-trend joint tests on the five lead coefficients
        pi = idx(PRE)
        V1p = V1[np.ix_(pi, pi)]
        V2p = f["V2"][np.ix_(pi, pi)]
        V2cp = V2c[np.ix_(pi, pi)]
        for cov_name, V in [("one_way_stock", V1p), ("two_way_raw", V2p), ("two_way_psd_clipped", V2cp)]:
            chi2, p = wald(b[pi], V)
            test_rows.append({"outcome": name, "test": "pre-trend joint Wald (Jan-May = 0)", "covariance": cov_name,
                              "statistic": chi2, "df": len(pi), "p_value": p, "estimate": np.nan, "se": np.nan,
                              "z": np.nan, "twoway_neg_eigs": neg})
        # mean(Jul-Aug) = mean(Sep-Dec)
        w = np.zeros(len(COEF_MONTHS))
        w[idx(JUL_AUG)] = 1 / len(JUL_AUG)
        w[idx(SEP_DEC)] = -1 / len(SEP_DEC)
        for cov_name, V in [("one_way_stock", V1), ("two_way_psd_clipped", V2c)]:
            est, se, z, p = contrast(b, V, w)
            test_rows.append({"outcome": name, "test": "mean(Jul-Aug) - mean(Sep-Dec) = 0", "covariance": cov_name,
                              "statistic": np.nan, "df": 1, "p_value": p, "estimate": est, "se": se, "z": z,
                              "twoway_neg_eigs": neg})
        est_ja = float(np.mean(b[idx(JUL_AUG)]))
        est_sd = float(np.mean(b[idx(SEP_DEC)]))
        print(f"{name}: mean Jul-Aug {est_ja:.4f}, mean Sep-Dec {est_sd:.4f}, "
              f"pre-trend p: one-way {test_rows[-5]['p_value']:.4g}, two-way clipped {test_rows[-3]['p_value']:.4g}, "
              f"two-way neg eigs {neg}")
    pd.DataFrame(monthly).to_csv(RESULTS / "rev_event_monthly.csv", index=False)
    pd.DataFrame(vcov_rows).to_csv(RESULTS / "rev_event_monthly_vcov.csv", index=False)
    pd.DataFrame(test_rows).to_csv(RESULTS / "rev_event_tests.csv", index=False)
    return fits


def honest_input(fits):
    rows = []
    for name, _, _, _ in OUTCOMES:
        f = fits[name]
        for i, b in enumerate(f["b"]):
            rows.append({"outcome": name, "kind": "beta", "i": i + 1, "j": 0, "value": b})
        for i in range(len(COEF_MONTHS)):
            for j in range(len(COEF_MONTHS)):
                rows.append({"outcome": name, "kind": "sigma", "i": i + 1, "j": j + 1, "value": f["V1"][i, j]})
    path = RESULTS / "rev_honest_input.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_honest(inp_path: Path):
    """One Rscript per outcome, two at a time (thread limit). Partial files are concatenated in OUTCOMES order."""
    if not os.environ.get("R_LIBS"):
        raise SystemExit("R_LIBS is not set: point it at the library holding HonestDiD 0.2.6 (see the header)")
    from concurrent.futures import ThreadPoolExecutor
    import tempfile

    script = str(ROOT / "code" / "10_honest.R")
    names = [o[0] for o in OUTCOMES]
    with tempfile.TemporaryDirectory() as td:
        def one(name):
            part = Path(td) / f"{name}.csv"
            subprocess.run(["Rscript", script, str(inp_path), str(part), name], check=True, env=os.environ,
                           cwd=str(ROOT))
            return pd.read_csv(part)

        with ThreadPoolExecutor(max_workers=2) as ex:
            parts = list(ex.map(one, names))
    h = pd.concat(parts, ignore_index=True)
    out = RESULTS / "rev_honest.csv"
    h.to_csv(out, index=False)
    bd = h[h["analysis"] == "breakdown_Mbar"]
    print(bd[["outcome", "target", "value"]].to_string(index=False))
    return out


def plot(monthly: pd.DataFrame):
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    for name, kind, label, stub in OUTCOMES:
        m = monthly[monthly["outcome"] == name].copy()
        x = np.arange(len(MONTHS))
        pos = {mm: i for i, mm in enumerate(MONTHS)}
        fig, ax = plt.subplots(figsize=(6.3, 3.4), dpi=300)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(pos[REF] + 0.5, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        est = m[~m["is_reference"]]
        xs = np.array([pos[mo[-2:]] for mo in est["month"]])
        ax.errorbar(xs, est["coef"], yerr=1.96 * est["se_twoway"], fmt="o", ms=5, color=BLUE,
                    elinewidth=1.2, capsize=0, markeredgecolor="white", markeredgewidth=0.8)
        ax.plot([pos[REF]], [0.0], marker="o", ms=5, mfc="white", mec=INK, mew=1.0, ls="none")
        ax.set_xticks(x)
        ax.set_xticklabels([MONTH_LABEL[mm] for mm in MONTHS])
        ax.set_xlim(-0.6, len(MONTHS) - 0.4)
        ax.set_ylabel(label)
        ax.text(pos[REF] + 0.6, ax.get_ylim()[1], "6 July reform", color=MUTED, fontsize=8, va="top", ha="left")
        ax.set_title("Monthly ST x main coefficients, reference June 2026", fontsize=9, loc="left")
        fig.text(0.01, 0.01, "Markers: monthly coefficients. Bars: 95% intervals (two-way CRV1). "
                 "Hollow: reference month (June, incl. 1-3 July).", fontsize=6.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(RESULTS / f"rev_fig_event_{stub}.png", dpi=300)
        plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    if "--plot-only" in sys.argv:  # redraw the figures from the saved monthly table
        plot(pd.read_csv(RESULTS / "rev_event_monthly.csv"))
        return
    p_raw = load_inputs()
    E_all = an.h3_events(p_raw)  # on the untouched panel: h3_events builds its own date_h/post_h columns
    p26 = add_c_outcomes(p_raw)
    check_against_plan(p26, E_all)
    E26 = event_sample(p_raw)

    days = p26.copy()
    days["treated_main"] = days["treated"] * days["main"]
    samples = {}
    for name, kind, _, _ in OUTCOMES:
        if kind == "event":
            samples[name] = {"data": E26, "y": "y_on_w", "sample": "H3 event days, window_ok"}
        elif name in ("c1", "c2"):
            d = days[days["on_valid"] == 1]
            samples[name] = {"data": d, "y": name, "sample": "stock-days with valid ON(t+1)"}
        else:
            samples[name] = {"data": days, "y": name, "sample": "all matched stock-days"}

    fits = run_monthly(samples)
    inp = honest_input(fits)
    monthly = pd.read_csv(RESULTS / "rev_event_monthly.csv")
    plot(monthly)
    run_honest(inp)


if __name__ == "__main__":
    sys.exit(main())
