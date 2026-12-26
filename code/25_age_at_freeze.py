"""Stage 25 (revision 5): warning age fixed at the freeze date.

Run from the repository root (OMP_NUM_THREADS is set to 1 inside the script):
    python3 code/25_age_at_freeze.py                  (all three parts, in this order)
    python3 code/25_age_at_freeze.py --part counts    (only results/rev5_age_counts.csv)
    python3 code/25_age_at_freeze.py --part refit     (rev5_age_ddd.csv and rev5_age_means.csv, plus the counts)

Problem addressed
  The warning age of stage 22 (age_of) uses the actual warning history after the event: a stock whose warning was
  removed keeps counting from the start of its last spell, but a stock warned again after the event is reset to the
  start of the new spell. Conditioning on that later history is a post-treatment selection.

Definition in this stage ("with_age_at_freeze")
  before the event: the age of stage 22, unchanged (age_of).
  from the event on: start = start of the merged spell that covers the freeze date b["freeze"]. If no merged spell
    covers the freeze date, the last spell starting on or before the freeze date is used (counted as a fallback).
    If there is none, the age is undefined (counted). Age = trading days from that start on the patched calendar,
    with the same sentinels and bins as age_of (censored at the first date of the spell file, ambiguous before the
    calendar, bins 0-20, 21-40, 41-60, 61-120, >120).

Outputs (results/)
  rev5_age_counts.csv   per year and group: stocks with a post-event panel day; of these, interrupted stocks, reset
                        stocks and reset stock-days (current definition: a post-event day whose spell start is later
                        than the freeze date); open-spell days at the first date of the spell file; fallback and
                        undefined frozen starts.
  rev5_age_ddd.csv      same layout as rev3_age_ddd.csv. Versions: baseline (no age controls), with_age_bins (the
                        stage 22 age, reproduced; must equal rev3_age_ddd.csv to 1e-8), with_age_at_freeze.
  rev5_age_means.csv    same layout as rev3_age_means.csv for with_age_bins (reproduced) and with_age_at_freeze.

The regressions, frames, controls, clustering and summary rows are those of stage 22 step_age: outcomes limit_close,
y_on_all_w and C1; years 2021-2026 (placebo 2021-2025, reform 2026); Y18.between_row for the summary.
Stage 22 and stage 18 are loaded by file path and their functions are reused unchanged.
"""
import argparse
import bisect
import importlib.util
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M22 = _load("stage22_for_25", "22_years_sensitivity.py")   # main() is guarded; import has no side effects
Y18 = M22.Y18
REFORM = M22.REFORM
PLACEBO = list(M22.PLACEBO)
YEARS = list(M22.YEARS)                                    # 2026, then 2021-2025
YEARS_SORTED = sorted(YEARS)
CENSORED, AMBIG = M22.CENSORED, M22.AMBIG
BIN_ORDER = M22.BIN_ORDER
BIN_DUMMY = M22.BIN_DUMMY
OUTS = ["limit_close", "y_on_all_w", "C1"]
VERSIONS_NEW = ["with_age_bins", "with_age_at_freeze"]
TOL = 1e-8


def save(df, name):
    path = RESULTS / name
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({len(df)} rows)", flush=True)


def check(cond, msg):
    M22.check(cond, msg)


# ------------------------------------------------------------------ spells and freeze start
def covering(iv, d):
    """Start of the merged spell that covers day d, or None."""
    for a, b in iv:
        if a <= d <= b:
            return a
    return None


def current_hit(iv, d, ev):
    """Spell start used by the current age_of (stage 22) for day d: covering spell; after the event, the last spell
    starting on or before d; before the event with no covering spell, none (age undefined)."""
    hit = covering(iv, d)
    if hit is not None:
        return hit
    if d < ev:
        return None
    starts = [a for a, _ in iv if a <= d]
    return starts[-1] if starts else None


def frozen_start(iv, fr):
    """Start used from the event on in the new version: the spell covering the freeze date; else the last spell
    starting on or before the freeze date (how = fallback); else none."""
    a = covering(iv, fr)
    if a is not None:
        return a, "covering"
    starts = [a for a, _ in iv if a <= fr]
    if starts:
        return starts[-1], "fallback"
    return None, "none"


def hit_to_age(hit, d, begin):
    """Same sentinels and index arithmetic as the tail of stage 22 age_of, for a given spell start."""
    cal, idx = M22.AGE_CAL, M22.AGE_IDX
    if hit == begin:
        return CENSORED
    i_d = idx[d]
    if hit < cal[0]:
        return CENSORED if i_d >= 120 else AMBIG
    return float(i_d - bisect.bisect_left(cal, hit))


def age_fixed(iv, d, ev, begin, fr):
    """New version: stage 22 age before the event; from the event on, the age from the frozen start."""
    if d < ev:
        return M22.age_of(iv, d, ev, begin), "pre"
    start, how = frozen_start(iv, fr)
    if start is None:
        return np.nan, how
    return hit_to_age(start, d, begin), how


def stock_days(bund, y):
    """MT/GT stock-days of the year's panel (distinct code and date), as in stage 22 age_table."""
    b = bund["p"]
    return b[b["group"].isin(["MT", "GT"])][["code", "date_s", "group"]].drop_duplicates(["code", "date_s"])


# ------------------------------------------------------------------ step 1: counts
def count_year(bund, y):
    ev, fr = bund["event"], bund["freeze"]
    spells, begin = M22.merged_spells(M22.spell_file(y))
    t = stock_days(bund, y)
    rows = []
    for code, d, grp in zip(t["code"].to_numpy(), t["date_s"].to_numpy(), t["group"].to_numpy()):
        iv = spells.get(code, [])
        post = d >= ev
        cov = covering(iv, d)
        hit = current_hit(iv, d, ev)
        fs, how = frozen_start(iv, fr)
        rows.append({"code": code, "date_s": d, "group": grp, "post": post, "covered": cov is not None,
                     "reset": bool(post and hit is not None and hit > fr),
                     "open_begin": bool(cov is not None and cov == begin),
                     "freeze_how": how})
    r = pd.DataFrame(rows)
    r["year"] = y
    return r, begin


def counts_table(recs):
    out = []
    for y in YEARS_SORTED:
        r = recs[y]
        for grp in ["MT", "GT"]:
            g = r[r["group"] == grp]
            post = g[g["post"]]
            stocks = g.groupby("code")["freeze_how"].first()
            post_stocks = post["code"].unique()
            fh = stocks.loc[post_stocks] if len(post_stocks) else stocks.iloc[:0]
            out.append({"year": y, "group": grp,
                        "n_stocks_panel": int(g["code"].nunique()),
                        "n_post_stocks": int(len(post_stocks)),
                        "n_interrupted": int(post.loc[~post["covered"], "code"].nunique()),
                        "n_reset_stocks": int(post.loc[post["reset"], "code"].nunique()),
                        "n_reset_stockdays": int(post["reset"].sum()),
                        "n_post_stockdays": int(len(post)),
                        "n_open_begin_days": int(g["open_begin"].sum()),
                        "n_open_begin_days_post": int(post["open_begin"].sum()),
                        "n_freeze_fallback_post": int((fh == "fallback").sum()),
                        "n_freeze_none_post": int((fh == "none").sum())})
    return pd.DataFrame(out)


def step_counts(bund):
    recs, begins = {}, {}
    for y in YEARS_SORTED:
        recs[y], begins[y] = count_year(bund[y], y)
    tab = counts_table(recs)
    print(tab.to_string(index=False), flush=True)
    # sanity: interrupted and reset are subsets of the post-event stocks
    check(bool((tab["n_interrupted"] <= tab["n_post_stocks"]).all()), "interrupted stocks <= post-event stocks")
    check(bool((tab["n_reset_stocks"] <= tab["n_post_stocks"]).all()), "reset stocks <= post-event stocks")
    save(tab, "rev5_age_counts.csv")
    return recs


# ------------------------------------------------------------------ age tables
def age_tables(bund, y, version):
    """Age table (code, date_s, age, age_bin, year) for every MT/GT stock-day of the year."""
    ev, fr = bund["event"], bund["freeze"]
    spells, begin = M22.merged_spells(M22.spell_file(y))
    t = stock_days(bund, y)
    if version == "with_age_bins":
        ag, _ = M22.age_table(bund, y)
        return ag
    ages, hows = np.empty(len(t)), []
    for i, (code, d) in enumerate(zip(t["code"].to_numpy(), t["date_s"].to_numpy())):
        a, how = age_fixed(spells.get(code, []), d, ev, begin, fr)
        ages[i] = a
        hows.append(how)
    out = t.copy()
    out["age"] = ages
    out["age_bin"] = [M22.bin_label(a) for a in ages]
    out["year"] = y
    return out


def check_identity(b, y, ag_cur, ag_fix):
    """Where the current spell is the frozen start, the two ages must be identical (no other difference)."""
    ev, fr = b["event"], b["freeze"]
    spells, begin = M22.merged_spells(M22.spell_file(y))
    j = ag_cur[["code", "date_s", "age"]].merge(ag_fix[["code", "date_s", "age"]], on=["code", "date_s"],
                                                suffixes=("_cur", "_fix"))
    n_same_start = 0
    bad = 0
    for code, d, ac, af in zip(j["code"], j["date_s"], j["age_cur"], j["age_fix"]):
        if d < ev:
            continue
        iv = spells.get(code, [])
        hit = current_hit(iv, d, ev)
        start, _ = frozen_start(iv, fr)
        if hit is None or start is None or hit != start:
            continue
        n_same_start += 1
        if not ((np.isnan(ac) and np.isnan(af)) or ac == af):
            bad += 1
    check(bad == 0, f"{y}: where the current spell equals the frozen start, both ages agree "
                    f"({n_same_start} post-event stock-days compared)")
    return n_same_start


# ------------------------------------------------------------------ means
def means_table(bund, ages):
    means = []
    for y in YEARS_SORTED:
        b = bund[y]
        ag = ages[y]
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
    return pd.DataFrame(means)


# ------------------------------------------------------------------ regressions (step_age)
def frame_with_ages(bund, y, o, ag):
    b = bund[y]
    df, cl = Y18.get_frame({"F": b["F"], "E": b["E"]}, o, "all")
    df = df.merge(ag[["code", "date_s", "age_bin", "age"]], on=["code", "date_s"], how="left")
    return df.reset_index(drop=True), cl


def fit_base(bund, ages):
    base = {}
    for o in OUTS:
        base[o] = {}
        for y in YEARS_SORTED:
            df, cl = frame_with_ages(bund, y, o, ages[y])
            fit = Y18.fit_single(df, o, cl)
            fit["n_input"] = int(df[[o, "st_main_post", "code", "mkt_fe", "tr_fe"] + cl].dropna().shape[0])
            base[o][y] = fit
            r2 = M22.singles_of(M22.load_rev2_years(), "full", "all", o).loc[y]
            check(abs(fit["coef"] - float(r2["coef"])) < 1e-8 and fit["N"] == int(r2["N"]),
                  f"age step baseline {o} {y} equals rev2_years (coef {fit['coef']:.6f})")
    return base


def fit_aug(bund, ages):
    aug = {}
    for o in OUTS:
        aug[o] = {}
        for y in YEARS_SORTED:
            df, cl = frame_with_ages(bund, y, o, ages[y])
            for g in ["MT", "GT"]:
                grpmask = (df["treated"] == 1) & ((df["main"] == 1) if g == "MT" else (df["main"] == 0))
                for bn in BIN_DUMMY:
                    df[f"ab_{g}_{bn.replace('-', '_')}"] = (grpmask & (df["age_bin"] == bn)).astype(int)
            extra = [f"ab_{g}_{bn.replace('-', '_')}" for g in ["MT", "GT"] for bn in BIN_DUMMY]
            aug[o][y] = M22.fit_single_extra(df, o, cl, extra)
    return aug


def layout(base, augs):
    """Rows in the layout of rev3_age_ddd.csv for the baseline and every age version."""
    out = []
    for version, aug in augs.items():
        for o in OUTS:
            for y in YEARS_SORTED:
                for term, (c, se_, p_) in aug[o][y]["terms"].items():
                    out.append({"table": "age coefficient", "outcome": o, "version": version, "year": y,
                                "term": term, "coef": c, "se": se_, "p": p_, "N": aug[o][y]["N"],
                                "n_input": aug[o][y]["n_input"]})
    all_fits = {"baseline": base, **augs}
    for o in OUTS:
        for version, fits in all_fits.items():
            for y in YEARS_SORTED:
                f = fits[o][y]
                out.append({"table": "single-year", "outcome": o, "version": version, "year": y,
                            "term": "st_main_post", "coef": f["coef"], "se": f["se"], "p": f["p"], "N": f["N"],
                            "n_input": f.get("n_input", np.nan)})
    summ = []
    for o in OUTS:
        g_base = pd.DataFrame([{"year": y, "coef": base[o][y]["coef"], "se": base[o][y]["se"]} for y in YEARS_SORTED])
        rb = Y18.between_row("full", "all", o, g_base, PLACEBO)
        for version, fits in all_fits.items():
            g = pd.DataFrame([{"year": y, "coef": fits[o][y]["coef"], "se": fits[o][y]["se"]} for y in YEARS_SORTED])
            r = Y18.between_row("full", "all", o, g, PLACEBO)
            summ.append({"table": "summary", "outcome": o, "version": version, "year": "summary", "term": "",
                         "coef": np.nan, "se": np.nan, "p": np.nan, "N": np.nan, "n_input": np.nan,
                         "b2026": r["b2026"], "placebo_mean": r["placebo_mean"], "placebo_sd": r["placebo_sd"],
                         "mean_p": r["mean_p"], "n_same_sign": r["n_same_sign"], "recurring": r["recurring"],
                         "between_p": r["p"], "between_t": r["t"],
                         "change_placebo_mean_vs_baseline": r["placebo_mean"] - rb["placebo_mean"]
                         if version != "baseline" else 0.0,
                         "change_b2026_vs_baseline": r["b2026"] - rb["b2026"] if version != "baseline" else 0.0})
    return pd.DataFrame(out + summ)


def compare_frames(new, old, keys, label):
    """Every row of old must have a row in new with the same keys (checked on the string form of the keys);
    all columns of old that are also in new must agree: numbers within TOL, other values equal."""
    n = new.copy()
    o = old.copy()
    for df in (n, o):
        for k in keys:
            df[k] = df[k].fillna("").astype(str)
    cols = [c for c in o.columns if c in n.columns and c not in keys]
    m = o[keys + cols].merge(n[keys + cols], on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    if not (len(m) == len(o) == len(n) and bool((m["_merge"] == "both").all())):
        print(f"{label}: rows new {len(n)}, stored {len(o)}, merged {len(m)}", flush=True)
        print(m.loc[m["_merge"] != "both", keys + ["_merge"]].head(10).to_string(), flush=True)
    check(len(m) == len(o) == len(n) and bool((m["_merge"] == "both").all()),
          f"{label}: same rows as the stored file ({len(o)} rows)")
    worst = 0.0
    for c in cols:
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        if pd.api.types.is_numeric_dtype(o[c]) and pd.api.types.is_numeric_dtype(n[c]):
            fa, fb = a.astype(float).to_numpy(), b.astype(float).to_numpy()
            both_nan = np.isnan(fa) & np.isnan(fb)
            d = np.where(both_nan, 0.0, np.abs(fa - fb))
            d = np.where(np.isnan(d), np.inf, d)
            worst = max(worst, float(d.max()) if len(d) else 0.0)
        else:
            sa, sb = a.fillna("").astype(str).to_numpy(), b.fillna("").astype(str).to_numpy()
            if not (sa == sb).all():
                bad = np.flatnonzero(sa != sb)[:5]
                print(f"{label}: column {c} differs, e.g. stored {sa[bad].tolist()} new {sb[bad].tolist()}", flush=True)
            check(bool((sa == sb).all()), f"{label}: column {c} identical")
    check(worst < TOL, f"{label}: numeric columns within 1e-8 (max abs diff {worst:.2e})")


def step_refit(bund):
    t0 = time.time()
    ages = {"with_age_bins": {}, "with_age_at_freeze": {}}
    info = []
    for y in YEARS_SORTED:
        ag_cur = age_tables(bund[y], y, "with_age_bins")
        ag_fix = age_tables(bund[y], y, "with_age_at_freeze")
        ages["with_age_bins"][y] = ag_cur
        ages["with_age_at_freeze"][y] = ag_fix
        for name, ag in (("with_age_bins", ag_cur), ("with_age_at_freeze", ag_fix)):
            check(int((ag["age_bin"] == "ambiguous").sum()) == 0, f"{y} {name}: no stock-day is ambiguous")
        check_identity(bund[y], y, ag_cur, ag_fix)
        info.append({"year": y, "version": "with_age_at_freeze",
                     "treated_stock_days": len(ag_fix),
                     "undefined": int((ag_fix["age_bin"] == "undefined").sum()),
                     "censored_gt120": int((ag_fix["age_bin"] == ">120").sum())})
    print(pd.DataFrame(info).to_string(index=False), flush=True)

    base = fit_base(bund, ages["with_age_bins"])
    augs = {}
    for version in VERSIONS_NEW:
        augs[version] = fit_aug(bund, ages[version])
        print(f"{version} fits done, {time.time() - t0:.0f} s", flush=True)

    ddd = layout(base, augs)
    old = pd.read_csv(RESULTS / "rev3_age_ddd.csv", low_memory=False)
    keys = ["table", "outcome", "version", "year", "term"]
    rep = ddd[ddd["version"].isin(["baseline", "with_age_bins"])]
    compare_frames(rep, old[old["version"].isin(["baseline", "with_age_bins"])], keys,
                   "with_age_bins reproduces rev3_age_ddd")
    save(ddd, "rev5_age_ddd.csv")

    means_cur = means_table(bund, ages["with_age_bins"])
    old_m = pd.read_csv(RESULTS / "rev3_age_means.csv")
    compare_frames(means_cur, old_m, ["year", "period", "bin", "group"], "with_age_bins means reproduce rev3_age_means")
    means_fix = means_table(bund, ages["with_age_at_freeze"])
    save(means_fix, "rev5_age_means.csv")
    print(f"refit done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", default="all", choices=["all", "counts", "refit"])
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bund = M22.load_bundles(YEARS)
    print(f"bundles built in {time.time() - t0:.0f} s", flush=True)
    M22.AGE_CAL, M22.AGE_IDX = M22.age_calendar()
    if args.part in ("all", "counts"):
        step_counts(bund)
    if args.part in ("all", "refit"):
        step_refit(bund)
    print(f"stage 25 finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
