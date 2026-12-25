"""Stage 3: groups, matching and daily panels.

Outputs
  data/groups_2026.csv, data/groups_2025.csv      group membership and matching diagnostics
  data/panel_2026.parquet                          matched sample, 5 Jan - 24 Dec 2026
  data/panel_full_2026.parquet                     all main and growth stocks with bars in 2026
  data/panel_2025.parquet                          placebo year, matched sample, 6 Jan - 24 Dec 2025
  results/balance_2026.csv, results/balance_2025.csv  pre-period means by group

Definitions (docs/research_design.md, docs/implementation_spec.md)
  Groups use status frozen at the close of 3 Jul 2026 (2025 placebo: 4 Jul 2025).
  MT / GT: main / growth stock ST on the freeze date. MC / GC: main / growth stock with no ST day from
  1 Jan of the prior year to the freeze date (2026: 1 Jan 2025; placebo: 1 Jan 2024).
  Matching: 5:1 nearest neighbour, without replacement, within MAIN / GROWTH, Mahalanobis distance on
  pre-period means (matching window 5 Jan - 9 Apr 2026; placebo 6 Jan - 9 Apr 2025) of log float market
  value, log price, log turnover and log of the daily high-low range.
  ST indicator st: daily ST status up to the freeze date; group membership afterwards (intention to treat).
  Days inside a delisting-arrangement period (name contains 退) are dropped.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RAW, RESULTS, ensure_dirs, get_logger  # noqa: E402

LOG = get_logger("03_panel")
BASE_START, BASE_END = "2024-12-01", "2026-12-24"
MIN_MATCH_DAYS = 40
K_MATCH = 5
MATCH_FEATURES = ["lnmv", "lnprice", "lnturn", "lnhl"]

YEARS = {
    2026: dict(start="2026-01-05", end="2026-12-24", event="2026-07-06", freeze="2026-07-03",
               match_start="2026-01-05", match_end="2026-04-09", never_start="2025-01-01"),
    2025: dict(start="2025-01-06", end="2025-12-24", event="2025-07-07", freeze="2025-07-04",
               match_start="2025-01-06", match_end="2025-04-09", never_start="2024-01-01"),
}


def round_half_up_cents(price_cents, pct):
    """Limit price in cents: round-half-up of price*(1 +/- pct/100), exact integer arithmetic."""
    up = (price_cents * (100 + pct) + 50) // 100
    dn = (price_cents * (100 - pct) + 50) // 100
    return up, dn


# ------------------------------------------------------------------ loading
def load_universe():
    with open(DATA / "stock_universe.csv", encoding="utf-8") as f:
        return {r["code"]: r for r in csv.DictReader(f)}


def load_spells():
    spells = {}
    with open(DATA / "st_spells.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            spells.setdefault(r["code"], []).append((r["start"], r["end"], r["type"]))
    return spells


def load_delist():
    out = {}
    with open(DATA / "name_delist.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["code"], []).append((r["start"], r["end"]))
    return out


def load_raw_frame(code):
    rows = json.loads((RAW / "bars" / f"{code}.json").read_text(encoding="utf-8"))["rows"]
    cols = ["date", "open", "close", "high", "low", "volume", "ev", "turnover", "amount"]
    df = pd.DataFrame([r[:9] for r in rows], columns=cols)
    if df.empty:
        return df
    for c in ["open", "close", "high", "low", "volume", "turnover", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["exdate"] = df["ev"].map(lambda x: isinstance(x, dict) and len(x) > 0)
    df = df.drop(columns=["ev"])
    df = df[(df["date"] >= BASE_START) & (df["date"] <= BASE_END)].reset_index(drop=True)
    return df


def load_qfq_close(code):
    p = RAW / "bars_qfq" / f"{code}.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    return {r[0]: float(r[2]) for r in rows}


def build_base(universe):
    """One row per stock-day for all main and growth stocks with raw bars in the base window."""
    frames = []
    qfq_missing = []
    for code, u in universe.items():
        df = load_raw_frame(code)
        if df.empty:
            continue
        df["code"] = code
        df["group_board"] = u["group"]
        df["exchange"] = u["exchange"]
        df["prev_close"] = df["close"].shift(1)
        df["prev_date"] = df["date"].shift(1)
        df["ret"] = 100.0 * np.log(df["close"] / df["prev_close"])
        df["range"] = 100.0 * np.log(df["high"] / df["low"])
        if df["exdate"].any():
            q = load_qfq_close(code)
            if q is None:
                qfq_missing.append(code)
            else:
                # qfq return on ex-dates (dividend / bonus adjusted); missing when a day is not in the qfq series
                qc = df["date"].map(q)
                qp = df["prev_date"].map(q)
                qret = 100.0 * np.log(qc / qp)
                df.loc[df["exdate"], "ret"] = qret[df["exdate"]]
        frames.append(df)
    base = pd.concat(frames, ignore_index=True)
    LOG.info("base rows %d, codes %d, ex-date rows %d, ex-date codes without qfq %d",
             len(base), base["code"].nunique(), int(base["exdate"].sum()), len(qfq_missing))
    return base


def daily_st_flags(base, spells):
    """Columns st_daily (0/1), stype ('ST','*ST' or ''), and delist (name contains 退)."""
    st = np.zeros(len(base), dtype=np.int8)
    stype = np.array([""] * len(base), dtype=object)
    idx_by_code = base.groupby("code").indices
    for code, idx in idx_by_code.items():
        dates = base["date"].values[idx]
        for s, e, t in spells.get(code, []):
            m = (dates >= s) & (dates <= e)
            st[idx[m]] = 1
            stype[idx[m]] = t
    base["st_daily"] = st
    base["stype"] = stype
    return base


def apply_delist(base, delist):
    drop = np.zeros(len(base), dtype=bool)
    for code, idx in base.groupby("code").indices.items():
        dates = base["date"].values[idx]
        for s, e in delist.get(code, []):
            drop[idx[(dates >= s) & (dates <= e)]] = True
    base["delist_name"] = drop
    return base


# ------------------------------------------------------------------ groups and matching
def status_span(spells, code, a, b):
    """True if the stock has an ST spell overlapping [a, b]."""
    for s, e, _ in spells.get(code, []):
        if s <= b and e >= a:
            return True
    return False


def in_spell_on(spells, code, day):
    for s, e, _ in spells.get(code, []):
        if s <= day <= e:
            return True
    return False


def window_features(base, cfg):
    """Pre-period means per stock over the matching window (days with valid values)."""
    w = base[(base["date"] >= cfg["match_start"]) & (base["date"] <= cfg["match_end"])
             & (~base["delist_name"]) & (base["amount"] > 0) & (base["turnover"] > 0) & (base["range"] > 0)
             & (base["close"] > 0)].copy()
    w["lnmv"] = np.log(w["amount"] / w["turnover"])  # float MV in million CNY = amount(10k CNY) / turnover(%)
    w["lnprice"] = np.log(w["close"])
    w["lnturn"] = np.log(w["turnover"])
    w["lnhl"] = np.log(w["range"])
    g = w.groupby("code")
    feats = g[MATCH_FEATURES].mean()
    feats["n_days"] = g.size()
    return feats


def mahalanobis_nn(treated, controls, feats, market):
    """5:1 nearest neighbour without replacement, Mahalanobis distance on pooled covariance of the candidate pool."""
    pool = feats.loc[list(treated) + list(controls), MATCH_FEATURES]
    cov = np.cov(pool.values, rowvar=False)
    vi = np.linalg.pinv(cov)
    X_t = feats.loc[treated, MATCH_FEATURES].values
    X_c = feats.loc[controls, MATCH_FEATURES].values
    available = np.ones(len(controls), dtype=bool)
    rows = []
    matched_control = {}
    treated_list = list(treated)
    for t in sorted(treated_list):
        diff = X_c - X_t[treated_list.index(t)]
        d = np.sqrt(np.einsum("ij,jk,ik->i", diff, vi, diff))
        d[~available] = np.inf
        order = np.argsort(d, kind="stable")[:K_MATCH]
        for rank, j in enumerate(order, start=1):
            if not np.isfinite(d[j]):
                break
            available[j] = False
            c = list(controls)[j]
            rows.append({"control": c, "treated": t, "rank": rank, "distance": float(d[j]), "market": market})
            matched_control[c] = t
    return rows, matched_control


def build_groups(base, spells, universe, year):
    cfg = YEARS[year]
    codes_active = set(base.loc[(base["date"] >= cfg["start"]) & (base["date"] <= cfg["end"]), "code"])
    feats = window_features(base, cfg)
    groups = {}
    for code in codes_active:
        u = universe[code]
        st_freeze = in_spell_on(spells, code, cfg["freeze"])
        never = not status_span(spells, code, cfg["never_start"], cfg["freeze"])
        if st_freeze:
            g = "MT" if u["group"] == "main" else "GT"
        elif never:
            g = "MC" if u["group"] == "main" else "GC"
        else:
            g = "OTHER"
        groups[code] = g
    out_rows = []
    matched_rows = []
    for market_name, t_lab, c_lab in (("main", "MT", "MC"), ("growth", "GT", "GC")):
        treated_all = [c for c, g in groups.items() if g == t_lab]
        controls_all = [c for c, g in groups.items() if g == c_lab]
        treated = [c for c in treated_all if c in feats.index and feats.loc[c, "n_days"] >= MIN_MATCH_DAYS]
        controls = [c for c in controls_all if c in feats.index and feats.loc[c, "n_days"] >= MIN_MATCH_DAYS]
        LOG.info("%d %s: treated %d (eligible %d), %s: %d (eligible %d)", year, t_lab, len(treated_all),
                 len(treated), c_lab, len(controls_all), len(controls))
        rows, mc = mahalanobis_nn(treated, controls, feats, market_name)
        matched_rows.extend(rows)
        for c in treated_all:
            out_rows.append({"code": c, "group": t_lab, "market": market_name, "matched_to": "",
                             "match_rank": "", "distance": "", "eligible": c in treated})
        for c in controls_all:
            out_rows.append({"code": c, "group": c_lab, "market": market_name, "matched_to": mc.get(c, ""),
                             "match_rank": next((r["rank"] for r in rows if r["control"] == c), ""),
                             "distance": next((r["distance"] for r in rows if r["control"] == c), ""),
                             "eligible": c in controls})
    for c, g in groups.items():
        if g == "OTHER":
            out_rows.append({"code": c, "group": "OTHER", "market": universe[c]["group"], "matched_to": "",
                             "match_rank": "", "distance": "", "eligible": False})
    gdf = pd.DataFrame(out_rows)
    gdf["matched"] = gdf["matched_to"].astype(str).str.len() > 0
    gdf.loc[gdf["group"].isin(["MT", "GT"]), "matched"] = gdf.loc[gdf["group"].isin(["MT", "GT"]), "eligible"]
    for col in ["lnmv", "lnprice", "lnturn", "lnhl", "n_days"]:
        gdf[col] = gdf["code"].map(feats[col]) if col in feats else np.nan
    gdf["exchange"] = gdf["code"].map(lambda c: universe[c]["exchange"])
    gdf["name"] = gdf["code"].map(lambda c: universe[c]["name"])
    gdf = gdf.sort_values(["group", "code"]).reset_index(drop=True)
    return gdf, pd.DataFrame(matched_rows), feats


def balance_table(gdf, feats, year):
    """Pre-period means by group: treated (eligible MT/GT), matched controls (MC/GC), and all eligible controls."""
    rows = []
    for mk, t_lab, c_lab in (("main", "MT", "MC"), ("growth", "GT", "GC")):
        for lab, sel in ((t_lab, gdf[(gdf["market"] == mk) & (gdf["group"] == t_lab) & gdf["eligible"]]),
                         (c_lab + "_matched", gdf[(gdf["market"] == mk) & (gdf["group"] == c_lab) & gdf["matched"]]),
                         (c_lab + "_all_eligible", gdf[(gdf["market"] == mk) & (gdf["group"] == c_lab) & gdf["eligible"]])):
            rec = {"market": mk, "group": lab, "n": len(sel)}
            for f in MATCH_FEATURES:
                rec[f] = sel[f].mean()
            rows.append(rec)
    bal = pd.DataFrame(rows)
    # standardised differences treated vs matched controls
    sd_rows = []
    for mk in ["main", "growth"]:
        t_lab, c_lab = ("MT", "MC") if mk == "main" else ("GT", "GC")
        t = gdf[(gdf["market"] == mk) & (gdf["group"] == t_lab) & gdf["eligible"]]
        c = gdf[(gdf["market"] == mk) & (gdf["group"] == c_lab) & gdf["matched"]]
        for f in MATCH_FEATURES:
            pooled = np.sqrt((t[f].var() + c[f].var()) / 2) if len(t) > 1 and len(c) > 1 else np.nan
            sd_rows.append({"market": mk, "feature": f, "mean_treated": t[f].mean(), "mean_matched_control": c[f].mean(),
                            "std_diff": (t[f].mean() - c[f].mean()) / pooled if pooled else np.nan})
    return bal, pd.DataFrame(sd_rows)


# ------------------------------------------------------------------ panel
def make_panel(base, spells, delist, gdf, year, full=False, status_sink=None, audit=None):
    cfg = YEARS[year]
    label = dict(zip(gdf["code"], gdf["group"]))
    matched = dict(zip(gdf["code"], gdf["matched"]))
    if full:
        keep_codes = set(gdf["code"])
    else:
        keep_codes = set(gdf.loc[gdf["matched"] | (gdf["group"].isin(["MT", "GT"]) & gdf["eligible"]), "code"])
    p = base[(base["date"] >= cfg["start"]) & (base["date"] <= cfg["end"]) & base["code"].isin(keep_codes)].copy()
    p = p[~p["delist_name"]]
    p = p[p["prev_close"].notna()]
    p = p[p["amount"] > 0]  # zero-amount days (no trading) dropped
    p["group"] = p["code"].map(label)
    p["matched"] = p["code"].map(lambda c: int(bool(matched.get(c, False))))
    treated = p["group"].isin(["MT", "GT"])
    p["treated"] = treated.astype(int)
    p["market"] = np.where(p["group_board"] == "main", "MAIN", "GROWTH")
    p["post"] = (p["date"] >= cfg["event"]).astype(int)
    frozen = p["date"] > cfg["freeze"]
    # ST indicator: daily status up to the freeze date, group membership afterwards (intention to treat)
    p["st"] = np.where(frozen, treated, p["st_daily"]).astype(int)
    # price-limit rule (percent). Main board: 5% before the event for ST, 10% after; non-ST main 10%; growth 20%
    main = p["group_board"].eq("main")
    st_limit_pre = main & p["group"].eq("MT") & (p["date"] < cfg["event"])
    st_limit_post = main & p["group"].eq("MT") & (p["date"] >= cfg["event"])
    other_main_st = main & ~p["group"].eq("MT") & p["st_daily"].eq(1)
    p["L_pct"] = np.select(
        [st_limit_pre, st_limit_post, other_main_st & (p["date"] < cfg["event"]), other_main_st & (p["date"] >= cfg["event"]),
         main, ~main],
        [5, 10, 5, 10, 10, 20], default=np.nan)
    pc = np.round(p["prev_close"].values * 100).astype(np.int64)
    up, dn = round_half_up_cents(pc, p["L_pct"].fillna(0).astype(int).values)
    p["limit_up"] = np.where(p["exdate"], np.nan, up / 100.0)
    p["limit_dn"] = np.where(p["exdate"], np.nan, dn / 100.0)
    p["hit_up"] = np.where(p["exdate"], np.nan, (np.abs(p["close"] - p["limit_up"]) < 1e-9).astype(float))
    p["hit_dn"] = np.where(p["exdate"], np.nan, (np.abs(p["close"] - p["limit_dn"]) < 1e-9).astype(float))
    p["touch_up"] = np.where(p["exdate"], np.nan, (p["high"] >= p["limit_up"] - 1e-9).astype(float))
    p["touch_dn"] = np.where(p["exdate"], np.nan, (p["low"] <= p["limit_dn"] + 1e-9).astype(float))
    p["zero_range"] = (p["high"] == p["low"]).astype(int)
    p["abs_ret"] = p["ret"].abs()
    p["amihud"] = p["abs_ret"] / (p["amount"] / 100.0)  # amount 10k CNY -> million CNY
    p["log_float_mv"] = np.log(p["amount"] / p["turnover"]).where((p["turnover"] > 0) & (p["amount"] > 0))
    p["log_turnover"] = np.log(p["turnover"]).where(p["turnover"] > 0)
    p["year"] = year
    if status_sink is not None:  # unfiltered daily status of the same rows (used for clean-window and market-mean checks)
        status_sink.append(p[["code", "date", "market", "group", "st_daily", "stype", "ret"]].copy())
    # ST-day rule (research_design.md, Groups): treated stocks (MT, GT) count before the event only on days they were ST
    st_drop = p["treated"].eq(1) & (p["date"] < cfg["event"]) & p["st_daily"].eq(0)
    if audit is not None:
        for g in ("MT", "GT"):
            audit.append({"year": year, "sample": "panel_full" if full else "panel_matched", "group": g,
                          "st_rule_dropped_stock_days": int((st_drop & p["group"].eq(g)).sum())})
    p = p[~st_drop].copy()
    LOG.info("%d %s: ST-day rule dropped %d MT/GT pre-event non-ST stock-days", year,
             "full" if full else "matched", int(st_drop.sum()))
    # within-year 1/99 winsorised copies (for regressions); raw columns are kept
    for col in ["abs_ret", "range", "amihud", "log_turnover"]:
        lo, hi = p[col].quantile([0.01, 0.99])
        p[col + "_w"] = p[col].clip(lo, hi)
    out_cols = ["code", "date", "year", "exchange", "market", "group", "treated", "matched", "post", "st", "st_daily", "stype",
                "L_pct", "exdate", "prev_close", "open", "high", "low", "close", "volume", "amount", "turnover",
                "ret", "abs_ret", "range", "zero_range", "limit_up", "limit_dn", "hit_up", "hit_dn", "touch_up", "touch_dn",
                "amihud", "log_float_mv", "log_turnover", "abs_ret_w", "range_w", "amihud_w", "log_turnover_w"]
    p = p[out_cols].sort_values(["code", "date"]).reset_index(drop=True)
    p["date"] = pd.to_datetime(p["date"])
    p["post"] = p["post"].astype(np.int8)
    return p


def main():
    ensure_dirs()
    universe = load_universe()
    spells = load_spells()
    delist = load_delist()
    base = build_base(universe)
    base = daily_st_flags(base, spells)
    base = apply_delist(base, delist)
    audit, status_sink = [], []
    for year in (2026, 2025):
        cfg = YEARS[year]
        gdf, matches, feats = build_groups(base, spells, universe, year)
        gdf.to_csv(DATA / f"groups_{year}.csv", index=False)
        matches.to_csv(RESULTS / f"matches_{year}.csv", index=False)
        bal, sd = balance_table(gdf, feats, year)
        bal.to_csv(RESULTS / f"balance_{year}.csv", index=False)
        sd.to_csv(RESULTS / f"balance_std_diff_{year}.csv", index=False)
        LOG.info("%d group counts: %s", year, gdf.groupby(["group", "market"]).size().to_dict())
        LOG.info("%d matched: %s", year, gdf[gdf["matched"]].groupby("group").size().to_dict())
        LOG.info("%d balance:\n%s\n%s", year, bal.to_string(), sd.to_string())
        if year == 2026:
            panel = make_panel(base, spells, delist, gdf, year, audit=audit)
            panel.to_parquet(DATA / "panel_2026.parquet", index=False)
            full = make_panel(base, spells, delist, gdf, year, full=True, status_sink=status_sink, audit=audit)
            full.to_parquet(DATA / "panel_full_2026.parquet", index=False)
            pd.concat(status_sink, ignore_index=True).to_parquet(DATA / "status_daily_2026.parquet", index=False)
            LOG.info("panel_2026 rows %d, stocks %d, dates %s..%s", len(panel), panel["code"].nunique(),
                     panel["date"].min().date(), panel["date"].max().date())
            LOG.info("panel_full_2026 rows %d, stocks %d", len(full), full["code"].nunique())
        else:
            panel = make_panel(base, spells, delist, gdf, year, audit=audit)
            panel.to_parquet(DATA / f"panel_{year}.parquet", index=False)
            LOG.info("panel_%d rows %d, stocks %d, dates %s..%s", year, len(panel), panel["code"].nunique(),
                     panel["date"].min().date(), panel["date"].max().date())


    pd.DataFrame(audit).to_csv(RESULTS / "st_rule_drops.csv", index=False)


if __name__ == "__main__":
    main()
