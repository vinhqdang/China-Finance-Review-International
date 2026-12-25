"""Stage 13 (revision plan A9): earnings-forecast announcements and the July 2026 reform.

Downloads the CNInfo earnings-forecast announcement lists for January and July of 2025 and 2026 (category
category_yjygjxz_szsh, main board only: growth boards have no usable July 2026 forecast), then estimates the
triple difference of A9 in docs/revision_plan.md.

Event: first qualifying forecast title of a stock in a season (January or July) of a year. Day 0 is the first
trading day on or after a 00:00 stamp; stamps from 15:00 move to the next trading day; other stamps are dropped.
July events before the (pseudo-)reform date are dropped. No return threshold selects events.

Estimator (A9): y = beta * ST x July x 2026 with ST x year, ST x season and date fixed effects, clustered by
stock and date (two-way CRV1). Check: stock x year fixed effects, using only stock-years with both seasons.

Outcomes
  lead   sign(r_0) * ON(+1)        ON = 100 * ln(open / previous close); r_0 = panel log return x 100
  limit  limit close on day 0      1 if the close is at the upper or lower limit
  |ON_0| |100 * ln(open_0 / previous close)|
  |ID_0| |100 * ln(close_0 / open_0)|
  share  |r_0| / sum_{j=0..3} |r_j|

Outputs
  data/earnings_announcements.csv   all announcements of the category in the four windows (raw)
  data/raw/earn/                    cached result pages
  results/rev_earnings.csv          coefficient, SE, t, p, N and counts for each outcome (main and check)
  results/rev_earnings_counts.csv   event counts by group x year x season, with the plan table and differences

Run from the repository root:  python3 code/13_earnings.py
"""
import calendar as cal_mod
import datetime as dt
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RAW, RESULTS, FailureLog, ensure_dirs, get_logger, http_get_json  # noqa: E402

LOG = get_logger("13_earnings")
ANN_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CATEGORY = "category_yjygjxz_szsh"
CACHE = RAW / "earn"
OUT_ANN = DATA / "earnings_announcements.csv"
PAGE = 30
WINDOW_DAYS = 3  # d0..d0+3: four calendar days per request, as in the feasibility scripts
YEARS = (2025, 2026)
MONTHS = (1, 7)
EVENT = {2025: "2025-07-07", 2026: "2026-07-06"}  # reform date (2026) and pseudo-reform date (2025)
KEEP = re.compile(r"预告|预亏|预盈|预增|预减|预计")
DROP = re.compile(r"修正|更正|补充|快报|取消|提示|问询函")
# Stocks with a usable day 0 in the panel, from the plan's A9 table (MT, MC)
PLAN = {("MT", 2025, 1): 56, ("MT", 2025, 7): 111, ("MT", 2026, 1): 67, ("MT", 2026, 7): 125,
        ("MC", 2025, 1): 436, ("MC", 2025, 7): 399, ("MC", 2026, 1): 485, ("MC", 2026, 7): 458}


def load_analysis():
    """Import code/05_analysis.py (filename starts with a digit, so importlib is used)."""
    path = Path(__file__).resolve().parent / "05_analysis.py"
    spec = importlib.util.spec_from_file_location("analysis05", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ download
def fetch_window(a, b, fail):
    """All announcements of the category with date in [a, b], all result pages (cached per page)."""
    out, page = [], 1
    CACHE.mkdir(parents=True, exist_ok=True)
    while True:
        cache = CACHE / f"{a:%Y%m%d}_{b:%Y%m%d}_p{page}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            payload = {"pageNum": page, "pageSize": PAGE, "column": "szse", "tabName": "fulltext",
                       "stock": "", "searchkey": "", "secid": "", "category": CATEGORY,
                       "seDate": f"{a:%Y-%m-%d}~{b:%Y-%m-%d}", "sortName": "", "sortType": "",
                       "isHLtitle": "true"}
            try:
                data = http_get_json(ANN_URL, data=payload, method="POST", log=LOG)
            except RuntimeError as exc:
                fail.add(f"earn:{a:%Y%m%d}-{b:%Y%m%d}:p{page}", exc)
                return out
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            time.sleep(0.15)
        anns = data.get("announcements") or []
        total = data.get("totalAnnouncement", 0)
        out.extend(anns)
        if not anns or page * PAGE >= total:
            break
        page += 1
    if len(out) != total:
        fail.add(f"earn:{a:%Y%m%d}-{b:%Y%m%d}", f"row count {len(out)} != total {total}")
    return out


def download():
    ensure_dirs()
    fail = FailureLog("earn")
    rows = []
    for y in YEARS:
        for m in MONTHS:
            end = dt.date(y, m, cal_mod.monthrange(y, m)[1])
            d0 = dt.date(y, m, 1)
            while d0 <= end:
                d1 = min(d0 + dt.timedelta(days=WINDOW_DAYS), end)
                rows.extend(fetch_window(d0, d1, fail))
                d0 = d1 + dt.timedelta(days=1)
    fail.save()
    if fail.rows:
        raise RuntimeError(f"{len(fail.rows)} download failures, see data/failed.csv")
    df = pd.DataFrame([{
        "announcement_id": a["announcementId"],
        "code": str(a["secCode"]).zfill(6),
        "sec_name": a.get("secName") or "",
        "title": a["announcementTitle"] or "",
        "ts_ms": int(a["announcementTime"]),
    } for a in rows]).drop_duplicates("announcement_id")
    df["time_cst"] = (pd.to_datetime(df["ts_ms"] + 8 * 3600 * 1000, unit="ms")).dt.strftime("%Y-%m-%d %H:%M:%S")
    df.to_csv(OUT_ANN, index=False, encoding="utf-8")
    LOG.info("announcements saved: %d rows -> %s", len(df), OUT_ANN)
    return df


# ------------------------------------------------------------------ events
def load_groups():
    out = []
    for y in YEARS:
        g = pd.read_csv(DATA / f"groups_{y}.csv", dtype={"code": str})
        g = g[(g["group"] == "MT") | ((g["group"] == "MC") & g["matched"].astype(bool))]
        out.append(g.assign(year=y)[["code", "year", "group"]])
    return pd.concat(out, ignore_index=True)


def build_events(ann, cal):
    """Events with the stamp rule and the first-per-season rule. Returns (events, counts-by-stage frame)."""
    ann = ann.copy()
    ann["time_cst"] = pd.to_datetime(ann["time_cst"])
    ann["year"] = ann["time_cst"].dt.year
    ann["month"] = ann["time_cst"].dt.month
    ann = ann[ann["year"].isin(YEARS) & ann["month"].isin(MONTHS)]
    qual = ann[ann["title"].str.contains(KEEP) & ~ann["title"].str.contains(DROP)].copy()
    qual = qual.merge(load_groups(), on=["code", "year"], how="inner")
    stage = {}
    stage["titled"] = qual.groupby(["group", "year", "month"]).code.nunique()
    qual = qual.sort_values(["ts_ms", "announcement_id"]).drop_duplicates(["code", "year", "month"], keep="first")
    stage["first"] = qual.groupby(["group", "year", "month"]).size()

    hour = qual["time_cst"].dt.hour
    mid = (qual["time_cst"].dt.strftime("%H%M") == "0000")
    valid = mid | (hour >= 15)
    d = qual["time_cst"].dt.strftime("%Y-%m-%d").values
    cal_arr = np.array(cal)
    i_left = np.searchsorted(cal_arr, d, "left")
    i_right = np.searchsorted(cal_arr, d, "right")
    idx = np.where(mid.values, i_left, i_right)
    qual["day0"] = np.where(idx < len(cal_arr), cal_arr[np.minimum(idx, len(cal_arr) - 1)], None)
    qual["stamp"] = np.where(mid, "midnight", np.where(valid, "after15", "dropped"))
    qual = qual[valid.values & qual["day0"].notna()]
    stage["valid_stamp"] = qual.groupby(["group", "year", "month"]).size()

    before = qual[(qual["month"] == 7) & (qual["day0"] < qual["year"].map(EVENT))]
    stage["before_reform_dropped"] = before.groupby(["group", "year", "month"]).size()
    ev = qual.drop(before.index)
    ev = ev.rename(columns={"month": "season"})
    return ev, stage


# ------------------------------------------------------------------ outcomes
def panel_rows(analysis, year):
    raw = analysis.load_panel(f"panel_{year}")
    if year == 2025:  # placebo year: pre-reform limits apply throughout
        raw = analysis.fixed_limit_hits(raw)
    d = analysis.prep(raw, year)
    d = d[d["group"].isin(["MT", "MC"])]
    cols = ["code", "date_s", "open", "close", "prev_close", "ret", "exdate", "hit_up", "hit_dn"]
    p = d[cols].copy()
    p["exdate"] = p["exdate"].astype(bool)
    p["present"] = 1
    if p.duplicated(["code", "date_s"]).any():
        raise ValueError("duplicate code-date rows in panel")
    return p


def flag_events(ev, p, cal):
    """Attach panel data for days 0..3 (consecutive trading days) and usability flags.

    ok_k: panel row present on day k and not an ex-date. usable0: day 0 usable (plan's event count).
    usable_on1: day 0 and day +1 usable with positive prices. usable_win: days 0..3 usable."""
    ev = ev.copy()
    pos = {d: i for i, d in enumerate(cal)}
    ev["i0"] = ev["day0"].map(pos).astype(int)
    for k in range(0, 4):
        ev[f"d{k}"] = [cal[i + k] if (i + k) < len(cal) else None for i in ev["i0"]]
    base = ["open", "close", "prev_close", "ret", "exdate", "hit_up", "hit_dn", "present"]
    for k in range(0, 4):
        cols = base if k == 0 else ["open", "ret", "exdate", "present"]
        key = ev[["code", f"d{k}"]].rename(columns={f"d{k}": "date_s"})
        m = key.merge(p[["code", "date_s"] + cols], on=["code", "date_s"], how="left")
        for c in cols:
            ev[f"{c}_{k}"] = m[c].values
        ev[f"ok_{k}"] = ((ev[f"present_{k}"] == 1) & (ev[f"exdate_{k}"] != True)).astype(bool)  # noqa: E712
    ev["usable0"] = ev["ok_0"]
    ev["usable_on1"] = ev["ok_0"] & ev["ok_1"] & (ev["open_1"] > 0) & (ev["close_0"] > 0)
    ev["usable_win"] = ev["ok_0"] & ev["ok_1"] & ev["ok_2"] & ev["ok_3"]
    return ev


def outcomes(ev):
    """Outcome columns for usable day-0 events (rows of ev with usable0)."""
    o = ev[ev["usable0"]].copy()
    o["r0"] = o["ret_0"]
    o["ON1"] = 100 * np.log(o["open_1"] / o["close_0"])
    o["ON0"] = 100 * np.log(o["open_0"] / o["prev_close_0"])
    o["ID0"] = 100 * np.log(o["close_0"] / o["open_0"])
    o["lead"] = np.sign(o["r0"]) * o["ON1"]
    o["limit"] = ((o["hit_up_0"] == 1) | (o["hit_dn_0"] == 1)).astype(float)
    o["abs_ON0"] = o["ON0"].abs()
    o["abs_ID0"] = o["ID0"].abs()
    denom = o[["ret_0", "ret_1", "ret_2", "ret_3"]].abs().sum(axis=1)
    o["share"] = (o["ret_0"].abs() / denom.where(denom > 0)).where(o["usable_win"])
    chk = (o["r0"] - (o["ON0"] + o["ID0"])).abs()
    LOG.info("check r0 - (ON0 + ID0): max abs diff %.6f over %d events", chk.max(), len(chk))
    return o


# ------------------------------------------------------------------ counts
def counts_table(ev, stage):
    """Stage counts by group x year x season. usable_day0 is the plan's table quantity."""
    rows = []
    for g in ("MT", "MC"):
        for y in YEARS:
            for m in MONTHS:
                s = ev[(ev["group"] == g) & (ev["year"] == y) & (ev["season"] == m)]

                def sv(name):
                    try:
                        return int(stage[name].loc[(g, y, m)])
                    except KeyError:
                        return 0
                rows.append({
                    "group": g, "year": y, "season": {1: "Jan", 7: "Jul"}[m],
                    "titled_codes": sv("titled"),
                    "first_per_season": sv("first"),
                    "valid_stamp": sv("valid_stamp"),
                    "dropped_before_reform": sv("before_reform_dropped"),
                    "events_after_drop": len(s),
                    "no_panel_day0": int((s["present_0"] != 1).sum()),
                    "day0_exdate": int((s["exdate_0"] == True).sum()),  # noqa: E712
                    "usable_day0": int(s["usable0"].sum()),
                    "usable_on1": int(s["usable_on1"].sum()),
                    "usable_window": int(s["usable_win"].sum()),
                    "plan_usable_day0": PLAN[(g, y, m)],
                })
    c = pd.DataFrame(rows)
    c["diff_vs_plan"] = c["usable_day0"] - c["plan_usable_day0"]
    return c


# ------------------------------------------------------------------ estimation
def regressors(o):
    d = o.copy()
    d["date_s"] = d["day0"]
    d["st"] = (d["group"] == "MT").astype(int)
    d["jul"] = (d["season"] == 7).astype(int)
    d["y26"] = (d["year"] == 2026).astype(int)
    d["st_jul_y26"] = d["st"] * d["jul"] * d["y26"]
    d["st_year"] = d["group"] + "_" + d["year"].astype(str)
    d["st_season"] = d["group"] + "_" + d["season"].astype(str)
    d["code_year"] = d["code"] + "_" + d["year"].astype(str)
    return d


def estimate(d, y, fe, spec, rows):
    dd = d.dropna(subset=[y]).copy()
    fit = pf.feols(f"{y} ~ st_jul_y26 | {fe}", data=dd, vcov={"CRV1": "code+date_s"})
    coef, se, tt, pv = fit.coef(), fit.se(), fit.tstat(), fit.pvalue()
    rows.append({
        "spec": spec, "outcome": y, "term": "st_jul_y26",
        "coef": float(coef["st_jul_y26"]), "se": float(se["st_jul_y26"]),
        "t": float(tt["st_jul_y26"]), "p": float(pv["st_jul_y26"]),
        "N": int(fit._N), "n_input": len(dd), "singletons_dropped": len(dd) - int(fit._N),
        "n_stocks": int(dd["code"].nunique()), "n_dates": int(dd["date_s"].nunique()),
        "n_mt": int((dd["group"] == "MT").sum()), "n_mc": int((dd["group"] == "MC").sum()),
        "fe": fe, "cluster": "code + date (two-way CRV1)",
    })


def cell_means(d, y):
    return d.groupby(["group", "year", "season"])[y].agg(["mean", "std", "size"])


def main():
    analysis = load_analysis()
    cal = sorted(pd.read_csv(DATA / "trading_calendar.csv")["date"].astype(str).tolist())

    download()
    ann = pd.read_csv(OUT_ANN, dtype={"code": str, "announcement_id": str})
    ev_all, stage = build_events(ann, cal)

    flagged = []
    for y in YEARS:
        p_y = panel_rows(analysis, y)
        flagged.append(flag_events(ev_all[ev_all["year"] == y], p_y, cal).assign(year=y))
    ev = pd.concat(flagged, ignore_index=True)
    counts = counts_table(ev, stage)
    counts.to_csv(RESULTS / "rev_earnings_counts.csv", index=False)
    LOG.info("counts:\n%s", counts.to_string(index=False))
    n_diff = int((counts["diff_vs_plan"] != 0).sum())
    LOG.info("cells differing from the plan table: %d", n_diff)

    o = outcomes(ev)
    d = regressors(o)
    rows = []
    names = ["lead", "limit", "abs_ON0", "abs_ID0", "share"]
    for y in names:
        LOG.info("cell means of %s:\n%s", y, cell_means(d, y).to_string())
        estimate(d, y, "st_year + st_season + date_s",
                 "main: ST x Jul x 2026 | ST x year, ST x season, date", rows)

    both = d.groupby(["code", "year"])["season"].nunique()
    keys = set(both[both == 2].index)
    dc = d[[(c, y) in keys for c, y in zip(d["code"], d["year"])]].copy()
    LOG.info("stock-years with both seasons: %d; events in them: %d (MT %d, MC %d)", len(keys), len(dc),
             int((dc["group"] == "MT").sum()), int((dc["group"] == "MC").sum()))
    for y in names:
        estimate(dc, y, "code_year + st_season + date_s",
                 "check: stock x year FE | ST x season, date; stock-years with both seasons", rows)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "rev_earnings.csv", index=False)
    LOG.info("estimates:\n%s", res[["spec", "outcome", "coef", "se", "t", "p", "N", "n_stocks", "n_dates"]].to_string(index=False))


if __name__ == "__main__":
    main()
