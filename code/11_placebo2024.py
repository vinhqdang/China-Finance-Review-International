"""Stage 11 (A6 of docs/revision_plan.md): placebo tests for the 2026 risk-warning price-limit reform.

  2024 placebo     2 Jan - 24 Dec 2024, pseudo-event 8 Jul 2024, freeze 5 Jul 2024, matching window 2 Jan - 9 Apr 2024,
                   controls never ST since 1 Jan 2023. Rebuilt from the FULL stock list (all main and growth codes),
                   not from data/stock_universe.csv, which omits codes without 2025-26 bars.
                   Variant: sample ends 20 Sep 2024.
  27 Jun 2025      consultation test on the existing 2025 placebo panel. Day 0 = 30 Jun 2025, check day 0 = 27 Jun 2025.
                   Windows days 0-4 and 5-10 against days -20..-1. Also the 2025 placebo re-estimated without
                   27 Jun - 18 Jul 2025.

Usage (repository root):  python3 code/11_placebo2024.py [bars|ann|spells|panel|analysis|consult|all]

Stages
  bars      raw bars ending 2024-12-24 -> data/raw/bars_2024/<code>.json (all main and growth codes in the stock list);
            qfq bars for codes with an ex-date in 2024 -> data/raw/bars_qfq_2024/<code>.json
  ann       full announcement lists (any category, 2023-01..2026-12) for codes not yet cached in data/raw/ann_full/.
            Only new cache files are written.
  spells    universe with 2024 bars; ST spells and delisting-name periods from announcements dated on or before
            24 Dec 2024; ST validation for 2024 (results/rev_placebo2024_st_validation.csv)
  panel     groups, matching and daily panel for 2024 (data/placebo2024/, results/rev_placebo2024_*.csv)
  analysis  Model A, H2 and H3 style outcomes and the variance-share outcome for 2024 (results/rev_placebo2024_*.csv)
  consult   27 June 2025 consultation test and the 2025 placebo without 27 Jun - 18 Jul
            (results/rev_consultation2025_*.csv)

Definitions follow docs/implementation_spec.md and docs/revision_plan.md (A3, A4, A6). Existing modules are reused:
01_download (stock list, qq endpoint), 02_st_status (build_timeline, spells_from_segments, fetch_full_list),
03_panel (build_base, build_groups, make_panel, balance_table) and 05_analysis (prep, h3_events, h2_long, run,
fixed_limit_flags). Their main() functions are NOT called, because they overwrite production files.

Nothing that already exists is overwritten: safe_write() permits only this script's own rev_placebo2024* and
rev_consultation2025* files in results/ and *_2024 files in data/placebo2024/.
"""
import os

# estimation uses at most 2 threads (set before numpy / pyfixest are imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "2"

import csv  # noqa: E402
import datetime as dt  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, RAW, RESULTS, ensure_dirs, get_logger, http_get_json  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M01 = _load("m01_download", "01_download.py")
M02 = _load("m02_st_status", "02_st_status.py")
M03 = _load("m03_panel", "03_panel.py")
M05 = _load("m05_analysis", "05_analysis.py")

LOG = get_logger("11_placebo2024")
QQ_URL = M01.QQ_URL
WORKERS = 3              # bar server: modest concurrency
ANN_WORKERS = 2          # announcement server: modest concurrency
SLEEP = 0.15             # seconds between requests per worker (plus jitter)
END_2024 = "2024-12-24"
END_2024_SHORT = "2024-09-20"
FREEZE_2024 = "2024-07-05"
EVENT_2024 = "2024-07-08"
START_2024 = "2024-01-02"
BASE_START_2024 = "2023-12-01"   # one extra month for the previous close of 2 Jan 2024

BARS_2024 = RAW / "bars_2024"
QFQ_2024 = RAW / "bars_qfq_2024"
ANN_FULL = RAW / "ann_full"
PLA = DATA / "placebo2024"

CFG_2024 = dict(start=START_2024, end=END_2024, event=EVENT_2024, freeze=FREEZE_2024,
                match_start=START_2024, match_end="2024-04-09", never_start="2023-01-01")
M03.YEARS[2024] = CFG_2024   # 03_panel reads YEARS[year]; the module's own dict is not written to disk

PSEUDO_2025 = "2025-07-07"
DROP_2025 = ("2025-06-27", "2025-07-18")
CONSULT_DAY0 = {"primary 30 Jun 2025": "2025-06-30", "check 27 Jun 2025": "2025-06-27"}

ALLOWED_RESULTS = ("rev_placebo2024", "rev_consultation2025")
ALLOWED_PLA = ("failed_2024", "universe_2024", "st_spells_2024", "st_transitions_2024", "name_delist_2024",
               "groups_2024", "matches_2024", "panel_2024", "st_validation_2024")


# ------------------------------------------------------------------ output guard
def safe_write(path):
    """Return path if this script may write it: a new file, or one of its own outputs. Refuse anything else."""
    path = Path(path)
    if path.exists():
        own = (path.parent == RESULTS and path.name.startswith(ALLOWED_RESULTS)) or \
              (path.parent == PLA and path.name.startswith(ALLOWED_PLA))
        if not own:
            raise FileExistsError(f"refusing to overwrite existing file: {path}")
    return path


def write_csv(df, path):
    path = safe_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    LOG.info("wrote %s (%d rows)", path, len(df))


def write_parquet(df, path):
    path = safe_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    LOG.info("wrote %s (%d rows)", path, len(df))


def winsor(s):
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    return s.clip(lo, hi)


def universe_full():
    """All main and growth codes in the cached stock list (data/raw/szse_stock.json), via 01_download.stage_list."""
    return M01.stage_list()


# ------------------------------------------------------------------ stage: bars
def fetch_bars(code, ex, qfq):
    folder = QFQ_2024 if qfq else BARS_2024
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.json"
    if path.exists():
        return "cached"
    time.sleep(SLEEP + SLEEP * random.random())
    param = f"{ex}{code},day,2024-01-01,{END_2024},640," + ("qfq" if qfq else "")
    data = http_get_json(QQ_URL, params={"param": param}, log=LOG)
    if data.get("code") != 0:
        raise RuntimeError(f"api code {data.get('code')} {data.get('msg')}")
    series = (data.get("data") or {}).get(f"{ex}{code}")
    if series is None:
        raise RuntimeError("series missing from response")
    key = "qfqday" if qfq else "day"
    rows = series.get(key, [])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"code": code, "rows": rows,
                               "meta": {k: v for k, v in series.items() if k != key}}, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)
    return "ok"


def run_pool(items, fn):
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fn, *it): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 - every failure is recorded, nothing is imputed
                failures.append((it[0], f"{type(exc).__name__}: {exc}"[:300]))
            if done % 500 == 0 or done == len(items):
                LOG.info("progress %d/%d failures=%d", done, len(items), len(failures))
    return failures


def stage_bars():
    ensure_dirs()
    PLA.mkdir(parents=True, exist_ok=True)
    stock = universe_full()
    LOG.info("full stock list, main+growth codes: %d", len(stock))
    items = [(r["code"], r["exchange"], False) for r in stock]
    failures = []
    for attempt in range(2):  # the second pass retries whatever failed in the first
        todo = [it for it in items if not (BARS_2024 / f"{it[0]}.json").exists()]
        if not todo:
            break
        LOG.info("bars pass %d: %d requests", attempt + 1, len(todo))
        failures = run_pool(todo, fetch_bars)
    LOG.info("bars: %d files, %d failures", len(list(BARS_2024.glob("*.json"))), len(failures))

    ex_items = []
    for r in stock:
        rows = read_bars(r["code"])
        if rows is None:
            continue
        if any(isinstance(x[6], dict) and x[6] and START_2024 <= x[0] <= END_2024 for x in rows):
            ex_items.append((r["code"], r["exchange"], True))
    LOG.info("codes with an ex-date in 2024: %d; fetching qfq", len(ex_items))
    qfail = []
    for attempt in range(2):
        todo = [it for it in ex_items if not (QFQ_2024 / f"{it[0]}.json").exists()]
        if not todo:
            break
        qfail = run_pool(todo, fetch_bars)
    rows = [{"stage": "bars", "key": c, "reason": why} for c, why in failures]
    rows += [{"stage": "qfq", "key": c, "reason": why} for c, why in qfail]
    write_csv(pd.DataFrame(rows, columns=["stage", "key", "reason"]), PLA / "failed_2024.csv")


def read_bars(code):
    p = BARS_2024 / f"{code}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["rows"]


# ------------------------------------------------------------------ stage: announcements
class _Fail:
    def __init__(self):
        self.rows = []

    def add(self, key, reason):
        self.rows.append({"stage": "ann", "key": str(key), "reason": str(reason)[:300]})


def candidate_codes():
    with open(DATA / "candidate_codes.csv", encoding="utf-8") as f:
        return {r["code"] for r in csv.DictReader(f)}


def stage_ann():
    stock = {r["code"]: r for r in universe_full()}
    anns = M02.load_announcements()
    cat_codes = set(c for c in stock if c in anns) | (candidate_codes() & set(stock))
    todo = sorted(c for c in cat_codes if not (ANN_FULL / f"{c}.json").exists())
    LOG.info("codes with category or keyword announcements: %d; full lists to fetch: %d",
             len(cat_codes), len(todo))
    fail = _Fail()

    def one(code):
        time.sleep(SLEEP + SLEEP * random.random())
        M02.fetch_full_list(code, stock[code]["orgId"], fail)  # writes only missing cache files

    with ThreadPoolExecutor(max_workers=ANN_WORKERS) as ex:
        list(ex.map(one, todo))
    LOG.info("announcement lists fetched; failures %d", len(fail.rows))
    write_csv(pd.DataFrame(fail.rows, columns=["stage", "key", "reason"]), PLA / "failed_2024_ann.csv")


# ------------------------------------------------------------------ stage: universe, spells, validation
def ann_records(code, anns, end):
    """Announcement records of one code, as 02_st_status builds them: full list if cached, else category rows.
    Only records dated on or before `end` are used."""
    full = M02.load_full(code)
    if full is not None:
        recs = [{"date": dt.datetime.fromtimestamp(r["announcementTime"] / 1000,
                                                   tz=dt.timezone(dt.timedelta(hours=8))).date().isoformat(),
                 "sec_name": r.get("secName") or "", "title": r.get("announcementTitle") or "",
                 "announcement_id": r.get("announcementId")} for r in full]
    elif code in anns:
        recs = [{"date": a["date"], "sec_name": a["sec_name"], "title": a["title"],
                 "announcement_id": a["announcement_id"]} for a in anns[code]]
    else:
        recs = []
    recs = [r for r in recs if r["date"] <= end]
    return sorted(recs, key=lambda a: (a["date"], str(a["announcement_id"]))), full is not None


def bar_summary(code):
    rows = read_bars(code)
    if not rows:
        return None
    win = [x for x in rows if START_2024 <= x[0] <= END_2024]
    if not win:
        return None
    return {"n": len(win), "first": win[0][0], "last": win[-1][0],
            "ex": sum(1 for x in win if isinstance(x[6], dict) and x[6]), "rows": rows}


def build_universe_2024():
    rows = []
    for r in universe_full():
        s = bar_summary(r["code"])
        if s is None:
            continue
        rows.append({**r, "n_bars_2024": s["n"], "first_bar_2024": s["first"], "last_bar_2024": s["last"],
                     "n_exdates_2024": s["ex"],
                     "has_full_list": (ANN_FULL / f"{r['code']}.json").exists()})
    return rows


def delist_period(recs, end):
    """Delisting-arrangement period (name contains 退), as 02_st_status.main builds it, for records up to `end`."""
    entry = [a["date"] for a in recs if "退市整理期" in (a["title"] or "") and not M02.EXCLUDE_TITLE.search(a["title"] or "")]
    name_days = [a["date"] for a in recs if M02.parse_name(a["sec_name"])[1]]
    if not name_days and not entry:
        return None
    start = min(name_days + entry[:1]) if name_days else entry[0]
    if entry:
        start = min(start, entry[0])
    last_name = max(name_days) if name_days else None
    ended = bool(recs) and last_name is not None and last_name < recs[-1]["date"] and \
        not M02.parse_name(recs[-1]["sec_name"])[1]
    return {"start": start, "end": last_name if ended else end,
            "note": "name ended 退" if ended else "open (delisting arrangement continues at data end)"}


def stage_spells():
    ensure_dirs()
    PLA.mkdir(parents=True, exist_ok=True)
    uni = build_universe_2024()
    LOG.info("universe with bars in 2024 (full stock list): %d", len(uni))
    write_csv(pd.DataFrame(uni), PLA / "universe_2024.csv")
    anns = M02.load_announcements()
    calendar = [d for d in M02.load_calendar() if d <= END_2024]
    spells, transitions, delists = [], [], []
    n_full, n_cat_only = 0, 0
    for r in uni:
        code = r["code"]
        s = bar_summary(code)
        recs, has_full = ann_records(code, anns, END_2024)
        n_full += has_full
        n_cat_only += (not has_full) and bool(recs)
        seg, recs_tr = M02.build_timeline(code, recs, calendar)
        transitions.extend(recs_tr)
        cal_code = [d for d in calendar if d <= s["last"]]  # a status cannot run past the last bar
        spells.extend(M02.spells_from_segments(code, seg, cal_code))
        dp = delist_period(recs, END_2024)
        if dp:
            delists.append({"code": code, **dp})
    LOG.info("codes with full announcement lists: %d; category rows only: %d", n_full, n_cat_only)
    write_csv(pd.DataFrame(spells, columns=["code", "start", "end", "type", "flag"]), PLA / "st_spells_2024.csv")
    write_csv(pd.DataFrame(transitions, columns=["code", "kind", "from_name", "to_name", "ann_date", "decision_date",
                                                 "effective", "flag", "note"]),
              PLA / "st_transitions_2024.csv")
    write_csv(pd.DataFrame(delists), PLA / "name_delist_2024.csv")
    validation_2024(uni, load_spells_2024(), load_delist_2024(), calendar)


def load_spells_2024():
    out = {}
    with open(PLA / "st_spells_2024.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["code"], []).append((r["start"], r["end"], r["type"]))
    return out


def load_delist_2024():
    out = {}
    with open(PLA / "name_delist_2024.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["code"], []).append((r["start"], r["end"]))
    return out


def validation_2024(uni, spells, delist, calendar):
    """ST-status rule checks for 2024 (implementation_spec.md, validation (a)-(c), applied to 2024).
    The main-board ST limit was 5% all of 2024 (no change before the placebo pseudo-event), so ST daily
    moves beyond 5.5% should be rare. Ex-date and delisting-arrangement days are excluded, as in 02."""
    cal_idx = {d: k for k, d in enumerate(calendar)}
    in_spell = lambda c, d: any(a <= d <= b for a, b, _ in spells.get(c, []))  # noqa: E731
    in_delist = lambda c, d: any(a <= d <= b for a, b in delist.get(c, []))  # noqa: E731
    stats = {k: 0 for k in ("a_pre_days", "a_pre_big", "a_pre_mid", "a_pre_beyond", "a_pre_lim",
                            "a_full_days", "a_full_big", "a_full_beyond", "b_n", "b_big", "gap_days")}
    beyond = []
    for r in uni:
        if r["group"] != "main":
            continue
        rows = read_bars(r["code"])
        complete = len(rows) < 640
        for i in range(1, len(rows)):
            d, close, prev_close = rows[i][0], float(rows[i][2]), float(rows[i - 1][2])
            if not (START_2024 <= d <= END_2024) or rows[i][6]:
                continue
            if in_delist(r["code"], d):
                continue
            if d not in cal_idx or rows[i - 1][0] not in cal_idx or cal_idx[d] - cal_idx[rows[i - 1][0]] != 1:
                stats["gap_days"] += 1
                continue
            if prev_close <= 0:
                continue
            ret = close / prev_close - 1.0
            st_now = in_spell(r["code"], d)
            if st_now:
                up, dn = M02.cents_limits(prev_close, 5)
                stats["a_full_days"] += 1
                if abs(ret) > 0.055:
                    stats["a_full_big"] += 1
                if close > up + 1e-9 or close < dn - 1e-9:
                    stats["a_full_beyond"] += 1
                    beyond.append((r["code"], d, rows[i - 1][2], rows[i][2], round(100 * ret, 2)))
                if d <= FREEZE_2024:
                    stats["a_pre_days"] += 1
                    if abs(ret) > 0.055:
                        stats["a_pre_big"] += 1
                    if 0.050 < abs(ret) <= 0.055:
                        stats["a_pre_mid"] += 1
                    if close > up + 1e-9 or close < dn - 1e-9:
                        stats["a_pre_beyond"] += 1
                    if abs(close - up) < 1e-9 or abs(close - dn) < 1e-9:
                        stats["a_pre_lim"] += 1
            elif (not complete) or i >= 60:  # as 02: drop the first 60 bars of a listing
                stats["b_n"] += 1
                if abs(ret) > 0.105:
                    stats["b_big"] += 1
    # (c) ST counts on the freeze date, by board, against the expected 94 main and 25 growth
    counts = {"main_ST": 0, "growth_ST": 0, "main_SH": 0, "main_SZ": 0, "growth_STAR_ST": 0}
    for r in uni:
        if not in_spell(r["code"], FREEZE_2024):
            continue
        if r["group"] == "main":
            counts["main_ST"] += 1
            counts["main_SH" if r["exchange"] == "sh" else "main_SZ"] += 1
        else:
            counts["growth_ST"] += 1
            counts["growth_STAR_ST"] += r["code"].startswith(("688", "689"))
    rows_out = [
        ("a", "ST main-board stock-days 2 Jan - 5 Jul 2024 (ex-dates, delisting days, gaps excluded)", stats["a_pre_days"], ""),
        ("a", "share of pre-freeze ST days with |ret| > 5.5%", round(stats["a_pre_big"] / stats["a_pre_days"], 6) if stats["a_pre_days"] else "", stats["a_pre_big"]),
        ("a", "share of pre-freeze ST days with 5.0% < |ret| <= 5.5%", round(stats["a_pre_mid"] / stats["a_pre_days"], 6) if stats["a_pre_days"] else "", stats["a_pre_mid"]),
        ("a", "share of pre-freeze ST days with close beyond the 5% limit (rounded)", round(stats["a_pre_beyond"] / stats["a_pre_days"], 6) if stats["a_pre_days"] else "", stats["a_pre_beyond"]),
        ("a", "share of pre-freeze ST days with close exactly at the 5% limit", round(stats["a_pre_lim"] / stats["a_pre_days"], 6) if stats["a_pre_days"] else "", stats["a_pre_lim"]),
        ("a", "ST main-board stock-days 2 Jan - 24 Dec 2024 (whole year, 5% limit)", stats["a_full_days"], ""),
        ("a", "share of whole-year ST days with |ret| > 5.5%", round(stats["a_full_big"] / stats["a_full_days"], 6) if stats["a_full_days"] else "", stats["a_full_big"]),
        ("a", "share of whole-year ST days with close beyond the 5% limit", round(stats["a_full_beyond"] / stats["a_full_days"], 6) if stats["a_full_days"] else "", stats["a_full_beyond"]),
        ("b", "non-ST main-board stock-days 2024 (first 60 bars dropped)", stats["b_n"], ""),
        ("b", "share of non-ST days with |ret| > 10.5%", round(stats["b_big"] / stats["b_n"], 6) if stats["b_n"] else "", stats["b_big"]),
        ("c", "main-board ST stocks on 5 Jul 2024 (total)", counts["main_ST"], "expected ~94"),
        ("c", "  Shanghai (600,601,603,605)", counts["main_SH"], ""),
        ("c", "  Shenzhen (000,001,002,003)", counts["main_SZ"], ""),
        ("c", "growth-group ST stocks on 5 Jul 2024 (total, incl. 688/689 STAR)", counts["growth_ST"], "expected ~25"),
        ("c", "  of which STAR (688/689)", counts["growth_STAR_ST"], ""),
        ("info", "main-board stock-days with a gap in bars (not the previous trading day), excluded", stats["gap_days"], ""),
    ]
    write_csv(pd.DataFrame(rows_out, columns=["check", "metric", "value", "count_or_note"]),
              RESULTS / "rev_placebo2024_st_validation.csv")
    write_csv(pd.DataFrame(beyond, columns=["code", "date", "prev_close", "close", "ret_pct"]),
              PLA / "st_validation_2024_beyond_limit.csv")
    for r in rows_out:
        LOG.info("validation (%s) %s = %s [%s]", *r)
    return counts, stats


# ------------------------------------------------------------------ stage: panel
def load_raw_2024(code):
    rows = read_bars(code)
    cols = ["date", "open", "close", "high", "low", "volume", "ev", "turnover", "amount"]
    df = pd.DataFrame([r[:9] for r in rows], columns=cols) if rows else pd.DataFrame(columns=cols)
    if df.empty:
        return df
    for c in ["open", "close", "high", "low", "volume", "turnover", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["exdate"] = df["ev"].map(lambda x: isinstance(x, dict) and len(x) > 0)
    df = df.drop(columns=["ev"])
    return df[(df["date"] >= BASE_START_2024) & (df["date"] <= END_2024)].reset_index(drop=True)


def load_qfq_2024(code):
    p = QFQ_2024 / f"{code}.json"
    if not p.exists():
        return None
    return {r[0]: float(r[2]) for r in json.loads(p.read_text(encoding="utf-8"))["rows"]}


def stage_panel():
    ensure_dirs()
    uni_rows = build_universe_2024()
    universe = {r["code"]: {"group": r["group"], "exchange": r["exchange"], "name": r["name"]} for r in uni_rows}
    spells = load_spells_2024()
    delist = load_delist_2024()
    # 03_panel reads raw bars through these module-level functions: point them at the 2024 files
    M03.BASE_START, M03.BASE_END = BASE_START_2024, END_2024
    M03.load_raw_frame = load_raw_2024
    M03.load_qfq_close = load_qfq_2024
    base = M03.build_base(universe)
    base = M03.daily_st_flags(base, spells)
    base = M03.apply_delist(base, delist)
    gdf, matches, feats = M03.build_groups(base, spells, universe, 2024)
    bal, sd = M03.balance_table(gdf, feats, 2024)
    write_csv(gdf, PLA / "groups_2024.csv")
    write_csv(matches, PLA / "matches_2024.csv")
    write_csv(bal, RESULTS / "rev_placebo2024_balance.csv")
    write_csv(sd, RESULTS / "rev_placebo2024_balance_std_diff.csv")
    audit = []
    panel = M03.make_panel(base, spells, delist, gdf, 2024, audit=audit)
    write_csv(pd.DataFrame(audit), RESULTS / "rev_placebo2024_st_rule_drops.csv")
    write_parquet(panel, PLA / "panel_2024.parquet")
    counts = gdf.groupby(["group", "market"]).size().rename("n").reset_index()
    matched = gdf[gdf["matched"]].groupby("group").size().rename("n_matched").reset_index()
    write_csv(counts.merge(matched, on="group", how="left"), RESULTS / "rev_placebo2024_group_counts.csv")
    LOG.info("panel_2024 rows %d, stocks %d, dates %s..%s", len(panel), panel["code"].nunique(),
             panel["date"].min().date(), panel["date"].max().date())


# ------------------------------------------------------------------ stage: analysis (2024 placebo)
def load_panel_file(path):
    d = pd.read_parquet(path)
    d["code"] = d["code"].astype(str)
    d["date_s"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    return d


def carry(d):
    """A3 outcomes. ON(t+1) = 100 ln(open_{t+1} / close_t), kept only when t+1 is the next trading day, in the same
    period, and not an ex-date. ON is winsorised at 1/99% first. C1 = 1(event) sign(r_t) ON(t+1) (zero on non-event
    days). C2 = sign(r_t) ON(t+1). Event = |simple return| >= 4.9% or close at the rounded 5% limit (05 rule 'level')."""
    x = d.copy()
    x["cal"] = x["date_s"].map(M05.CAL_IDX)
    look = x[["code", "cal", "open", "exdate", "date_s", "post"]].copy()
    look["cal"] = look["cal"] - 1
    look = look.rename(columns={"open": "open_1", "exdate": "exd_1", "date_s": "date_1", "post": "post_1"})
    x = x.merge(look, on=["code", "cal"], how="left")
    exd1 = x["exd_1"].fillna(True).astype(bool)
    ok = x["date_1"].notna() & (x["post_1"] == x["post"]) & (~exd1)
    on = 100 * np.log(x["open_1"] / x["close"])
    x["ON"] = np.where(ok, on, np.nan)
    x["ON_w"] = winsor(x["ON"])
    sgn = np.sign(x["ret"])
    simple = 100 * np.expm1(x["ret"] / 100)
    r5u, r5d = M05.rounded_limits(x["prev_close"].values)
    ex = x["exdate"].fillna(False).astype(bool).values
    close = x["close"].values
    at_limit = (~ex) & ((close >= r5u - 1e-9) | (close <= r5d + 1e-9))
    event = ((simple.abs() >= 4.9).values | at_limit)
    x["C2"] = np.where(ok, sgn * x["ON_w"], np.nan)
    x["C1"] = np.where(ok, np.where(event, sgn * x["ON_w"], 0.0), np.nan)
    x["event"] = event.astype(float)
    return x.drop(columns=["open_1", "exd_1", "date_1", "post_1"])


def variance_shares(d):
    """A4 at stock x period level (pre / post). ON_t = r_t - ID_t, ID_t = 100 ln(close/open). Requires >= 40 days.
    C3 = V_ON / (V_ON + V_ID)."""
    x = d.copy()
    x["ID"] = 100 * np.log(x["close"] / x["open"])
    x["ONd"] = x["ret"] - x["ID"]
    grp = x.groupby("code")[["group", "market", "treated", "main"]].first()
    recs = []
    for (code, post), g in x.groupby(["code", "post"]):
        g = g.dropna(subset=["ONd", "ID"])
        if len(g) < M05.MIN_OBS:
            continue
        von = g["ONd"].var(ddof=1)
        vid = g["ID"].var(ddof=1)
        if not (von > 0 and vid > 0):
            continue
        cov = np.cov(g["ONd"], g["ID"], ddof=1)[0, 1]
        recs.append({"code": code, "post": int(post), "n_days": len(g), "V_ON": von, "V_ID": vid,
                     "two_cov": 2 * cov, "C3": von / (von + vid), "ln_V_ON": np.log(von), "ln_V_ID": np.log(vid)})
    v = pd.DataFrame(recs).join(grp, on="code")
    v["st_main_post"] = v["treated"] * v["main"] * v["post"]
    v["mkt_post"] = v["market"] + "_" + v["post"].astype(str)
    v["tr_post"] = v["treated"].astype(str) + "_" + v["post"].astype(str)
    return v


def model_a_block(rows, p, table, spec, lim_flags):
    """H1 (|r|, range), limit close (fixed pre-reform limits), A3 carry (C1, C2), and H3 events (y_on_w)."""
    for y in ["abs_ret_w", "range_w"]:
        M05.run(rows, table, spec, y, p, ["st_main_post"])
    M05.run(rows, table, spec, "limit_close", lim_flags, ["st_main_post"])
    c = carry(p)
    for y in ["C1", "C2"]:
        M05.run(rows, table, spec, y, c[c[y].notna()], ["st_main_post"])
    E = M05.h3_events(p)
    Ew = E[E["window_ok"]]
    M05.run(rows, table, spec, "y_on_w", Ew, ["st_main_post"])
    return c


def analysis_2024():
    M05.SAMPLE[2024] = (START_2024, END_2024)
    M05.EVENT[2024] = EVENT_2024
    M05.FREEZE[2024] = FREEZE_2024
    raw = load_panel_file(PLA / "panel_2024.parquet")
    p = M05.prep(raw, 2024, None)
    lim = M05.fixed_limit_flags(p)
    rows = []
    c = model_a_block(rows, p, "Placebo 2024", "Model A, pseudo-event 8 Jul 2024, sample to 24 Dec", lim)
    # A4 variance shares and ln Var(k) (A4 / A8 H2 spec at the same sample)
    L = M05.h2_long(p, "ret", 2024)
    M05.h2_regs(rows, L, "Placebo 2024 H2", "Model A on ln var, pseudo-event 8 Jul 2024")
    v = variance_shares(p)
    for y in ["C3", "ln_V_ON", "ln_V_ID"]:
        M05.run(rows, "Placebo 2024 A4", "Model A at stock x period, pseudo-event 8 Jul 2024", y, v,
                ["st_main_post"], fe=["code", "mkt_post", "tr_post"], cl=["code"], n_dates=2)
    # variant: sample ends 20 Sep 2024 (A6 request)
    rs = raw[raw["date_s"] <= END_2024_SHORT].copy()
    ps = M05.prep(rs, 2024, None)
    model_a_block(rows, ps, "Placebo 2024 ends 20 Sep", "Model A, pseudo-event 8 Jul 2024, sample to 20 Sep",
                  M05.fixed_limit_flags(ps))
    # reference: the same A3 carry outcomes (C1, C2) in the 2026 reform year and the existing 2025 placebo
    # (05_analysis.py does not compute them), so that the 2024 placebo can be read against the same definitions
    for yr, fname in ((2026, "panel_2026"), (2025, "panel_2025")):
        pr = M05.prep(load_panel_file(DATA / f"{fname}.parquet"), yr, None)
        cr = carry(pr)
        label = "reform (6 Jul 2026)" if yr == 2026 else "pseudo-event 7 Jul 2025"
        for y in ["C1", "C2"]:
            M05.run(rows, f"Reference {yr}", f"A3 carry, Model A, {label}", y, cr[cr[y].notna()], ["st_main_post"])
    write_csv(pd.DataFrame(rows), RESULTS / "rev_placebo2024_regressions.csv")
    # sample counts by group and period (pre = before 8 Jul 2024)
    lim = lim.assign(period=np.where(lim["post"] == 1, "post", "pre"))  # fixed pre-reform limits, as in the regressions
    sc = (lim.groupby(["group", "period"])
          .agg(stock_days=("code", "size"), stocks=("code", "nunique"), limit_closes=("limit_close", "sum"))
          .reset_index())
    write_csv(sc, RESULTS / "rev_placebo2024_sample_counts.csv")
    LOG.info("2024 analysis: %d regression rows; model-error count %d", len(rows), len(M05.ERRORS))


# ------------------------------------------------------------------ stage: consultation 2025
def consult_2025():
    raw25 = load_panel_file(DATA / "panel_2025.parquet")  # read only
    p = M05.prep(raw25, 2025, None)
    p = M05.fixed_limit_flags(p)
    p = carry(p)
    p["ret_w"] = winsor(p["ret"])
    cal = M05.CAL
    idx = M05.CAL_IDX
    rows = []
    for label, day0 in CONSULT_DAY0.items():
        i0 = idx[day0]
        pre = cal[i0 - 20:i0]
        for wname, (a, b) in (("days 0-4", (0, 4)), ("days 5-10", (5, 10))):
            post = cal[i0 + a:i0 + b + 1]
            sub = p[p["date_s"].isin(set(pre) | set(post))].copy()
            sub["st_w"] = sub["treated"] * sub["main"] * sub["date_s"].isin(set(post)).astype(int)
            overlap = " (window contains 2025 pseudo-event 7 Jul)" if post[-1] >= PSEUDO_2025 >= post[0] else ""
            spec = f"consultation {label}, pre days -20..-1, {wname}{overlap}"
            for y in ["ret_w", "abs_ret_w", "range_w", "limit_close", "C2"]:
                M05.run(rows, "Consultation 2025 DDD", spec, y, sub[sub[y].notna()], ["st_w"],
                        n_dates=len(set(pre) | set(post)))
    base = p
    pq = p[~p["date_s"].between(DROP_2025[0], DROP_2025[1])]
    for y in ["abs_ret_w", "range_w", "limit_close", "C2"]:
        M05.run(rows, "Placebo 2025 full (reference)", "Model A, pseudo-event 7 Jul 2025, full year", y,
                base[base[y].notna()], ["st_main_post"])
        M05.run(rows, "Placebo 2025 excl. 27 Jun - 18 Jul", "Model A, pseudo-event 7 Jul 2025, dates 27 Jun-18 Jul dropped",
                y, pq[pq[y].notna()], ["st_main_post"])
    write_csv(pd.DataFrame(rows), RESULTS / "rev_consultation2025_regressions.csv")
    LOG.info("consultation: %d rows; model-error count %d", len(rows), len(M05.ERRORS))


# ------------------------------------------------------------------ main
def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"bars": stage_bars, "ann": stage_ann, "spells": stage_spells, "panel": stage_panel,
             "analysis": analysis_2024, "consult": consult_2025}
    order = ["bars", "ann", "spells", "panel", "analysis", "consult"] if stage == "all" else [stage]
    for s in order:
        if s not in steps:
            raise SystemExit(f"unknown stage {s}")
        LOG.info("stage %s start", s)
        steps[s]()
        LOG.info("stage %s finished", s)


if __name__ == "__main__":
    main()
