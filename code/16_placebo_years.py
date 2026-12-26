"""Stage 16 (B1 of docs/revision_plan_2.md): placebo panels for 2021, 2022 and 2023.

Same construction as code/11_placebo2024.py for 2024, parameterised by year Y:
  sample           first trading day of Y to 24 December Y (bars 640 ending 24 Dec Y, as 11 requests them)
  pseudo-event     the Monday falling on 6-12 July Y (12 Jul 2021, 11 Jul 2022, 10 Jul 2023)
  freeze           last trading day before the pseudo-event
  matching window  first trading day of Y to 9 April Y
  controls         never ST from 1 January Y-1 to the freeze date
  status           from announcements dated on or before 24 December Y only (no look-ahead)

What this stage does NOT do: it estimates no treatment effect and computes no outcome (no carry-over,
variance, limit-hit regression). It builds data, validates it, and writes the validation table.

Differences from stage 11, all forced by the data
  * The stock list (data/raw/szse_stock.json) is used as in 11. Codes that the announcement keyword search finds
    but the stock list omits (fully delisted codes) are added from their announcement records (source column).
  * Announcement lists for 2020-2023 are cached in a new folder data/raw/ann_full_2020/ (the existing
    data/raw/ann_full/ starts in 2023). Candidate search runs over 1 Jan 2020 to 31 Dec 2023 (cache data/raw/cand_2020/).
  * The trading calendar in data/trading_calendar.csv starts on 13 Oct 2021, so an extended calendar from
    1 Dec 2019 is written to data/placebo_years/trading_calendar_ext.csv (calendar stage).
  * 02_st_status.load_calendar() is hard-coded to 2023-2026, so its timeline functions receive the extended calendar
    directly. 01/02/03 and 11 are imported unchanged and not modified.
  * Writes never overwrite a file of another stage: outputs go to data/placebo_years/, data/placebo{Y}/ and
    results/rev2_placebo_validation.csv / results/rev_placebo{Y}_*.csv. data/failed.csv is not rebuilt; failures
    are written per stage to data/placebo_years/failed_<stage>.csv.

Usage (repository root):  python3 code/16_placebo_years.py [calendar|cand|list|ann|bars|spells|panel|validate|all]

Stages
  calendar  extended trading calendar 1 Dec 2019 - 25 Dec 2026 (index bars) -> data/placebo_years/trading_calendar_ext.csv
  cand      keyword announcement search 1 Jan 2020 - 31 Dec 2023 -> data/raw/cand_2020/ (cache),
            data/placebo_years/candidate_hits_2020_2023.csv
  list      universe: stock list (main + growth A-shares) plus hit-only codes -> data/placebo_years/universe_ext.csv
  ann       full announcement lists 2020-01-01 .. 2023-12-31 -> data/raw/ann_full_2020/<code>.json (cache)
  bars      raw bars -> data/raw/bars_<Y>/<code>.json and qfq bars for codes with an ex-date in the sample
            -> data/raw/bars_qfq_<Y>/<code>.json, for Y = 2021, 2022, 2023
  spells    per year: universe, ST spells, transitions, delisting periods -> data/placebo<Y>/
  panel     per year: groups, matches, balance, panel -> data/placebo<Y>/panel_<Y>.parquet
  validate  per year: ST-rule checks, counts, dropped rows, balance, failures, inclusion rule
            -> results/rev2_placebo_validation.csv

Resumable: every download is cached per code and is skipped when the cache file exists. Failures are retried on
a second pass and then recorded.
"""
import os

# estimation is not run here, but the imported modules (05_analysis) are loaded as in 11: keep threads low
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
from common import DATA, RAW, RESULTS, code_market, ensure_dirs, get_logger, http_get_json  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M01 = _load("m01_download", "01_download.py")
M02 = _load("m02_st_status", "02_st_status.py")
M03 = _load("m03_panel", "03_panel.py")
M11 = _load("m11_placebo2024", "11_placebo2024.py")  # used for delist_period() only

LOG = get_logger("16_placebo_years")
YEARS = (2021, 2022, 2023)
WORKERS = 4             # per host (cninfo and the quote server each get at most 4 concurrent requests)
SLEEP = 0.15            # seconds between requests per worker, plus jitter
SH = dt.timezone(dt.timedelta(hours=8))
CAND_KEYS = ["风险警示", "退市整理期", "特别处理", "终止上市", "摘牌"]
EXT_CAL_FROM, EXT_CAL_TO = "2019-12-01", "2026-12-25"
ANN_FROM, ANN_TO = "2020-01-01", "2023-12-31"

OUT = DATA / "placebo_years"
CAND_DIR = RAW / "cand_2020"
ANN_DIR = RAW / "ann_full_2020"
CAL_DIR = RAW / "calendar_ext"
UNIVERSE_EXT = OUT / "universe_ext.csv"
HITS = OUT / "candidate_hits_2020_2023.csv"
CAL_EXT = OUT / "trading_calendar_ext.csv"
VALIDATION = RESULTS / "rev2_placebo_validation.csv"
ALLOWED_RES = ("rev2_placebo", "rev_placebo2021", "rev_placebo2022", "rev_placebo2023")


def pla_dir(y):
    return DATA / f"placebo{y}"


def bars_dir(y):
    return RAW / f"bars_{y}"


def qfq_dir(y):
    return RAW / f"bars_qfq_{y}"


# ------------------------------------------------------------------ output guard
def safe_write(path):
    """Refuse to overwrite anything that this stage does not own."""
    path = Path(path)
    if path.exists():
        own = (path.parent == OUT) or any(path.parent == pla_dir(y) for y in YEARS) or \
              (path.parent == RESULTS and path.name.startswith(ALLOWED_RES))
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


def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_failures(stage, rows):
    write_csv(pd.DataFrame(rows, columns=["stage", "key", "reason"]), OUT / f"failed_{stage}.csv")


# ------------------------------------------------------------------ calendar and year configuration
def load_cal_ext():
    with open(CAL_EXT, encoding="utf-8") as f:
        return [r["date"] for r in csv.DictReader(f)]


def year_cfg(y, cal):
    """Sample, pseudo-event, freeze and matching window for year y (same rule as 11 for 2024-2026)."""
    end = f"{y}-12-24"
    days = [d for d in cal if f"{y}-01-01" <= d <= end]
    start = days[0]
    mondays = [dt.date(y, 7, d) for d in range(6, 13) if dt.date(y, 7, d).weekday() == 0]
    assert len(mondays) == 1, mondays
    event = mondays[0].isoformat()
    assert event in cal, f"pseudo-event {event} is not a trading day"
    freeze = max(d for d in cal if d < event)
    return dict(start=start, end=end, event=event, freeze=freeze, match_start=start,
                match_end=f"{y}-04-09", never_start=f"{y - 1}-01-01", n_days=len(days))


def stage_calendar():
    ensure_dirs()
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    path = CAL_DIR / "sh000001_2022-01-05.json"
    if not path.exists():
        data = http_get_json(M01.QQ_URL, params={"param": f"sh000001,day,{EXT_CAL_FROM},2022-01-05,640,"}, log=LOG)
        rows = data["data"]["sh000001"]["day"]
        write_json_atomic(path, rows)
    dates = set()
    for p in list(CAL_DIR.glob("sh000001_*.json")) + list((RAW / "calendar").glob("sh000001_*.json")):
        for r in json.loads(p.read_text(encoding="utf-8")):
            dates.add(r[0])
    dates = sorted(d for d in dates if EXT_CAL_FROM <= d <= EXT_CAL_TO)
    write_csv(pd.DataFrame({"date": dates}), CAL_EXT)
    old = [r["date"] for r in csv.DictReader(open(DATA / "trading_calendar.csv", encoding="utf-8"))]
    ext_set = set(dates)
    lo, hi = old[0], old[-1]
    missing = [d for d in old if d not in ext_set]
    extra = [d for d in dates if lo <= d <= hi and d not in set(old)]
    LOG.info("calendar: %d days %s..%s; existing calendar %s..%s, days missing from ext %d, extra in range %d",
             len(dates), dates[0], dates[-1], lo, hi, len(missing), len(extra))
    for y in range(2020, 2027):
        LOG.info("calendar %d: %d trading days", y, sum(d.startswith(str(y)) for d in dates))


# ------------------------------------------------------------------ candidate search (cninfo, 4 workers)
def month_windows(y0, y1):
    out = []
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            first = dt.date(y, m, 1)
            last = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
            out.append((first, last))
    return out


def search_pages(key, first, last, fail):
    """All pages of one keyword search for one month (cached per page, as 02 does for 2023-2026)."""
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    rows, page, total = [], 1, 0
    tag = f"{first:%Y%m}_{key}"
    while True:
        cache = CAND_DIR / f"{tag}_p{page}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            time.sleep(SLEEP + SLEEP * random.random())
            payload = {"pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext", "stock": "",
                       "searchkey": key, "secid": "", "category": "",
                       "seDate": f"{first:%Y-%m-%d}~{last:%Y-%m-%d}", "sortName": "", "sortType": "",
                       "isHLtitle": "true"}
            try:
                data = http_get_json(M02.ANN_URL, data=payload, method="POST", log=LOG)
            except RuntimeError as exc:
                fail.append(("cand", tag, f"page {page}: {exc}"[:300]))
                return rows
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        total = data.get("totalAnnouncement", 0)
        anns = data.get("announcements") or []
        rows.extend(anns)
        if not anns or page * 30 >= total:
            break
        page += 1
    if len(rows) != total:
        fail.append(("cand", tag, f"row count {len(rows)} != totalAnnouncement {total}"))
    return rows


def stage_cand():
    ensure_dirs()
    jobs = [(k, a, b) for k in CAND_KEYS for a, b in month_windows(2020, 2023)]
    fail, found = [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(search_pages, k, a, b, fail): (k, a) for k, a, b in jobs}
        for n, fut in enumerate(as_completed(futs), start=1):
            k, a = futs[fut]
            for r in fut.result():
                found.append((k, r))
            if n % 40 == 0 or n == len(jobs):
                LOG.info("cand progress %d/%d, announcements so far %d, failures %d", n, len(jobs), len(found), len(fail))
    hits = {}
    for k, r in found:
        code = r.get("secCode")
        if not code:
            continue
        d = dt.datetime.fromtimestamp(r["announcementTime"] / 1000, tz=SH).date().isoformat()
        h = hits.setdefault(code, {"ids": set(), "keys": set(), "first": d, "last": d, "last_name": "",
                                   "org": r.get("orgId") or "", "name_date": ""})
        h["ids"].add(r.get("announcementId"))
        h["keys"].add(k)
        h["first"] = min(h["first"], d)
        h["last"] = max(h["last"], d)
        if d >= h["name_date"]:
            h["name_date"] = d
            h["last_name"] = r.get("secName") or ""
            h["org"] = r.get("orgId") or h["org"]
    rows = [{"code": c, "sec_name_latest": h["last_name"], "org_id": h["org"], "n_announcements": len(h["ids"]),
             "first_date": h["first"], "last_date": h["last"], "keywords": "|".join(sorted(h["keys"]))}
            for c, h in sorted(hits.items())]
    write_csv(pd.DataFrame(rows), HITS)
    save_failures("cand", fail)
    LOG.info("candidate hits: %d codes, %d failures", len(rows), len(fail))


# ------------------------------------------------------------------ universe (stock list + hit-only codes)
def stage_list():
    base = M01.stage_list()   # cached stock list; main and growth A-shares only
    stock_codes = {r["code"] for r in base}
    hits = pd.read_csv(HITS, dtype=str)
    out = [dict(code=r["code"], name=r["name"], orgId=r["orgId"], group=r["group"], exchange=r["exchange"],
                source="stock_list") for r in base]
    extra = []
    for _, h in hits.iterrows():
        code = h["code"]
        if code in stock_codes:
            continue
        grp, ex = code_market(code)
        if grp is None:
            continue  # B-shares and other non-A codes are outside the universe, as in 11
        extra.append(dict(code=code, name=h["sec_name_latest"], orgId=h["org_id"], group=grp, exchange=ex,
                          source="announcement_only"))
    out += extra
    out.sort(key=lambda r: r["code"])
    write_csv(pd.DataFrame(out), UNIVERSE_EXT)
    LOG.info("universe_ext: %d codes = %d stock list + %d announcement-only (fully delisted, absent from stock list)",
             len(out), len(base), len(extra))
    for r in extra:
        LOG.info("announcement-only code %s %s (%s)", r["code"], r["name"], r["orgId"])


def universe_rows():
    if UNIVERSE_EXT.exists():
        return pd.read_csv(UNIVERSE_EXT, dtype={"code": str}).to_dict("records")
    return M01.stage_list()


# ------------------------------------------------------------------ announcement lists 2020-2023 (cninfo, 4 workers)
def fetch_full_2020(code, org_id):
    path = ANN_DIR / f"{code}.json"
    if path.exists():
        return "cached"
    rows, page, total = [], 1, None
    while True:
        time.sleep(SLEEP + SLEEP * random.random())
        payload = {"pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext", "stock": f"{code},{org_id}",
                   "searchkey": "", "secid": "", "category": "", "seDate": f"{ANN_FROM}~{ANN_TO}",
                   "sortName": "", "sortType": "", "isHLtitle": "true"}
        data = http_get_json(M02.ANN_URL, data=payload, method="POST", log=LOG)
        anns = data.get("announcements") or []
        rows.extend(anns)
        total = data.get("totalAnnouncement", 0)
        if not anns or page * 30 >= total:
            break
        page += 1
    if len(rows) != total:
        raise RuntimeError(f"row count {len(rows)} != totalAnnouncement {total}")
    write_json_atomic(path, rows)
    return "ok"


def stage_ann():
    ensure_dirs()
    uni = pd.read_csv(UNIVERSE_EXT, dtype=str)
    uni_codes = set(uni["code"])
    hits = set(pd.read_csv(HITS, dtype=str)["code"])
    prev = set(pd.read_csv(DATA / "candidate_codes.csv", dtype=str)["code"])          # keyword list 2023-2026
    cat = set(pd.read_csv(DATA / "announcements_st.csv", dtype=str)["code"].dropna())  # category ST list 2023-2026
    st_name = {r["code"] for _, r in uni.iterrows()
               if str(r["name"]).startswith(("ST", "*ST", "S*ST")) or "退" in str(r["name"])}
    targets = sorted((hits | prev | cat | st_name) & uni_codes)
    org = dict(zip(uni["code"], uni["orgId"]))
    todo = [c for c in targets if not (ANN_DIR / f"{c}.json").exists()]
    LOG.info("announcement lists 2020-2023: %d target codes, %d to fetch", len(targets), len(todo))
    fail = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch_full_2020, c, org[c]): c for c in todo}
        for n, fut in enumerate(as_completed(futs), start=1):
            c = futs[fut]
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 - recorded, nothing imputed
                fail.append(("ann", c, f"{type(exc).__name__}: {exc}"[:300]))
            if n % 100 == 0 or n == len(todo):
                LOG.info("ann progress %d/%d failures %d", n, len(todo), len(fail))
    save_failures("ann_2020", fail)
    LOG.info("ann lists cached: %d; failures %d", len(list(ANN_DIR.glob("*.json"))), len(fail))


# ------------------------------------------------------------------ daily bars (quote server, 4 workers)
def fetch_bars(y, code, ex, qfq):
    folder = qfq_dir(y) if qfq else bars_dir(y)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.json"
    if path.exists():
        return "cached"
    time.sleep(SLEEP + SLEEP * random.random())
    param = f"{ex}{code},day,{y}-01-01,{y}-12-24,640," + ("qfq" if qfq else "")
    data = http_get_json(M01.QQ_URL, params={"param": param}, log=LOG)
    if data.get("code") != 0:
        raise RuntimeError(f"api code {data.get('code')} {data.get('msg')}")
    series = (data.get("data") or {}).get(f"{ex}{code}")
    if series is None:
        raise RuntimeError("series missing from response")
    key = "qfqday" if qfq else "day"
    rows = series.get(key, [])   # empty for codes not yet listed in year y
    write_json_atomic(path, {"code": code, "rows": rows,
                             "meta": {k: v for k, v in series.items() if k != key}})
    return "ok"


def run_pool(items, fn):
    failures, done = [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fn, *it): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                failures.append((it[1], f"{type(exc).__name__}: {exc}"[:300]))
            if done % 500 == 0 or done == len(items):
                LOG.info("progress %d/%d failures=%d", done, len(items), len(failures))
    return failures


def read_rows(y, code, qfq=False):
    p = (qfq_dir(y) if qfq else bars_dir(y)) / f"{code}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["rows"]


def has_exdate(rows, start, end):
    return any(isinstance(x[6], dict) and x[6] and start <= x[0] <= end for x in rows)


def stage_bars(codes=None):
    ensure_dirs()
    if codes is None:
        codes = [(r["code"], r["exchange"]) for r in universe_rows()]
    LOG.info("bars: %d codes per year", len(codes))
    for y in YEARS:
        cfg_end = f"{y}-12-24"
        items = [(y, c, ex, False) for c, ex in codes]
        fails = []
        for attempt in range(2):  # the second pass retries whatever failed in the first
            todo = [it for it in items if not (bars_dir(y) / f"{it[1]}.json").exists()]
            if not todo:
                break
            LOG.info("bars %d pass %d: %d requests", y, attempt + 1, len(todo))
            fails = run_pool(todo, fetch_bars)
        ex_items = []
        for c, ex in codes:
            rows = read_rows(y, c)
            if rows and has_exdate(rows, f"{y}-01-01", cfg_end):
                ex_items.append((y, c, ex, True))
        LOG.info("bars %d: codes with an ex-date in the sample: %d; fetching qfq", y, len(ex_items))
        qfails = []
        for attempt in range(2):
            todo = [it for it in ex_items if not (qfq_dir(y) / f"{it[1]}.json").exists()]
            if not todo:
                break
            qfails = run_pool(todo, fetch_bars)
        n_bar = len(list(bars_dir(y).glob("*.json")))
        n_nonempty = sum(1 for p in bars_dir(y).glob("*.json") if json.loads(p.read_text(encoding="utf-8"))["rows"])
        LOG.info("bars %d: files %d, non-empty %d, failures %d, qfq failures %d", y, n_bar, n_nonempty,
                 len(fails), len(qfails))
        save_failures(f"bars_{y}", [("bars", c, why) for c, why in fails] + [("qfq", c, why) for c, why in qfails])


# ------------------------------------------------------------------ ST spells, universe per year
def ann_records_2020(code, end):
    p = ANN_DIR / f"{code}.json"
    if not p.exists():
        return []
    rows = json.loads(p.read_text(encoding="utf-8"))
    recs = [{"date": dt.datetime.fromtimestamp(r["announcementTime"] / 1000, tz=SH).date().isoformat(),
             "sec_name": r.get("secName") or "", "title": r.get("announcementTitle") or "",
             "announcement_id": r.get("announcementId")} for r in rows]
    recs = [r for r in recs if r["date"] <= end]  # no look-ahead: announcements up to the year's end only
    return sorted(recs, key=lambda a: (a["date"], str(a["announcement_id"])))


def bar_window(y, code):
    rows = read_rows(y, code)
    if not rows:
        return None
    win = [x for x in rows if f"{y}-01-01" <= x[0] <= f"{y}-12-24"]
    if not win:
        return None
    return {"rows": rows, "n": len(win), "first": win[0][0], "last": win[-1][0],
            "ex": sum(1 for x in win if isinstance(x[6], dict) and x[6])}


def stage_spells():
    cal_all = load_cal_ext()
    meta = {r["code"]: r for r in universe_rows()}
    for y in YEARS:
        cfg = year_cfg(y, cal_all)
        end = cfg["end"]
        cal = [d for d in cal_all if "2020-01-01" <= d <= end]
        uni, spells_rows, trans_rows, delist_rows = [], [], [], []
        for code, m in meta.items():
            s = bar_window(y, code)
            if s is None:
                continue
            recs = ann_records_2020(code, end)
            has_full = (ANN_DIR / f"{code}.json").exists()
            uni.append({"code": code, "name": m["name"], "group": m["group"], "exchange": m["exchange"],
                        "source": m.get("source", "stock_list"), "n_bars_year": s["n"], "first_bar_year": s["first"],
                        "last_bar_year": s["last"], "n_exdates_year": s["ex"], "has_full_list": has_full,
                        "n_ann_to_end": len(recs)})
            if not recs:
                continue
            seg, tr = M02.build_timeline(code, recs, cal)
            trans_rows.extend(tr)
            cal_code = [d for d in cal if d <= s["last"]]  # a status cannot run past the last bar
            spells_rows.extend(M02.spells_from_segments(code, seg, cal_code))
            dp = M11.delist_period(recs, end)
            if dp:
                delist_rows.append({"code": code, **dp})
        write_csv(pd.DataFrame(uni), pla_dir(y) / f"universe_{y}.csv")
        write_csv(pd.DataFrame(spells_rows, columns=["code", "start", "end", "type", "flag"]),
                  pla_dir(y) / f"st_spells_{y}.csv")
        write_csv(pd.DataFrame(trans_rows, columns=["code", "kind", "from_name", "to_name", "ann_date",
                                                    "decision_date", "effective", "flag", "note"]),
                  pla_dir(y) / f"st_transitions_{y}.csv")
        write_csv(pd.DataFrame(delist_rows), pla_dir(y) / f"name_delist_{y}.csv")
        LOG.info("%d: universe %d codes with bars, %d with full lists, %d ST spells, %d transitions",
                 y, len(uni), sum(u["has_full_list"] for u in uni), len(spells_rows), len(trans_rows))


# ------------------------------------------------------------------ groups, matching, panel
def load_spells(y):
    out = {}
    with open(pla_dir(y) / f"st_spells_{y}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["code"], []).append((r["start"], r["end"], r["type"]))
    return out


def load_delist(y):
    out = {}
    with open(pla_dir(y) / f"name_delist_{y}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["code"], []).append((r["start"], r["end"]))
    return out


def load_universe(y):
    df = pd.read_csv(pla_dir(y) / f"universe_{y}.csv", dtype={"code": str})
    return {r["code"]: {"group": r["group"], "exchange": r["exchange"], "name": r["name"]} for _, r in df.iterrows()}


def make_raw_loader(y):
    cols = ["date", "open", "close", "high", "low", "volume", "ev", "turnover", "amount"]
    lo, hi = f"{y - 1}-12-01", f"{y}-12-24"

    def load(code):
        rows = read_rows(y, code)
        if not rows:
            return pd.DataFrame(columns=cols[:6] + ["exdate", "turnover", "amount"])
        df = pd.DataFrame([r[:9] for r in rows], columns=cols)
        for c in ["open", "close", "high", "low", "volume", "turnover", "amount"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["exdate"] = df["ev"].map(lambda x: isinstance(x, dict) and len(x) > 0)
        df = df.drop(columns=["ev"])
        return df[(df["date"] >= lo) & (df["date"] <= hi)].reset_index(drop=True)

    return load


def make_qfq_loader(y):
    def load(code):
        p = qfq_dir(y) / f"{code}.json"
        if not p.exists():
            return None
        return {r[0]: float(r[2]) for r in json.loads(p.read_text(encoding="utf-8"))["rows"]}

    return load


def drop_counts(base, gdf, panel, audit, cfg):
    """Stock-days dropped at each step of 03.make_panel, for the sample used (matched and treated stocks)."""
    win = base[(base["date"] >= cfg["start"]) & (base["date"] <= cfg["end"])]
    matched = dict(zip(gdf["code"], gdf["matched"]))
    keep = set(gdf.loc[gdf["matched"] | (gdf["group"].isin(["MT", "GT"]) & gdf["eligible"]), "code"])
    sub = win[win["code"].isin(keep)]
    s1 = sub[~sub["delist_name"]]
    s2 = s1[s1["prev_close"].notna()]
    s3 = s2[s2["amount"] > 0]
    st_rule = sum(a["st_rule_dropped_stock_days"] for a in audit)
    kept = len(s3) - st_rule
    assert kept == len(panel), (kept, len(panel))
    return {"stock_days_all_bars_in_sample": len(win), "stock_days_outside_matched_sample": len(win) - len(sub),
            "dropped_delisting_arrangement_days": len(sub) - len(s1), "dropped_no_previous_close": len(s1) - len(s2),
            "dropped_zero_amount": len(s2) - len(s3), "dropped_st_rule_pre_event_non_st": st_rule,
            "panel_rows": len(panel)}


def stage_panel():
    cal = load_cal_ext()
    for y in YEARS:
        cfg = year_cfg(y, cal)
        uni = load_universe(y)
        spells = load_spells(y)
        delist = load_delist(y)
        M03.YEARS[y] = {k: cfg[k] for k in ("start", "end", "event", "freeze", "match_start", "match_end", "never_start")}
        M03.load_raw_frame = make_raw_loader(y)
        M03.load_qfq_close = make_qfq_loader(y)
        base = M03.build_base(uni)
        base = M03.daily_st_flags(base, spells)
        base = M03.apply_delist(base, delist)
        gdf, matches, feats = M03.build_groups(base, spells, uni, y)
        bal, sd = M03.balance_table(gdf, feats, y)
        audit = []
        panel = M03.make_panel(base, spells, delist, gdf, y, audit=audit)
        d = drop_counts(base, gdf, panel, audit, cfg)
        pdir = pla_dir(y)
        write_csv(gdf, pdir / f"groups_{y}.csv")
        write_csv(matches, pdir / f"matches_{y}.csv")
        write_parquet(panel, pdir / f"panel_{y}.parquet")
        write_csv(bal, RESULTS / f"rev_placebo{y}_balance.csv")
        write_csv(sd, RESULTS / f"rev_placebo{y}_balance_std_diff.csv")
        write_csv(pd.DataFrame(audit), RESULTS / f"rev_placebo{y}_st_rule_drops.csv")
        counts = gdf.groupby(["group", "market"]).size().rename("n").reset_index()
        matched_n = gdf[gdf["matched"]].groupby("group").size().rename("n_matched").reset_index()
        write_csv(counts.merge(matched_n, on="group", how="left"), RESULTS / f"rev_placebo{y}_group_counts.csv")
        write_csv(pd.DataFrame([d]).T.reset_index().rename(columns={"index": "item", 0: "value"}),
                  OUT / f"drops_{y}.csv")
        LOG.info("%d: panel rows %d, stocks %d, %s..%s; drops %s", y, len(panel), panel["code"].nunique(),
                 panel["date"].min().date(), panel["date"].max().date(), d)


# ------------------------------------------------------------------ validation
def validate_year(y, cal, cfg):
    """ST-rule checks as validation_2024 in 11, applied to year y, plus counts, balance and failures."""
    end = cfg["end"]
    uni = load_universe(y)
    spells = load_spells(y)
    delist = load_delist(y)
    gdf = pd.read_csv(pla_dir(y) / f"groups_{y}.csv", dtype={"code": str})
    panel = pd.read_parquet(pla_dir(y) / f"panel_{y}.parquet")
    bal = pd.read_csv(RESULTS / f"rev_placebo{y}_balance.csv")
    sd = pd.read_csv(RESULTS / f"rev_placebo{y}_balance_std_diff.csv")
    cal_idx = {d: k for k, d in enumerate(cal)}
    in_spell = lambda c, d: any(a <= d <= b for a, b, _ in spells.get(c, []))  # noqa: E731
    in_delist = lambda c, d: any(a <= d <= b for a, b in delist.get(c, []))  # noqa: E731
    z = {k: 0 for k in ("full_days", "full_big", "full_beyond", "full_lim", "pre_days", "pre_big", "pre_beyond",
                        "pre_lim", "pre_mid", "nonst_main_n", "nonst_big", "nonst_at5", "gap_days")}
    beyond = []
    for code, u in uni.items():
        if u["group"] != "main":
            continue
        rows = read_rows(y, code)
        if not rows:
            continue
        for i in range(1, len(rows)):
            d, close, prev = rows[i][0], float(rows[i][2]), float(rows[i - 1][2])
            if not (f"{y}-01-01" <= d <= end) or rows[i][6]:
                continue
            if in_delist(code, d):
                continue
            if d not in cal_idx or rows[i - 1][0] not in cal_idx or cal_idx[d] - cal_idx[rows[i - 1][0]] != 1:
                z["gap_days"] += 1
                continue
            if prev <= 0:
                continue
            ret = close / prev - 1.0
            if in_spell(code, d):
                up, dn = M02.cents_limits(prev, 5)
                at_lim = abs(close - up) < 1e-9 or abs(close - dn) < 1e-9
                beyond_now = close > up + 1e-9 or close < dn - 1e-9
                z["full_days"] += 1
                z["full_big"] += abs(ret) > 0.055
                z["full_beyond"] += beyond_now
                z["full_lim"] += at_lim
                if beyond_now:
                    beyond.append((code, d, rows[i - 1][2], rows[i][2], round(100 * ret, 2)))
                if d <= cfg["freeze"]:
                    z["pre_days"] += 1
                    z["pre_big"] += abs(ret) > 0.055
                    z["pre_mid"] += 0.050 < abs(ret) <= 0.055
                    z["pre_beyond"] += beyond_now
                    z["pre_lim"] += at_lim
            else:
                z["nonst_main_n"] += 1
                z["nonst_big"] += abs(ret) > 0.055
                up, dn = M02.cents_limits(prev, 5)
                z["nonst_at5"] += abs(close - up) < 1e-9 or abs(close - dn) < 1e-9
    # ST counts at freeze, by board
    st_frz = {"main": 0, "growth": 0, "star_st": 0, "main_sh": 0, "main_sz": 0}
    for code, u in uni.items():
        if not in_spell(code, cfg["freeze"]):
            continue
        if u["group"] == "main":
            st_frz["main"] += 1
            st_frz["main_sh" if u["exchange"] == "sh" else "main_sz"] += 1
        else:
            st_frz["growth"] += 1
            st_frz["star_st"] += code.startswith(("688", "689"))
    grp = gdf.groupby(["group"]).size().to_dict()
    matched_n = gdf[gdf["matched"]].groupby("group").size().to_dict()
    elig_n = gdf[gdf["eligible"]].groupby("group").size().to_dict()
    gt_elig = int(elig_n.get("GT", 0))
    frac = lambda a, b: round(a / b, 6) if b else float("nan")  # noqa: E731
    max_sd = float(sd["std_diff"].abs().max())
    beyond_share = frac(z["full_beyond"], z["full_days"])
    include = (beyond_share < 0.005) and (gt_elig >= 15)
    n_undetected = z["nonst_at5"]
    rows = [
        ("calendar", "first trading day / pseudo-event / freeze", f"{cfg['start']} / {cfg['event']} / {cfg['freeze']}", ""),
        ("calendar", "trading days in sample (1 Jan to 24 Dec)", cfg["n_days"], ""),
        ("a", "main ST stock-days, whole year (5% limit)", z["full_days"], ""),
        ("a", "share of whole-year main ST days with |simple return| > 5.5%", frac(z["full_big"], z["full_days"]), z["full_big"]),
        ("a", "main ST days with close beyond the rounded 5% limit", z["full_beyond"], ""),
        ("a", "share of whole-year main ST days with close beyond the rounded 5% limit", beyond_share, z["full_beyond"]),
        ("a", "share of whole-year main ST days closing exactly at the 5% limit", frac(z["full_lim"], z["full_days"]), z["full_lim"]),
        ("a", "pre-freeze main ST stock-days", z["pre_days"], ""),
        ("a", "share of pre-freeze main ST days with |simple return| > 5.5%", frac(z["pre_big"], z["pre_days"]), z["pre_big"]),
        ("a", "share of pre-freeze main ST days with 5.0% < |return| <= 5.5%", frac(z["pre_mid"], z["pre_days"]), z["pre_mid"]),
        ("a", "pre-freeze main ST days closing beyond the rounded 5% limit", z["pre_beyond"], ""),
        ("a", "share of pre-freeze main ST days closing exactly at the 5% limit", frac(z["pre_lim"], z["pre_days"]), z["pre_lim"]),
        ("diag", "non-ST main stock-days (first 60 bars not dropped; ex-date, delisting and gap days excluded)", z["nonst_main_n"], ""),
        ("diag", "share of non-ST main days with |simple return| > 5.5%", frac(z["nonst_big"], z["nonst_main_n"]), z["nonst_big"]),
        ("diag", "non-ST main days closing exactly at a rounded 5% limit (undetected-ST signature)", z["nonst_at5"], ""),
        ("diag", "main stock-days with a gap in bars, excluded", z["gap_days"], ""),
        ("c", "main-board ST stocks at freeze (expected ~ no fixed value; compare with the 2024 placebo)", st_frz["main"], ""),
        ("c", "  Shanghai", st_frz["main_sh"], ""),
        ("c", "  Shenzhen", st_frz["main_sz"], ""),
        ("c", "growth-board ST stocks at freeze (incl. STAR)", st_frz["growth"], ""),
        ("c", "  of which STAR (688/689)", st_frz["star_st"], ""),
        ("groups", "MT (main ST at freeze) / eligible / matched", grp.get("MT", 0), f"{elig_n.get('MT', 0)} / {matched_n.get('MT', 0)}"),
        ("groups", "MC (main never ST) / eligible / matched", grp.get("MC", 0), f"{elig_n.get('MC', 0)} / {matched_n.get('MC', 0)}"),
        ("groups", "GT (growth ST at freeze) / eligible / matched", grp.get("GT", 0), f"{elig_n.get('GT', 0)} / {matched_n.get('GT', 0)}"),
        ("groups", "GC (growth never ST) / eligible / matched", grp.get("GC", 0), f"{elig_n.get('GC', 0)} / {matched_n.get('GC', 0)}"),
        ("balance", "largest |standardised difference| treated vs matched controls, across the four features", round(max_sd, 4), ""),
        ("panel", "panel rows", len(panel), f"stocks {panel['code'].nunique()}"),
        ("decision", "inclusion rule (B1): beyond-limit share < 0.5% of main ST days AND >= 15 eligible GT stocks",
         "INCLUDE" if include else "FAIL", f"beyond share {beyond_share}; eligible GT {gt_elig}"),
    ]
    return rows, beyond, dict(include=include, beyond=beyond_share, gt=gt_elig, undetected=n_undetected)


def failure_count(stage_glob):
    total = 0
    for p in sorted(OUT.glob(f"failed_{stage_glob}.csv")):
        total += max(0, sum(1 for _ in open(p, encoding="utf-8")) - 1)
    return total


def stage_validate():
    cal = load_cal_ext()
    out = []
    summary = {}
    for y in YEARS:
        cfg = year_cfg(y, cal)
        rows, beyond, dec = validate_year(y, cal, cfg)
        summary[y] = dec
        for r in rows:
            out.append({"year": y, "check": r[0], "metric": r[1], "value": r[2], "count_or_note": r[3]})
        write_csv(pd.DataFrame(beyond, columns=["code", "date", "prev_close", "close", "ret_pct"]),
                  pla_dir(y) / f"st_validation_{y}_beyond_limit.csv")
        uni = pd.read_csv(pla_dir(y) / f"universe_{y}.csv", dtype={"code": str})
        last_td = max(d for d in cal if f"{y}-01-01" <= d <= cfg["end"])  # last trading day of the sample
        last_bar = uni["last_bar_year"].astype(str)
        ceased = uni[last_bar < last_td]
        out.append({"year": y, "check": "universe", "metric": "codes with bars in the year (sample universe)",
                    "value": len(uni), "count_or_note": f"from stock list {int((uni['source'] == 'stock_list').sum())}, "
                                                          f"announcement-only {int((uni['source'] == 'announcement_only').sum())}"})
        out.append({"year": y, "check": "universe", "metric": "codes whose last bar is before the last trading day of the year (ceased or suspended)",
                    "value": len(ceased), "count_or_note": f"announcement-only {int((ceased['source'] == 'announcement_only').sum())}"})
        out.append({"year": y, "check": "universe", "metric": "codes with a full announcement list (2020-2023)",
                    "value": int(uni["has_full_list"].sum()), "count_or_note": ""})
        out.append({"year": y, "check": "failures", "metric": "failed bar requests (all years, see failed_bars_<Y>.csv)",
                    "value": failure_count(f"bars_{y}"), "count_or_note": "retried twice; not imputed"})
        out.append({"year": y, "check": "failures", "metric": "failed announcement-list requests (2020-2023)",
                    "value": failure_count("ann_2020"), "count_or_note": "not imputed; codes without a list have no ST spells"})
        out.append({"year": y, "check": "failures", "metric": "failed keyword-search requests (2020-2023)",
                    "value": failure_count("cand"), "count_or_note": "month/keyword pages that failed"})
    # the placebo universe must contain 300023 (delisted 2022) when it has bars in 2021 and 2022
    for y in YEARS:
        uni = pd.read_csv(pla_dir(y) / f"universe_{y}.csv", dtype={"code": str})
        hit = uni[uni["code"] == "300023"]
        out.append({"year": y, "check": "named code", "metric": "300023 (delisted 2022) has bars in the year",
                    "value": "yes" if len(hit) else "no",
                    "count_or_note": ("last bar " + hit["last_bar_year"].iloc[0]) if len(hit) else
                    "no bars in year; expected after its 2022 delisting"})
    df = pd.DataFrame(out)
    write_csv(df, VALIDATION)
    for y, dec in summary.items():
        LOG.info("%d decision: include=%s beyond_share=%s gt_eligible=%d undetected_signature=%d",
                 y, dec["include"], dec["beyond"], dec["gt"], dec["undetected"])


# ------------------------------------------------------------------ main
def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"calendar": stage_calendar, "cand": stage_cand, "list": stage_list, "ann": stage_ann,
             "bars": stage_bars, "spells": stage_spells, "panel": stage_panel, "validate": stage_validate}
    order = ["calendar", "cand", "list", "ann", "bars", "spells", "panel", "validate"] if stage == "all" else [stage]
    for s in order:
        if s not in steps:
            raise SystemExit(f"unknown stage {s}")
        LOG.info("stage %s start", s)
        steps[s]()
        LOG.info("stage %s finished", s)


if __name__ == "__main__":
    main()
