"""Stage 1: download stock list, ST announcements (2023-01..2026-12), raw daily bars and qfq bars.

Outputs
  data/raw/szse_stock.json               stock list (cninfo)
  data/raw/ann/<YYYYMMDD>_<YYYYMMDD>_p<n>.json  announcement pages (cache)
  data/raw/bars/<code>.json              raw daily bars (qq), cache
  data/raw/bars_qfq/<code>.json          qfq daily bars, only codes with an ex-date in 2025-2026
  data/stock_universe.csv                main+growth A-share codes, with first/last bar dates
  data/announcements_st.csv              de-duplicated ST-related announcements
  data/failed.csv                        download failures (rebuilt by every stage)

Usage: python3 code/01_download.py [list|ann|bars|qfq|all]
Resumable: cached responses are reused; failures are retried on the next run.
"""
import csv
import datetime as dt
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RAW, FailureLog, code_market, ensure_dirs, get_logger, http_get_json  # noqa: E402

LOG = get_logger("01_download")
MAX_WORKERS = 6
BAR_END = "2026-12-25"
BAR_START = "2024-12-01"
WIN_START, WIN_END = "2025-01-01", "2026-12-25"
ANN_START, ANN_END = dt.date(2023, 1, 1), dt.date(2026, 12, 31)
STOCK_LIST_URL = "http://www.cninfo.com.cn/new/data/szse_stock.json"
ANN_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
QQ_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"


# ---------------------------------------------------------------- stock list
def stage_list():
    ensure_dirs()
    path = RAW / "szse_stock.json"
    if path.exists():
        stocks = json.loads(path.read_text(encoding="utf-8"))["stockList"]
    else:
        data = http_get_json(STOCK_LIST_URL, log=LOG)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        stocks = data["stockList"]
    rows = []
    for s in stocks:
        if s.get("category") != "A股":
            continue
        grp, ex = code_market(s["code"])
        if grp is None:
            continue
        rows.append({"code": s["code"], "name": s["zwjc"], "orgId": s["orgId"], "group": grp, "exchange": ex})
    LOG.info("A-share main+growth codes in stock list: %d", len(rows))
    return rows


# ---------------------------------------------------------------- announcements
def _ann_window(start, end, fail):
    """Fetch all pages for [start, end]; split the window if the row count does not match the total."""
    key = f"{start:%Y%m%d}_{end:%Y%m%d}"
    rows, total = [], None
    page = 1
    while True:
        cache = RAW / "ann" / f"{key}_p{page}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            payload = {
                "pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext",
                "stock": "", "searchkey": "", "secid": "", "category": "category_tbclts_szsh",
                "seDate": f"{start:%Y-%m-%d}~{end:%Y-%m-%d}", "sortName": "", "sortType": "",
                "isHLtitle": "true",
            }
            try:
                data = http_get_json(ANN_URL, data=payload, method="POST", log=LOG)
            except RuntimeError as exc:
                fail.add(f"ann:{key}:p{page}", exc)
                return rows, False
            (RAW / "ann").mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        if total is None:
            total = data.get("totalAnnouncement", 0)
        anns = data.get("announcements") or []
        rows.extend(anns)
        if not anns or page * 30 >= total:
            break
        page += 1
        time.sleep(0.2)
    if len(rows) != total:
        if start < end:
            mid = start + (end - start) // 2
            r1, ok1 = _ann_window(start, mid, fail)
            r2, ok2 = _ann_window(mid + dt.timedelta(days=1), end, fail)
            return r1 + r2, ok1 and ok2
        fail.add(f"ann:{key}", f"row count {len(rows)} != totalAnnouncement {total}")
        return rows, False
    return rows, True


def stage_ann():
    fail = FailureLog("ann")
    months = []
    y, m = ANN_START.year, ANN_START.month
    while (y, m) <= (ANN_END.year, ANN_END.month):
        first = dt.date(y, m, 1)
        last = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1))
        months.append((first, last))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    all_rows, checks = [], []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_ann_window, a, b, fail): (a, b) for a, b in months}
        for fut in as_completed(futs):
            a, b = futs[fut]
            rows, ok = fut.result()
            all_rows.extend(rows)
            checks.append((a, len(rows), ok))
            LOG.info("announcements %s..%s rows=%d ok=%s", a, b, len(rows), ok)
    seen, out = set(), []
    for r in all_rows:
        aid = r.get("announcementId")
        if aid in seen:
            continue
        seen.add(aid)
        ts = dt.datetime.fromtimestamp(r["announcementTime"] / 1000, tz=dt.timezone(dt.timedelta(hours=8)))
        out.append({
            "announcement_id": aid,
            "code": r.get("secCode"),
            "sec_name": r.get("secName"),
            "date": ts.date().isoformat(),
            "title": r.get("announcementTitle"),
            "category": r.get("announcementType"),
        })
    out.sort(key=lambda r: (r["code"] or "", r["date"], r["announcement_id"]))
    with open(DATA / "announcements_st.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    fail.save()
    LOG.info("announcements unique=%d (raw rows %d), failures=%d", len(out), len(all_rows), len(fail.rows))


# ---------------------------------------------------------------- daily bars
def qq_param(code, ex, qfq):
    return f"{ex}{code},day,{BAR_START},{BAR_END},640," + ("qfq" if qfq else "")


def fetch_bars(code, ex, qfq):
    folder = RAW / ("bars_qfq" if qfq else "bars")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.json"
    if path.exists():
        return "cached"
    data = http_get_json(QQ_URL, params={"param": qq_param(code, ex, qfq)}, log=LOG)
    if data.get("code") != 0:
        raise RuntimeError(f"api code {data.get('code')} {data.get('msg')}")
    series = (data.get("data") or {}).get(f"{ex}{code}")
    if series is None:
        raise RuntimeError("series missing from response")
    key = "qfqday" if qfq else "day"
    rows = series.get(key, [])
    path.write_text(json.dumps({"code": code, "rows": rows, "meta": {k: v for k, v in series.items() if k not in (key,)}},
                               ensure_ascii=False), encoding="utf-8")
    return "ok"


def run_parallel(items, fn, fail, label):
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fn, *it): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 - every failure is logged, nothing imputed
                fail.add(f"{label}:{it[0]}", exc)
            if done % 500 == 0 or done == len(items):
                LOG.info("%s progress %d/%d failures=%d", label, done, len(items), len(fail.rows))


def stage_bars(universe):
    fail = FailureLog("bars")
    items = [(r["code"], r["exchange"], False) for r in universe]
    run_parallel(items, fetch_bars, fail, "bars")
    fail.save()


def summarise_universe(universe):
    """Keep codes with at least one raw bar in 2025-2026; record first/last bar and ex-date flags."""
    out, ex_codes = [], []
    for r in universe:
        path = RAW / "bars" / f"{r['code']}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        win = [x for x in rows if WIN_START <= x[0] <= WIN_END]
        if not win:
            continue
        ex_in = [x[0] for x in win if isinstance(x[6], dict) and x[6]]
        out.append({**r, "first_bar": rows[0][0], "last_bar": rows[-1][0], "n_bars_2025_26": len(win),
                    "first_bar_win": win[0][0], "last_bar_win": win[-1][0],
                    "n_exdates_win": len(ex_in)})
        if ex_in:
            ex_codes.append(r["code"])
    with open(DATA / "stock_universe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    LOG.info("universe with bars in 2025-26: %d; codes with ex-date in window: %d", len(out), len(ex_codes))
    return out, ex_codes


def stage_qfq(ex_codes, universe):
    fail = FailureLog("qfq")
    ex_map = {r["code"]: r["exchange"] for r in universe}
    items = [(c, ex_map[c], True) for c in ex_codes]
    run_parallel(items, fetch_bars, fail, "qfq")
    fail.save()


def stage_calendar():
    """Trading calendar from the Shanghai Composite index bars (two requests cover 2022-2026)."""
    dates = set()
    for end in ("2024-06-01", "2026-12-25"):
        path = RAW / "calendar" / f"sh000001_{end}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            data = http_get_json(QQ_URL, params={"param": f"sh000001,day,2022-01-01,{end},640,"}, log=LOG)
            rows = data["data"]["sh000001"]["day"]
            path.write_text(json.dumps(rows), encoding="utf-8")
        for r in json.loads(path.read_text(encoding="utf-8")):
            dates.add(r[0])
    dates = sorted(dates)
    with open(DATA / "trading_calendar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date"])
        w.writerows([[d] for d in dates])
    LOG.info("trading calendar from index: %d days, %s .. %s", len(dates), dates[0], dates[-1])


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    universe_rows = stage_list()
    if stage == "calendar":
        stage_calendar()
        return
    if stage in ("ann", "all"):
        stage_ann()
    if stage in ("all",):
        stage_calendar()
    if stage in ("bars", "all", "qfq"):
        stage_bars(universe_rows)
        universe, ex_codes = summarise_universe(universe_rows)
    if stage in ("qfq", "all"):
        stage_qfq(ex_codes, universe)
    LOG.info("stage %s finished", stage)


if __name__ == "__main__":
    main()
