"""Stage 2: ST status timelines (spells) from announcement secName and titles.

Outputs
  data/st_spells.csv        code,start,end,type,flag   (ST and *ST spells on the trading calendar)
  data/st_transitions.csv   every detected status change with its resolution (audit trail)
  data/name_delist.csv      delisting-arrangement periods (secName contains 退), for the panel exclusion
  results/st_validation.csv validation (a), (b), (c) from the implementation spec
  data/raw/ann_full/<code>.json  full announcement lists (no category) for ambiguous codes only

Rules (docs/implementation_spec.md)
  * secName is the name at the time of the announcement. Parsed type: ST, *ST or none; 退 in name = delisting arrangement.
  * A status change announced on day D (suspension day) applies from the first trading bar after D.
  * A change without a matching change title is dated at the first trading bar after the last old-name
    announcement and flagged. Ambiguous codes are re-examined with the full announcement list (no category).
  * Titles that are progress reports, "可能", "将", "申请撤销", "提示性" or "继续" are not changes.
"""
import csv
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RAW, FailureLog, ensure_dirs, get_logger, http_get_json, RESULTS  # noqa: E402

LOG = get_logger("02_st_status")
ANN_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
BAR_DATE_MIN, BAR_DATE_MAX = "2024-12-01", "2026-12-31"
STATUS_END = "2026-12-31"  # open spells run to here (last bar in the data is 2026-12-24)
EXCLUDE_TITLE = re.compile(r"进展|提示性|可能|申请撤销|期间|措施|解决|风险提示|法律意见书|更正|说明|独立意见|专项|股票交易异常|定期|年度报告|半年度|季度报告|通知")
CONTINUING = re.compile(r"继续")

IMPL = re.compile(r"(实施|叠加实施|实行).{0,12}风险警示")
REVOKE = re.compile(r"撤销.{0,12}风险警示")
DELIST_START = re.compile(r"退市整理期|终止上市|摘牌|退市")


def parse_name(name):
    """Return (type, delisting) from a secName."""
    s = re.sub(r"\s+", "", name or "")
    s = re.sub(r"^(XD|XR|DR|XW|N|C)", "", s)
    delist = "退" in s
    if s.startswith("*ST") or s.startswith("S*ST"):
        t = "*ST"
    elif s.startswith("ST") or s.startswith("SST"):
        t = "ST"
    elif delist:
        # 退市整理期 names drop the *ST prefix ("XX退") but the risk warning continues: status stays *ST
        t = "*ST"
    else:
        t = "none"
    return t, delist


def is_change_title(kind, title):
    """Does a title announce the status change of this kind? Progress reports, 可能, 提示性, 申请撤销 are not changes."""
    title = title or ""
    if EXCLUDE_TITLE.search(title):
        return False
    if kind == "on":  # none -> ST
        return bool(IMPL.search(title)) and not CONTINUING.search(title)
    if kind == "off":  # ST -> none
        return bool(REVOKE.search(title)) and not CONTINUING.search(title)
    if kind == "delist":  # name gains 退
        return bool(DELIST_START.search(title)) and not CONTINUING.search(title)
    if kind == "type":  # ST <-> *ST: delisting-risk warning implemented or revoked
        return bool(re.search(r"(实施|将被实施).{0,6}退市风险警示|撤销.{0,6}退市风险警示", title))
    return False


def load_calendar():
    """Trading calendar from the index bars (code/01_download.py, stage calendar)."""
    with open(DATA / "trading_calendar.csv", encoding="utf-8") as f:
        days = [r["date"] for r in csv.DictReader(f)]
    return [d for d in days if "2023-01-01" <= d <= "2026-12-24"]  # 2026-12-25 is not in stock bar data


def load_announcements(path=DATA / "announcements_st.csv"):
    by_code = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["code"]:
                by_code[r["code"]].append(r)
    return by_code


def load_full(code):
    path = RAW / "ann_full" / f"{code}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_full_list(code, org_id, fail):
    """Full announcement list for one stock, all categories, 2023-01..2026-12 (cached)."""
    path = RAW / "ann_full" / f"{code}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    rows, page = [], 1
    while True:
        payload = {
            "pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext",
            "stock": f"{code},{org_id}", "searchkey": "", "secid": "", "category": "",
            "seDate": "2023-01-01~2026-12-31", "sortName": "", "sortType": "", "isHLtitle": "true",
        }
        try:
            data = http_get_json(ANN_URL, data=payload, method="POST", log=LOG)
        except RuntimeError as exc:
            fail.add(f"ann_full:{code}", exc)
            return
        anns = data.get("announcements") or []
        rows.extend(anns)
        total = data.get("totalAnnouncement", 0)
        if not anns or page * 30 >= total:
            break
        page += 1
    if len(rows) != total:
        fail.add(f"ann_full:{code}", f"row count {len(rows)} != total {total}")
        return
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


CAND_KEYS = ["风险警示", "退市整理期", "特别处理"]


def month_windows(y0=2023, y1=2026):
    out = []
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            first = dt.date(y, m, 1)
            last = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
            out.append((first, last))
    return out


def fetch_search_candidates(fail):
    """Candidate codes: any announcement (any category) whose title contains a risk-warning keyword.

    Every ST status change is announced with such a title, but the category filter used for the ST list
    misses some of them, so the keyword search (no category) is used to find the codes to examine.
    """
    hits = defaultdict(set)

    def one(key, first, last):
        rows, page = [], 1
        tag = f"{first:%Y%m}_{key}"
        while True:
            cache = RAW / "cand" / f"{tag}_p{page}.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                data = json.loads(cache.read_text(encoding="utf-8"))
            else:
                payload = {"pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext", "stock": "",
                           "searchkey": key, "secid": "", "category": "",
                           "seDate": f"{first:%Y-%m-%d}~{last:%Y-%m-%d}", "sortName": "", "sortType": "",
                           "isHLtitle": "true"}
                try:
                    data = http_get_json(ANN_URL, data=payload, method="POST", log=LOG)
                except RuntimeError as exc:
                    fail.add(f"cand:{tag}:p{page}", exc)
                    return rows, None
                cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            total = data.get("totalAnnouncement", 0)
            anns = data.get("announcements") or []
            rows.extend(anns)
            if not anns or page * 30 >= total:
                break
            page += 1
        if len(rows) != total:
            fail.add(f"cand:{tag}", f"row count {len(rows)} != total {total}")
        return rows, total

    jobs = [(k, a, b) for k in CAND_KEYS for a, b in month_windows()]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(one, k, a, b): (k, a) for k, a, b in jobs}
        for fut in as_completed(futs):
            k, a = futs[fut]
            rows, total = fut.result()
            for r in rows:
                if r.get("secCode"):
                    hits[r["secCode"]].add(k)
    LOG.info("keyword candidates: %d codes", len(hits))
    with open(DATA / "candidate_codes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "keywords"])
        for c in sorted(hits):
            w.writerow([c, "|".join(sorted(hits[c]))])
    return set(hits)


def build_timeline(code, anns, calendar):
    """Return (segments, transition records) for one code.

    anns: all announcements of the code (any category), dicts with date, sec_name, title, announcement_id,
    sorted by date. secName gives the status of each announcement; titles give the change dates.
    """
    pool = [{"date": a["date"], "title": a["title"] or ""} for a in anns]

    # one state per announcement date: use the last announcement of that date
    states = []
    for a in anns:
        t, d = parse_name(a["sec_name"])
        states.append({"date": a["date"], "type": t, "delist": d, "title": a["title"], "name": a["sec_name"]})
    # collapse same-date records keeping the last one (ordering inside a day is unknown)
    collapsed = []
    for s in states:
        if collapsed and collapsed[-1]["date"] == s["date"]:
            collapsed[-1] = s
        else:
            collapsed.append(s)
    states = collapsed
    if not states:
        return [], []

    changes = []  # (effective_date, type, delist, flag, note)
    first = states[0]
    cur_type, cur_delist = first["type"], first["delist"]
    segments = [("0000-00-00", cur_type, cur_delist, "")]
    recs = []
    for a, b in zip(states, states[1:]):
        if (a["type"], a["delist"]) == (b["type"], b["delist"]):
            continue
        st_a, st_b = a["type"] != "none", b["type"] != "none"
        if st_a != st_b:
            kind = "on" if st_b else "off"
        elif a["type"] != b["type"]:
            kind = "type"
        else:
            kind = "delist"
        # the change title is dated D (suspension day) and can precede the first announcement that shows the
        # new name, so search from the previous decision date up to the first new-name announcement and take the latest
        lo = recs[-1]["decision_date"] if recs else "0000-00-00"
        a_minus = (dt.date.fromisoformat(a["date"]) - dt.timedelta(days=30)).isoformat()
        lo = max(lo, a_minus)  # look back at most 30 days before the last old-name announcement
        hits = [p for p in pool if lo <= p["date"] <= b["date"] and is_change_title(kind, p["title"])]
        if hits:
            hit = max(hits, key=lambda h: h["date"])
            d_ann = hit["date"]
            flag, note = "", "change_title:" + hit["title"][:60]
        else:
            d_ann = a["date"]
            flag, note = "no_change_title", "no title; dated after last old-name announcement"
        # effective: first bar strictly after the announcement date
        eff = next((x for x in calendar if x > d_ann), None)
        if eff is None:
            eff = "2099-01-01"
        recs.append({"code": code, "kind": kind, "from_name": a["name"], "to_name": b["name"],
                     "ann_date": a["date"], "decision_date": d_ann, "effective": eff,
                     "flag": flag, "note": note})
        segments.append((eff, b["type"], b["delist"], flag))
    return segments, recs


def spells_from_segments(code, segments, calendar):
    """ST spells (type ST or *ST) on the trading calendar, from status segments."""
    out = []
    cur = None  # [start, type, flags]
    if not segments:  # no category announcements for this code: never ST in the data
        return out
    seg_iter = sorted(segments, key=lambda s: s[0])
    # map each calendar day to the segment in force
    j = 0
    for day in calendar:
        while j + 1 < len(seg_iter) and seg_iter[j + 1][0] <= day:
            j += 1
        _, t, _, flag = seg_iter[j]
        if t == "none":
            typ = None
        else:
            typ = t
        if typ is None:
            if cur:
                out.append(cur)
                cur = None
            continue
        if cur and cur["type"] == typ:
            cur["end"] = day
            if flag:
                cur["flag"] = ";".join(sorted(set([x for x in (cur["flag"] + ";" + flag).split(";") if x])))
        else:
            if cur:
                out.append(cur)
            cur = {"code": code, "start": day, "end": day, "type": typ, "flag": flag}
    if cur:
        out.append(cur)
    return out


def round_half_up(x):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_bars(code):
    path = RAW / "bars" / f"{code}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return rows


def st_day_index(spells):
    idx = defaultdict(list)
    for s in spells:
        idx[s["code"]].append((s["start"], s["end"]))
    return idx


def in_spell(idx, code, day):
    for a, b in idx.get(code, []):
        if a <= day <= b:
            return True
    return False


def cents_limits(prev_close, pct):
    """Limit prices (up, down) in yuan: round-half-up of prev*(1 +/- pct/100), exact integer arithmetic."""
    c = int(round(prev_close * 100))
    return ((c * (100 + pct) + 50) // 100) / 100.0, ((c * (100 - pct) + 50) // 100) / 100.0


def last_bar(code):
    rows = json.loads((RAW / "bars" / f"{code}.json").read_text(encoding="utf-8"))["rows"]
    return rows[-1][0] if rows else ""


def validation(uni, spells, delist_periods, calendar):
    """Checks (a), (b), (c) of the implementation spec. Ex-date and delisting-arrangement (退) days are excluded."""
    idx = st_day_index(spells)
    cal_idx = {d: k for k, d in enumerate(calendar)}
    gap_days = 0
    in_delist = lambda code, d: any(a <= d <= b for a, b in delist_periods.get(code, []))  # noqa: E731
    a_n = a_big = a_lim = a_lim_up = a_lim_dn = a_mid = 0
    a_days = 0
    a_beyond = 0
    a_beyond_list = []
    b_n = b_big = 0
    c_sh = c_sz = 0
    c_codes = []
    a_list = []
    for code, u in uni.items():
        if u["group"] != "main":
            continue
        rows = load_bars(code)
        complete = len(rows) < 640  # listing observed in the data
        for i in range(1, len(rows)):
            d, close, prev_close = rows[i][0], float(rows[i][2]), float(rows[i - 1][2])
            if rows[i][6]:  # ex-date: raw return not a price move
                continue
            if in_delist(code, d):  # delisting-arrangement days are dropped (as in the panel)
                continue
            # the move spans a suspension when the previous bar is not the previous trading day: not testable
            if d not in cal_idx or rows[i - 1][0] not in cal_idx or cal_idx[d] - cal_idx[rows[i - 1][0]] != 1:
                gap_days += 1
                continue
            if prev_close <= 0:
                continue
            ret = close / prev_close - 1.0
            st_now = in_spell(idx, code, d)
            if "2025-01-01" <= d <= "2026-07-03" and st_now and d < "2026-07-06":
                a_days += 1
                up, dn = cents_limits(prev_close, 5)
                if abs(ret) > 0.055:
                    a_big += 1
                if close > up + 1e-9 or close < dn - 1e-9:
                    a_beyond += 1
                    a_beyond_list.append((code, d, rows[i - 1][2], rows[i][2], round(100 * ret, 2)))
                if abs(ret) > 0.050 and abs(ret) <= 0.055:
                    a_mid += 1
                if abs(close - up) < 1e-9 or abs(close - dn) < 1e-9:
                    a_lim += 1
                    if abs(close - up) < 1e-9:
                        a_lim_up += 1
                    else:
                        a_lim_dn += 1
            if "2025-01-01" <= d <= "2026-12-24" and not st_now:
                if complete and i < 60:
                    continue
                b_n += 1
                if abs(ret) > 0.105:
                    b_big += 1
    # (c) main-board ST stocks on 3 July 2026
    for code, u in uni.items():
        if u["group"] != "main":
            continue
        if in_spell(idx, code, "2026-07-03") and last_bar(code) >= "2026-07-03":  # trading on the freeze date
            c_codes.append(code)
            if code.startswith(("600", "601", "603", "605")):
                c_sh += 1
            else:
                c_sz += 1
    rows_out = [
        ("a", "ST main-board stock-days before 6 Jul 2026 (2025-01-01..2026-07-03, ex-dates excluded)", a_days, ""),
        ("a", "share of days with |ret| > 5.5%", round(a_big / a_days, 6) if a_days else "", a_big),
        ("a", "share of days with 5.0% < |ret| <= 5.5%", round(a_mid / a_days, 6) if a_days else "", a_mid),
        ("a", "share of days with close beyond round(prev*1.05,2) / round(prev*0.95,2) (rounding at low prices)",
         round(a_beyond / a_days, 6) if a_days else "", a_beyond),
        ("a", "share of days with close exactly at round(prev*1.05,2) or round(prev*0.95,2)",
         round(a_lim / a_days, 6) if a_days else "", a_lim),
        ("a", "  of which limit-up / limit-down", "", f"{a_lim_up} / {a_lim_dn}"),
        ("a", "main-board stock-days with a gap in bars (not the previous trading day) excluded from (a) and (b)", gap_days, ""),
        ("b", "non-ST main-board stock-days 2025-01-01..2026-12-24 (new listings: first 60 bars dropped)", b_n, ""),
        ("b", "share of days with |ret| > 10.5%", round(b_big / b_n, 6) if b_n else "", b_big),
        ("c", "main-board ST stocks on 3 Jul 2026 (total)", len(c_codes), ""),
        ("c", "  Shanghai (600,601,603,605)", c_sh, "press 69-70"),
        ("c", "  Shenzhen (000,001,002,003)", c_sz, "press 81-84"),
    ]
    with open(RESULTS / "st_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "metric", "value", "count_or_note"])
        w.writerows(rows_out)
    for r in rows_out:
        LOG.info("validation (%s) %s = %s [%s]", r[0], r[1], r[2], r[3])
    with open(DATA / "st_validation_beyond_limit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "date", "prev_close", "close", "ret_pct"])
        w.writerows(a_beyond_list)
    return rows_out


def main():
    ensure_dirs()
    fail = FailureLog("st")
    calendar = load_calendar()
    LOG.info("trading calendar days: %d (%s .. %s)", len(calendar), calendar[0], calendar[-1])
    uni = {}
    with open(DATA / "stock_universe.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            uni[r["code"]] = r
    anns_all = load_announcements()
    codes = sorted(uni)

    # full announcement lists (any category) for every code that has a category announcement:
    # names in ordinary announcements show status changes that have no category announcement
    cand = fetch_search_candidates(fail)
    cat_codes = sorted((set(c for c in codes if c in anns_all) | (cand & set(codes))))
    LOG.info("codes examined (category or keyword candidates): %d; fetching full lists", len(cat_codes))
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda c: fetch_full_list(c, uni[c]["orgId"], fail), cat_codes))

    timelines, transitions = {}, []
    recs_map = {}
    cat_only = []
    for code in codes:
        full = load_full(code) if code in cat_codes else None
        if code in cat_codes and full is None:
            cat_only.append(code)
        if full is not None:
            recs = [{"date": dt.datetime.fromtimestamp(r["announcementTime"] / 1000,
                                                        tz=dt.timezone(dt.timedelta(hours=8))).date().isoformat(),
                     "sec_name": r.get("secName") or "", "title": r.get("announcementTitle") or "",
                     "announcement_id": r.get("announcementId")} for r in full]
        elif code in anns_all:
            recs = [{"date": a["date"], "sec_name": a["sec_name"], "title": a["title"],
                     "announcement_id": a["announcement_id"]} for a in anns_all[code]]
        else:
            recs = []
        recs = sorted(recs, key=lambda a: (a["date"], str(a["announcement_id"])))
        seg, rec_list = build_timeline(code, recs, calendar)
        timelines[code] = seg
        recs_map[code] = recs
        transitions.extend(rec_list)
    flagged_codes = sorted({r["code"] for r in transitions if r["flag"]})
    LOG.info("codes with category-only timeline (full list unavailable): %d", len(cat_only))
    LOG.info("transitions: %d; without change title: %d; codes affected: %d", len(transitions),
             sum(1 for r in transitions if r["flag"]), len(flagged_codes))

    # spells
    _cache_cal = {}

    def calendar_until(code):
        lb = last_bar(code)
        if lb not in _cache_cal:
            _cache_cal[lb] = [d for d in calendar if d <= lb]
        return _cache_cal[lb]

    spells = []
    for code in codes:
        # a stock's status cannot run past its last trading bar (delisted stocks stop at their last day)
        spells.extend(spells_from_segments(code, timelines[code], calendar_until(code)))
    spells = [s for s in spells]
    with open(DATA / "st_spells.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["code", "start", "end", "type", "flag"])
        w.writeheader()
        for s in spells:
            w.writerow(s)
    with open(DATA / "st_transitions.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["code", "kind", "from_name", "to_name", "ann_date", "decision_date", "effective", "flag", "note"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in transitions:
            w.writerow({k: r[k] for k in fields})

    # delisting-arrangement periods (days dropped by the panel): from the first 退 name or the first
    # announcement of entry into 退市整理期 (names lag trading by a few days), to the last 退 name
    delist_rows = []
    for code in codes:
        anns = recs_map.get(code, [])
        entry = [a["date"] for a in anns if "退市整理期" in (a["title"] or "") and not EXCLUDE_TITLE.search(a["title"] or "")]
        name_days = [a["date"] for a in anns if parse_name(a["sec_name"])[1]]
        if not name_days and not entry:
            continue
        start = min(name_days + entry[:1]) if name_days else entry[0]
        if entry:
            start = min(start, entry[0])
        last_name = max(name_days) if name_days else None
        ended = bool(anns) and last_name is not None and last_name < anns[-1]["date"] and not parse_name(anns[-1]["sec_name"])[1]
        end = last_name if ended else "2026-12-31"
        delist_rows.append({"code": code, "start": start, "end": end,
                            "note": "name ended 退" if ended else "open (delisting arrangement continues at data end)"})
    with open(DATA / "name_delist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["code", "start", "end", "note"])
        w.writeheader()
        w.writerows(delist_rows)

    delist_periods = defaultdict(list)
    for r in csv.DictReader(open(DATA / "name_delist.csv", encoding="utf-8")):
        delist_periods[r["code"]].append((r["start"], r["end"]))
    validation(uni, spells, delist_periods, calendar)
    fail.save()
    LOG.info("spells: %d; flagged spells: %d; transitions flagged: %d", len(spells),
             sum(1 for s in spells if s["flag"]), sum(1 for r in transitions if r["flag"]))


if __name__ == "__main__":
    main()
