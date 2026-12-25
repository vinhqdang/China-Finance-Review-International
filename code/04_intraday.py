"""Stage 4: 30-minute bars for the matched 2026 sample and daily realised volatility.

Outputs
  data/raw/sina30/<code>.json          raw Sina responses (cache)
  data/intraday_2026.parquet           30-minute bars, matched sample, 5 Jan - 24 Dec 2026 (raw prices)
  data/rv_daily_2026.parquet           daily realised volatility per stock-day (merge on code, date)
  data/failed.csv                      failures (rebuilt)

Realised volatility (percent squared, sum of squared 30-minute log returns within the day):
  rv_on   : first bar return measured from the previous close (overnight move included)
  rv_off  : first bar return measured from its open (overnight move excluded)
  On ex-dates the previous close is put on the ex-date-adjusted basis (raw previous close x qfq/raw factor
  on the previous day), so a dividend drop is not counted as a return. Days with a missing previous close
  or fewer than two bars are left missing.

Usage: python3 code/04_intraday.py
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RAW, UA, FailureLog, ensure_dirs, get_logger  # noqa: E402

LOG = get_logger("04_intraday")
SINA = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
MAX_WORKERS = 4
SAMPLE_START, SAMPLE_END = "2026-01-05", "2026-12-24"
_pause_until = [0.0]
_lock = __import__("threading").Lock()


def sina_symbol(code):
    return ("sh" if code.startswith(("600", "601", "603", "605", "688", "689")) else "sz") + code


def fetch_sina(code):
    folder = RAW / "sina30"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.json"
    if path.exists():
        return "cached"
    params = {"symbol": sina_symbol(code), "scale": "30", "ma": "no", "datalen": "1970"}
    last = None
    for attempt in range(6):
        # a global pause is set when the server answers HTTP 456 (rate limit)
        wait = _pause_until[0] - time.time()
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(SINA, params=params, headers=UA, timeout=30)
            if r.status_code == 456:
                with _lock:
                    _pause_until[0] = max(_pause_until[0], time.time() + 60)
                last = "HTTP 456"
                LOG.warning("HTTP 456 for %s; pausing 60 s", code)
                continue
            if r.status_code == 200:
                text = r.text.strip()
                data = json.loads(text) if text and text != "null" else []
                if not isinstance(data, list):
                    raise ValueError("unexpected payload")
                path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                return "ok"
            last = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(last)


def load_bars(code):
    rows = json.loads((RAW / "sina30" / f"{code}.json").read_text(encoding="utf-8"))
    if not rows:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "amount"])
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["day"])
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop(columns=["day"]).sort_values("datetime").reset_index(drop=True)


def qfq_factor_before(code, ex_dates):
    """For each ex-date, qfq close / raw close on the previous raw bar date (puts the previous close on the adjusted basis)."""
    raw_rows = json.loads((RAW / "bars" / f"{code}.json").read_text(encoding="utf-8"))["rows"]
    raw = {r[0]: float(r[2]) for r in raw_rows}
    dates = [r[0] for r in raw_rows]
    prev = {dates[i]: dates[i - 1] for i in range(1, len(dates))}
    p = RAW / "bars_qfq" / f"{code}.json"
    if not p.exists():
        return {}
    q = {r[0]: float(r[2]) for r in json.loads(p.read_text(encoding="utf-8"))["rows"]}
    out = {}
    for d in ex_dates:
        pd_ = prev.get(d)
        if pd_ and pd_ in q and pd_ in raw:
            out[d] = q[pd_] / raw[pd_]
    return out


def daily_rv(code, bars, daily):
    """daily: DataFrame for this code (date, prev_close, exdate, prev_date) on the sample."""
    out = []
    if bars.empty:
        return out
    bars = bars.copy()
    bars["date"] = bars["datetime"].dt.strftime("%Y-%m-%d")
    factors = None
    ex_dates = list(daily.loc[daily["exdate"].astype(bool), "date"])
    if ex_dates:
        factors = qfq_factor_before(code, ex_dates)
    for d, g in bars.groupby("date", sort=True):
        row = daily.loc[daily["date"] == d]
        if row.empty:
            continue
        row = row.iloc[0]
        prev_close = row["prev_close"]
        if pd.isna(prev_close):
            prev_close = np.nan
        elif bool(row["exdate"]):
            f = factors.get(d, np.nan)
            prev_close = prev_close * f if not pd.isna(f) else np.nan
        g = g.sort_values("datetime")
        c = g["close"].values
        o = g["open"].values
        n = len(g)
        rv_on = rv_off = np.nan
        if n >= 2 and np.all(c > 0) and np.all(o > 0):
            r_inner = np.diff(np.log(c))  # bars 2..n from previous bar close
            first_off = np.log(c[0] / o[0])
            rv_off = 1e4 * (np.sum(r_inner ** 2) + first_off ** 2)
            if not np.isnan(prev_close) and prev_close > 0:
                first_on = np.log(c[0] / prev_close)
                rv_on = 1e4 * (np.sum(r_inner ** 2) + first_on ** 2)
        out.append({"code": code, "date": d, "n_bars": n, "rv_on": rv_on, "rv_off": rv_off})
    return out


def main():
    ensure_dirs()
    panel = pd.read_parquet(DATA / "panel_2026.parquet", columns=["code", "date", "prev_close", "exdate", "matched", "group"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
    codes = sorted(panel["code"].unique())
    LOG.info("matched 2026 sample: %d stocks, %d stock-days", len(codes), len(panel))

    fail = FailureLog("intraday")
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_sina, c): c for c in codes}
        for fut in as_completed(futs):
            c = futs[fut]
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 - logged, nothing imputed
                fail.add(f"sina30:{c}", exc)
            if done % 100 == 0 or done == len(codes):
                LOG.info("sina30 progress %d/%d failures=%d", done, len(codes), len(fail.rows))
    fail.save()

    bars_frames, rv_rows = [], []
    for c in codes:
        if not (RAW / "sina30" / f"{c}.json").exists():
            continue
        b = load_bars(c)
        b = b[(b["datetime"] >= SAMPLE_START) & (b["datetime"] <= SAMPLE_END + " 23:59:59")]
        if b.empty:
            continue
        b.insert(0, "code", c)
        b["date"] = b["datetime"].dt.strftime("%Y-%m-%d")
        bars_frames.append(b)
        d = panel[panel["code"] == c][["date", "prev_close", "exdate"]]
        rv_rows.extend(daily_rv(c, b, d))
    intr = pd.concat(bars_frames, ignore_index=True)
    # keep only stock-days that are in the (ST-rule-adjusted) panel, so bars and RV refer to the same sample
    keys = panel[["code", "date"]].drop_duplicates()
    intr = intr.merge(keys, on=["code", "date"], how="inner")
    intr.to_parquet(DATA / "intraday_2026.parquet", index=False)
    rv = pd.DataFrame(rv_rows)
    rv["date"] = pd.to_datetime(rv["date"])
    rv.to_parquet(DATA / "rv_daily_2026.parquet", index=False)
    LOG.info("intraday rows %d, stocks %d, dates %s..%s", len(intr), intr["code"].nunique(),
             intr["datetime"].min(), intr["datetime"].max())
    LOG.info("rv rows %d; rv_on missing %d; rv_off missing %d", len(rv), rv["rv_on"].isna().sum(), rv["rv_off"].isna().sum())


if __name__ == "__main__":
    main()
