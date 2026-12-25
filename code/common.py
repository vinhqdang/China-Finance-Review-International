"""Shared helpers for the data pipeline (download, retries, logging, failure log)."""
import csv
import json
import logging
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
LOGS = DATA / "logs"
RESULTS = ROOT / "results"

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}

MAIN_PREFIX = ("600", "601", "603", "605", "000", "001", "002", "003")
GROWTH_PREFIX = ("300", "301", "302", "688", "689")


def ensure_dirs():
    for d in (DATA, RAW, LOGS, RESULTS):
        d.mkdir(parents=True, exist_ok=True)


def get_logger(name):
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def http_get_json(url, params=None, data=None, method="GET", timeout=30, retries=4, log=None):
    """Return parsed JSON or raise after retries. Back-off 2, 4, 8, 16 s."""
    last = None
    for attempt in range(retries):
        try:
            if method == "POST":
                r = requests.post(url, data=data, headers=UA, timeout=timeout)
            else:
                r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200 and r.text.strip():
                return r.json()
            last = f"HTTP {r.status_code} len={len(r.text)}"
        except (requests.RequestException, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if log:
            log.warning("retry %d for %s: %s", attempt + 1, url, last)
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(last)


class FailureLog:
    """Per-stage failure records. Each run overwrites its stage file; data/failed.csv is rebuilt from all stages."""

    FIELDS = ["stage", "key", "reason"]

    def __init__(self, stage):
        self.stage = stage
        self.rows = []
        self.path = RAW / f"failed_{stage}.json"

    def add(self, key, reason):
        self.rows.append({"stage": self.stage, "key": str(key), "reason": str(reason)[:300]})

    def save(self):
        ensure_dirs()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.rows, f, ensure_ascii=False, indent=1)
        rebuild_failed_csv()


def rebuild_failed_csv():
    rows = []
    for p in sorted(RAW.glob("failed_*.json")):
        with open(p, encoding="utf-8") as f:
            rows.extend(json.load(f))
    with open(DATA / "failed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FailureLog.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FailureLog.FIELDS})


def code_market(code):
    """Return ('main'|'growth'|None, exchange 'sh'|'sz')."""
    if code.startswith(MAIN_PREFIX):
        grp = "main"
    elif code.startswith(GROWTH_PREFIX):
        grp = "growth"
    else:
        grp = None
    ex = "sh" if code.startswith(("600", "601", "603", "605", "688", "689")) else "sz"
    return grp, ex
