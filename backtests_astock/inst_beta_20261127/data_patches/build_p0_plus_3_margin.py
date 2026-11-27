#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""P0+ Task 3: Fetch 2015-2026 A-share Stock-level Margin Trading Details (PIT) via pure HTTP Eastmoney API.
Uses 3 concurrent month workers x 6 page threads + adaptive bisection (< 90 pages/slice).
ZERO akshare, ZERO yfinance.
"""
import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import calendar
import concurrent.futures
import datetime as dt
import json
import sys
import time
import numpy as np
import pandas as pd
import requests

assert "yfinance" not in sys.modules, "D12 violation"
assert "akshare" not in sys.modules, "akshare forbidden"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
OUT_PQ = f"{DATA_DIR}/a_margin_pit_2015_2026.parquet"
PATCH_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
CACHE_DIR = f"{PATCH_DIR}/_cache_margin"
AUDIT_JSON = f"{PATCH_DIR}/p0_plus_3_margin_audit.json"
os.makedirs(CACHE_DIR, exist_ok=True)

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://data.eastmoney.com/",
}
LEADERS_16 = [
    "300308", "300394", "300502", "300570", "002428", "603678", "300408", "688183",
    "002463", "002938", "603186", "688146", "603629", "002929", "300750", "601012",
]
COLS = "DATE,SCODE,SECUCODE,RZYE,RZMRE,RZJME,RQYE,RQYL,RZRQYE,RZYEZB"

MONTHS = []
for y in range(2026, 2014, -1):
    max_m = 11 if y == 2026 else 12
    for m in range(max_m, 0, -1):
        last_d = 26 if (y == 2026 and m == 11) else calendar.monthrange(y, m)[1]
        MONTHS.append((f"{y:04d}-{m:02d}", f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{last_d:02d}"))


def _make_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.headers.update(HEADERS)
    return s


def _get_page(sess: requests.Session, start_d: str, end_d: str, page: int, retries: int = 7) -> dict:
    params = {
        "reportName": "RPTA_WEB_RZRQ_GGMX",
        "columns": COLS,
        "filter": f"(DATE>='{start_d}')(DATE<='{end_d}')",
        "sortColumns": "DATE,SCODE",
        "sortTypes": "1,1",
        "pageNumber": str(page),
        "pageSize": "500",
    }
    for att in range(retries):
        try:
            r = sess.get(URL, params=params, timeout=25)
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, dict) and j.get("success") is True:
                    return j.get("result") or {}
                if isinstance(j, dict) and j.get("code") == 9201:
                    return {"data": [], "pages": 0, "count": 0}
        except Exception:
            pass
        time.sleep(0.4 * (2 ** att))
    raise RuntimeError(f"Failed margin {start_d}..{end_d} page={page}")


def _fetch_range_safe(start_d: str, end_d: str, page_ex: concurrent.futures.ThreadPoolExecutor) -> tuple[list[dict], int]:
    sess = _make_session()
    res1 = _get_page(sess, start_d, end_d, 1)
    exp_count = int(res1.get("count") or 0)
    pages = int(res1.get("pages") or 0)
    if pages == 0 or exp_count == 0:
        return [], 0

    if pages > 90 and start_d < end_d:
        d1 = dt.date.fromisoformat(start_d)
        d2 = dt.date.fromisoformat(end_d)
        mid = d1 + dt.timedelta(days=(d2 - d1).days // 2)
        left_rows, left_cnt = _fetch_range_safe(start_d, mid.isoformat(), page_ex)
        right_rows, right_cnt = _fetch_range_safe((mid + dt.timedelta(days=1)).isoformat(), end_d, page_ex)
        return left_rows + right_rows, left_cnt + right_cnt

    rows = list(res1.get("data") or [])
    if pages > 1:
        def _fetch_pg(pg: int) -> list[dict]:
            s = _make_session()
            return list(_get_page(s, start_d, end_d, pg).get("data") or [])

        for chunk in page_ex.map(_fetch_pg, range(2, pages + 1)):
            rows.extend(chunk)
    return rows, exp_count


def fetch_month(args: tuple[str, str, str]) -> tuple[str, int, int]:
    ym, start_d, end_d = args
    cp = f"{CACHE_DIR}/{ym}.parquet"
    if os.path.exists(cp) and os.path.getsize(cp) > 0:
        n = len(pd.read_parquet(cp, columns=["SCODE"]))
        return ym, n, n

    y, m = int(ym[:4]), int(ym[5:])
    last_day = int(end_d[-2:])
    bounds = [
        (f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{min(7, last_day):02d}"),
        (f"{y:04d}-{m:02d}-08", f"{y:04d}-{m:02d}-{min(15, last_day):02d}"),
        (f"{y:04d}-{m:02d}-16", f"{y:04d}-{m:02d}-{min(23, last_day):02d}"),
        (f"{y:04d}-{m:02d}-24", end_d),
    ]
    rows = []
    exp_total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as page_ex:
        for s_d, e_d in bounds:
            if s_d > e_d:
                continue
            r_chunk, c_chunk = _fetch_range_safe(s_d, e_d, page_ex)
            rows.extend(r_chunk)
            exp_total += c_chunk

    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["DATE", "SCODE", "SECUCODE", "RZYE", "RZMRE", "RZJME", "RQYE", "RQYL", "RZRQYE", "RZYEZB"])
    else:
        for c in ("RZYE", "RZMRE", "RZJME", "RQYE", "RQYL", "RZRQYE", "RZYEZB"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["DATE"] = pd.to_datetime(df["DATE"]).dt.strftime("%Y-%m-%d")
        df["SCODE"] = df["SCODE"].astype(str).str.strip().str.zfill(6)
        df["SECUCODE"] = df["SECUCODE"].astype(str).str.strip()

    tmp = cp + ".tmp"
    df.to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, cp)
    return ym, len(df), exp_total


def main():
    t0 = time.time()
    print(f"[Task3] Fetching {len(MONTHS)} months (3 month-workers x 6 page-threads)...", flush=True)
    mismatch_months = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as month_ex:
        for i, (ym_out, got_n, exp_n) in enumerate(month_ex.map(fetch_month, MONTHS), 1):
            if got_n != exp_n:
                mismatch_months.append({"ym": ym_out, "got": got_n, "expected": exp_n})
            if i % 10 == 0 or i == len(MONTHS) or got_n != exp_n:
                print(f"  [{i}/{len(MONTHS)}] {ym_out}: rows={got_n:,}/{exp_n:,} [{time.time()-t0:.1f}s]", flush=True)

    print(f"[Task3] All months fetched in {time.time()-t0:.1f}s, assembling parquet...", flush=True)
    ad = pd.read_parquet(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", columns=["date"])
    cal = sorted(pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d").unique())
    cal = [d for d in cal if d >= "2015-01-01"] + ["2026-11-27"]
    cal_arr = np.array(cal, dtype="<U10")

    frames = [pd.read_parquet(f"{CACHE_DIR}/{ym}.parquet") for ym, _, _ in reversed(MONTHS)]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={
        "DATE": "date", "SCODE": "code", "SECUCODE": "secucode",
        "RZYE": "rzye", "RZMRE": "rzmre", "RZJME": "rzjme",
        "RQYE": "rqye", "RQYL": "rqyl", "RZRQYE": "rzrqye", "RZYEZB": "rzyezb",
    })
    df = df[df["code"].str.fullmatch(r"\d{6}") & df["secucode"].str.endswith((".SH", ".SZ", ".BJ"))].copy()
    raw_rows = len(df)
    df = df.sort_values(["date", "code"]).drop_duplicates(subset=["date", "code"], keep="first").reset_index(drop=True)
    dup_dropped = raw_rows - len(df)

    d_arr = df["date"].to_numpy(dtype="<U10")
    idx = np.searchsorted(cal_arr, d_arr, side="right")
    idx = np.clip(idx, 0, len(cal_arr) - 1)
    df["pit_avail_date"] = cal_arr[idx]

    inv_pit = int((df["pit_avail_date"] <= df["date"]).sum())
    assert inv_pit == 0, f"PIT violation: {inv_pit}"

    for c in ("rzye", "rzmre", "rzjme", "rqye", "rqyl", "rzrqye", "rzyezb"):
        df[c] = df[c].astype(np.float64)

    cols = ["date", "pit_avail_date", "code", "secucode", "rzye", "rzmre", "rzjme", "rqye", "rqyl", "rzrqye", "rzyezb"]
    df = df[cols].reset_index(drop=True)
    df.to_parquet(OUT_PQ, index=False, compression="snappy")

    codes_out = set(df["code"].unique())
    hits_16 = sorted(set(LEADERS_16) & codes_out)
    df["yr"] = df["date"].str[:4]
    yr_counts = df.groupby("yr").agg(rows=("code", "size"), unique_codes=("code", "nunique"), trading_days=("date", "nunique")).to_dict(orient="index")

    audit = {
        "output": OUT_PQ,
        "rows": int(len(df)),
        "unique_codes": int(df["code"].nunique()),
        "trading_days": int(df["date"].nunique()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "pit_avail_date_min": str(df["pit_avail_date"].min()),
        "pit_avail_date_max": str(df["pit_avail_date"].max()),
        "pit_violations_le_date": inv_pit,
        "dup_dropped": int(dup_dropped),
        "mismatch_months": mismatch_months,
        "leaders_hit": f"{len(hits_16)}/16",
        "leaders_missing": sorted(set(LEADERS_16) - set(hits_16)),
        "yearly_summary": yr_counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[Task3 DONE] rows={len(df):,}, codes={df['code'].nunique()}, days={df['date'].nunique()}, {df['date'].min()}..{df['date'].max()}, leaders={len(hits_16)}/16, pit_bad={inv_pit}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
