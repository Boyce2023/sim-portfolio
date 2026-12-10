#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Incremental PIT sync for data/a_margin_pit_2015_2026.parquet via Eastmoney HTTP."""
import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import concurrent.futures, datetime as dt, sys, time
from pathlib import Path
import numpy as np, pandas as pd, requests

assert "yfinance" not in sys.modules, "D12 violation"

SIM = Path(__file__).resolve().parent.parent
OUT_PQ = SIM / "data/a_margin_pit_2015_2026.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
COLS = "DATE,SCODE,SECUCODE,RZYE,RZMRE,RZJME,RQYE,RQYL,RZRQYE,RZYEZB"
HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", "Referer": "https://data.eastmoney.com/"}


def _get_page(sess: requests.Session, start_d: str, end_d: str, page: int) -> dict:
    p = {"reportName": "RPTA_WEB_RZRQ_GGMX", "columns": COLS,
         "filter": f"(DATE>='{start_d}')(DATE<='{end_d}')",
         "sortColumns": "DATE,SCODE", "sortTypes": "1,1", "pageNumber": str(page), "pageSize": "500"}
    for att in range(5):
        try:
            r = sess.get(URL, params=p, timeout=20)
            if r.status_code == 200:
                j = r.json()
                if j.get("success") is True:
                    return j.get("result") or {}
                if j.get("code") == 9201:
                    return {"data": [], "pages": 0, "count": 0}
        except Exception:
            pass
        time.sleep(0.4 * (2 ** att))
    raise RuntimeError(f"margin fetch failed {start_d}..{end_d} p={page}")


def _fetch_range(start_d: str, end_d: str) -> list[dict]:
    s = requests.Session(); s.trust_env = False; s.headers.update(HDR)
    r1 = _get_page(s, start_d, end_d, 1)
    pages = int(r1.get("pages") or 0)
    if pages == 0:
        return []
    if pages > 80 and start_d < end_d:
        d1, d2 = dt.date.fromisoformat(start_d), dt.date.fromisoformat(end_d)
        mid = d1 + dt.timedelta(days=(d2 - d1).days // 2)
        return _fetch_range(start_d, mid.isoformat()) + _fetch_range((mid + dt.timedelta(days=1)).isoformat(), end_d)
    rows = list(r1.get("data") or [])
    if pages > 1:
        def _pg(pg: int) -> list[dict]:
            ss = requests.Session(); ss.trust_env = False; ss.headers.update(HDR)
            return list(_get_page(ss, start_d, end_d, pg).get("data") or [])
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for chunk in ex.map(_pg, range(2, pages + 1)):
                rows.extend(chunk)
    return rows


def main() -> int:
    t0 = time.time()
    old = pd.read_parquet(OUT_PQ)
    max_old = str(old["date"].max())[:10]
    today = dt.date.today().isoformat()
    start_d = (dt.date.fromisoformat(max_old) + dt.timedelta(days=1)).isoformat()
    if start_d > today:
        print(f"[margin_sync] up to date: max={max_old}"); return 0
    rows = _fetch_range(start_d, today)
    if not rows:
        print(f"[margin_sync] no new rows for {start_d}..{today} (max={max_old})"); return 0
    ndf = pd.DataFrame(rows).rename(columns={"DATE": "date", "SCODE": "code", "SECUCODE": "secucode",
        "RZYE": "rzye", "RZMRE": "rzmre", "RZJME": "rzjme", "RQYE": "rqye", "RQYL": "rqyl", "RZRQYE": "rzrqye", "RZYEZB": "rzyezb"})
    ndf["date"] = pd.to_datetime(ndf["date"]).dt.strftime("%Y-%m-%d")
    ndf["code"] = ndf["code"].astype(str).str.strip().str.zfill(6)
    ndf["secucode"] = ndf["secucode"].astype(str).str.strip()
    ndf = ndf[ndf["code"].str.fullmatch(r"\d{6}") & ndf["secucode"].str.endswith((".SH", ".SZ", ".BJ"))].copy()
    for c in ("rzye", "rzmre", "rzjme", "rqye", "rqyl", "rzrqye", "rzyezb"):
        ndf[c] = pd.to_numeric(ndf[c], errors="coerce").astype(np.float64)
    ad = pd.read_parquet(AD_PQ, columns=["date"])
    cal = sorted(pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d").unique())
    nxt = dt.date.fromisoformat(cal[-1]) + dt.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += dt.timedelta(days=1)
    cal_arr = np.array(cal + [nxt.isoformat()], dtype="<U10")
    idx = np.clip(np.searchsorted(cal_arr, ndf["date"].to_numpy("<U10"), side="right"), 0, len(cal_arr) - 1)
    ndf["pit_avail_date"] = cal_arr[idx]
    assert int((ndf["pit_avail_date"] <= ndf["date"]).sum()) == 0, "PIT violation"
    cols = ["date", "pit_avail_date", "code", "secucode", "rzye", "rzmre", "rzjme", "rqye", "rqyl", "rzrqye", "rzyezb"]
    merged = pd.concat([old[cols], ndf[cols]], ignore_index=True).sort_values(["date", "code"]).drop_duplicates(["date", "code"], keep="last").reset_index(drop=True)
    tmp = OUT_PQ.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, OUT_PQ)
    print(f"[margin_sync OK] +{len(ndf)} raw rows | date {max_old} -> {merged['date'].max()} | pit_avail={merged['pit_avail_date'].max()} | total={len(merged):,} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
