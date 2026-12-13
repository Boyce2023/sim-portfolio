#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Incremental PIT sync for data/a_margin_pit_2015_2026.parquet via GuardedHttpSession (Eastmoney)."""
from __future__ import annotations

import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import concurrent.futures, datetime as dt, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 violation"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crawler_guard_lib import atomic_write_parquet, guard_check
from crawler_http_client import GuardedHttpSession

SIM = Path(__file__).resolve().parent.parent
OUT_PQ = SIM / "data/a_margin_pit_2015_2026.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
COLS = "DATE,SCODE,SECUCODE,RZYE,RZMRE,RZJME,RQYE,RQYL,RZRQYE,RZYEZB"
HDR = {"Referer": "https://data.eastmoney.com/"}
MIN_FULL_DAY_ROWS = 3500


def _get_page(sess: GuardedHttpSession, start_d: str, end_d: str, page: int) -> dict:
    p = {
        "reportName": "RPTA_WEB_RZRQ_GGMX", "columns": COLS,
        "filter": f"(DATE>='{start_d}')(DATE<='{end_d}')",
        "sortColumns": "DATE,SCODE", "sortTypes": "1,1", "pageNumber": str(page), "pageSize": "500",
    }
    r = sess.get(URL, params=p, timeout=(6.0, 20.0), expect_json=True)
    r.raise_for_status()
    j = r.json()
    if j.get("success") is True:
        return j.get("result") or {}
    if j.get("code") == 9201:
        return {"data": [], "pages": 0, "count": 0}
    raise RuntimeError(f"margin unexpected response {start_d}..{end_d} p={page}: {str(j)[:120]}")


def _fetch_range(start_d: str, end_d: str) -> list[dict]:
    ok_g, rsn_g, _ = guard_check("datacenter-web.eastmoney.com", planned_reqs=10)
    if not ok_g:
        raise RuntimeError(f"GUARD_SKIP:{rsn_g}")
    with GuardedHttpSession(domain="datacenter-web.eastmoney.com", timeout=(6.0, 20.0), default_headers=HDR) as s:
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
            time.sleep(random.uniform(0.15, 0.35))
            with GuardedHttpSession(domain="datacenter-web.eastmoney.com", timeout=(6.0, 20.0), default_headers=HDR) as ss:
                return list(_get_page(ss, start_d, end_d, pg).get("data") or [])
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for chunk in ex.map(_pg, range(2, pages + 1)):
                rows.extend(chunk)
    return rows


def main() -> int:
    t0 = time.time()
    old = pd.read_parquet(OUT_PQ)
    old_dates = old["date"].astype(str).str[:10]
    max_old = str(old_dates.max())
    today = dt.date.today().isoformat()
    recent_floor = (dt.date.fromisoformat(max_old) - dt.timedelta(days=7)).isoformat()
    recent_counts = old_dates[old_dates >= recent_floor].value_counts()
    incomplete_dates = sorted(d for d, cnt in recent_counts.items() if int(cnt) < MIN_FULL_DAY_ROWS)
    if incomplete_dates:
        start_d = incomplete_dates[0]
        print(
            f"[margin_sync] incomplete recent dates (<{MIN_FULL_DAY_ROWS}): "
            f"{[(d, int(recent_counts[d])) for d in incomplete_dates]} -> rollback start_d={start_d}"
        )
    else:
        start_d = (dt.date.fromisoformat(max_old) + dt.timedelta(days=1)).isoformat()
    if start_d > today:
        print(f"[margin_sync] up to date: max={max_old} rows={int(recent_counts.get(max_old, 0))}")
        return 0
    rows = _fetch_range(start_d, today)
    if not rows:
        print(f"[margin_sync] no new rows for {start_d}..{today} (max={max_old})")
        return 0
    ndf = pd.DataFrame(rows).rename(columns={
        "DATE": "date", "SCODE": "code", "SECUCODE": "secucode",
        "RZYE": "rzye", "RZMRE": "rzmre", "RZJME": "rzjme",
        "RQYE": "rqye", "RQYL": "rqyl", "RZRQYE": "rzrqye", "RZYEZB": "rzyezb",
    })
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
    atomic_write_parquet(merged, OUT_PQ, compression="snappy")
    new_max = str(merged["date"].max())[:10]
    new_max_rows = int((merged["date"].astype(str).str[:10] == new_max).sum())
    if new_max_rows < MIN_FULL_DAY_ROWS:
        print(f"[margin_sync WARN] date={new_max} has {new_max_rows}<{MIN_FULL_DAY_ROWS} rows (partial exchange publish; will auto-retry next run)")
    print(f"[margin_sync OK] +{len(ndf)} raw rows | date {max_old} -> {new_max} (last_rows={new_max_rows}) | pit_avail={merged['pit_avail_date'].max()} | total={len(merged):,} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
