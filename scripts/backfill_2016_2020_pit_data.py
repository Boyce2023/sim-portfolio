#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
backfill_2016_2020_pit_data.py — 2016-2020 Historical Data Backfill Engine

Builds three strictly PIT, deduplicated datasets matching exact 5y schemas:
  1. sim-portfolio/data/clean_lhb_2016_2020.parquet (EastMoney seat-level LHB, 2016-01-04..2020-12-31)
  2. sim-portfolio/data/pit_reg_tox_notices_2016_2020.parquet (CNINFO reg & toxic notices, 2016-01-01..2020-12-31)
  3. sim-portfolio/data/cand_5m_2020_pit.parquet (Baostock 2020 candidate 5-min bars, 2020-01-02..2020-12-31)

Safety rails:
  - ZERO yfinance (D12)
  - NEVER modifies existing 5y parquet or SQLite files
  - Atomic .tmp + os.replace writes
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import datetime
import json
import re
import signal
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden!"
sys.dont_write_bytecode = True

bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
socket.setdefaulttimeout(15)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
A_DAILY = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_ISST = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"

OUT_LHB = DATA_DIR / "clean_lhb_2016_2020.parquet"
OUT_CNINFO = DATA_DIR / "pit_reg_tox_notices_2016_2020.parquet"
OUT_5M = DATA_DIR / "cand_5m_2020_pit.parquet"
TMP_ROOT = DATA_DIR / "_tmp_backfill_2016_2020"

UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
}
TZ_CST = datetime.timezone(datetime.timedelta(hours=8))

LHB_SCHEMA = pa.schema([
    ("TRADE_DATE", pa.string()), ("SECURITY_CODE", pa.string()),
    ("OPERATEDEPT_CODE", pa.string()), ("OPERATEDEPT_NAME", pa.string()),
    ("BUY", pa.float64()), ("SELL", pa.float64()), ("NET", pa.float64()),
    ("EXPLANATION", pa.string()), ("TRADE_ID", pa.string()),
    ("side", pa.string()), ("date", pa.string()), ("stock_code", pa.string()),
    ("is_three", pa.int64()), ("dept_code", pa.string()), ("dept_name", pa.string()),
])

CNINFO_SCHEMA = pa.schema([
    ("sec_code", pa.string()), ("pub_datetime_cst", pa.string()),
    ("title", pa.string()), ("adjunct_url", pa.string()),
])

BAR5M_SCHEMA = pa.schema([
    ("c6", pa.string()), ("date", pa.string()), ("time", pa.string()),
    ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
    ("close", pa.float64()), ("volume", pa.float64()), ("amount", pa.float64()),
    ("hhmm", pa.string()), ("hhmm_int", pa.int64()),
])

CNINFO_KEYWORDS = [
    "监管函", "监管工作函", "关注函", "问询函", "警示函",
    "立案", "处罚", "异常波动", "严重异常波动", "风险提示",
    "减持", "停牌核查", "退市", "违法违规", "预亏",
    "重点监控", "通报批评", "公开谴责", "风险警示", "终止上市",
]
_TLS = threading.local()


def _get_opener() -> urllib.request.OpenerDirector:
    op = getattr(_TLS, "opener", None)
    if op is None:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        _TLS.opener = op
    return op


def _atomic_write_parquet(df: pd.DataFrame, out_path: Path, schema: pa.Schema) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, out_path)


def _load_trading_dates_2016_2020() -> set[str]:
    flt = (ds.field("date") >= pd.Timestamp("2016-01-01")) & (ds.field("date") <= pd.Timestamp("2020-12-31"))
    tbl = ds.dataset(A_DAILY, format="parquet").scanner(columns=["date"], filter=flt).to_table()
    return set(tbl.column("date").to_pandas().dt.strftime("%Y-%m-%d").unique())


# ---------------------------------------------------------------------------
# 1. EastMoney Seat-Level LHB (2016-01-04 .. 2020-12-31)
# ---------------------------------------------------------------------------
EM_LHB_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_LHB_COLS = "TRADE_DATE,SECURITY_CODE,OPERATEDEPT_CODE,OPERATEDEPT_NAME,BUY,SELL,NET,EXPLANATION,TRADE_ID"


def _fetch_em_lhb_page(report_name: str, flt: str, page_num: int) -> tuple[int, list[dict]]:
    params = urllib.parse.urlencode({
        "reportName": report_name, "columns": EM_LHB_COLS, "filter": flt,
        "pageNumber": page_num, "pageSize": 500,
        "sortColumns": "TRADE_DATE,SECURITY_CODE,TRADE_ID", "sortTypes": "1,1,1",
        "source": "WEB", "client": "WEB",
    })
    url = f"{EM_LHB_URL}?{params}"
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            raw = _get_opener().open(urllib.request.Request(url, headers=UA), timeout=25).read().decode("utf-8")
            js = json.loads(raw)
            res = js.get("result")
            if res is None:
                return 0, []
            return int(res.get("pages") or 0), list(res.get("data") or [])
        except Exception as exc:
            last_err = exc
            _TLS.opener = None
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"EM LHB failed {report_name} {flt} p={page_num}: {last_err}")


def _fetch_em_lhb_month(side: str, month_str: str, ckpt_dir: Path) -> Path:
    out_p = ckpt_dir / f"{side}_{month_str}.parquet"
    if out_p.exists():
        return out_p
    p = pd.Period(month_str, freq="M")
    flt = f"(TRADE_DATE>='{p.start_time:%Y-%m-%d}')(TRADE_DATE<='{p.end_time:%Y-%m-%d}')"
    rep = "RPT_BILLBOARD_DAILYDETAILSBUY" if side == "B" else "RPT_BILLBOARD_DAILYDETAILSSELL"
    pages, rows = _fetch_em_lhb_page(rep, flt, 1)
    for pg in range(2, max(1, pages) + 1):
        _, more = _fetch_em_lhb_page(rep, flt, pg)
        if not more:
            break
        rows.extend(more)
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=EM_LHB_COLS.split(","))
    df["side"] = side
    tmp = out_p.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_p)
    return out_p


def run_lhb_backfill(workers: int = 5) -> None:
    t0 = time.time()
    ckpt_dir = TMP_ROOT / "lhb"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    months = [str(m) for m in pd.period_range("2016-01", "2020-12", freq="M")]
    tasks = [(sd, m) for m in months for sd in ("B", "S")]
    print(f"[LHB] Launching {len(tasks)} monthly tasks with {workers} workers...", flush=True)
    paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_em_lhb_month, sd, m, ckpt_dir): (sd, m) for sd, m in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            paths.append(fut.result())
            if i % 20 == 0 or i == len(tasks):
                print(f"  [LHB] {i}/{len(tasks)} chunks ready ({time.time()-t0:.1f}s)", flush=True)

    raw = pd.concat([pd.read_parquet(p) for p in sorted(paths) if p.exists()], ignore_index=True)
    valid_dts = _load_trading_dates_2016_2020()
    raw["TRADE_DATE"] = raw["TRADE_DATE"].astype(str)
    raw["date"] = raw["TRADE_DATE"].str[:10]
    raw = raw[raw["date"].isin(valid_dts)].copy()
    raw["SECURITY_CODE"] = raw["SECURITY_CODE"].fillna("").astype(str).str[:6].str.zfill(6)
    raw["stock_code"] = raw["SECURITY_CODE"]
    raw["OPERATEDEPT_CODE"] = raw["OPERATEDEPT_CODE"].fillna("").astype(str)
    raw["OPERATEDEPT_NAME"] = raw["OPERATEDEPT_NAME"].fillna("").astype(str)
    raw["EXPLANATION"] = raw["EXPLANATION"].fillna("").astype(str)
    raw["TRADE_ID"] = raw["TRADE_ID"].fillna("").astype(str)
    raw["BUY"] = pd.to_numeric(raw["BUY"], errors="coerce").astype("float64")
    raw["SELL"] = pd.to_numeric(raw["SELL"], errors="coerce").astype("float64")
    raw["NET"] = pd.to_numeric(raw["NET"], errors="coerce").astype("float64")
    raw["is_three"] = raw["EXPLANATION"].str.contains("三个交易日|3个交易日", regex=True).astype("int64")
    raw["dept_code"] = raw["OPERATEDEPT_CODE"]
    raw["dept_name"] = raw["OPERATEDEPT_NAME"]

    canon_tid = raw.groupby(["date", "stock_code", "is_three"], as_index=False)["TRADE_ID"].min()
    raw = raw.merge(canon_tid, on=["date", "stock_code", "is_three", "TRADE_ID"], how="inner")
    non_org = raw[raw["dept_code"] != "0"].drop_duplicates(["date", "stock_code", "is_three", "dept_code", "BUY", "SELL"])
    non_org = non_org.drop_duplicates(["date", "stock_code", "is_three", "dept_code"])
    org = raw[raw["dept_code"] == "0"].drop_duplicates(["date", "stock_code", "is_three", "side", "BUY", "SELL"])
    clean = pd.concat([non_org, org], ignore_index=True)[[f.name for f in LHB_SCHEMA]]
    clean = clean.sort_values(["date", "stock_code", "is_three", "side", "dept_code"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(clean, OUT_LHB, LHB_SCHEMA)
    yr_vc = clean["date"].str[:4].value_counts().sort_index().to_dict()
    print(f"[LHB DONE] {len(clean):,} rows -> {OUT_LHB} | years={yr_vc} | elapsed={time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 2. CNINFO Regulatory & Toxic Notices (2016-01-01 .. 2020-12-31)
# ---------------------------------------------------------------------------
CNINFO_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
HTML_TAG_RE = re.compile(r"<[^>]+>")
_CNINFO_LOCK = threading.Lock()
_CNINFO_LAST_TS = 0.0


def _cninfo_post(payload: dict[str, Any], min_interval: float = 0.30) -> dict[str, Any]:
    global _CNINFO_LAST_TS
    encoded = urllib.parse.urlencode(payload).encode("utf-8")
    headers = {
        **UA,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    }
    last_err: Exception | None = None
    for attempt in range(8):
        with _CNINFO_LOCK:
            wait = min_interval - (time.monotonic() - _CNINFO_LAST_TS)
            if wait > 0:
                time.sleep(wait)
            _CNINFO_LAST_TS = time.monotonic()
        try:
            req = urllib.request.Request(CNINFO_URL, data=encoded, headers=headers)
            raw = _get_opener().open(req, timeout=25).read().decode("utf-8")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            last_err = exc
            _TLS.opener = None
            if exc.code == 403:
                time.sleep(25.0 * (attempt + 1))
            else:
                time.sleep(2.0 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            _TLS.opener = None
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"CNINFO post failed {payload.get('searchkey')} {payload.get('seDate')} p={payload.get('pageNum')}: {last_err}")


def _cninfo_fetch_window(kw: str, d0: datetime.date, d1: datetime.date, plate: str = "") -> list[dict]:
    se_date = f"{d0.isoformat()}~{d1.isoformat()}"
    base_payload = {
        "pageNum": 1, "pageSize": 30, "column": "szse", "plate": plate,
        "tabName": "fulltext", "searchkey": kw, "seDate": se_date, "isHLtitle": "false",
    }
    first = _cninfo_post(base_payload)
    total = int(first.get("totalAnnouncement") or 0)
    if total == 0:
        return []
    if total >= 2400:
        if d0 < d1:
            mid = d0 + datetime.timedelta(days=(d1 - d0).days // 2)
            return _cninfo_fetch_window(kw, d0, mid, plate) + _cninfo_fetch_window(kw, mid + datetime.timedelta(days=1), d1, plate)
        if not plate:
            return _cninfo_fetch_window(kw, d0, d1, "sz") + _cninfo_fetch_window(kw, d0, d1, "sh")

    out: list[dict] = list(first.get("announcements") or [])
    has_more = bool(first.get("hasMore"))
    pg = 2
    while has_more and pg <= 100:
        js = _cninfo_post({**base_payload, "pageNum": pg})
        anns = js.get("announcements") or []
        if not anns:
            break
        out.extend(anns)
        has_more = bool(js.get("hasMore"))
        pg += 1
    return out


def _fetch_cninfo_kw_year(kw: str, yr: int, ckpt_dir: Path) -> Path:
    out_p = ckpt_dir / f"kw_{kw}_{yr}.parquet"
    if out_p.exists():
        return out_p
    raw_anns = _cninfo_fetch_window(kw, datetime.date(yr, 1, 1), datetime.date(yr, 12, 31))
    rows: list[dict[str, str]] = []
    for a in raw_anns:
        sc = str(a.get("secCode") or "").strip().zfill(6)
        if not sc.startswith(("00", "30", "60", "68")):
            continue
        raw_title = HTML_TAG_RE.sub("", str(a.get("announcementTitle") or "")).strip()
        if not raw_title:
            continue
        sec_name = HTML_TAG_RE.sub("", str(a.get("secName") or "")).strip()
        title = f"{sec_name}:{raw_title}" if (sec_name and not raw_title.startswith((sec_name, sc))) else raw_title
        ts_ms = a.get("announcementTime")
        if ts_ms is None:
            continue
        pub_str = datetime.datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=TZ_CST).strftime("%Y-%m-%d %H:%M:%S")
        if not ("2016-01-01 00:00:00" <= pub_str <= "2020-12-31 23:59:59"):
            continue
        adj = str(a.get("adjunctUrl") or "").strip().lstrip("/")
        rows.append({
            "sec_code": sc,
            "pub_datetime_cst": pub_str,
            "title": title,
            "adjunct_url": f"http://static.cninfo.com.cn/{adj}" if adj else "",
        })
    df = pd.DataFrame(rows, columns=["sec_code", "pub_datetime_cst", "title", "adjunct_url"])
    if not df.empty:
        df = df.drop_duplicates(["sec_code", "pub_datetime_cst", "title"], keep="first")
    tmp = out_p.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_p)
    return out_p


def run_cninfo_backfill(workers: int = 2) -> None:
    t0 = time.time()
    ckpt_dir = TMP_ROOT / "cninfo_clean"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(kw, yr) for kw in CNINFO_KEYWORDS for yr in range(2016, 2021)]
    print(f"[CNINFO] Launching {len(tasks)} (keyword, year) tasks with {workers} polite workers...", flush=True)
    paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = {ex.submit(_fetch_cninfo_kw_year, kw, yr, ckpt_dir): (kw, yr) for kw, yr in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            kw, yr = futs[fut]
            p = fut.result()
            paths.append(p)
            if i % 10 == 0 or i == len(tasks):
                print(f"  [CNINFO] {i}/{len(tasks)} ({kw}-{yr}) ready ({time.time()-t0:.1f}s)", flush=True)

    frames = [pd.read_parquet(p) for p in sorted(paths) if p.exists()]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["sec_code", "pub_datetime_cst", "title", "adjunct_url"])
    df = df.drop_duplicates(["sec_code", "pub_datetime_cst", "title"], keep="first")
    df = df.sort_values(["pub_datetime_cst", "sec_code", "title"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(df, OUT_CNINFO, CNINFO_SCHEMA)
    yr_vc = df["pub_datetime_cst"].str[:4].value_counts().sort_index().to_dict()
    print(f"[CNINFO DONE] {len(df):,} rows -> {OUT_CNINFO} | years={yr_vc} | elapsed={time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 3. 2020 Candidate 5-Minute Intraday Bars (Baostock, 2020-01-02 .. 2020-12-31)
# ---------------------------------------------------------------------------
def _identify_2020_candidate_pairs() -> tuple[set[tuple[str, str]], set[tuple[str, str]], dict[tuple[str, str], float]]:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "amount"]
    flt = (ds.field("date") >= pd.Timestamp("2019-11-01")) & (ds.field("date") <= pd.Timestamp("2021-01-15"))
    d1 = ds.dataset(A_DAILY, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(A_DELISTED, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    df = pd.concat([d1, d2], ignore_index=True)
    df["c6"] = df["ticker"].astype(str).str[:6]
    df = df[df["ticker"].astype(str).str.endswith((".SH", ".SZ")) & df["c6"].str.startswith(("00", "30", "60", "68"))].copy()
    df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

    g = df.groupby("c6", sort=False)
    df["adjf"] = np.where(df["close"] > 0, df["adj_close"] / df["close"], 1.0)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    df["pct"] = df["close"] / df["pre_c"] - 1.0

    is_20_eff = df["c6"].str.startswith("68") | (df["c6"].str.startswith("30") & (df["dt"] >= "2020-08-24"))
    lim = np.where(is_20_eff, 1.20, 1.10)
    df["zt_px"] = np.floor(df["pre_c"] * lim * 100.0 + 0.5) / 100.0
    df["is_zt"] = np.where(
        is_20_eff,
        (df["close"] >= df["zt_px"] - 0.011) & (df["pct"] >= 0.195),
        (df["close"] >= df["zt_px"] - 0.011) & (df["pct"] >= 0.095),
    ) & (df["pre_c"] > 0)
    df["is_yizi"] = df["is_zt"] & (df["open"] >= df["zt_px"] - 0.011) & (df["low"] >= df["zt_px"] - 0.011)

    s_zt = df["is_zt"].astype(int)
    streak_grp = (s_zt != g["is_zt"].shift().infer_objects(copy=False).fillna(False).astype(bool)).cumsum()
    df["streak"] = s_zt.groupby([df["c6"], streak_grp]).cumsum() * s_zt
    df["t1_dt"] = g["dt"].shift(-1)
    df["t2_dt"] = g["dt"].shift(-2)
    df["t1_open"] = g["open"].shift(-1)
    df["t1_open_ret"] = df["t1_open"] / df["close"] - 1.0
    df["t1_zt_px"] = g["zt_px"].shift(-1)
    df["t1_buyable"] = df["t1_open"].notna() & (df["t1_open"] < df["t1_zt_px"] - 0.011)

    isst = ds.dataset(VAL_ISST, format="parquet").scanner(
        columns=["date", "code", "isST"],
        filter=(ds.field("date") >= "2020-01-01") & (ds.field("date") <= "2020-12-31") & (ds.field("isST") == 1),
    ).to_table().to_pandas()
    st_pairs = set(zip(isst["code"].astype(str).str[:6].str.zfill(6), isst["date"].astype(str).str[:10]))

    raw_open_map = {
        (r.c6, r.dt): float(r.open)
        for r in df[(df["dt"] >= "2020-01-02") & (df["dt"] <= "2020-12-31")][["c6", "dt", "open"]].itertuples(index=False)
        if r.open and r.open > 0
    }

    sub20 = df[(df["dt"] >= "2020-01-02") & (df["dt"] <= "2020-12-31")].copy()
    sub20["is_20_eff"] = is_20_eff.loc[sub20.index].to_numpy()
    sub20["is_st"] = [(r.c6, r.dt) in st_pairs for r in sub20[["c6", "dt"]].itertuples(index=False)]

    m_10 = (~sub20["is_st"]) & sub20["c6"].str.startswith(("00", "60")) & (~sub20["is_yizi"]) & sub20["t1_buyable"]
    m_core = (
        (m_10 & (sub20["streak"] == 2) & sub20["t1_open_ret"].between(-0.065, 0.025))
        | (m_10 & (sub20["streak"] == 3) & sub20["t1_open_ret"].between(0.030, 0.092))
        | (m_10 & (sub20["streak"] >= 4))
        | ((~sub20["is_st"]) & sub20["is_20_eff"] & sub20["is_zt"] & (sub20["streak"] == 1) & (~sub20["is_yizi"]) & (sub20["amount"] >= 1e8) & (sub20["close"] >= 2.0) & sub20["t1_buyable"] & sub20["t1_open_ret"].between(-0.100, -0.030))
    )
    all_sig = sub20[(sub20["streak"] >= 2) | (sub20["is_20_eff"] & sub20["is_zt"])]
    core_sig = sub20[m_core]

    def _expand(sig_df: pd.DataFrame) -> set[tuple[str, str]]:
        out: set[tuple[str, str]] = set()
        for r in sig_df[["c6", "dt", "t1_dt", "t2_dt"]].itertuples(index=False):
            for d in (r.dt, r.t1_dt, r.t2_dt):
                if isinstance(d, str) and "2020-01-02" <= d <= "2020-12-31":
                    out.add((r.c6, d))
        return out

    return _expand(core_sig), _expand(all_sig), raw_open_map


def _group_pairs_to_spans(pairs: set[tuple[str, str]], prio_pairs: set[tuple[str, str]], max_gap: int = 7) -> list[tuple[int, str, str, str, set[str]]]:
    by_code: dict[str, list[str]] = {}
    for c6, dt in sorted(pairs):
        by_code.setdefault(c6, []).append(dt)
    spans: list[tuple[int, str, str, str, set[str]]] = []
    for c6, dts in sorted(by_code.items()):
        s_dt = e_dt = dts[0]
        cur = {dts[0]}
        for d in dts[1:]:
            if (datetime.date.fromisoformat(d) - datetime.date.fromisoformat(e_dt)).days <= max_gap:
                e_dt = d
                cur.add(d)
            else:
                has_p = 0 if any((c6, x) in prio_pairs for x in cur) else 1
                spans.append((has_p, c6, s_dt, e_dt, cur))
                s_dt = e_dt = d
                cur = {d}
        has_p = 0 if any((c6, x) in prio_pairs for x in cur) else 1
        spans.append((has_p, c6, s_dt, e_dt, cur))
    spans.sort(key=lambda x: (x[0], x[1], x[2]))
    return spans


class _AlarmTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _AlarmTimeout("Baostock socket call timed out")


def _bs_login_with_retry() -> None:
    signal.signal(signal.SIGALRM, _alarm_handler)
    for attempt in range(5):
        try:
            signal.alarm(20)
            lg = bs.login()
            signal.alarm(0)
            if lg.error_code == "0":
                return
        except Exception:
            signal.alarm(0)
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Baostock login failed after 5 retries")


def _flush_bs_part(ckpt_dir: Path, nodata_json: Path, new_rows: list[dict], nodata_pairs: set[tuple[str, str]], part_idx: int) -> int:
    if new_rows:
        df_new = pd.DataFrame(new_rows).drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
        part_p = ckpt_dir / f"part_{part_idx:04d}.parquet"
        _atomic_write_parquet(df_new, part_p, BAR5M_SCHEMA)
        new_rows.clear()
        part_idx += 1
    tmp_j = nodata_json.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(sorted([f"{c}_{d}" for c, d in nodata_pairs])), encoding="utf-8")
    os.replace(tmp_j, nodata_json)
    return part_idx


def _publish_5m_from_parts(ckpt_dir: Path, prio_pairs: set[tuple[str, str]], all_pairs: set[tuple[str, str]], tag: str) -> None:
    parts = sorted(ckpt_dir.glob("part_*.parquet"))
    if not parts:
        return
    df_final = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df_final = df_final.drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
    df_final = df_final[[f.name for f in BAR5M_SCHEMA]].sort_values(["c6", "date", "hhmm_int"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(df_final, OUT_5M, BAR5M_SCHEMA)
    got_pairs = set(zip(df_final["c6"], df_final["date"]))
    p_cov = len(prio_pairs & got_pairs) / max(len(prio_pairs), 1) * 100.0
    a_cov = len(all_pairs & got_pairs) / max(len(all_pairs), 1) * 100.0
    print(f"[5M {tag}] {len(df_final):,} bars ({len(got_pairs):,} pairs) -> {OUT_5M} | core5_cov={p_cov:.2f}% all_cov={a_cov:.2f}%", flush=True)


def run_baostock_2020_5m(max_spans: int = 0, tier0_only: bool = False) -> None:
    t0 = time.time()
    ckpt_dir = TMP_ROOT / "bs5m"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    nodata_json = ckpt_dir / "nodata_pairs.json"
    existing_parts = sorted(ckpt_dir.glob("part_*.parquet"))
    part_idx = len(existing_parts)

    done_pairs: set[tuple[str, str]] = set()
    for p in existing_parts:
        df_p = pd.read_parquet(p, columns=["c6", "date"]).drop_duplicates()
        done_pairs.update(zip(df_p["c6"], df_p["date"]))
    if nodata_json.exists():
        for x in json.loads(nodata_json.read_text(encoding="utf-8")):
            c6, dt = x.split("_", 1)
            done_pairs.add((c6, dt))

    prio_pairs, all_pairs, raw_open_map = _identify_2020_candidate_pairs()
    target_pairs = prio_pairs if tier0_only else all_pairs
    remaining_pairs = target_pairs - done_pairs
    spans = _group_pairs_to_spans(remaining_pairs, prio_pairs, max_gap=7)
    if max_spans > 0:
        spans = spans[:max_spans]

    t0_cnt = sum(1 for sp in spans if sp[0] == 0)
    print(f"[5M] target_pairs={len(target_pairs):,} (core5={len(prio_pairs):,}) | done_pairs={len(done_pairs):,} | todo_spans={len(spans)} (tier0={t0_cnt})", flush=True)

    if spans:
        _bs_login_with_retry()
        new_rows: list[dict[str, Any]] = []
        nodata_pairs: set[tuple[str, str]] = set()
        if nodata_json.exists():
            for x in json.loads(nodata_json.read_text(encoding="utf-8")):
                c6, dt = x.split("_", 1)
                nodata_pairs.add((c6, dt))
        mismatch_cnt = 0
        no_data_spans = 0
        prev_tier = spans[0][0]
        try:
            for idx, (tier, c6, s_dt, e_dt, target_dts) in enumerate(spans, 1):
                if tier != prev_tier:
                    part_idx = _flush_bs_part(ckpt_dir, nodata_json, new_rows, nodata_pairs, part_idx)
                    _publish_5m_from_parts(ckpt_dir, prio_pairs, all_pairs, "TIER0_MILESTONE")
                    prev_tier = tier

                bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
                fetched: list[list[str]] = []
                ok = False
                for attempt in range(3):
                    try:
                        signal.alarm(20)
                        rs = bs.query_history_k_data_plus(
                            bc, "date,time,open,high,low,close,volume,amount",
                            start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3",
                        )
                        if rs.error_code == "0":
                            while rs.next():
                                fetched.append(rs.get_row_data())
                            signal.alarm(0)
                            ok = True
                            break
                        signal.alarm(0)
                    except Exception:
                        signal.alarm(0)
                    try:
                        signal.alarm(5)
                        bs.logout()
                    except Exception:
                        pass
                    finally:
                        signal.alarm(0)
                    time.sleep(1.5 * (attempt + 1))
                    _bs_login_with_retry()

                if not ok:
                    print(f"  [WARN] Failed span {c6}_{s_dt}_{e_dt}", flush=True)
                    continue

                if not fetched:
                    no_data_spans += 1
                    for d_s in target_dts:
                        nodata_pairs.add((c6, d_s))
                else:
                    found_dts: set[str] = set()
                    first_open_by_dt: dict[str, float] = {}
                    for rr in fetched:
                        dt_s = str(rr[0])[:10]
                        if dt_s not in target_dts:
                            continue
                        t_str = str(rr[1]).strip()
                        hh = t_str[8:12]
                        if len(hh) != 4 or not hh.isdigit():
                            continue
                        found_dts.add(dt_s)
                        op = float(rr[2] or 0.0)
                        if dt_s not in first_open_by_dt and hh == "0935":
                            first_open_by_dt[dt_s] = op
                        new_rows.append({
                            "c6": c6, "date": dt_s, "time": t_str, "open": op,
                            "high": float(rr[3] or 0.0), "low": float(rr[4] or 0.0),
                            "close": float(rr[5] or 0.0), "volume": float(rr[6] or 0.0),
                            "amount": float(rr[7] or 0.0), "hhmm": hh, "hhmm_int": int(hh),
                        })
                    for d_s in (target_dts - found_dts):
                        nodata_pairs.add((c6, d_s))
                    for dt_s, o5 in first_open_by_dt.items():
                        od = raw_open_map.get((c6, dt_s), 0.0)
                        if od > 0 and o5 > 0 and abs(o5 / od - 1.0) > 0.03:
                            mismatch_cnt += 1

                if idx % 25 == 0 or idx == len(spans):
                    part_idx = _flush_bs_part(ckpt_dir, nodata_json, new_rows, nodata_pairs, part_idx)
                    rate = idx / max(time.time() - t0, 1.0)
                    eta_m = (len(spans) - idx) / max(rate, 1e-6) / 60.0
                    print(
                        f"  [5M] {idx}/{len(spans)} spans (tier={tier}) | "
                        f"nodata={no_data_spans} mismatch={mismatch_cnt} | {rate:.2f} sp/s ETA={eta_m:.1f}m",
                        flush=True,
                    )
        finally:
            signal.alarm(0)
            try:
                bs.logout()
            except Exception:
                pass

    _publish_5m_from_parts(ckpt_dir, prio_pairs, all_pairs, "DONE")


def verify_all() -> None:
    checks = [
        ("LHB", OUT_LHB, LHB_SCHEMA, "date", ["date", "stock_code", "is_three", "side", "dept_code", "BUY", "SELL"]),
        ("CNINFO", OUT_CNINFO, CNINFO_SCHEMA, "pub_datetime_cst", ["sec_code", "pub_datetime_cst", "title"]),
        ("5M_2020", OUT_5M, BAR5M_SCHEMA, "date", ["c6", "date", "hhmm_int"]),
    ]
    for name, path, expected_schema, dt_col, dedup_cols in checks:
        if not path.exists():
            print(f"[VERIFY] {name}: MISSING ({path})")
            continue
        pf = pq.ParquetFile(path)
        assert pf.schema_arrow.names == expected_schema.names, f"{name} cols mismatch: {pf.schema_arrow.names}"
        assert [str(f.type) for f in pf.schema_arrow] == [str(f.type) for f in expected_schema], f"{name} types mismatch"
        df = pd.read_parquet(path)
        nan_dt = int(df[dt_col].isna().sum())
        dups = int(df.duplicated(dedup_cols).sum())
        yr_vc = df[dt_col].astype(str).str[:4].value_counts().sort_index().to_dict()
        mb = path.stat().st_size / (1024 * 1024)
        print(f"[VERIFY {name}] {mb:.2f} MB | rows={len(df):,} | min={df[dt_col].min()} max={df[dt_col].max()} | nan_dt={nan_dt} dups={dups} | years={yr_vc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "lhb", "cninfo", "bs5m", "verify", "cleanup"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-spans", type=int, default=0)
    ap.add_argument("--tier0-only", action="store_true")
    args = ap.parse_args()
    if args.only in ("all", "lhb"):
        run_lhb_backfill(workers=args.workers)
    if args.only in ("all", "cninfo"):
        run_cninfo_backfill(workers=args.workers)
    if args.only in ("all", "bs5m"):
        run_baostock_2020_5m(max_spans=args.max_spans, tier0_only=args.tier0_only)
    if args.only in ("all", "verify"):
        verify_all()
    if args.only == "cleanup" and TMP_ROOT.exists():
        import shutil
        shutil.rmtree(TMP_ROOT)
        print(f"[CLEANUP] Removed {TMP_ROOT}")


if __name__ == "__main__":
    main()
