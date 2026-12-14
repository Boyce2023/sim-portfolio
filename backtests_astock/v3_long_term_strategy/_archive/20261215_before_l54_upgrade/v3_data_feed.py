#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Incremental daily raw data & pure price/volume feature builder for V3.0 Long-Term Strategy."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gc
import json
import math
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

import v34_stage2b_feed as s2b

TZ_CST = ZoneInfo("Asia/Shanghai")
THIS_DIR = Path(__file__).resolve().parent
LIVE_CACHE_DIR = THIS_DIR / "_live_cache"
LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
US_ALL_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
XQ_GB_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
VAL_ISST_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
BROKER_PARQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
IND_REP_PARQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"
IR_HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
PM_PARQ = DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
FH_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
TODAY_FEAT_PARQ = DATA_DIR / "v3_deps/today_20261127_features.parquet"
SW_PARQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"

V3_DEPS_DIR = DATA_DIR / "v3_deps"
PB_PARQ = V3_DEPS_DIR / "policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = V3_DEPS_DIR / "w1b_daily_pit_panel_2016_2026.parquet"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
POLY_DIR = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1"
V2_MP_LAT = POLY_DIR / "daily_market_panel_v2_latest.parquet"
V2_EV_LAT = POLY_DIR / "master_events_v2_latest.parquet"
LIVE_EVENTS_JSON = POLY_DIR / "live_events_store.json"
TOOL1_WP_JSON = ROOT / "output/china_policy_macro_rd027_20261125/wave2_practical/tool1_waterpool_live_latest.json"

BUILDER_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
EM_REPORT_API = "https://reportapi.eastmoney.com/report/list"
EM_DELTA_PARQ = LIVE_CACHE_DIR / "em_reports_delta.parquet"
YF_DELTA_JSON = LIVE_CACHE_DIR / "us_baskets_delta.json"
US_SPY_PARQ = DATA_DIR / "us_price_db/benchmarks/SPY.parquet"
US_CHAINS_DELTA_JSON = LIVE_CACHE_DIR / "us_chains_s4_delta.json"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
FLASH_DELTA_PARQ = LIVE_CACHE_DIR / "flash_news_delta.parquet"
SINA_724_API = "https://zhibo.sina.com.cn/api/zhibo/feed"
FLASH_ANCHOR_ID = 5208526
FLASH_ANCHOR_DT = "2026-11-11 21:49:05"

US_BASKETS: dict[str, list[str]] = {
    "US_AI_SEMI": ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE", "FN", "SMCI"],
    "US_CLOUD_SW": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "ORCL", "CRM", "PLTR", "CRWD", "PANW"],
    "US_DC_POWER": ["VRT", "ETN", "PWR", "GE", "CEG", "VST"],
    "US_ENERGY": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG"],
    "US_MAT": ["FCX", "NEM", "AA", "ALB", "SQM"],
    "US_PHARMA": ["LLY", "NVO", "AMGN", "GILD", "REGN", "TMO", "DHR", "ISRG", "ABBV"],
    "US_FIN": ["JPM", "GS", "MS", "BLK", "SCHW", "BAC"],
    "US_IND_DEF": ["LMT", "RTX", "NOC", "BA", "CAT", "DE"],
    "US_ADR": ["BABA", "PDD", "JD", "BIDU", "NIO", "LI", "XPEV", "BILI", "TME"],
    "US_EV": ["TSLA", "ALB", "SQM"],
}
US_BASKETS["US_BROAD"] = sorted({t for k, lst in US_BASKETS.items() if k != "US_ADR" for t in lst})

SW1_US = {
    "电子": "US_AI_SEMI", "通信": "US_AI_SEMI", "计算机": "US_CLOUD_SW", "传媒": "US_CLOUD_SW",
    "电力设备": "US_DC_POWER", "机械设备": "US_IND_DEF", "国防军工": "US_IND_DEF",
    "汽车": "US_EV", "医药生物": "US_PHARMA", "石油石化": "US_ENERGY", "煤炭": "US_ENERGY",
    "有色金属": "US_MAT", "基础化工": "US_MAT", "银行": "US_FIN", "非银金融": "US_FIN",
    "食品饮料": "US_ADR", "商贸零售": "US_ADR", "社会服务": "US_ADR", "家用电器": "US_BROAD",
}
SW2_US = {
    "消费电子": "US_CLOUD_SW", "游戏Ⅱ": "US_CLOUD_SW", "广告营销": "US_CLOUD_SW",
    "计算机设备": "US_AI_SEMI", "能源金属": "US_EV", "电池": "US_EV",
    "通用设备": "US_DC_POWER", "专用设备": "US_AI_SEMI",
}

US_CHAINS_S4: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}


def map_sw_to_us_chain_s4(sw1: str, sw2: str) -> int:
    if sw2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"):
        return 0
    if sw2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"):
        return 1
    if sw2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"):
        return 2
    if sw2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"):
        return 3
    if sw2 in ("消费电子", "光学光电子"):
        return 4
    if sw2 in ("化学制药", "生物制品", "医疗服务", "医疗器械"):
        return 5
    if sw2 in ("工业金属", "小金属", "能源金属", "贵金属", "油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采"):
        return 6
    if sw1 in ("通信", "计算机"):
        return 0
    if sw1 == "电子":
        return 1
    if sw1 in ("电力设备", "机械设备"):
        return 2
    if sw1 == "汽车":
        return 3
    if sw1 == "医药生物":
        return 5
    if sw1 in ("有色金属", "石油石化", "煤炭"):
        return 6
    return -1


SW2014_P4 = {
    "80101": ("农林牧渔", "农林牧渔"), "80102": ("煤炭", "煤炭开采"), "80103": ("基础化工", "化学制品"),
    "80104": ("钢铁", "钢铁"), "80105": ("有色金属", "工业金属"), "80108": ("电子", "半导体"),
    "80111": ("家用电器", "白色家电"), "80112": ("食品饮料", "白酒Ⅱ"), "80113": ("纺织服饰", "服装家纺"),
    "80114": ("轻工制造", "造纸"), "80115": ("医药生物", "化学制药"), "80116": ("公用事业", "电力"),
    "80117": ("交通运输", "物流"), "80118": ("房地产", "房地产开发"), "80120": ("商贸零售", "一般零售"),
    "80121": ("社会服务", "旅游及景区"), "80123": ("综合", "综合"), "80171": ("建筑材料", "水泥"),
    "80172": ("建筑装饰", "基础建设"), "80173": ("电力设备", "电网设备"), "80174": ("国防军工", "航空装备Ⅱ"),
    "80175": ("计算机", "软件开发"), "80176": ("传媒", "影视院线"), "80177": ("通信", "通信设备"),
    "80178": ("银行", "股份制银行Ⅱ"), "80179": ("非银金融", "证券Ⅱ"), "80188": ("汽车", "汽车零部件"),
    "80189": ("机械设备", "通用设备"), "80195": ("煤炭", "煤炭开采"), "80196": ("石油石化", "油服工程"),
    "80197": ("环保", "环境治理"), "80198": ("美容护理", "化妆品"),
}
SW_P2 = {"80": "未知"}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def roll_mean(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    if min_p is None:
        min_p = max(1, win // 2)
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, t_len + 1) - win)
    hi = np.arange(1, t_len + 1)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        sv = cs_v[hi] - cs_v[lo]
        sc = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(sc >= min_p, sv / np.maximum(sc, 1), np.nan).astype(np.float32)
    return out


def roll_sum(mat: np.ndarray, win: int) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, t_len + 1) - win)
    hi = np.arange(1, t_len + 1)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        out[:, c0:c1] = np.where((cs_c[hi] - cs_c[lo]) > 0, cs_v[hi] - cs_v[lo], np.nan).astype(np.float32)
    return out


def roll_max(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=mp).max().to_numpy(np.float32)
    return out


def roll_min(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=mp).min().to_numpy(np.float32)
    return out


def ffill_chunked(mat: np.ndarray, limit: int | None = None) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.empty((t_len, n_stk), dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).ffill(limit=limit).to_numpy(np.float32)
    return out


def cs_rank_pct_v6(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float16)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti])
        cnt = int(ok.sum())
        if cnt < 10:
            continue
        rk = (rankdata(mat[ti, ok].astype(np.float64), method="average") - 0.5) / float(cnt)
        out[ti, ok] = rk.astype(np.float16)
    return out


def cs_rank_pct_s2(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti])
        cnt = int(ok.sum())
        if cnt < 10:
            continue
        rk = (rankdata(mat[ti, ok].astype(np.float64), method="average") - 0.5) / float(cnt)
        out[ti, ok] = rk.astype(np.float32)
    return out


def within_group_rank_pct(mat: np.ndarray, grp: np.ndarray, mask: np.ndarray, unk_id: int) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti]) & (grp[ti] != unk_id) & (grp[ti] >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        g = grp[ti, idx]
        v = mat[ti, idx].astype(np.float64)
        order = np.lexsort((v, g))
        gs, vs = g[order], v[order]
        brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
        starts, ends = np.r_[0, brk], np.r_[brk, len(gs)]
        r_sorted = np.full(len(gs), 0.5, dtype=np.float64)
        for st, en in zip(starts, ends):
            m = en - st
            if m <= 1:
                continue
            rk = np.arange(m, dtype=np.float64)
            i = 0
            while i < m:
                j = i + 1
                while j < m and vs[st + j] == vs[st + i]:
                    j += 1
                if j - i > 1:
                    rk[i:j] = 0.5 * (i + j - 1)
                i = j
            r_sorted[st:en] = rk / (m - 1)
        out[ti, idx[order]] = r_sorted.astype(np.float32)
    return out


def _hyst_state(raw: np.ndarray, k_on: int = 3, k_off: int = 3) -> np.ndarray:
    out = np.zeros(len(raw), dtype=bool)
    if len(raw) == 0:
        return out
    st, up_c, dn_c = bool(raw[0]), 0, 0
    for i, val in enumerate(raw):
        if bool(val):
            up_c += 1
            dn_c = 0
            if not st and up_c >= k_on:
                st = True
        else:
            dn_c += 1
            up_c = 0
            if st and dn_c >= k_off:
                st = False
        out[i] = st
    return out


def _fetch_tencent_index_klines(sym: str, n_days: int = 320) -> pd.DataFrame:
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{n_days},qfq"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"}, timeout=10)
        resp.raise_for_status()
        obj = resp.json().get("data", {}).get(sym, {})
        rows = obj.get("day") or obj.get("qfqday") or []
        recs = []
        for r in rows:
            if len(r) >= 5:
                recs.append((str(r[0])[:10], float(r[1]), float(r[2])))
        return pd.DataFrame(recs, columns=["date", "open", "close"]).drop_duplicates("date")
    except Exception:
        return pd.DataFrame(columns=["date", "open", "close"])


def fetch_em_reports_incremental(cutoff: str, feed_status: dict) -> pd.DataFrame:
    """Incrementally fetch EastMoney stock(qType=0) and industry(qType=1) reports past 2026-11-27."""
    cols_keep = ["publish_date", "publish_datetime", "code", "title", "org_name", "org_full_name", "is_first_coverage", "industry_name", "info_code", "qtype"]
    first_cov_re = re.compile(r"首次覆盖|首次给予|首次评级|首次点评|首次推荐|首次关注|首次深度|深度报告.*首次|首次.*深度")
    delta_df = pd.read_parquet(EM_DELTA_PARQ) if EM_DELTA_PARQ.exists() else pd.DataFrame(columns=cols_keep)
    if cutoff <= "2026-11-27":
        feed_status["em_reports"] = {"status": "OK_HISTORICAL", "max_date": "2026-11-27", "delta_rows": 0, "critical": False}
        return delta_df[delta_df["publish_date"] <= cutoff].copy() if not delta_df.empty else delta_df

    start_fetch = "2026-11-28"
    if not delta_df.empty:
        mx_d = str(delta_df["publish_date"].max())
        if mx_d >= cutoff:
            feed_status["em_reports"] = {"status": "OK_CACHED", "max_date": mx_d, "delta_rows": len(delta_df), "critical": False}
            return delta_df[delta_df["publish_date"] <= cutoff].copy()
        start_fetch = (datetime.strptime(mx_d, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")

    new_recs, errors = [], []
    sys.path.insert(0, str(SIM / "scripts"))
    from crawler_guard_lib import atomic_write_parquet
    from crawler_http_client import GuardedHttpSession
    with GuardedHttpSession(domain="reportapi.eastmoney.com", timeout=(6.0, 15.0), default_headers={"Referer": "https://data.eastmoney.com/"}) as sess:
        for qt in (0, 1):
            try:
                page, hits = 1, None
                while True:
                    params = {
                        "industryCode": "*", "pageSize": 100, "industry": "*", "rating": "",
                        "ratingChange": "", "beginTime": start_fetch, "endTime": cutoff,
                        "pageNo": page, "fields": "", "qType": qt, "orgCode": "", "code": "*", "rcode": "",
                    }
                    resp = sess.get(EM_REPORT_API, params=params, expect_json=True)
                    resp.raise_for_status()
                    js = resp.json()
                    if hits is None:
                        hits = int(js.get("hits") or 0)
                    rows = js.get("data") or []
                    for r in rows:
                        ic = str(r.get("infoCode") or "").strip()
                        if not ic:
                            continue
                        pdt = str(r.get("publishDate") or "").strip()
                        rc = str(r.get("stockCode") or "").strip()
                        c6 = rc.zfill(6) if (rc and rc.isdigit() and len(rc) <= 6) else rc
                        ttl = str(r.get("title") or "").strip()
                        rc_code = "" if r.get("ratingChange") is None else str(r.get("ratingChange")).strip()
                        new_recs.append({
                            "publish_date": pdt[:10], "publish_datetime": pdt, "code": c6, "title": ttl,
                            "org_name": str(r.get("orgSName") or "").strip() or str(r.get("orgName") or "").strip(),
                            "org_full_name": str(r.get("orgName") or "").strip(),
                            "is_first_coverage": bool((rc_code == "2") or first_cov_re.search(ttl)),
                            "industry_name": str(r.get("indvInduName") or "").strip() or str(r.get("industryName") or "").strip(),
                            "info_code": ic, "qtype": qt,
                        })
                    if page * 100 >= (hits or 0) or not rows or page >= 30:
                        break
                    page += 1
                    time.sleep(0.25)
            except Exception as exc:
                errors.append(f"qt{qt}:{type(exc).__name__}")

    if new_recs:
        df_new = pd.DataFrame(new_recs)
        delta_df = pd.concat([delta_df, df_new], ignore_index=True).drop_duplicates("info_code", keep="last")
        delta_df = delta_df.sort_values(["publish_date", "info_code"]).reset_index(drop=True)
        atomic_write_parquet(delta_df, EM_DELTA_PARQ, compression="zstd")
    mx_out = str(delta_df["publish_date"].max()) if not delta_df.empty else "2026-11-27"
    feed_status["em_reports"] = {
        "status": ("WARN_PARTIAL" if errors else "OK_LIVE"), "max_date": mx_out,
        "delta_rows": len(delta_df), "errors": errors, "critical": False,
    }
    return delta_df[delta_df["publish_date"] <= cutoff].copy() if not delta_df.empty else delta_df


def _sina_fetch_range(lo_id: int, hi_id: int) -> list[tuple[str, int, str, str, str]]:
    sys.path.insert(0, str(SIM / "scripts"))
    from crawler_http_client import GuardedHttpSession
    cur = hi_id + 1
    recs: list[tuple[str, int, str, str, str]] = []
    empty = 0
    tag_rx = re.compile(r"<[^>]+>")
    ttl_rx = re.compile(r"【(.*?)】(.*)")
    with GuardedHttpSession(domain="zhibo.sina.com.cn", timeout=(6.0, 12.0), default_headers={"Referer": "https://finance.sina.com.cn/"}) as sess:
        while cur > lo_id:
            items = None
            try:
                resp = sess.get(SINA_724_API, params={"zhibo_id": 152, "id": cur, "type": 1, "page_size": 100}, expect_json=True)
                if resp.status_code == 200:
                    items = resp.json().get("result", {}).get("data", {}).get("feed", {}).get("list", [])
            except Exception:
                items = None
            if not items:
                empty += 1
                if empty >= 3:
                    cur -= 200
                    empty = 0
                    continue
                time.sleep(0.25)
                continue
            empty = 0
            ids = []
            for it in items:
                try:
                    iid = int(it["id"])
                except Exception:
                    continue
                ids.append(iid)
                if lo_id <= iid <= hi_id:
                    pdt = str(it.get("create_time") or "")[:19]
                    if not pdt:
                        continue
                    txt = tag_rx.sub("", it.get("rich_text") or it.get("text") or "").strip()
                    m = ttl_rx.match(txt)
                    ttl = m.group(1).strip() if m else txt[:40]
                    cnt = m.group(2).strip() if m else txt
                    recs.append((str(iid), iid, pdt, ttl, cnt))
            if not ids:
                break
            mn = min(ids)
            cur = (cur - 100) if mn >= cur else mn
            time.sleep(0.22)
    return recs


def fetch_flash_news_incremental(cutoff: str) -> tuple[pd.DataFrame, str]:
    """Incrementally fetch Sina 7x24 flash news past FLASH_ANCHOR_DT into FLASH_DELTA_PARQ."""
    cols = ["news_id", "id_num", "pub_datetime_cst", "title", "content"]
    delta_df = pd.read_parquet(FLASH_DELTA_PARQ) if FLASH_DELTA_PARQ.exists() else pd.DataFrame(columns=cols)
    if cutoff <= "2026-11-11":
        return pd.DataFrame(columns=cols), "OK_HISTORICAL"

    need_ts = f"{cutoff} 15:00:00"
    mx_dt = str(delta_df["pub_datetime_cst"].max()) if not delta_df.empty else ""
    if not delta_df.empty and mx_dt >= need_ts:
        sub = delta_df[delta_df["pub_datetime_cst"] <= need_ts].copy()
        return sub, "OK_CACHED"

    stop_id = int(delta_df["id_num"].max()) if not delta_df.empty else FLASH_ANCHOR_ID
    err_tag = ""
    try:
        sys.path.insert(0, str(SIM / "scripts"))
        from crawler_guard_lib import atomic_write_parquet
        from crawler_http_client import GuardedHttpSession
        with GuardedHttpSession(domain="zhibo.sina.com.cn", timeout=(6.0, 12.0), default_headers={"Referer": "https://finance.sina.com.cn/"}) as sess:
            r0 = sess.get(SINA_724_API, params={"zhibo_id": 152, "page": 1, "page_size": 100, "type": 0}, expect_json=True)
            r0.raise_for_status()
            lst0 = r0.json().get("result", {}).get("data", {}).get("feed", {}).get("list", [])
        if lst0:
            head_id = max(int(x["id"]) for x in lst0 if x.get("id"))
            if head_id > stop_id:
                span = head_id - stop_id
                if span > 4000:
                    n_sh = 2
                    step = span // n_sh + 1
                    bounds = [
                        (max(stop_id + 1, stop_id + 1 + i * step - 80), min(head_id, stop_id + (i + 1) * step + 80))
                        for i in range(n_sh)
                    ]
                    with ThreadPoolExecutor(max_workers=2) as ex:
                        parts = list(ex.map(lambda b: _sina_fetch_range(b[0], b[1]), bounds))
                    new_recs = [r for p in parts for r in p]
                else:
                    new_recs = _sina_fetch_range(stop_id + 1, head_id)
                if new_recs:
                    df_new = pd.DataFrame(new_recs, columns=cols)
                    df_new = df_new[(df_new["id_num"] > FLASH_ANCHOR_ID) & (df_new["pub_datetime_cst"] > FLASH_ANCHOR_DT)]
                    if not df_new.empty:
                        delta_df = pd.concat([delta_df, df_new], ignore_index=True).drop_duplicates("news_id", keep="last")
                        delta_df = delta_df.sort_values(["pub_datetime_cst", "id_num"]).reset_index(drop=True)
                        atomic_write_parquet(delta_df, FLASH_DELTA_PARQ, compression="zstd")
    except Exception as exc:
        err_tag = f"WARN_FETCH_{type(exc).__name__}"

    if delta_df.empty:
        return delta_df, (err_tag or "WARN_EMPTY")
    sub = delta_df[delta_df["pub_datetime_cst"] <= need_ts].copy()
    mx_sub = str(sub["pub_datetime_cst"].max()) if not sub.empty else ""
    status = err_tag if err_tag else ("OK_LIVE" if mx_sub[:10] >= cutoff else "WARN_PARTIAL")
    return sub, status


def _fetch_yf_cli_history(ticker: str, period: str = "3mo") -> list[tuple[str, float]]:
    yf_bin = shutil.which("yf") or "/Users/huaichuaibeimeng/.local/bin/yf"
    if not Path(yf_bin).exists():
        return []
    try:
        res = subprocess.run([yf_bin, "history", ticker, period], capture_output=True, text=True, timeout=20, check=False)
        if res.returncode != 0:
            return []
        pts = []
        for ln in res.stdout.splitlines():
            m = re.search(r"(\d{4}-\d{2}-\d{2})\s*│[^│]+│[^│]+│[^│]+│\s*([0-9]+\.?[0-9]*)", ln)
            if m:
                pts.append((m.group(1), float(m.group(2))))
        return pts
    except Exception:
        return []


def load_us_baskets_r20(dates_ev: np.ndarray, cutoff: str, feed_status: dict, morning_refresh: bool = False) -> dict[str, np.ndarray]:
    """Compute US sector basket 20d return (strictly us_date < a_date EOD, or <= a_date on morning refresh)."""
    all_tks = sorted({t for lst in US_BASKETS.values() for t in lst})
    pf = pq.ParquetFile(US_ALL_PARQ)
    min_d = (datetime.strptime(str(dates_ev[0]), "%Y-%m-%d") - timedelta(days=60)).strftime("%Y-%m-%d")
    tk_arr_pa = pa.array(all_tks)
    ts_lo_u = pa.scalar(pd.Timestamp(min_d), type=pa.timestamp("ns"))
    ts_hi_u = pa.scalar(pd.Timestamp(cutoff), type=pa.timestamp("ns"))
    chunks = []
    for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
        sub_b = batch.filter(pc.and_(pc.is_in(batch["ticker"], value_set=tk_arr_pa), pc.and_(pc.greater_equal(batch["date"], ts_lo_u), pc.less_equal(batch["date"], ts_hi_u))))
        if sub_b.num_rows == 0:
            continue
        bdf = sub_b.to_pandas()
        bdf["ds"] = bdf["date"].dt.strftime("%Y-%m-%d")
        chunks.append(bdf[["ds", "ticker", "adj_close"]])
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["ds", "ticker", "adj_close"])
    del chunks
    pa.default_memory_pool().release_unused()

    max_us = str(df["ds"].max()) if not df.empty else ""
    cut_dt = datetime.strptime(cutoff, "%Y-%m-%d")
    lag_days = (cut_dt - datetime.strptime(max_us, "%Y-%m-%d")).days if max_us else 999
    if cutoff > "2026-11-27" and lag_days > 4:
        cached = json.loads(YF_DELTA_JSON.read_text(encoding="utf-8")) if YF_DELTA_JSON.exists() else {}
        extra_rows = []
        for tk in all_tks:
            pts = cached.get(tk)
            if not pts or max(d for d, _ in pts) < (cut_dt - timedelta(days=3)).strftime("%Y-%m-%d"):
                fetched = _fetch_yf_cli_history(tk)
                if fetched:
                    cached[tk] = fetched
                    pts = fetched
            for ds, cl in (pts or []):
                if min_d <= ds <= cutoff:
                    extra_rows.append({"ds": ds, "ticker": tk, "adj_close": cl})
        if cached:
            YF_DELTA_JSON.write_text(json.dumps(cached), encoding="utf-8")
        if extra_rows:
            df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
            max_us = str(df["ds"].max())
            lag_days = (cut_dt - datetime.strptime(max_us, "%Y-%m-%d")).days

    df = df.sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="last").reset_index(drop=True)
    ext_dates = np.sort(df["ds"].unique()).astype("<U10")
    k_ext, m_t = len(ext_dates), len(all_tks)
    d2i = {str(d): i for i, d in enumerate(ext_dates)}
    t2j = {t: j for j, t in enumerate(all_tks)}
    px = np.full((k_ext, m_t), np.nan, dtype=np.float64)
    if k_ext > 0:
        px[df["ds"].map(d2i).to_numpy(np.int32), df["ticker"].map(t2j).to_numpy(np.int32)] = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    px_ff = pd.DataFrame(px).ffill(limit=5).to_numpy(np.float64)
    lg20 = np.vstack([np.full((20, m_t), np.nan), px_ff[:-20]]) if k_ext > 20 else np.full_like(px_ff, np.nan)
    r20_ext = np.where((lg20 > 0) & np.isfinite(px), px_ff / lg20 - 1.0, np.nan)

    t_ev = len(dates_ev)
    ext_idx_lt = np.searchsorted(ext_dates, dates_ev, side="left") - 1
    if morning_refresh and k_ext > 0 and t_ev > 0 and max_us >= cutoff:
        ext_idx_lt[-1] = int(np.searchsorted(ext_dates, dates_ev[-1:], side="right")[0]) - 1
    ev_ts = pd.to_datetime(dates_ev).to_numpy("datetime64[D]").astype(np.int64)
    ext_ts = pd.to_datetime(ext_dates).to_numpy("datetime64[D]").astype(np.int64) if k_ext > 0 else np.array([], dtype=np.int64)
    valid_lt = np.zeros(t_ev, dtype=bool)
    if k_ext > 0:
        age_days = ev_ts - ext_ts[np.clip(ext_idx_lt, 0, k_ext - 1)]
        valid_lt = (ext_idx_lt >= 0) & (age_days <= 7)

    out: dict[str, np.ndarray] = {}
    safe_i = np.clip(ext_idx_lt, 0, max(k_ext - 1, 0))
    for bn, tlist in US_BASKETS.items():
        cols_j = np.array([t2j[t] for t in tlist if t in t2j], dtype=np.int32)
        if k_ext > 0 and len(cols_j) > 0:
            sub = r20_ext[:, cols_j]
            cnt_r = np.sum(np.isfinite(sub), axis=1)
            b_s = np.where(cnt_r > 0, np.nansum(sub, axis=1) / np.maximum(cnt_r, 1), np.nan)
            out[bn] = np.where(valid_lt, b_s[safe_i], np.nan).astype(np.float32)
        else:
            out[bn] = np.full(t_ev, np.nan, dtype=np.float32)
    feed_status["us_baskets"] = {
        "status": ("WARN_STALE" if (not max_us or lag_days > 7) else "OK"),
        "max_date": max_us, "lag_days": int(lag_days), "critical": bool((not max_us) or (lag_days > 7)),
    }
    return out


def load_us_chains_s4(dates_ev: np.ndarray, cutoff: str, feed_status: dict, morning_refresh: bool = False) -> dict[str, np.ndarray]:
    """Compute S4 US-chain 20d/60d/excess-vs-SPY returns aligned strictly to us_date < a_date (or <= on morning_refresh)."""
    chain_tks = sorted({t for lst in US_CHAINS_S4.values() for t in lst})
    min_d = (datetime.strptime(str(dates_ev[0]), "%Y-%m-%d") - timedelta(days=140)).strftime("%Y-%m-%d")
    frames = []
    if US_ALL_PARQ.exists():
        pf = pq.ParquetFile(US_ALL_PARQ)
        tk_pa = pa.array(chain_tks)
        ts_lo = pa.scalar(pd.Timestamp(min_d), type=pa.timestamp("ns"))
        ts_hi = pa.scalar(pd.Timestamp(cutoff), type=pa.timestamp("ns"))
        chunks = []
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
            sub_b = batch.filter(pc.and_(pc.is_in(batch["ticker"], value_set=tk_pa), pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi))))
            if sub_b.num_rows > 0:
                bdf = sub_b.to_pandas()
                bdf["us_dt"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
                chunks.append(bdf[["us_dt", "ticker", "adj_close"]])
        if chunks:
            frames.append(pd.concat(chunks, ignore_index=True))
        del chunks, pf
        pa.default_memory_pool().release_unused()

    if US_SPY_PARQ.exists():
        b = pd.read_parquet(US_SPY_PARQ).reset_index()
        dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
        sdt = pd.to_datetime(b[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
        b = b[(b["us_dt"] >= min_d) & (b["us_dt"] <= cutoff)].copy()
        pxc = "adj_close" if "adj_close" in b.columns else "close"
        b["ticker"] = "SPY"
        frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["us_dt", "ticker", "adj_close"])
    del frames
    all_need = chain_tks + ["SPY"]
    max_us = str(df["us_dt"].max()) if not df.empty else ""
    cut_dt = datetime.strptime(cutoff, "%Y-%m-%d")
    lag_days = (cut_dt - datetime.strptime(max_us, "%Y-%m-%d")).days if max_us else 999
    if cutoff > "2026-11-27" and lag_days > 4:
        cached = json.loads(US_CHAINS_DELTA_JSON.read_text(encoding="utf-8")) if US_CHAINS_DELTA_JSON.exists() else {}
        extra_rows = []
        for tk in all_need:
            pts = cached.get(tk)
            if not pts or max(d for d, _ in pts) < (cut_dt - timedelta(days=3)).strftime("%Y-%m-%d"):
                fetched = _fetch_yf_cli_history(tk, period="6mo")
                if fetched:
                    cached[tk] = fetched
                    pts = fetched
            for ds, cl in (pts or []):
                if min_d <= ds <= cutoff:
                    extra_rows.append({"us_dt": ds, "ticker": tk, "adj_close": cl})
        if cached:
            US_CHAINS_DELTA_JSON.write_text(json.dumps(cached), encoding="utf-8")
        if extra_rows:
            df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
            max_us = str(df["us_dt"].max())
            lag_days = (cut_dt - datetime.strptime(max_us, "%Y-%m-%d")).days

    t_ev = len(dates_ev)
    aligned: dict[str, dict[str, np.ndarray]] = {}
    if not df.empty:
        df = df.sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"], keep="last").reset_index(drop=True)
        for tk, sub in df.groupby("ticker", sort=False):
            sub = sub.sort_values("us_dt").reset_index(drop=True)
            ac_s = pd.to_numeric(sub["adj_close"], errors="coerce")
            r20_s = (ac_s / ac_s.shift(20) - 1.0).to_numpy(np.float32)
            r60_s = (ac_s / ac_s.shift(60) - 1.0).to_numpy(np.float32)
            u_dates = sub["us_dt"].to_numpy("<U10")
            idx_lt = np.searchsorted(u_dates, dates_ev, side="left") - 1
            if morning_refresh and len(u_dates) > 0 and t_ev > 0 and str(u_dates[-1]) >= cutoff:
                idx_lt[-1] = int(np.searchsorted(u_dates, dates_ev[-1:], side="right")[0]) - 1
            ok_idx = idx_lt >= 0
            safe_i = np.clip(idx_lt, 0, max(len(u_dates) - 1, 0))
            aligned[str(tk)] = {
                "r20": np.where(ok_idx, r20_s[safe_i], np.nan).astype(np.float32),
                "r60": np.where(ok_idx, r60_s[safe_i], np.nan).astype(np.float32),
            }

    spy_r20 = aligned["SPY"]["r20"] if "SPY" in aligned else np.full(t_ev, np.nan, dtype=np.float32)
    chain_r20 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    chain_r60 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    chain_ex20 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    for cid, mbs in US_CHAINS_S4.items():
        m20 = [aligned[t]["r20"] for t in mbs if t in aligned]
        m60 = [aligned[t]["r60"] for t in mbs if t in aligned]
        with np.errstate(all="ignore"):
            if m20:
                chain_r20[:, cid] = np.nanmean(np.vstack(m20), axis=0).astype(np.float32)
            if m60:
                chain_r60[:, cid] = np.nanmean(np.vstack(m60), axis=0).astype(np.float32)
        chain_ex20[:, cid] = (chain_r20[:, cid] - spy_r20).astype(np.float32)

    feed_status["us_chains_s4"] = {
        "status": ("WARN_STALE" if (not max_us or lag_days > 7) else "OK"),
        "max_date": max_us, "lag_days": int(lag_days), "critical": bool((not max_us) or (lag_days > 7)),
    }
    return {"us_s4_r20": chain_r20, "us_s4_r60": chain_r60, "us_s4_ex20": chain_ex20}


def _build_live_policy_llm(cal_dates: list[str], cutoff: str, feed_status: dict) -> pd.DataFrame:
    """Compute causal Policy-LLM signals from master_events_v2_latest + live_events_store <= cutoff."""
    if not V2_EV_LAT.exists():
        feed_status["policy_events"] = {"status": "ERROR_MISSING", "critical": True}
        return pd.DataFrame({"date": cal_dates})
    ev = pd.read_parquet(V2_EV_LAT)
    drop_fwd = [c for c in ev.columns if c.startswith(("ret_", "fwd"))]
    ev = ev.drop(columns=drop_fwd, errors="ignore").copy()
    if LIVE_EVENTS_JSON.exists():
        raw_st = json.loads(LIVE_EVENTS_JSON.read_text(encoding="utf-8"))
        evs = raw_st.get("events", []) if isinstance(raw_st, dict) else raw_st
        seen_ids = set(ev["master_id"].astype(str))
        extra = [x for x in evs if str(x.get("master_id", "")) not in seen_ids]
        if extra:
            df_ex = pd.DataFrame(extra)
            for col in ev.columns:
                if col not in df_ex.columns:
                    df_ex[col] = np.nan if ev[col].dtype.kind in "fc" else (0 if ev[col].dtype.kind in "iu" else "")
            ev = pd.concat([ev, df_ex[ev.columns]], ignore_index=True)

    ev["event_date"] = ev["event_date"].astype(str).str[:10]
    ev = ev[ev["event_date"] <= cutoff].sort_values(["event_date", "master_id"]).reset_index(drop=True)
    n = len(cal_dates)
    cal_arr = np.array(cal_dates, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_dates)}
    tall_idx = np.array([d2i[d] if d in d2i else int(np.searchsorted(cal_arr, d, side="right")) for d in ev["event_date"]], dtype=np.int32)
    ev = ev[(tall_idx >= 0) & (tall_idx < n)].copy()
    ev["tall_idx"] = tall_idx[(tall_idx >= 0) & (tall_idx < n)]

    mrs = ev["market_rescue_signal"].fillna(0).to_numpy(float)
    liq = ev["liquidity_long_term_capital"].fillna(0).to_numpy(float)
    auth = ev["authority_level"].fillna("").astype(str)
    stg = ev["action_verb_stage"].fillna("").astype(str)
    hl = ev["hard_levers_joined"].fillna("").astype(str)
    ns = ev["named_sectors_joined"].fillna("").astype(str)
    spec_cr = ev["speculation_fraud_crackdown"].fillna(0).to_numpy(float)

    ev["llm_is_rescue"] = ((mrs >= 1) | (liq >= 1)).astype(float)
    ev["llm_is_hard_action_rescue"] = ((stg == "HARD_ACTION_NOW") & (mrs >= 1) & (auth != "EXCHANGE_SURVEILLANCE")).astype(float)
    ev["llm_sc_tech_innovation_support"] = np.maximum(0.0, ev["tech_innovation_support"].fillna(0).to_numpy(float))
    ev["llm_sc_brokerage_investment_bank"] = np.maximum(0.0, ev["brokerage_investment_bank"].fillna(0).to_numpy(float))
    ev["llm_hl_TECH_BOARD_REFORM"] = hl.str.contains("TECH_BOARD_REFORM", regex=False).astype(float)
    sec_pats = {
        "llm_ns_broker_fintech": "券商|非银|多元金融|金融科技|互联网金融|两融|证券",
        "llm_ns_semi_ai_tech": "半导体|集成电路|人工智能|算力|硬科技|科创|新质生产力|专精特新|科技创新",
        "llm_ns_new_energy_bio": "新能源|光伏|锂电|储能|生物医药|医药|高端制造|商业航天|低空|创业板",
        "llm_ns_soe_div_bank": "高\u80a1\u606f|红利|破净|央企|央国企|国有大行|银行|保险|沪深300|宽基",
        "llm_ns_cons_re": "房地产|大消费|消费|家电|汽车",
        "llm_ns_micro_neg": "微盘|ST|量化|连板题材|高标妖股",
    }
    for col, pat in sec_pats.items():
        ev[col] = (ns.str.contains(pat, regex=True) & (((mrs < 0) | (spec_cr >= 1)) if col == "llm_ns_micro_neg" else (mrs >= 0))).astype(float)

    num_cols = [c for c in ev.columns if c.startswith("llm_")]
    mat = np.zeros((n, len(num_cols)), dtype=np.float64)
    for r in ev.itertuples(index=False):
        ii = int(r.tall_idx)
        for j, c in enumerate(num_cols):
            mat[ii, j] += float(getattr(r, c))

    df = pd.DataFrame(mat, columns=[f"{c}_1d" for c in num_cols])
    df.insert(0, "date", cal_dates)
    for c in num_cols:
        s1 = df[f"{c}_1d"]
        df[f"{c}_5d"] = s1.rolling(5, min_periods=1).sum()
        df[f"{c}_10d"] = s1.rolling(10, min_periods=1).sum()
    df["pos_cluster_causal_10d"] = df["llm_is_rescue_10d"]
    max_ev = str(ev["event_date"].max()) if not ev.empty else ""
    feed_status["policy_events"] = {"status": "OK_LIVE", "max_event_date": max_ev, "n_events": int(len(ev)), "critical": False}
    return df


def load_macro_and_policy_schedule(dates_win: np.ndarray, cutoff: str, up_win: np.ndarray, amt_win: np.ndarray, feed_status: dict) -> dict:
    """Load full 2016..cutoff macro & Policy-V3 schedule seamlessly without lookahead."""
    pol_b = pd.read_parquet(PB_PARQ, columns=["date", "csi300_open", "csi300_close", "csi300_cc_ret", "csi300_ret5d", "chinext_cc_ret", "star50_cc_ret"])
    pol_b["date"] = pol_b["date"].astype(str).str[:10]
    pol_b = pol_b[pol_b["date"] <= min(cutoff, "2026-11-27")].copy()

    w1b_cols = [
        "date", "dmp_csi300_open", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close",
        "up_ratio", "w1b_amt_ratio20", "bench_dd_60d", "w1b_bench_dd60_min5d",
        "v3_score_eod", "w1b_v3_max5_eod_or_live", "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d",
        "llm_ns_semi_ai_tech_10d", "llm_sc_tech_innovation_support_10d", "llm_hl_TECH_BOARD_REFORM_10d",
        "llm_ns_broker_fintech_10d", "llm_sc_brokerage_investment_bank_10d",
        "llm_ns_new_energy_bio_10d", "llm_ns_soe_div_bank_10d", "llm_ns_cons_re_10d", "llm_ns_micro_neg_10d",
    ]
    w1b = pd.read_parquet(W1B_PARQ, columns=w1b_cols)
    w1b["date"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["date"] <= min(cutoff, "2026-11-27")].copy()
    base_df = pol_b.merge(w1b, on="date", how="inner").sort_values("date").reset_index(drop=True)
    # Keep total_amount_yi from V2_MP_LAT for continuous 20d amt_ratio rolling across 11/27 boundary
    mp = pd.read_parquet(V2_MP_LAT) if V2_MP_LAT.exists() else pd.DataFrame()
    if not mp.empty:
        mp["date"] = mp["date"].astype(str).str[:10]
        mp = mp[mp["date"] <= cutoff].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        base_df = base_df.merge(mp[["date", "total_amount_yi"]], on="date", how="left")
    else:
        base_df["total_amount_yi"] = np.nan

    if cutoff > "2026-11-27":
        extra_dates = sorted({str(d) for d in dates_win if str(d) > "2026-11-27"} | ({str(d) for d in mp["date"] if "2026-11-27" < str(d) <= cutoff} if not mp.empty else set()))
        idx_map = {
            "csi300": _fetch_tencent_index_klines("sh000300"),
            "chinext": _fetch_tencent_index_klines("sz399006"),
            "csi1000": _fetch_tencent_index_klines("sh000852"),
            "star50": _fetch_tencent_index_klines("sh000688"),
        }
        mp_map = mp.set_index("date").to_dict(orient="index") if not mp.empty else {}
        win_u = {str(d): (float(up_win[i]), float(amt_win[i])) for i, d in enumerate(dates_win)}
        ext_rows = []
        for ds in extra_dates:
            r_mp = mp_map.get(ds, {})
            row = {"date": ds}
            for px_k, tc_df in idx_map.items():
                sub = tc_df[tc_df["date"] == ds]
                if not sub.empty:
                    row[f"{px_k}_open"] = float(sub.iloc[0]["open"])
                    row[f"{px_k}_close"] = float(sub.iloc[0]["close"])
                else:
                    row[f"{px_k}_open"] = float(r_mp.get(f"{px_k}_open", np.nan))
                    row[f"{px_k}_close"] = float(r_mp.get(f"{px_k}_close", np.nan))
            row["dmp_csi300_open"] = row["csi300_open"]
            row["dmp_csi300_close"] = row["csi300_close"]
            row["dmp_chinext_close"] = row["chinext_close"]
            row["dmp_csi1000_close"] = row["csi1000_close"]
            row["up_ratio"] = float(r_mp["up_ratio"]) if pd.notna(r_mp.get("up_ratio")) else win_u.get(ds, (np.nan, np.nan))[0]
            row["total_amount_yi"] = float(r_mp["total_amount_yi"]) if pd.notna(r_mp.get("total_amount_yi")) else win_u.get(ds, (np.nan, np.nan))[1]
            row["v3_score_eod"] = float(r_mp.get("v3_score_eod", 0.0)) if pd.notna(r_mp.get("v3_score_eod")) else 0.0
            row["v3_score_live"] = float(r_mp.get("v3_score_live", 0.0)) if pd.notna(r_mp.get("v3_score_live")) else 0.0
            ext_rows.append(row)
        ext_df = pd.DataFrame(ext_rows)
        df = pd.concat([base_df, ext_df], ignore_index=True).sort_values("date").reset_index(drop=True)
        m_post = df["date"] > "2026-11-27"
        for k_idx in ("csi300", "chinext", "star50"):
            if f"{k_idx}_close" in df.columns:
                ret1 = df[f"{k_idx}_close"] / df[f"{k_idx}_close"].shift(1) - 1.0
                df.loc[m_post, f"{k_idx}_cc_ret"] = ret1.loc[m_post]
        c3_r5 = df["csi300_close"] / df["csi300_close"].shift(5) - 1.0
        df.loc[m_post, "csi300_ret5d"] = c3_r5.loc[m_post]
        bdd = df["csi300_close"] / df["csi300_close"].rolling(60, min_periods=10).max() - 1.0
        df.loc[m_post, "bench_dd_60d"] = bdd.loc[m_post]
        bdd_m5 = df["bench_dd_60d"].rolling(5, min_periods=1).min()
        df.loc[m_post, "w1b_bench_dd60_min5d"] = bdd_m5.loc[m_post]
        amt_s = pd.to_numeric(df["total_amount_yi"], errors="coerce")
        ar20_s = amt_s / amt_s.rolling(20, min_periods=10).mean().shift(1)
        df.loc[m_post, "w1b_amt_ratio20"] = ar20_s.loc[m_post]
        v3_m5 = np.maximum(
            pd.to_numeric(df["v3_score_eod"], errors="coerce").fillna(0.0).rolling(5, min_periods=1).max(),
            pd.to_numeric(df.get("v3_score_live", 0.0), errors="coerce").fillna(0.0).rolling(5, min_periods=1).max(),
        )
        df.loc[m_post, "w1b_v3_max5_eod_or_live"] = v3_m5.loc[m_post]
        llm_df = _build_live_policy_llm(df["date"].tolist(), cutoff, feed_status)
        for col in [c for c in llm_df.columns if c != "date" and c in df.columns]:
            df.loc[m_post, col] = llm_df.loc[m_post, col]
        mp_max = str(mp["date"].max()) if not mp.empty else ""
        feed_status["broad_indices"] = {"status": "OK_LIVE_TENCENT_MP", "max_date": str(df["date"].max()), "v2_mp_max": mp_max, "critical": False}
        feed_status["policy_v3_score"] = {"status": ("OK" if mp_max >= cutoff else "WARN_STALE_MP"), "max_date": mp_max, "critical": False}
    else:
        df = base_df
        feed_status["broad_indices"] = {"status": "OK_HISTORICAL", "max_date": str(df["date"].max()), "critical": False}
        feed_status["policy_v3_score"] = {"status": "OK_HISTORICAL", "max_date": str(df["date"].max()), "critical": False}
        feed_status["policy_events"] = {"status": "OK_HISTORICAL", "max_date": str(df["date"].max()), "critical": False}

    # Index 60d/10d MAs for S2 (g1c + rebound_ok) and S3 (g1b)
    df["csi300_ma60"] = df["dmp_csi300_close"].rolling(60, min_periods=40).mean()
    df["csi300_ma10"] = df["dmp_csi300_close"].rolling(10, min_periods=7).mean()
    df["chinext_ma60"] = df["dmp_chinext_close"].rolling(60, min_periods=40).mean()
    df["csi1000_ma60"] = df["dmp_csi1000_close"].rolling(60, min_periods=40).mean()
    df["csi1000_ma10"] = df["dmp_csi1000_close"].rolling(10, min_periods=7).mean()
    c3c = df["dmp_csi300_close"].to_numpy(np.float64)
    c1kc = df["dmp_csi1000_close"].to_numpy(np.float64)
    c3_r5_v = np.zeros(len(df)); c3_r5_v[5:] = c3c[5:] / c3c[:-5] - 1.0
    c1k_r5_v = np.zeros(len(df)); c1k_r5_v[5:] = c1kc[5:] / c1kc[:-5] - 1.0
    df["g1b"] = _hyst_state(((df["dmp_chinext_close"] > df["chinext_ma60"]) | (df["dmp_csi300_close"] > df["csi300_ma60"])).to_numpy(), 3, 3)
    df["g1c"] = _hyst_state(((df["dmp_chinext_close"] > df["chinext_ma60"]) | (df["dmp_csi300_close"] > df["csi300_ma60"]) | (df["dmp_csi1000_close"] > df["csi1000_ma60"])).to_numpy(), 3, 3)
    df["rebound_ok"] = (c3c > df["csi300_ma10"].to_numpy()) | (c1kc > df["csi1000_ma10"].to_numpy()) | (c3_r5_v > 0.0) | (c1k_r5_v > 0.0)

    # Waterpool merge (exact WEEKLY_PARQ <= cutoff, carrying forward latest monthly snapshot cleanly)
    wk = pd.read_parquet(WEEKLY_PARQ, columns=["date_str", "entry_date", "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m"])
    wk["ed_str"] = wk["entry_date"].fillna(wk["date_str"]).astype(str).str[:10]
    wk = wk[wk["ed_str"] <= cutoff].copy()
    wk["dt"] = pd.to_datetime(wk["ed_str"])
    wk = wk.sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["date"])
    df = pd.merge_asof(df, wk[["dt", "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m"]], on="dt", direction="backward")
    wk_max = str(wk["ed_str"].max()) if not wk.empty else ""
    if cutoff <= "2026-11-27":
        feed_status["waterpool"] = {"status": "OK", "max_date": wk_max, "critical": False}
    else:
        wp_st = f"CARRIED_MONTHLY_{wk_max}"
        wp_mx = wk_max
        wp_meta: dict = {}
        if TOOL1_WP_JSON.exists():
            try:
                wp_js = json.loads(TOOL1_WP_JSON.read_text(encoding="utf-8"))
                wp_live_dt = str(wp_js.get("latest_market_date") or "")
                wp_snap = wp_js.get("pit_completed_month") or {}
                if wp_live_dt:
                    wp_mx = max(wk_max, wp_live_dt)
                    wp_st = "OK_LIVE_TOOL1" if wp_live_dt >= cutoff else "WARN_TOOL1_LAG"
                    wp_meta = {
                        "tool1_score": wp_snap.get("total_score"),
                        "tool1_regime": wp_snap.get("regime_label"),
                        "month": wp_snap.get("waterpool_month_used"),
                    }
            except Exception:
                pass
        feed_status["waterpool"] = {"status": wp_st, "max_date": wp_mx, **wp_meta, "critical": False}

    t_all = len(df)
    v3_eod = df["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
    s1_eod = np.zeros(t_all, dtype=bool)
    last_s1 = -999
    for i in range(t_all):
        if v3_eod[i] >= 60.0 and i - last_s1 >= 20:
            s1_eod[i] = True
            last_s1 = i

    dd5 = df["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
    ar20 = df["w1b_amt_ratio20"].fillna(0.0).to_numpy(np.float64)
    cl10 = df["pos_cluster_causal_10d"].fillna(0.0).to_numpy(np.float64)
    hr5 = df["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy(np.float64)
    v3m5 = df["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
    f616 = (dd5 <= -0.08) & (ar20 >= 1.20) & (cl10 >= 2.0) & ((hr5 >= 1.0) | (v3m5 >= 65.0))
    ladder = s1_eod | f616

    c3_r1 = df["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    chx_r1 = df["chinext_cc_ret"].fillna(0.0).to_numpy(np.float64)
    up_r = df["up_ratio"].fillna(0.0).to_numpy(np.float64)
    bdd60 = df["bench_dd_60d"].fillna(0.0).to_numpy(np.float64)
    c3_prev5 = df["csi300_ret5d"].shift(1).fillna(0.0).to_numpy(np.float64)
    surge = (c3_r1 >= 0.035) & (chx_r1 >= 0.070) & (up_r >= 0.92) & (ar20 >= 1.20) & (c3_prev5 <= 0.030) & (bdd60 <= -0.050)
    wp_inj = df["wp_inject_total_incl_div_mcap_12m"].fillna(0.0).to_numpy(np.float64)
    wp_net = df["wp_net_waterpool_incl_div_mcap_12m"].fillna(-9.0).to_numpy(np.float64)
    w1_scale = np.where((wp_net >= 0.0) & (wp_inj >= 2.0), 1.0, np.where((wp_net >= -0.25) & (wp_inj >= 2.0), 0.5, 0.0))
    w1_exempt = np.where(surge, 1.0, w1_scale)
    sched_valve = np.zeros(t_all, dtype=np.int8)
    for i in range(t_all):
        if ladder[i] and w1_exempt[i] > 0:
            for off in (0, 5, 10):
                if i + off < t_all and w1_exempt[i + off] > 0:
                    sched_valve[i + off] = 1

    pol_tbl = np.column_stack([
        (df["llm_ns_semi_ai_tech_10d"].fillna(0.0) + 0.5 * df["llm_sc_tech_innovation_support_10d"].fillna(0.0) + df["llm_hl_TECH_BOARD_REFORM_10d"].fillna(0.0)).to_numpy(np.float32),
        (df["llm_ns_broker_fintech_10d"].fillna(0.0) + 0.5 * df["llm_sc_brokerage_investment_bank_10d"].fillna(0.0)).to_numpy(np.float32),
        df["llm_ns_new_energy_bio_10d"].fillna(0.0).to_numpy(np.float32),
        df["llm_ns_soe_div_bank_10d"].fillna(0.0).to_numpy(np.float32),
        df["llm_ns_cons_re_10d"].fillna(0.0).to_numpy(np.float32),
        df["llm_ns_micro_neg_10d"].fillna(0.0).to_numpy(np.float32),
    ]).astype(np.float32)

    df_idx = {str(d): i for i, d in enumerate(df["date"])}
    sel = [df_idx.get(str(d), -1) for d in dates_win]
    assert all(i >= 0 for i in sel), "Missing calendar dates in macro schedule!"
    sel_a = np.asarray(sel, dtype=np.int32)
    c3_s = pd.Series(df["dmp_csi300_close"].ffill().to_numpy(np.float64))
    c3_r5_s1 = (c3_s / c3_s.shift(5) - 1.0).to_numpy(np.float64)
    c3_r20_s1 = (c3_s / c3_s.shift(20) - 1.0).to_numpy(np.float64)
    c3_dd120_s1 = (c3_s / c3_s.rolling(120, min_periods=20).max() - 1.0).to_numpy(np.float64)
    c3_m60 = df["csi300_ma60"].to_numpy(np.float64)
    chx_c = df["dmp_chinext_close"].to_numpy(np.float64)
    chx_m60 = df["chinext_ma60"].to_numpy(np.float64)
    c1k_m60 = df["csi1000_ma60"].to_numpy(np.float64)
    return {
        "csi300_cc_ret": c3_r1[sel_a], "chinext_cc_ret": chx_r1[sel_a],
        "star50_cc_ret": df["star50_cc_ret"].to_numpy(np.float32)[sel_a],
        "up_ratio": up_r[sel_a], "amt_ratio20": ar20[sel_a], "wp_inj": wp_inj[sel_a],
        "ladder": ladder[sel_a], "surge": surge[sel_a], "w1_exempt": w1_exempt[sel_a],
        "sched_valve": sched_valve[sel_a], "g1b": df["g1b"].to_numpy(bool)[sel_a],
        "g1c": df["g1c"].to_numpy(bool)[sel_a], "rebound_ok": df["rebound_ok"].to_numpy(bool)[sel_a],
        "c3c": c3c[sel_a], "c3_r5": c3_r5_s1[sel_a], "c3_r20": c3_r20_s1[sel_a], "c3_dd120": c3_dd120_s1[sel_a],
        "pol_tbl": pol_tbl[sel_a],
        "csi300_ma60": c3_m60[sel_a], "chinext_c": chx_c[sel_a], "chinext_ma60": chx_m60[sel_a],
        "csi1000_c": c1kc[sel_a], "csi1000_ma60": c1k_m60[sel_a],
    }


def _rolling_sum_valid(mat: np.ndarray, valid: np.ndarray, win: int, min_p: int) -> np.ndarray:
    n_d, k = mat.shape
    v_int = valid.astype(np.int32)
    clean = np.where(valid[:, None], mat.astype(np.float64), 0.0)
    cs_v = np.cumsum(v_int)
    cs_x = np.cumsum(clean, axis=0)
    out = np.full((n_d, k), np.nan, dtype=np.float64)
    for di in range(n_d):
        if not valid[di]:
            continue
        lo = di - win
        if int(cs_v[di] - (cs_v[lo] if lo >= 0 else 0)) < min_p:
            continue
        out[di] = cs_x[di] - (cs_x[lo] if lo >= 0 else 0.0)
    return out


def _rolling_share_valid(cnt_2d: np.ndarray, valid_1d: np.ndarray, win: int, min_p: int) -> np.ndarray:
    rs = _rolling_sum_valid(cnt_2d, valid_1d, win, min_p)
    tot = np.nansum(rs, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(rs), rs / np.maximum(tot, 1.0), np.nan).astype(np.float64)


def _rolling_prior_z(val_2d: np.ndarray, valid_1d: np.ndarray, win: int, min_p: int, std_floor: float) -> np.ndarray:
    n_d, k = val_2d.shape
    ok = valid_1d[:, None] & np.isfinite(val_2d)
    x = np.where(ok, val_2d.astype(np.float64), 0.0)
    cs_c = np.cumsum(ok.astype(np.int32), axis=0)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)
    z_out = np.full((n_d, k), np.nan, dtype=np.float32)
    for di in range(1, n_d):
        if not valid_1d[di]:
            continue
        hi, lo = di - 1, di - win - 1
        cnt = cs_c[hi] - (cs_c[lo] if lo >= 0 else 0)
        enough = (cnt >= min_p) & ok[di]
        if not np.any(enough):
            continue
        cnt_f = np.maximum(cnt, 1).astype(np.float64)
        mu = (cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)) / cnt_f
        var = np.maximum((cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)) / cnt_f - mu * mu, 0.0)
        sd = np.maximum(np.sqrt(var), std_floor)
        z_out[di, enough] = ((x[di, enough] - mu[enough]) / sd[enough]).astype(np.float32)
    return z_out


def load_sw2_3layer_heat(
    dates_win: np.ndarray, cutoff: str, sw2_names: list[str],
    codes: np.ndarray, sw2_ev: np.ndarray, em_delta_df: pd.DataFrame, feed_status: dict,
) -> dict[str, np.ndarray]:
    """Load IR_HEAT_PARQ <= 2026-11-27 and incrementally compute Stage2B SW2 flash/IR heat up to cutoff."""
    t_len, k2 = len(dates_win), len(sw2_names)
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    unk_s2 = s2i.get("未知", -1)
    valid_s2_cols = np.arange(k2) != unk_s2
    d2i = {str(d): i for i, d in enumerate(dates_win)}
    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    k_inst3_t1 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k_br_z60_t1 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k_ret_pct_t1 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k_ret_pct = np.full((t_len, k2), np.nan, dtype=np.float32)
    k_gold_1d_t1 = np.zeros((t_len, k2), dtype=np.float32)
    k_ml_z120 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k_strk = np.zeros((t_len, k2), dtype=np.float32)
    k_strk_t1 = np.zeros((t_len, k2), dtype=np.float32)

    # Exact Wave 2B Stage2B SW2 heat matrices
    sw2_fl_avail_t = np.zeros(t_len, dtype=bool)
    sw2_fl_z60_t = np.full((t_len, k2), np.nan, dtype=np.float32)
    sw2_fl_rk5_t = np.full((t_len, k2), np.nan, dtype=np.float32)
    sw2_fl_rk5_t1 = np.full((t_len, k2), np.nan, dtype=np.float32)
    sw2_ir_z60_t = np.full((t_len, k2), np.nan, dtype=np.float32)

    if not IR_HEAT_PARQ.exists():
        feed_status["sw2_3layer_heat"] = {"status": "ERR_MISSING_IR_HEAT_PARQ", "critical": True}
        return {
            "k_inst3_t1": k_inst3_t1, "k_br_z60_t1": k_br_z60_t1,
            "k_ret_pct": k_ret_pct, "k_ret_pct_t1": k_ret_pct_t1,
            "k_gold_20d_t1": np.zeros((t_len, k2), dtype=np.float32), "k_ml_z120": k_ml_z120,
            "k_strk": k_strk, "k_strk_t1": k_strk_t1,
            "sw2_fl_avail_t": sw2_fl_avail_t, "sw2_fl_z60_t": sw2_fl_z60_t,
            "sw2_fl_rk5_t": sw2_fl_rk5_t, "sw2_fl_rk5_t1": sw2_fl_rk5_t1,
            "sw2_ir_z60_t": sw2_ir_z60_t,
        }

    ih = pd.read_parquet(
        IR_HEAT_PARQ,
        columns=[
            "trade_date", "theme_layer", "theme_name", "flash_avail_flag", "flash_cnt",
            "share_pct_rank_5d", "heat_z_60d", "ir_surge_z_60d",
            "inst_lead_minus_retail_lag_3layer_t1", "broker_report_share_z_60d_t1",
            "retail_lag_pct_rank", "early_inst_golden_flag_t1",
            "mainline_20d_z120", "top3_streak_days", "top3_streak_days_t1",
        ],
    )
    pa.default_memory_pool().release_unused()
    ih["d"] = ih["trade_date"].astype(str).str.slice(0, 10)
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= str(dates_win[0])) & (ih["d"] <= min(cutoff, "2026-11-27"))].sort_values(["theme_name", "d"]).copy()
    ih["flash_rk5_t1"] = ih.groupby("theme_name", sort=False)["share_pct_rank_5d"].shift(1)
    ret_raw_prev = np.full((t_len, k2), np.nan, dtype=np.float32)
    hist_fl_cnt = np.zeros((t_len, k2), dtype=np.float64) if cutoff > "2026-11-11" else None
    hist_fl_av = np.zeros(t_len, dtype=bool) if cutoff > "2026-11-11" else None
    for r in ih.itertuples(index=False):
        ti, ki = d2i.get(str(r.d), -1), s2i.get(str(r.theme_name), -1)
        if ti < 0 or ki < 0:
            continue
        if str(r.d) <= "2026-11-11":
            if pd.notna(r.flash_avail_flag) and int(r.flash_avail_flag) > 0:
                sw2_fl_avail_t[ti] = True
                if hist_fl_av is not None:
                    hist_fl_av[ti] = True
            if pd.notna(r.heat_z_60d):
                sw2_fl_z60_t[ti, ki] = float(r.heat_z_60d)
            if pd.notna(r.share_pct_rank_5d):
                sw2_fl_rk5_t[ti, ki] = float(r.share_pct_rank_5d)
            if pd.notna(r.flash_rk5_t1):
                sw2_fl_rk5_t1[ti, ki] = float(r.flash_rk5_t1)
        if hist_fl_cnt is not None and str(r.d) <= "2026-11-11" and pd.notna(r.flash_cnt):
            hist_fl_cnt[ti, ki] = float(r.flash_cnt)
        if pd.notna(r.ir_surge_z_60d):
            sw2_ir_z60_t[ti, ki] = float(r.ir_surge_z_60d)
        if pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
            k_inst3_t1[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
        if pd.notna(r.broker_report_share_z_60d_t1):
            k_br_z60_t1[ti, ki] = float(r.broker_report_share_z_60d_t1)
        if pd.notna(r.retail_lag_pct_rank):
            ret_raw_prev[ti, ki] = float(r.retail_lag_pct_rank)
            k_ret_pct[ti, ki] = float(r.retail_lag_pct_rank)
        if pd.notna(r.early_inst_golden_flag_t1):
            k_gold_1d_t1[ti, ki] = float(r.early_inst_golden_flag_t1)
        if pd.notna(r.mainline_20d_z120):
            k_ml_z120[ti, ki] = float(r.mainline_20d_z120)
        if pd.notna(r.top3_streak_days):
            k_strk[ti, ki] = float(r.top3_streak_days)
        if pd.notna(r.top3_streak_days_t1):
            k_strk_t1[ti, ki] = float(r.top3_streak_days_t1)
    k_ret_pct_t1[1:] = ret_raw_prev[:-1]
    del ih, ret_raw_prev

    if cutoff > "2026-11-11":
        if str(BUILDER_DIR) not in sys.path:
            sys.path.insert(0, str(BUILDER_DIR))
        import w0_3_theme_dictionary as td  # noqa: E402
        term_re_list = []
        for s2_nm, terms in td.SW2_EXPLICIT_TERMS.items():
            if s2_nm in s2i and terms:
                clean_t = [re.escape(t) for t in terms if not t.startswith("RAW:")]
                if clean_t:
                    term_re_list.append((s2i[s2_nm], re.compile("|".join(clean_t))))

        sub_lo = str(dates_win[max(0, t_len - 180)])
        n_sub = int(np.searchsorted(dates_win, sub_lo, side="left"))
        d_sub = dates_win[n_sub:]
        m_len = len(d_sub)

        def _map_dt(pdts: list[str], cutoff_hh: str = "15:00:00") -> np.ndarray:
            dp = np.array([str(x or "")[:10] for x in pdts], "<U10")
            tp = np.array([str(x or "")[11:19] or "00:00:00" for x in pdts], "<U8")
            pl = np.searchsorted(d_sub, dp, side="left")
            pr = np.searchsorted(d_sub, dp, side="right")
            is_tr = (pl < m_len) & (d_sub[np.minimum(pl, m_len - 1)] == dp)
            return np.where(is_tr & (tp < cutoff_hh), pl, pr).astype(np.int32)

        def _stock_sw2(ti_loc: int, c6: str) -> int:
            jj = c6_to_j.get(c6, -1)
            if jj >= 0:
                gid = int(sw2_ev[n_sub + ti_loc, jj])
                if 0 <= gid < k2:
                    return gid
            return -1

        ir_cnt = np.zeros((m_len, k2), dtype=np.float64)
        ir_max_dt = ""
        if IR_QA_DB.exists():
            ci = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
            rows_ir = ci.execute("SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE substr(pub_datetime_cst,1,10) BETWEEN ? AND ?", (sub_lo, cutoff)).fetchall()
            ci.close()
            if rows_ir:
                ir_max_dt = max(str(r[1]) for r in rows_ir if r[1])
                ei = _map_dt([str(r[1]) for r in rows_ir])
                for ti_l, (sc, _) in zip(ei, rows_ir):
                    if ti_l < m_len:
                        wi = _stock_sw2(int(ti_l), str(sc or "").zfill(6))
                        if wi >= 0:
                            ir_cnt[ti_l, wi] += 1.0
        ir_avail = ir_cnt.sum(axis=1) > 0

        br_cnt = np.zeros((m_len, k2), dtype=np.float64)
        br_frames = []
        br_hi = min(cutoff, "2026-11-27")
        for fp_rep, qt_val in ((BROKER_PARQ, 0), (IND_REP_PARQ, 1)):
            if fp_rep.exists():
                col_n = ["publish_date", "publish_datetime", "org_name", "org_full_name", "code" if qt_val == 0 else "industry_name"]
                pf_r = pq.ParquetFile(fp_rep)
                for rb_b in pf_r.iter_batches(batch_size=150_000, columns=col_n):
                    d_s10 = pc.utf8_slice_codeunits(pc.cast(rb_b["publish_date"], pa.string()), 0, 10)
                    sub_rb = rb_b.filter(pc.and_(pc.greater_equal(d_s10, pa.scalar(sub_lo)), pc.less_equal(d_s10, pa.scalar(br_hi))))
                    if sub_rb.num_rows > 0:
                        df_r = sub_rb.to_pandas()
                        df_r["publish_date"] = df_r["publish_date"].astype(str).str[:10]
                        df_r["qtype"] = qt_val
                        br_frames.append(df_r)
                del pf_r
                pa.default_memory_pool().release_unused()
        if not em_delta_df.empty:
            br_frames.append(em_delta_df[em_delta_df["publish_date"] >= sub_lo].copy())
        if br_frames:
            bdf = pd.concat(br_frames, ignore_index=True)
            is_tb = bdf["org_name"].astype(str).str.contains("头豹", na=False) | bdf.get("org_full_name", pd.Series("", index=bdf.index)).astype(str).str.contains("头豹", na=False)
            bdf = bdf[~is_tb].reset_index(drop=True)
            pdts_b = [f"{d} {str(dt)[11:19]}" if len(str(dt)) >= 19 else f"{d} 18:00:00" for d, dt in zip(bdf["publish_date"], bdf["publish_datetime"].fillna(""))]
            ei_b = _map_dt(pdts_b)
            for idx_b, r_b in enumerate(bdf.itertuples(index=False)):
                ti_l = int(ei_b[idx_b])
                if ti_l >= m_len:
                    continue
                wi = _stock_sw2(ti_l, str(getattr(r_b, "code", "") or "").zfill(6)) if int(r_b.qtype) == 0 else s2i.get(str(getattr(r_b, "industry_name", "") or ""), -1)
                if wi >= 0:
                    br_cnt[ti_l, wi] += 1.0
            del bdf, pdts_b, ei_b
        br_avail = br_cnt.sum(axis=1) > 0
        del br_frames

        ret_srcs: list[tuple[np.ndarray, np.ndarray]] = []
        cm_max_dt = ""
        if COMM_DB.exists():
            cc = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
            cur_c = cc.execute("SELECT source, symbol, pub_datetime_cst, title FROM community_posts WHERE substr(pub_datetime_cst,1,10) BETWEEN ? AND ?", (sub_lo, cutoff))
            by_src: dict[str, np.ndarray] = {}
            while (rows_c := cur_c.fetchmany(30_000)):
                mx_chunk = max((str(r[2]) for r in rows_c if r[2]), default="")
                if mx_chunk > cm_max_dt:
                    cm_max_dt = mx_chunk
                ei_c = _map_dt([str(r[2]) for r in rows_c])
                for ti_l, (src, sym, _, ttl) in zip(ei_c, rows_c):
                    if ti_l >= m_len:
                        continue
                    sn = "guba" if "guba" in str(src or "") else str(src or "")
                    mat_s = by_src.setdefault(sn, np.zeros((m_len, k2), dtype=np.float64))
                    c6_m = re.search(r"(\d{6})", str(sym or ""))
                    wi = _stock_sw2(int(ti_l), c6_m.group(1)) if c6_m else -1
                    if wi >= 0:
                        mat_s[ti_l, wi] += 1.0
                    elif ttl:
                        for w_hit, rx in term_re_list:
                            if rx.search(str(ttl)):
                                mat_s[ti_l, w_hit] += 1.0
            cc.close()
            for mat_s in by_src.values():
                ret_srcs.append((mat_s, mat_s.sum(axis=1) > 0))
            del by_src

        fl_cnt = hist_fl_cnt[n_sub:].copy()
        fl_avail = hist_fl_av[n_sub:].copy()
        fl_tot = np.zeros(m_len, dtype=np.int32)
        fl_df, fl_st = fetch_flash_news_incremental(cutoff)
        bridge_rows: list[tuple[str, str, str]] = []
        if FLASH_DB.exists():
            cf_fl = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
            bridge_rows = cf_fl.execute(
                "SELECT pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst >= '2026-11-11 15:00:00' AND pub_datetime_cst <= ?",
                (FLASH_ANCHOR_DT,),
            ).fetchall()
            cf_fl.close()
        all_fl_rows = bridge_rows + (
            list(zip(fl_df["pub_datetime_cst"].astype(str), fl_df["title"].astype(str), fl_df["content"].astype(str)))
            if not fl_df.empty else []
        )
        fl_max_dt = ""
        if all_fl_rows:
            import ctypes as _ct
            import w0_3_scanners as _w03sc  # noqa: E402
            _sw2_ac, _sw2_s1_m, _hist_sw2 = td.load_pit_sw2_table(cutoff)
            _ac_to_k2 = {i: s2i[nm] for i, nm in enumerate(_sw2_ac) if nm in s2i}
            _ac_lib, _ac_obj, _pat_meta = _w03sc.build_ac_matcher(True, cutoff, set(_hist_sw2.keys()), _sw2_ac)
            _scan_fn = _ac_lib.ac_scan_unique
            _out_buf = (_ct.c_int32 * 512)()
            _gold_wi = s2i.get("贵金属", -1)
            ei_fl = _map_dt([str(r[0]) for r in all_fl_rows])
            for ti_l, (pdt, ttl, cnt) in zip(ei_fl, all_fl_rows):
                if pdt and pdt > fl_max_dt:
                    fl_max_dt = pdt
                if ti_l >= m_len or str(d_sub[ti_l]) <= "2026-11-11":
                    continue
                fl_tot[ti_l] += 1
                txt = f"{ttl or ''}\n{cnt or ''}"
                b = txt.encode("utf-8", errors="ignore")
                n_hits = _scan_fn(_ac_obj, b, len(b), _out_buf, 512)
                sw2s: set[int] = set()
                d_raw = pdt[:10]
                for k_i in range(n_hits):
                    _s_ids, w_ids, sinfo = _pat_meta[_out_buf[k_i]]
                    if w_ids:
                        for wi_ac in w_ids:
                            ki_g = _ac_to_k2.get(wi_ac, -1)
                            if ki_g >= 0:
                                sw2s.add(ki_g)
                    if sinfo and d_raw >= sinfo[1]:
                        s2_nm = td.resolve_stock_sw2_asof(_hist_sw2, sinfo[0], d_raw)
                        if s2_nm and s2_nm in s2i:
                            sw2s.add(s2i[s2_nm])
                if _gold_wi >= 0 and "黄金" in txt and _w03sc.RE_GOLD.search(txt):
                    sw2s.add(_gold_wi)
                if any(ch in txt for ch in ("(", "（", ".S", ".B")):
                    for mc in _w03sc.RE_CODE6_STRICT.finditer(txt):
                        s2_nm = td.resolve_stock_sw2_asof(_hist_sw2, mc.group(1), d_raw)
                        if s2_nm and s2_nm in s2i:
                            sw2s.add(s2i[s2_nm])
                for wi_g in sw2s:
                    fl_cnt[ti_l, wi_g] += 1.0
            _ac_lib.ac_free(_ac_obj)
            del _pat_meta, _hist_sw2
            for di_f in range(m_len):
                if str(d_sub[di_f]) > "2026-11-11":
                    fl_avail[di_f] = fl_tot[di_f] >= 50
        del bridge_rows, all_fl_rows, fl_df, hist_fl_cnt, hist_fl_av

        std_f = 3e-4
        ir_z = 0.5 * _rolling_prior_z(_rolling_share_valid(ir_cnt, ir_avail, 5, 3), ir_avail, 60, 20, std_f) + 0.5 * _rolling_prior_z(_rolling_share_valid(ir_cnt, ir_avail, 20, 10), ir_avail, 60, 20, std_f)
        br_sh5 = _rolling_share_valid(br_cnt, br_avail, 5, 3)
        br_z60 = _rolling_prior_z(br_sh5, br_avail, 60, 20, std_f)
        fl_sh5 = _rolling_share_valid(fl_cnt, fl_avail, 5, 3)
        fl_z60 = _rolling_prior_z(fl_sh5, fl_avail, 60, 20, std_f)
        # Exact Wave 2B _thm_delta_bridge SW2 rank & z60 over valid SW2 industries (excl "未知")
        rk_fl_w2b, hz_fl_w2b = s2b.roll_sh5_hz60(fl_cnt, fl_avail, valid_cols=valid_s2_cols)
        ti_11_sub = int(np.searchsorted(d_sub, "2026-11-11", side="left"))
        if not (ti_11_sub < m_len and str(d_sub[ti_11_sub]) == "2026-11-11"):
            ti_11_sub = -1
        for ti_l in range(m_len):
            ti_g = n_sub + ti_l
            dt_g = str(dates_win[ti_g])
            if dt_g > "2026-11-11" and fl_avail[ti_l]:
                sw2_fl_avail_t[ti_g] = True
                sw2_fl_z60_t[ti_g] = hz_fl_w2b[ti_l].astype(np.float32)
                sw2_fl_rk5_t[ti_g] = rk_fl_w2b[ti_l].astype(np.float32)
                if ti_l - 1 == ti_11_sub and ti_g > 0:
                    sw2_fl_rk5_t1[ti_g] = sw2_fl_rk5_t[ti_g - 1]
                elif ti_l > 0:
                    sw2_fl_rk5_t1[ti_g] = rk_fl_w2b[ti_l - 1].astype(np.float32)
            if dt_g > "2026-11-27":
                sw2_ir_z60_t[ti_g] = ir_z[ti_l].astype(np.float32)

        num_3 = (
            np.where(np.isfinite(ir_z), 0.40 * ir_z, 0.0)
            + np.where(np.isfinite(br_z60), 0.25 * br_z60, 0.0)
            + np.where(np.isfinite(fl_z60), 0.35 * fl_z60, 0.0)
        )
        den_3 = (
            np.where(np.isfinite(ir_z), 0.40, 0.0)
            + np.where(np.isfinite(br_z60), 0.25, 0.0)
            + np.where(np.isfinite(fl_z60), 0.35, 0.0)
        )
        lead_3l = np.where(den_3 > 0, num_3 / np.maximum(den_3, 1e-9), np.nan).astype(np.float32)

        ret_zs = [_rolling_prior_z(_rolling_share_valid(mc, av, 5, 3), av, 60, 20, std_f) for mc, av in ret_srcs]
        ret_lag = np.full((m_len, k2), np.nan, dtype=np.float32)
        for di in range(m_len):
            act = [rz[di] for (_, av), rz in zip(ret_srcs, ret_zs) if av[di] and np.any(np.isfinite(rz[di]))]
            if act:
                ret_lag[di] = np.nanmean(np.vstack(act), axis=0).astype(np.float32)

        diff_3l = np.where(np.isfinite(lead_3l) & np.isfinite(ret_lag), lead_3l - ret_lag, np.nan).astype(np.float32)
        inst_lead_2l = np.where(
            np.isfinite(fl_z60) & np.isfinite(ir_z),
            0.55 * ir_z + 0.45 * fl_z60,
            np.where(np.isfinite(ir_z), ir_z, np.where(np.isfinite(fl_z60), fl_z60, br_z60)),
        ).astype(np.float32)
        ret_rk = np.full((m_len, k2), np.nan, dtype=np.float32)
        gold_1d = np.zeros((m_len, k2), dtype=np.float32)
        for di in range(m_len):
            fin_r = np.isfinite(ret_lag[di])
            if np.sum(fin_r) >= 5:
                ret_rk[di, fin_r] = pd.Series(ret_lag[di, fin_r]).rank(pct=True, method="average").to_numpy(np.float32)
            fin_i = np.isfinite(inst_lead_2l[di])
            if np.sum(fin_i) >= 5 and np.sum(fin_r) >= 5:
                irk = np.full(k2, np.nan, dtype=np.float32)
                irk[fin_i] = pd.Series(inst_lead_2l[di, fin_i]).rank(pct=True, method="average").to_numpy(np.float32)
                gold_1d[di] = ((irk >= 0.85) & (inst_lead_2l[di] >= 1.0) & (ret_rk[di] <= 0.65)).astype(np.float32)

        if cutoff > "2026-11-27":
            for ti_l in range(1, m_len):
                ti_g = n_sub + ti_l
                if str(dates_win[ti_g]) > "2026-11-27":
                    k_inst3_t1[ti_g] = diff_3l[ti_l - 1]
                    k_br_z60_t1[ti_g] = br_z60[ti_l - 1]
                    k_ret_pct[ti_g] = ret_rk[ti_l]
                    k_ret_pct_t1[ti_g] = ret_rk[ti_l - 1]
                    k_gold_1d_t1[ti_g] = gold_1d[ti_l - 1]
        fl_fresh_ok = bool(fl_max_dt and fl_max_dt[:10] >= cutoff and fl_avail[-1])
        prev_td = str(dates_win[-2]) if t_len >= 2 else cutoff
        ir_fresh_ok = bool(IR_QA_DB.exists() and ir_max_dt and (cutoff <= "2026-11-27" or ir_max_dt[:10] >= prev_td))
        fl_ok_3l = bool(fl_fresh_ok and ir_fresh_ok and cm_max_dt)
        crit_heat = (not fl_fresh_ok) or (not ir_fresh_ok)
        feed_status["sw2_3layer_heat"] = {
            "status": ("OK_3LAYER_ACTIVE" if fl_ok_3l else ("ERR_FLASH_OR_IR_LAGGED" if crit_heat else "OK_2LAYER_DEGRADED")),
            "flash_news": f"OK_SINA724_3LAYER (max={fl_max_dt}, feed={fl_st})" if fl_fresh_ok else f"LAGGED_OR_MISSING ({fl_st}, max={fl_max_dt}, expected={cutoff})",
            "flash_max": fl_max_dt, "ir_qa_max": ir_max_dt, "comm_max": cm_max_dt, "critical": crit_heat,
        }
    else:
        feed_status["sw2_3layer_heat"] = {"status": "OK_HISTORICAL", "max_date": min(cutoff, "2026-11-11"), "critical": False}

    k_gold_20d_t1 = pd.DataFrame(k_gold_1d_t1).rolling(20, min_periods=1).max().to_numpy(np.float32)
    return {
        "k_inst3_t1": k_inst3_t1, "k_br_z60_t1": k_br_z60_t1,
        "k_ret_pct": k_ret_pct, "k_ret_pct_t1": k_ret_pct_t1,
        "k_gold_20d_t1": k_gold_20d_t1, "k_ml_z120": k_ml_z120,
        "k_strk": k_strk, "k_strk_t1": k_strk_t1,
        "sw2_fl_avail_t": sw2_fl_avail_t, "sw2_fl_z60_t": sw2_fl_z60_t,
        "sw2_fl_rk5_t": sw2_fl_rk5_t, "sw2_fl_rk5_t1": sw2_fl_rk5_t1,
        "sw2_ir_z60_t": sw2_ir_z60_t,
    }


def load_gov_all(
    dates_win: np.ndarray, codes: np.ndarray, is_st_mat: np.ndarray, cutoff: str, feed_status: dict,
    notice_cutoff_ts: str | None = None,
) -> tuple[dict[int, list[tuple[int, list[str]]]], np.ndarray]:
    """Load strict < 09:20:00 PIT governance blocks (streaming low-RSS + optional pre-auction cutoff)."""
    t_len, n_stk = len(dates_win), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    # S1 regexes
    re_s1_reg = re.compile(r"立案调查|证监会.*调查|涉嫌信息披露违法违规|刑事立案|留置调查")
    re_s1_rex = re.compile(r"最近五年.*处罚|收到.*监管函|问询函|回复|消除|解除|撤回")
    re_s1_del = re.compile(r"退市风险警示|\*ST|终止上市风险|暂停上市|实施退市风险警示")
    re_s1_dex = re.compile(r"撤销退市风险警示|申请撤销|不触发|解除")
    re_s1_ex = re.compile(r"(董事长|总经理|总裁|首席执行官|CEO|核心技术|总工程师|生产总监|技术总监|副总经理|副总裁|董事会秘书|董秘|实际控制人).*(辞职|辞任|离职|留置|被采取强制措施|失联|配合调查)|(留置|采取强制措施|失联|突发辞职).*(董事长|总经理|总裁|CEO|核心技术|副总经理|副总裁|董秘|实际控制人)")
    re_s1_exx = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|任期届满|退休|工作调动|到期|年龄")
    re_s1_red = re.compile(r"(控股股东|实际控制人|第一大股东).*(大宗交易|集中竞价|减持计划|预披露减持|拟减持.*([2-9]|1[0-9])%|减持股份比例达到)")
    re_s1_rdx = re.compile(r"被动稀释|可转债转股|激励|减持时间届满|提前终止|减持计划实施完毕|未减持|完成减持|误操作|回购")

    # S2/S3 regexes (exact parity with nofin_gov_ks.py)
    re_nf_reg = re.compile(
        r"立案调查|立案告知|被证监会立案|重大违法强制退市|退市风险警示|实施退市风险|终止上市|"
        r"行政处罚事先告知|行政处罚决定|市场禁入|公开谴责|公开认定|责令改正|移送公安|涉嫌犯罪|"
        r"被采取留置|实施留置|立案侦查|刑事强制措施|逮捕|刑事拘留"
    )
    re_nf_clr = re.compile(r"撤销退市风险警示|解除留置|立案调查结案|撤回实施退市风险|撤销其他风险警示")
    re_nf_rl = re.compile(r"董事长|副董事长|总经理|总裁|法定代表人|实际控制人|核心技术人员|董秘")
    re_nf_act = re.compile(r"辞职|辞任|离职|解聘|罢免|免职|被留置|失联")
    re_nf_exc = re.compile(r"届满|换届|退休|到龄|工作调动|工作调整|不再兼任|内部职务调整|补选|增补|选举")
    re_nf_rp = re.compile(r"减持计划|预披露.{0,8}减持|拟减持|集中竞价减持计划|大宗交易减持计划")
    re_nf_rc = re.compile(r"控股股东|实际控制人|第一大股东|一致行动人|董事长|总经理")
    re_nf_dn = re.compile(r"减持计划.{0,12}(?:完成|届满|实施完毕|终止|提前终止)|未实施减持|终止减持")
    re_nf_rx = re.compile(r"承诺不减持|自愿不减持|不减持承诺|增持计划|回购")

    def _is_relevant_title(ttl: str) -> bool:
        return bool(
            re_s1_reg.search(ttl) or re_s1_del.search(ttl) or re_s1_ex.search(ttl) or re_s1_red.search(ttl)
            or re_nf_reg.search(ttl) or re_nf_clr.search(ttl) or (re_nf_rl.search(ttl) and re_nf_act.search(ttl))
            or re_nf_rp.search(ttl) or re_nf_dn.search(ttl)
        )

    min_notice_d = (datetime.strptime(str(dates_win[0]), "%Y-%m-%d") - timedelta(days=200)).strftime("%Y-%m-%d")
    end_d = notice_cutoff_ts[:10] if notice_cutoff_ts else cutoff
    re_c6 = re.compile(r"(\d{6})")
    seen_gov: set[tuple[str, str, str]] = set()
    kept_recs: list[tuple[int, str, str]] = []
    cn_max_dt = ""

    def _ingest_row(sc_raw, pdt_raw, ttl_raw) -> None:
        ttl = str(ttl_raw or "")
        if not _is_relevant_title(ttl):
            return
        m6 = re_c6.search(str(sc_raw or ""))
        if not m6:
            return
        c6 = m6.group(1).zfill(6)
        jv = c2j.get(c6, -1)
        if jv < 0:
            return
        pdt = str(pdt_raw or "").strip()
        if notice_cutoff_ts and pdt > notice_cutoff_ts:
            return
        key = (c6, pdt, ttl)
        if key in seen_gov:
            return
        seen_gov.add(key)
        kept_recs.append((jv, pdt, ttl))

    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        if notice_cutoff_ts:
            mx_row = con.execute("SELECT MAX(pub_datetime_cst) FROM notices WHERE pub_datetime_cst <= ?", (notice_cutoff_ts,)).fetchone()
        else:
            mx_row = con.execute("SELECT MAX(pub_datetime_cst) FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?", (end_d,)).fetchone()
        cn_max_dt = str(mx_row[0] or "") if mx_row else ""
        cur = con.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) BETWEEN ? AND ?", (min_notice_d, end_d))
        while (batch := cur.fetchmany(25_000)):
            for sc_r, pdt_r, ttl_r in batch:
                _ingest_row(sc_r, pdt_r, ttl_r)
        con.close()

    if REG_TOX_PARQ.exists():
        rt = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt_d = rt["pub_datetime_cst"].astype(str).str[:10]
        rt = rt[(rt_d >= min_notice_d) & (rt_d <= end_d)]
        for sc_r, pdt_r, ttl_r in zip(rt["sec_code"], rt["pub_datetime_cst"], rt["title"]):
            _ingest_row(sc_r, pdt_r, ttl_r)
        del rt, rt_d
    del seen_gov

    gov_s1_by_j: dict[int, list[tuple[int, list[str]]]] = {}
    reg_mat = np.zeros((t_len, n_stk), dtype=bool)
    exec_mat = np.zeros((t_len, n_stk), dtype=bool)
    red_mat = np.zeros((t_len, n_stk), dtype=bool)
    if kept_recs:
        ds_a = np.array([r[1][:10] for r in kept_recs], dtype="<U10")
        hm_a = np.array([r[1][11:19] if len(r[1]) >= 19 else "23:59:59" for r in kept_recs], dtype="<U8")
        pl = np.searchsorted(dates_win, ds_a, side="left")
        pr = np.searchsorted(dates_win, ds_a, side="right")
        ti_arr = np.where(hm_a < "09:20:00", pl, pr).astype(np.int32)
        if notice_cutoff_ts:
            # Map overnight/pre-auction notices onto day t_len-1 for morning refresh defense
            nxt_d = notice_cutoff_ts[:10]
            ov_mask = (ti_arr == t_len) & ((ds_a < nxt_d) | ((ds_a == nxt_d) & (hm_a < "09:20:00")))
            ti_arr = np.where(ov_mask, t_len - 1, ti_arr)
        s1_hit: dict[tuple[int, int], set[str]] = {}
        nf_rows: list[tuple[int, int, str]] = []
        for (j_v, _pdt, ttl), ti_v in zip(kept_recs, ti_arr.tolist()):
            if 0 <= ti_v < t_len:
                tgs = []
                if re_s1_reg.search(ttl) and not re_s1_rex.search(ttl): tgs.append("GOV_REG_INV")
                if re_s1_del.search(ttl) and not re_s1_dex.search(ttl): tgs.append("GOV_DELIST_RISK")
                if re_s1_ex.search(ttl) and not re_s1_exx.search(ttl): tgs.append("GOV_EXEC_LEAVE")
                if re_s1_red.search(ttl) and not re_s1_rdx.search(ttl): tgs.append("GOV_CTRL_REDUCE")
                if tgs:
                    s1_hit.setdefault((ti_v, j_v), set()).update(tgs)
            if ti_v < t_len:
                ti_c = max(0, ti_v)
                if re_nf_reg.search(ttl) and not re_nf_clr.search(ttl):
                    nf_rows.append((j_v, ti_c, "REG"))
                elif re_nf_clr.search(ttl) and ti_v >= 0:
                    nf_rows.append((j_v, ti_v, "CLR_REG"))
                if re_nf_rl.search(ttl) and re_nf_act.search(ttl) and not re_nf_exc.search(ttl):
                    nf_rows.append((j_v, ti_c, "EXEC"))
                if re_nf_rp.search(ttl) and re_nf_rc.search(ttl) and not re_nf_dn.search(ttl) and not re_nf_rx.search(ttl):
                    nf_rows.append((j_v, ti_c, "RED"))
                elif re_nf_dn.search(ttl) and ti_v >= 0:
                    nf_rows.append((j_v, ti_v, "CLR_RED"))
        for (ti_v, j_v), tgs in s1_hit.items():
            gov_s1_by_j.setdefault(j_v, []).append((ti_v, sorted(tgs)))
        for j_v in gov_s1_by_j:
            gov_s1_by_j[j_v].sort()
        nf_rows.sort(key=lambda x: (x[0], x[1]))
        reg_end: dict[int, int] = {}
        red_end: dict[int, int] = {}
        for j_v, ti_v, tg in nf_rows:
            if tg == "REG":
                en = min(t_len - 1, ti_v + 59)
                reg_end[j_v] = max(reg_end.get(j_v, -1), en)
                reg_mat[ti_v : reg_end[j_v] + 1, j_v] = True
            elif tg == "CLR_REG":
                if ti_v <= reg_end.get(j_v, -1):
                    reg_mat[ti_v : reg_end[j_v] + 1, j_v] = False
                    reg_end[j_v] = ti_v - 1
            elif tg == "EXEC":
                exec_mat[ti_v : min(t_len, ti_v + 60), j_v] = True
            elif tg == "RED":
                en = min(t_len - 1, ti_v + 119)
                red_end[j_v] = max(red_end.get(j_v, -1), en)
                red_mat[ti_v : red_end[j_v] + 1, j_v] = True
            elif tg == "CLR_RED":
                if ti_v <= red_end.get(j_v, -1):
                    red_mat[ti_v : red_end[j_v] + 1, j_v] = False
                    red_end[j_v] = ti_v - 1

    del kept_recs
    gov_nofin = is_st_mat | reg_mat | exec_mat | red_mat
    del reg_mat, exec_mat, red_mat
    feed_status["cninfo_notices"] = {
        "status": ("OK" if cn_max_dt else "WARN_EMPTY"), "max_datetime": cn_max_dt, "critical": False,
    }
    return gov_s1_by_j, gov_nofin


def load_community_matrices(
    dates_win: np.ndarray, codes: np.ndarray, amt_yi: np.ndarray, fmv: np.ndarray,
    r1: np.ndarray, bt: np.ndarray, is_20cm: np.ndarray, cutoff: str, feed_status: dict,
) -> dict[str, np.ndarray]:
    """Load Xueqiu + Guba 5d/60d counts & 150yi mega-trap strictly <= cutoff 15:00 across XQ_GB_DB + COMM_DB."""
    t_len, n_stk = len(dates_win), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    xq_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    gb_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    gb_euph = np.zeros((t_len, n_stk), dtype=np.float32)
    rx_eu = re.compile(r"翻倍|十倍|龙头|妖股|买爆|梭哈|满仓|牛市|起飞|大肉|涨停|连板|抢筹|主升浪|踏空|封板")
    min_d = (datetime.strptime(str(dates_win[0]), "%Y-%m-%d") - timedelta(days=90)).strftime("%Y-%m-%d")
    cut_ts = f"{cutoff} 15:00:00"

    def _add_rows(rows, target_mat: np.ndarray, euph_mat: np.ndarray | None = None) -> str:
        if not rows:
            return ""
        dp = np.array([str(r[1] or "")[:10] for r in rows], "<U10")
        hp = np.array([str(r[1] or "")[11:19] for r in rows], "<U8")
        ti = np.where(hp > "15:00:00", np.searchsorted(dates_win, dp, side="right"), np.searchsorted(dates_win, dp, side="left"))
        jx = np.array([c2j.get(m.group(1), -1) if (m := re.search(r"(\d{6})", str(r[0] or ""))) else -1 for r in rows], dtype=np.int32)
        ok = (ti < t_len) & (jx >= 0)
        if np.any(ok):
            np.add.at(target_mat, (ti[ok], jx[ok]), 1.0)
            if euph_mat is not None:
                eu = np.array([bool(rx_eu.search(str(r[2] or ""))) for r in rows], dtype=bool)
                ok_e = ok & eu
                if np.any(ok_e):
                    np.add.at(euph_mat, (ti[ok_e], jx[ok_e]), 1.0)
        return max(str(r[1] or "") for r in rows)

    if XQ_GB_DB.exists() and min_d <= "2026-11-12":
        con1 = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
        end1 = min(cut_ts, "2026-11-12 15:00:00")
        cur1 = con1.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE substr(created_time_str,1,10) >= ? AND created_time_str <= ?", (min_d, end1))
        while (rb := cur1.fetchmany(60_000)):
            _add_rows(rb, xq_cnt)
        cur_g = con1.execute("SELECT sec_code, pub_time, title FROM guba_posts WHERE substr(pub_time,1,10) >= ? AND pub_time <= ?", (min_d, end1))
        while (rb := cur_g.fetchmany(60_000)):
            _add_rows(rb, gb_cnt, gb_euph)
        con1.close()

    cm_max = ""
    if cut_ts > "2026-11-12 15:00:00" and COMM_DB.exists():
        con2 = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
        cur2 = con2.execute("SELECT source, symbol, pub_datetime_cst, title FROM community_posts WHERE pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?", (cut_ts,))
        while (rb := cur2.fetchmany(60_000)):
            x_r = [(r[1], r[2]) for r in rb if r[0] == "xueqiu"]
            g_r = [(r[1], r[2], r[3]) for r in rb if "guba" in str(r[0] or "")]
            mx_x = _add_rows(x_r, xq_cnt)
            mx_g = _add_rows(g_r, gb_cnt, gb_euph)
            cm_max = max(cm_max, mx_x, mx_g)
        con2.close()

    lo5 = np.maximum(0, np.arange(t_len) - 4)
    lo60 = np.maximum(0, np.arange(t_len) - 59)
    cs_x = np.vstack([np.zeros((1, n_stk), dtype=np.float32), np.cumsum(xq_cnt, axis=0, dtype=np.float64).astype(np.float32)])
    x5 = (cs_x[1:] - cs_x[lo5]).astype(np.float32)
    x60 = cs_x[1:] - cs_x[lo60]
    xq_surge = ((x5 / np.float32(5.0)) / np.maximum(x60 / np.float32(60.0), np.float32(0.2))).astype(np.float32)
    del xq_cnt, cs_x, x60

    cs_g = np.vstack([np.zeros((1, n_stk), dtype=np.float32), np.cumsum(gb_cnt, axis=0, dtype=np.float64).astype(np.float32)])
    g5 = cs_g[1:] - cs_g[lo5]
    g60_lag = np.vstack([np.zeros((1, n_stk), dtype=np.float32), (cs_g[1:] - cs_g[lo60])[:-1]])
    del cs_g
    gb_surge_1v60 = (gb_cnt / np.maximum(g60_lag / np.float32(60.0), np.float32(0.20))).astype(np.float32)
    del gb_cnt, g60_lag

    cs_e = np.vstack([np.zeros((1, n_stk), dtype=np.float32), np.cumsum(gb_euph, axis=0, dtype=np.float64).astype(np.float32)])
    e5 = cs_e[1:] - cs_e[lo5]
    del gb_euph, cs_e
    gb_euph_5d = np.where(g5 >= 3.0, e5 / np.maximum(g5, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
    del g5, e5

    lim_t = np.where(is_20cm, 0.195, np.where(bt == 2, 0.292, 0.095))[None, :]
    zt_mega = (r1 >= lim_t) & ((fmv >= 150.0) | (amt_yi >= 50.0)) & (xq_surge >= 1.5)
    cs_t = np.vstack([np.zeros((1, n_stk), dtype=np.int32), np.cumsum(zt_mega.astype(np.int32), axis=0)])
    trap_5d = ((cs_t[1:] - cs_t[lo5]) > 0).astype(np.int8)
    del zt_mega, cs_t
    gc.collect()
    feed_status["community"] = {"status": ("OK_LIVE" if cm_max else "OK_HISTORICAL"), "comm_max": cm_max, "critical": False}
    return {"xq_cnt_5d": x5, "xq_surge_5v60": xq_surge, "gb_euph_ratio_5d": gb_euph_5d, "gb_surge_1v60": gb_surge_1v60, "zt_150yi_trap_5d": trap_5d}


def load_inst_holdings(dates_win: np.ndarray, codes: np.ndarray, cutoff: str, feed_status: dict) -> dict[str, np.ndarray]:
    """Load PIT Top-50 PM and Fund Holdings matrices carried forward cleanly between quarterly filings."""
    t_len, n_stk = len(dates_win), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    pm_hold = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_na = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_wc = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_p4 = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_max_av = ""
    if PM_PARQ.exists():
        pm = pd.read_parquet(PM_PARQ, columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"])
        pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
        pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
        pm = pm[pm["avail"] <= cutoff].copy()
        pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter", "j"]).reset_index(drop=True)
        if not pm.empty:
            pm_max_av = str(pm["avail"].max())
            q_list = [(av, qtr, grp) for (av, qtr), grp in pm.groupby(["avail", "quarter"], sort=True)]
            q_cnt = len(q_list)
            qh = np.zeros((q_cnt, n_stk), dtype=np.float32)
            qna = np.zeros((q_cnt, n_stk), dtype=np.float32)
            qwc = np.zeros((q_cnt, n_stk), dtype=np.float32)
            q_avs = []
            for qi, (av, _, grp) in enumerate(q_list):
                q_avs.append(av)
                js = grp["j"].to_numpy(np.int32)
                qh[qi, js] = grp["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
                qna[qi, js] = grp["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
                qwc[qi, js] = grp["sum_weight_chg_pp"].fillna(0).to_numpy(np.float32)
            qh_prev4 = np.zeros_like(qh)
            qh_incl4 = np.zeros_like(qh)
            for qi in range(q_cnt):
                qh_prev4[qi] = np.max(qh[max(0, qi - 4) : qi], axis=0) if qi > 0 else 0.0
                qh_incl4[qi] = np.max(qh[max(0, qi - 3) : qi + 1], axis=0)
            av_idx = np.searchsorted(dates_win, np.array(q_avs, dtype="<U10"), side="left")
            for qi in range(q_cnt):
                s_i, e_i = int(av_idx[qi]), int(av_idx[qi + 1]) if qi + 1 < q_cnt else t_len
                if s_i < t_len and e_i > s_i:
                    pm_hold[s_i:e_i] = qh[qi][None, :]
                    pm_na[s_i:e_i] = qna[qi][None, :]
                    pm_wc[s_i:e_i] = qwc[qi][None, :]
                    pm_p4[s_i:e_i] = qh_prev4[qi][None, :]
            # For S1 pm_max4q: rolling 250-day max including current quarter snapshot
            pm_max4q_s1 = roll_max(pm_hold, 250, 1)
            # Fill earliest window rows with trailing 4q incl before win_start
            first_ai = int(av_idx[0]) if q_cnt > 0 else t_len
            for qi in range(q_cnt - 1, -1, -1):
                if q_avs[qi] <= str(dates_win[0]):
                    pm_hold[:first_ai] = qh[qi][None, :]
                    pm_na[:first_ai] = qna[qi][None, :]
                    pm_wc[:first_ai] = qwc[qi][None, :]
                    pm_p4[:first_ai] = qh_prev4[qi][None, :]
                    pm_max4q_s1 = roll_max(pm_hold, 250, 1)
                    break
        else:
            pm_max4q_s1 = np.zeros((t_len, n_stk), dtype=np.float32)
    else:
        pm_max4q_s1 = np.zeros((t_len, n_stk), dtype=np.float32)

    fh_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    fh_cq = np.zeros((t_len, n_stk), dtype=np.float32)
    fh_max_av = ""
    if FH_PARQ.exists():
        pf_f = pq.ParquetFile(FH_PARQ)
        f_chunks = []
        for b in pf_f.iter_batches(batch_size=300_000, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "fund_cnt_qoq"]):
            df_f = b.to_pandas()
            df_f["avail"] = df_f["pit_avail_date"].astype(str).str[:10]
            df_f = df_f[df_f["avail"] <= cutoff]
            if not df_f.empty:
                f_chunks.append(df_f)
        pa.default_memory_pool().release_unused()
        fh = pd.concat(f_chunks, ignore_index=True) if f_chunks else pd.DataFrame()
        del f_chunks
        if not fh.empty:
            fh_max_av = str(fh["avail"].max())
            fh["j"] = fh["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
            fh = fh[fh["j"] >= 0].sort_values(["j", "avail", "report_date"]).reset_index(drop=True)
            for j_v, grp in fh.groupby("j", sort=False):
                j_i = int(j_v)
                idxs = np.searchsorted(dates_win, grp["avail"].to_numpy("<U10"), side="left")
                fc_v = grp["fund_cnt"].fillna(0).to_numpy(np.float32)
                fq_v = grp["fund_cnt_qoq"].fillna(0).to_numpy(np.float32)
                for k_i in range(len(idxs)):
                    s_i = int(idxs[k_i])
                    e_i = int(idxs[k_i + 1]) if k_i + 1 < len(idxs) else t_len
                    if s_i < t_len and e_i > s_i:
                        fh_cnt[s_i:e_i, j_i] = fc_v[k_i]
                        fh_cq[s_i:e_i, j_i] = fq_v[k_i]
                # Ensure earliest dates before first inside-window filing get latest pre-window snapshot
                pre_m = grp["avail"].to_numpy("<U10") <= str(dates_win[0])
                if pre_m.any() and len(idxs) > 0 and idxs[0] == 0:
                    pass
                elif pre_m.any():
                    last_pre = int(np.flatnonzero(pre_m)[-1])
                    end_0 = int(idxs[0]) if len(idxs) else t_len
                    fh_cnt[:end_0, j_i] = fc_v[last_pre]
                    fh_cq[:end_0, j_i] = fq_v[last_pre]

    if 'fh' in locals(): del fh
    if 'pm' in locals(): del pm
    f_pm_nf = np.where((pm_hold >= 1.0) & (pm_hold <= 6.0) & ((pm_na >= 1.0) | (pm_wc > 0.0)) & (pm_p4 <= 7.0), 1.0, 0.0).astype(np.float32)
    f_fh_sq = (np.where(fh_cnt > 0, np.exp(-0.5 * ((np.log1p(fh_cnt) - 2.3) / 1.0) ** 2), 0.0) * (1.0 + np.clip(fh_cq, 0.0, 20.0) / 20.0)).astype(np.float32)
    del pm_na, pm_wc, fh_cq
    gc.collect()
    feed_status["inst_holdings"] = {
        "status": ("OK_QUARTERLY_PIT" if (pm_max_av and fh_max_av) else "ERR_MISSING_PARQUET"),
        "pm_avail": pm_max_av, "fh_avail": fh_max_av, "critical": not bool(pm_max_av and fh_max_av),
    }
    return {"pm_n_hold": pm_hold, "pm_max4q": pm_max4q_s1, "pm_prev4q_max": pm_p4, "f_pm_newface_anti_old": f_pm_nf, "fund_cnt": fh_cnt, "f_fh_sweet_qoq": f_fh_sq}


def load_broker_and_indrep_s4(
    dates_win: np.ndarray, cutoff: str, codes: np.ndarray,
    sw2_ev: np.ndarray, sw2_names: list[str], unk2: int,
    em_delta_df: pd.DataFrame, feed_status: dict,
) -> dict[str, np.ndarray]:
    """Build exact S4 broker coverage accel / 30d first-coverage & SW2 industry-report p95 flags."""
    t_len, n_stk = len(dates_win), len(codes)
    k2 = len(sw2_names)
    d_lo = str(dates_win[0])
    br_hi = min(cutoff, "2026-11-27")
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}

    br_fc_30d = np.zeros((t_len, n_stk), dtype=np.float32)
    br_acc = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    br_frames = []
    if BROKER_PARQ.exists():
        pf_b = pq.ParquetFile(BROKER_PARQ)
        cols_b = ["publish_date", "publish_datetime", "code", "org_name", "org_full_name", "is_first_coverage"]
        for batch in pf_b.iter_batches(batch_size=200_000, columns=cols_b):
            d_s10 = pc.utf8_slice_codeunits(pc.cast(batch["publish_date"], pa.string()), 0, 10)
            sub_b = batch.filter(pc.and_(pc.greater_equal(d_s10, pa.scalar(d_lo)), pc.less_equal(d_s10, pa.scalar(br_hi))))
            if sub_b.num_rows > 0:
                df_b = sub_b.to_pandas()
                df_b["d"] = df_b["publish_date"].astype(str).str[:10]
                br_frames.append(df_b)
        del pf_b
        pa.default_memory_pool().release_unused()
    if cutoff > "2026-11-27" and not em_delta_df.empty:
        emd0 = em_delta_df[(em_delta_df["qtype"] == 0) & (em_delta_df["publish_date"] > "2026-11-27") & (em_delta_df["publish_date"] <= cutoff)].copy()
        if not emd0.empty:
            emd0["d"] = emd0["publish_date"].astype(str).str[:10]
            br_frames.append(emd0[["d", "publish_datetime", "code", "org_name", "org_full_name", "is_first_coverage"]])

    br_max_d = ""
    if br_frames:
        br = pd.concat(br_frames, ignore_index=True)
        is_tb = br["org_name"].astype(str).str.contains("头豹", na=False) | br.get("org_full_name", pd.Series("", index=br.index)).astype(str).str.contains("头豹", na=False)
        br = br[~is_tb].reset_index(drop=True)
        if not br.empty:
            br_max_d = str(br["d"].max())
            pdt = br["publish_datetime"].fillna("").astype(str).str.slice(11, 19)
            is_post = (pdt == "00:00:00") | (pdt == "") | (pdt >= "15:00:00")
            d_arr = br["d"].to_numpy("<U10")
            ei_l = np.searchsorted(dates_win, d_arr, side="left")
            ei_r = np.searchsorted(dates_win, d_arr, side="right")
            on_cal = (ei_l < t_len) & (dates_win[np.minimum(ei_l, t_len - 1)] == d_arr)
            ai = np.where(on_cal & (~is_post.to_numpy()), ei_l, ei_r)
            cj = br["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
            fc = pd.to_numeric(br["is_first_coverage"], errors="coerce").fillna(0.0).to_numpy(np.float32)
            ok_b = (ai >= 0) & (ai < t_len) & (cj >= 0)
            b_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
            b_fc = np.zeros((t_len, n_stk), dtype=np.float32)
            np.add.at(b_cnt, (ai[ok_b], cj[ok_b]), 1.0)
            np.add.at(b_fc, (ai[ok_b], cj[ok_b]), fc[ok_b])
            b_fc_day = np.zeros((t_len, n_stk), dtype=np.float32)
            ok_fc = ok_b & (fc > 0)
            np.add.at(b_fc_day, (ai[ok_fc], cj[ok_fc]), 1.0)
            cs_b = np.cumsum(b_fc_day, axis=0, dtype=np.float32)
            br_fc_30d = cs_b.copy()
            if t_len > 30:
                br_fc_30d[30:] = cs_b[30:] - cs_b[:-30]
            c20 = roll_mean(b_cnt, 20, 1) * 20.0
            c120 = roll_mean(b_cnt, 120, 1) * 120.0
            fc60 = roll_mean(b_fc, 60, 1) * 60.0
            has_br = np.cumsum(b_cnt.sum(axis=1)) > 0
            br_acc = np.where(has_br[:, None], (c20 + 0.5 * fc60) / np.maximum(c120 / 6.0 + 0.5, 0.5), np.nan).astype(np.float32)
            del b_cnt, b_fc, b_fc_day, cs_b, c20, c120, fc60
        del br
    del br_frames

    ind_rep_p95 = np.zeros((t_len, n_stk), dtype=bool)
    ir_frames = []
    if IND_REP_PARQ.exists():
        pf_i = pq.ParquetFile(IND_REP_PARQ)
        cols_i = ["publish_date", "org_name", "org_full_name", "industry_name"]
        for batch in pf_i.iter_batches(batch_size=200_000, columns=cols_i):
            d_s10 = pc.utf8_slice_codeunits(pc.cast(batch["publish_date"], pa.string()), 0, 10)
            sub_i = batch.filter(pc.and_(pc.greater_equal(d_s10, pa.scalar(d_lo)), pc.less_equal(d_s10, pa.scalar(br_hi))))
            if sub_i.num_rows > 0:
                df_i = sub_i.to_pandas()
                df_i["d"] = df_i["publish_date"].astype(str).str[:10]
                ir_frames.append(df_i)
        del pf_i
        pa.default_memory_pool().release_unused()
    if cutoff > "2026-11-27" and not em_delta_df.empty:
        emd1 = em_delta_df[(em_delta_df["qtype"] == 1) & (em_delta_df["publish_date"] > "2026-11-27") & (em_delta_df["publish_date"] <= cutoff)].copy()
        if not emd1.empty:
            emd1["d"] = emd1["publish_date"].astype(str).str[:10]
            ir_frames.append(emd1[["d", "org_name", "org_full_name", "industry_name"]])

    ir_max_d = ""
    if ir_frames:
        rep = pd.concat(ir_frames, ignore_index=True)
        is_tb = rep["org_name"].astype(str).str.contains("头豹", na=False) | rep.get("org_full_name", pd.Series("", index=rep.index)).astype(str).str.contains("头豹", na=False)
        rep = rep[~is_tb].reset_index(drop=True)
        if not rep.empty:
            ir_max_d = str(rep["d"].max())
            k_cnt = np.zeros((t_len, k2), dtype=np.float32)
            ei = np.searchsorted(dates_win, rep["d"].to_numpy("<U10"), side="left")
            ks = rep["industry_name"].astype(str).map(s2i).fillna(-1).to_numpy(np.int32)
            ok_r = (ei < t_len) & (ks >= 0)
            np.add.at(k_cnt, (ei[ok_r], ks[ok_r]), 1.0)
            sh_r = (k_cnt / np.maximum(k_cnt.sum(axis=1, keepdims=True), 1.0)).astype(np.float32)
            sh30 = roll_mean(sh_r, 30, 5)
            k_p95 = (pd.DataFrame(sh30).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32) >= 0.95) & (k_cnt.cumsum(axis=0) > 5)
            has_rw = np.cumsum(k_cnt.sum(axis=1)) > 0
            for ti in range(t_len):
                if not has_rw[ti]:
                    continue
                g = sw2_ev[ti]
                ok_g = (g >= 0) & (g != unk2) & (g < k2)
                ind_rep_p95[ti, ok_g] = k_p95[ti, g[ok_g]]
            del k_cnt, sh_r, sh30, k_p95
        del rep
    del ir_frames
    gc.collect()
    feed_status["s4_broker_indrep"] = {
        "status": ("OK" if (br_max_d and ir_max_d) else "WARN_PARTIAL"),
        "broker_max": br_max_d, "indrep_max": ir_max_d, "critical": False,
    }
    return {"br_fc_30d": br_fc_30d, "f_br_cov_accel": br_acc, "ind_rep_p95": ind_rep_p95}


def _is_non_bj(tk: str) -> bool:
    return (not tk.endswith(".BJ")) and (tk[0] not in ("4", "8", "9"))


def _fetch_live_info_qt(tickers: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    syms = [("sh" + t[:6] if t.endswith(".SH") else "sz" + t[:6]) for t in tickers]
    for i in range(0, len(syms), 400):
        chunk = syms[i : i + 400]
        try:
            r = requests.get(f"https://qt.gtimg.cn/q={','.join(chunk)}", headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"}, timeout=8)
            for ln in r.text.splitlines():
                if "=" in ln and "~" in ln:
                    parts = ln.split("~")
                    if len(parts) > 45:
                        c6 = parts[2].zfill(6)
                        try:
                            px_q = float(parts[3] or 0.0)
                        except Exception:
                            px_q = 0.0
                        try:
                            fmv_q = float(parts[44] or 0.0)
                        except Exception:
                            fmv_q = 0.0
                        out[c6] = {"name": parts[1].strip(), "px": px_q, "fmv_yi": fmv_q}
        except Exception:
            break
    return out


def _fetch_live_names_qt(tickers: list[str]) -> dict[str, str]:
    return {c6: v["name"] for c6, v in _fetch_live_info_qt(tickers).items() if v.get("name")}


def load_pit_names(cutoff: str) -> dict[str, list[tuple[str, str, str]]]:
    pit_map: dict[str, list[tuple[str, str, str]]] = {}
    if CSRC_PIT.exists():
        df = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "start_date", "end_date"])
        df["sd"] = df["start_date"].astype(str).str[:10]
        df["ed"] = df["end_date"].fillna("2099-12-31").astype(str).str[:10]
        df = df[df["sd"] <= cutoff].sort_values("sd")
        for c6, nm, sd, ed in zip(df["sec_code"].astype(str).str.zfill(6), df["code_name"], df["sd"], df["ed"]):
            cn = re.sub(r"\s+", "", str(nm or "")).strip()
            if cn:
                pit_map.setdefault(c6, []).append((sd, min(ed, cutoff), cn))
    return pit_map


def lookup_pit_name(c6: str, on_date: str, pit_map: dict[str, list[tuple[str, str, str]]], live_names: dict[str, str], fallback: str) -> str:
    entries = pit_map.get(c6, [])
    for sd, ed, cn in reversed(entries):
        if sd <= on_date <= ed:
            return cn
    if live_names.get(c6):
        return live_names[c6]
    if entries:
        return entries[-1][2]
    return fallback or c6


def _load_price_and_sector_window(cutoff: str | None, win_days: int, feed_status: dict) -> dict:
    ad_pf = pq.ParquetFile(PRICE_DIR / "a_daily.parquet")
    day_set: set[int] = set()
    for b in ad_pf.iter_batches(batch_size=350_000, columns=["date"]):
        d_i = pc.divide(pc.cast(b["date"], pa.int64()), 86_400_000_000_000)
        day_set.update(int(x) for x in pc.unique(d_i).to_pylist() if x is not None)
    del ad_pf
    pa.default_memory_pool().release_unused()
    cut_day = int(np.datetime64(cutoff, "D").astype("int64")) if cutoff else None
    all_days = sorted(d for d in day_set if (cut_day is None or d <= cut_day))
    assert len(all_days) > 0, "No A-share dates <= cutoff in a_daily.parquet!"
    win_days_arr = np.array(all_days[max(0, len(all_days) - win_days) :], dtype=np.int32)
    dates_win = np.array([str(np.datetime64(int(d), "D")) for d in win_days_arr], dtype="<U10")
    eff_cut = str(dates_win[-1])
    win_start = str(dates_win[0])
    t_len = len(dates_win)
    d2i = {str(d): i for i, d in enumerate(dates_win)}
    day2i = {int(d): i for i, d in enumerate(win_days_arr)}

    pre_dl: dict[str, int] = {}
    tk_set: set[str] = set()
    ts_lo = pa.scalar(pd.Timestamp(win_start), type=pa.timestamp("ns"))
    ts_hi = pa.scalar(pd.Timestamp(eff_cut), type=pa.timestamp("ns"))
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "volume", "close", "qfq_factor"]):
            pre_sub = batch.filter(pc.and_(pc.less(batch["date"], ts_lo), pc.greater(batch["volume"], 0.0)))
            if pre_sub.num_rows > 0:
                vc = pc.value_counts(pre_sub["ticker"])
                for rec in vc.to_pylist():
                    tk_k = str(rec["values"])
                    if _is_non_bj(tk_k):
                        pre_dl[tk_k] = pre_dl.get(tk_k, 0) + int(rec["counts"])
            sub = batch.filter(
                pc.and_(
                    pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)),
                    pc.and_(pc.greater(batch["volume"], 0.0), pc.and_(pc.greater(batch["close"], 0.0), pc.greater(batch["qfq_factor"], 0.0))),
                )
            )
            if sub.num_rows > 0:
                for tk_u in pc.unique(sub["ticker"]).to_pylist():
                    if _is_non_bj(str(tk_u)):
                        tk_set.add(str(tk_u))
            del pre_sub, sub
        del pf
        pa.default_memory_pool().release_unused()

    tickers = np.array(sorted(tk_set), dtype="<U12")
    codes = np.array([str(t)[:6] for t in tickers], dtype="<U6")
    n_stk = len(tickers)
    t2j = {str(t): j for j, t in enumerate(tickers)}
    bt = np.array([1 if str(t).startswith(("300", "301", "688", "689")) else 0 for t in tickers], dtype=np.int8)
    is_20cm = bt == 1

    ht = np.zeros((t_len, n_stk), dtype=bool)
    op_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    hi_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    cl_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    qf_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    amt_y = np.zeros((t_len, n_stk), dtype=np.float32)
    osh_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=180_000, columns=["date", "ticker", "open", "high", "low", "close", "volume", "amount", "oshare", "qfq_factor"]):
            sub = batch.filter(
                pc.and_(
                    pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)),
                    pc.and_(pc.greater(batch["volume"], 0.0), pc.and_(pc.greater(batch["close"], 0.0), pc.greater(batch["qfq_factor"], 0.0))),
                )
            )
            if sub.num_rows > 0:
                d_i32 = pc.divide(pc.cast(sub["date"], pa.int64()), 86_400_000_000_000).to_numpy(zero_copy_only=False).astype(np.int32)
                tk_list = sub["ticker"].to_pylist()
                ti = np.array([day2i.get(int(dv), -1) for dv in d_i32], dtype=np.int32)
                si = np.array([t2j.get(str(tv), -1) for tv in tk_list], dtype=np.int32)
                ok = (ti >= 0) & (si >= 0)
                if np.any(ok):
                    tv, sv = ti[ok], si[ok]
                    ht[tv, sv] = True
                    op_r[tv, sv] = sub["open"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    hi_r[tv, sv] = sub["high"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    lo_r[tv, sv] = sub["low"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    cl_r[tv, sv] = sub["close"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    qf_r[tv, sv] = sub["qfq_factor"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    amt_y[tv, sv] = np.nan_to_num(sub["amount"].to_numpy(zero_copy_only=False).astype(np.float32)[ok], nan=0.0)
                    osh_r[tv, sv] = sub["oshare"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
            del sub
        del pf
        pa.default_memory_pool().release_unused()
    gc.collect()

    now_cst = datetime.now(TZ_CST)
    feed_status["a_daily"] = {
        "status": "OK", "max_date": eff_cut, "n_stocks": n_stk, "win_days": t_len,
        "lag_vs_today_days": (now_cst.date() - datetime.strptime(eff_cut, "%Y-%m-%d").date()).days, "critical": False,
    }

    # ST & Float MV
    is_st = np.zeros((t_len, n_stk), dtype=bool)
    fmv = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    pf_v = pq.ParquetFile(VAL_ISST_PARQ)
    v_lo_s, v_hi_s = pa.scalar(win_start, type=pa.string()), pa.scalar(min(eff_cut, "2026-11-26"), type=pa.string())
    for b in pf_v.iter_batches(batch_size=300_000, columns=["date", "ticker", "isST", "float_mv_yi"]):
        d_s10 = pc.utf8_slice_codeunits(b["date"], 0, 10)
        sub_b = b.filter(pc.and_(pc.greater_equal(d_s10, v_lo_s), pc.less_equal(d_s10, v_hi_s)))
        if sub_b.num_rows == 0:
            continue
        ds_sub = pc.utf8_slice_codeunits(sub_b["date"], 0, 10).to_pylist()
        tk_sub = sub_b["ticker"].to_pylist()
        tv = np.array([d2i.get(str(d), -1) for d in ds_sub], dtype=np.int32)
        sv = np.array([t2j.get(str(t), -1) for t in tk_sub], dtype=np.int32)
        ok = (tv >= 0) & (sv >= 0)
        if np.any(ok):
            is_st[tv[ok], sv[ok]] = np.nan_to_num(sub_b["isST"].to_numpy(zero_copy_only=False), nan=0).astype(bool)[ok]
            fmv[tv[ok], sv[ok]] = sub_b["float_mv_yi"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
    pa.default_memory_pool().release_unused()
    fmv = ffill_chunked(fmv, limit=5)
    osh_ff = ffill_chunked(osh_r, limit=20)
    idx_post26 = int(np.searchsorted(dates_win, "2026-11-27", side="left"))
    live_names: dict[str, str] = {}
    live_info: dict[str, dict] = {}
    if eff_cut >= "2026-11-17":
        live_info = _fetch_live_info_qt(tickers.tolist())
        live_names = {c6: v["name"] for c6, v in live_info.items() if v.get("name")}
    if idx_post26 < t_len:
        # Carry forward 2026-11-26 is_st and compute float_mv_yi from close * oshare / 1e8 (anchored by 11/27 snapshot & live QT fmv)
        tf_map: dict[str, tuple[float, int]] = {}
        if TODAY_FEAT_PARQ.exists() and str(dates_win[idx_post26]) == "2026-11-27":
            tf_df = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "float_mv_yi", "is_st_live"])
            for r in tf_df.itertuples(index=False):
                tf_map[str(r.c6).zfill(6)] = (float(r.float_mv_yi or 0.0), int(r.is_st_live or 0))
        for ti_p in range(max(1, idx_post26), t_len):
            is_st[ti_p] = is_st[ti_p - 1]
            calc_fmv = (cl_r[ti_p] * osh_ff[ti_p]) / np.float32(1e8)
            fmv[ti_p] = np.where(np.isfinite(calc_fmv) & (calc_fmv > 0), calc_fmv, fmv[ti_p])
            if str(dates_win[ti_p]) == "2026-11-27" and tf_map:
                for j, c6 in enumerate(codes):
                    tp = tf_map.get(str(c6))
                    if tp:
                        if tp[0] > 0:
                            fmv[ti_p, j] = np.float32(tp[0])
                        if tp[1]:
                            is_st[ti_p, j] = True
        if eff_cut > "2026-11-27" and live_info:
            lag_d = (now_cst.date() - datetime.strptime(eff_cut, "%Y-%m-%d").date()).days
            for j, c6 in enumerate(codes):
                info = live_info.get(str(c6))
                if not info:
                    continue
                nm = info.get("name", "")
                if nm and ("ST" in nm.upper() or "退" in nm):
                    is_st[-1, j] = True
                if lag_d <= 4 and info.get("fmv_yi", 0.0) > 0 and info.get("px", 0.0) > 0 and np.isfinite(cl_r[-1, j]) and cl_r[-1, j] > 0:
                    fmv[-1, j] = np.float32(info["fmv_yi"] * (float(cl_r[-1, j]) / info["px"]))
    feed_status["st_and_mv"] = {"status": "OK", "st_live_names": len(live_names), "critical": False}

    # SW1 / SW2 sectors
    sw_raw = pd.read_parquet(SW_PARQ)
    sw_raw["code"] = sw_raw["code"].astype(str).str.zfill(6)
    sw_raw["sd"] = sw_raw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw_raw["ed"] = sw_raw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_raw = sw_raw[sw_raw["sd"] <= eff_cut].copy()
    ic_s = sw_raw["industry_code"].astype(str).str.strip().tolist()
    s1_s, s2_s = sw_raw["sw1"].tolist(), sw_raw["sw2"].tolist()
    for ii in range(len(sw_raw)):
        if pd.isna(s1_s[ii]) or not s1_s[ii]:
            mp_s = SW2014_P4.get(ic_s[ii][:4], ("未知", "未知"))
            s1_s[ii] = mp_s[0]
            if pd.isna(s2_s[ii]) or not s2_s[ii]:
                s2_s[ii] = mp_s[1]
    sw1_names = sorted({str(x) for x in s1_s if pd.notna(x) and x} | {"未知"})
    sw2_names = sorted({str(x) for x in s2_s if pd.notna(x) and x} | {"未知"})
    sw1_id, sw2_id = {n: i for i, n in enumerate(sw1_names)}, {n: i for i, n in enumerate(sw2_names)}
    unk1, unk2 = sw1_id["未知"], sw2_id["未知"]
    c2js: dict[str, list[int]] = {}
    for idx_m, cd_m in enumerate(codes):
        c2js.setdefault(str(cd_m), []).append(idx_m)
    sw1_ev = np.full((t_len, n_stk), unk1, dtype=np.int16)
    sw2_ev = np.full((t_len, n_stk), unk2, dtype=np.int16)
    for c_v, sd_v, ed_v, v1, v2 in zip(sw_raw["code"], sw_raw["sd"], sw_raw["ed"], s1_s, s2_s):
        js = c2js.get(str(c_v))
        if not js:
            continue
        i0, i1 = int(np.searchsorted(dates_win, str(sd_v), side="left")), int(np.searchsorted(dates_win, str(ed_v), side="right"))
        if i1 > i0:
            v1i, v2i = sw1_id.get(str(v1) if pd.notna(v1) and v1 else "未知", unk1), sw2_id.get(str(v2) if pd.notna(v2) and v2 else "未知", unk2)
            for jm in js:
                sw1_ev[i0:i1, jm] = v1i
                sw2_ev[i0:i1, jm] = v2i

    del osh_r, osh_ff, sw_raw
    gc.collect()
    pre_arr = np.array([pre_dl.get(str(t), 0) for t in tickers], dtype=np.int32)
    dl_mat = pre_arr[None, :] + np.cumsum(ht.astype(np.int32), axis=0)
    return {
        "dates": dates_win, "cutoff": eff_cut, "tickers": tickers, "codes": codes, "bt": bt, "is_20cm": is_20cm,
        "ht": ht, "op_r": op_r, "hi_r": hi_r, "lo_r": lo_r, "cl_r": cl_r, "qf_r": qf_r, "amt_y": amt_y,
        "is_st": is_st, "fmv": fmv, "dl": dl_mat, "live_names": live_names,
        "sw1": sw1_ev, "sw2": sw2_ev, "sw1_names": sw1_names, "sw2_names": sw2_names, "unk1": unk1, "unk2": unk2,
    }


def _compute_s2_desoe(
    ht: np.ndarray, is_st: np.ndarray, r1: np.ndarray, r5: np.ndarray, r20: np.ndarray,
    amt_y: np.ndarray, amt20: np.ndarray, amt20v60: np.ndarray, fmv: np.ndarray,
    ac_ff: np.ndarray, ma20: np.ndarray, zt_ev: np.ndarray, sw2: np.ndarray, unk2: int, k2: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute causal SW2 de-SOE leadership & Part4/Part5 K2 sector arrays over the window."""
    t_len, n_stk = ht.shape
    valid_k = np.zeros((t_len, k2), dtype=bool)
    ex3_r1 = np.full((t_len, k2), np.nan, dtype=np.float64)
    med_r1 = np.full((t_len, k2), np.nan, dtype=np.float64)
    t5a_r1 = np.full((t_len, k2), np.nan, dtype=np.float64)
    ind_amt = np.zeros((t_len, k2), dtype=np.float64)
    pct_ma20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    zt_pct = np.zeros((t_len, k2), dtype=np.float32)
    mkt_amt = np.zeros(t_len, dtype=np.float64)
    k2_r1_ew = np.zeros((t_len, k2), dtype=np.float64)
    k2_sh = np.zeros((t_len, k2), dtype=np.float32)
    k2_lcnt = np.zeros((t_len, k2), dtype=np.int16)
    k2_t5_r20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_t5_pab20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_ew_r5 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_ew_r20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_t5_nliq5 = np.zeros((t_len, k2), dtype=bool)

    for ti in range(t_len):
        ok_b = ht[ti] & (~is_st[ti]) & np.isfinite(r1[ti])
        ok = ok_b & (sw2[ti] >= 0) & (sw2[ti] != unk2) & (sw2[ti] < k2)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        tot_m = float(np.nansum(amt_y[ti, ok_b]) / 1e8)
        mkt_amt[ti] = tot_m
        gs = sw2[ti, idx]
        fmvs = np.nan_to_num(fmv[ti, idx], nan=0.0)
        order = np.lexsort((-fmvs, gs))
        gs_s, cols = gs[order], idx[order]
        brk = np.flatnonzero(gs_s[1:] != gs_s[:-1]) + 1
        ab20_t = np.isfinite(ac_ff[ti]) & np.isfinite(ma20[ti]) & (ac_ff[ti] > ma20[ti])
        for st_i, en_i in zip(np.r_[0, brk], np.r_[brk, len(gs_s)]):
            gid = int(gs_s[st_i])
            cnt = en_i - st_i
            if cnt <= 0:
                continue
            valid_k[ti, gid] = True
            cs = cols[st_i:en_i]
            gr1 = r1[ti, cs].astype(np.float64)
            gam = np.nan_to_num(amt_y[ti, cs].astype(np.float64) / 1e8, nan=0.0)
            ga20 = np.nan_to_num(amt20[ti, cs].astype(np.float64), nan=0.0)
            ex3_r1[ti, gid] = float(np.mean(gr1[min(3, max(0, cnt - 3)) :]))
            med_r1[ti, gid] = float(np.median(gr1))
            k5 = min(5, cnt)
            top5_fmv = np.argpartition(-ga20, k5 - 1)[:k5]
            t5a_r1[ti, gid] = float(np.mean(gr1[top5_fmv]))
            ind_amt[ti, gid] = float(np.sum(gam))
            pct_ma20[ti, gid] = float(np.mean(ab20_t[cs]))
            zt_pct[ti, gid] = float(np.mean(zt_ev[ti, cs]))
            if tot_m > 1.0:
                k2_sh[ti, gid] = float(np.sum(gam) / tot_m)
            k2_r1_ew[ti, gid] = float(np.mean(gr1))
            lc = int(np.sum(ga20 >= 2.0))
            k2_lcnt[ti, gid] = lc
            vr5 = r5[ti, cs][np.isfinite(r5[ti, cs])]
            vr20 = r20[ti, cs][np.isfinite(r20[ti, cs])]
            if len(vr5):
                k2_ew_r5[ti, gid] = float(np.mean(vr5))
            if len(vr20):
                k2_ew_r20[ti, gid] = float(np.mean(vr20))
            ord_a = cs[np.argsort(-ga20, kind="mergesort")][:k5]
            vt5 = r20[ti, ord_a][np.isfinite(r20[ti, ord_a])]
            if len(vt5) and lc >= 5:
                k2_t5_nliq5[ti, gid] = True
                k2_t5_r20[ti, gid] = float(np.mean(vt5))
                m_ab = np.isfinite(ac_ff[ti, ord_a]) & np.isfinite(ma20[ti, ord_a]) & (ma20[ti, ord_a] > 0)
                if m_ab.any():
                    k2_t5_pab20[ti, gid] = float(np.mean(ac_ff[ti, ord_a][m_ab] > ma20[ti, ord_a][m_ab]))

    ind_amt_sh = np.where(mkt_amt[:, None] > 1.0, ind_amt / np.maximum(mkt_amt[:, None], 1.0), 0.0)
    def _comp(r1_k: np.ndarray, w: int) -> np.ndarray:
        lg = np.where(valid_k, np.log1p(np.clip(np.nan_to_num(r1_k, nan=0.0), -0.3, 0.3)), 0.0)
        cs_l = np.vstack([np.zeros((1, k2), dtype=np.float64), np.cumsum(lg, axis=0)])
        cs_c = np.vstack([np.zeros((1, k2), dtype=np.int32), np.cumsum(valid_k.astype(np.int32), axis=0)])
        lo, hi = np.maximum(0, np.arange(1, t_len + 1) - w), np.arange(1, t_len + 1)
        return np.where(valid_k & ((cs_c[hi] - cs_c[lo]) >= max(1, w // 2)), np.expm1(cs_l[hi] - cs_l[lo]), np.nan).astype(np.float32)

    ex3_5, ex3_20 = _comp(ex3_r1, 5), _comp(ex3_r1, 20)
    med_5, med_20 = _comp(med_r1, 5), _comp(med_r1, 20)
    t5a_5, t5a_20 = _comp(t5a_r1, 5), _comp(t5a_r1, 20)
    amt_ma20 = roll_mean(np.where(valid_k, ind_amt.astype(np.float32), np.nan), 20, 10)
    amt_ma60 = roll_mean(np.where(valid_k, ind_amt.astype(np.float32), np.nan), 60, 20)
    sh_5 = roll_mean(np.where(valid_k, ind_amt_sh.astype(np.float32), np.nan), 5, 3)
    sh_60 = roll_mean(np.where(valid_k, ind_amt_sh.astype(np.float32), np.nan), 60, 20)
    a20v60_k = np.where(valid_k & (amt_ma60 > 0), amt_ma20 / np.maximum(amt_ma60, 1e-6), np.nan).astype(np.float32)
    sh_5v60_k = np.where(valid_k & (sh_60 > 0), sh_5 / np.maximum(sh_60, 1e-6), np.nan).astype(np.float32)
    pma20_c5 = np.full((t_len, k2), np.nan, dtype=np.float32)
    pma20_c5[5:] = np.where(valid_k[5:] & valid_k[:-5], pct_ma20[5:] - pct_ma20[:-5], np.nan)
    zt_5d = roll_mean(zt_pct, 5, 3)

    d20_raw = (0.25 * np.nan_to_num(cs_rank_pct_s2(ex3_20, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct_s2(med_20, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct_s2(t5a_20, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct_s2(pct_ma20, valid_k), nan=0.5) + 0.15 * np.nan_to_num(cs_rank_pct_s2(a20v60_k, valid_k), nan=0.5)).astype(np.float32)
    d20_rk = cs_rank_pct_s2(np.where(valid_k & np.isfinite(ex3_20), d20_raw, np.nan).astype(np.float32), valid_k)
    d5_raw = (0.25 * np.nan_to_num(cs_rank_pct_s2(ex3_5, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct_s2(med_5, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct_s2(t5a_5, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct_s2(sh_5v60_k, valid_k), nan=0.5) + 0.15 * np.nan_to_num(cs_rank_pct_s2(pma20_c5, valid_k), nan=0.5)).astype(np.float32)
    d5_rk = cs_rank_pct_s2(np.where(valid_k & np.isfinite(ex3_5), d5_raw, np.nan).astype(np.float32), valid_k)

    k2_t5_rk20 = np.full((t_len, k2), 999, dtype=np.int16)
    for ti in range(t_len):
        ks = np.flatnonzero(k2_t5_nliq5[ti] & np.isfinite(k2_t5_r20[ti]))
        if len(ks):
            for rk, ki in enumerate(ks[np.argsort(-k2_t5_r20[ti, ks], kind="mergesort")], 1):
                k2_t5_rk20[ti, ki] = rk
    return d20_rk, d5_rk, zt_5d, {"k2_r1_ew": k2_r1_ew, "k2_t5_rk20": k2_t5_rk20, "k2_t5_pab20": k2_t5_pab20, "k2_ew_r5": k2_ew_r5, "k2_ew_r20": k2_ew_r20, "k2_sh_5d": sh_5.astype(np.float32)}


def build_v3_env(
    as_of_date: str | None = None,
    win_days: int = 620,
    morning_refresh: bool = False,
    notice_cutoff_ts: str | None = None,
) -> dict:
    """Build complete trailing-window live environment across S1/S2/S3 with strict low Peak RSS."""
    feed_status: dict = {}
    px = _load_price_and_sector_window(as_of_date, win_days, feed_status)
    dates, eff_cut = px["dates"], px["cutoff"]
    tickers, codes, bt, is_20cm = px["tickers"], px["codes"], px["bt"], px["is_20cm"]
    ht, op_r, hi_r, lo_r, cl_r, qf_r, amt_y = px["ht"], px["op_r"], px["hi_r"], px["lo_r"], px["cl_r"], px["qf_r"], px["amt_y"]
    is_st, fmv, dl_mat = px["is_st"], px["fmv"], px["dl"]
    sw1, sw2, sw1_names, sw2_names, unk1, unk2 = px["sw1"], px["sw2"], px["sw1_names"], px["sw2_names"], px["unk1"], px["unk2"]
    live_names = px["live_names"]
    del px
    t_len, n_stk = ht.shape

    ao = (op_r / qf_r).astype(np.float32)
    ah = (hi_r / qf_r).astype(np.float32)
    al = (lo_r / qf_r).astype(np.float32)
    ac = (cl_r / qf_r).astype(np.float32)
    del op_r, hi_r, lo_r, qf_r
    ac_ff = ffill_chunked(np.where(ht & (ac > 0), ac, np.nan))
    prev_ac = np.vstack([np.full((1, n_stk), np.nan, dtype=np.float32), ac_ff[:-1]])
    ah_raw = np.where(ht & np.isfinite(ah) & (ah > 0), ah, np.nan).astype(np.float32)
    ah_u = np.where(ht & np.isfinite(ah) & (ah > 0), ah, ac_ff).astype(np.float32)
    al_u = np.where(ht & np.isfinite(al) & (al > 0), al, ac_ff).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(ht & (prev_ac > 0), ac / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)
        op_ret = np.where(ht & (prev_ac > 0), ao / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)

    up_win = np.array([float(np.mean(r1[ti, ht[ti] & np.isfinite(r1[ti])] > 0)) if np.any(ht[ti] & np.isfinite(r1[ti])) else np.nan for ti in range(t_len)], dtype=np.float64)
    amt_win = np.array([float(np.nansum(amt_y[ti, ht[ti]]) / 1e8) for ti in range(t_len)], dtype=np.float64)
    macro = load_macro_and_policy_schedule(dates, eff_cut, up_win, amt_win, feed_status)

    def _lag(k: int) -> np.ndarray:
        return np.vstack([np.full((k, n_stk), np.nan, dtype=np.float32), ac_ff[:-k]])

    r5 = np.where(ht & (_lag(5) > 0), ac_ff / np.maximum(_lag(5), 1e-6) - 1.0, np.nan).astype(np.float32)
    r20 = np.where(ht & (_lag(20) > 0), ac_ff / np.maximum(_lag(20), 1e-6) - 1.0, np.nan).astype(np.float32)
    r40 = np.where(ht & (_lag(40) > 0), ac_ff / np.maximum(_lag(40), 1e-6) - 1.0, np.nan).astype(np.float32)
    r60 = np.where(ht & (_lag(60) > 0), ac_ff / np.maximum(_lag(60), 1e-6) - 1.0, np.nan).astype(np.float32)

    ma20 = roll_mean(ac_ff, 20, 12)
    ma60 = roll_mean(ac_ff, 60, 30)
    ma20_sl5 = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    ma20_sl5[5:] = ma20[5:] - ma20[:-5]

    hi60_c = roll_max(ac_ff, 60, 20)
    hi60_h = roll_max(ah_u, 60, 1)
    hi120_c = roll_max(ac_ff, 120, 40)
    hi120_h = roll_max(ah_u, 120, 40)
    hi120_p = roll_max(ah_u, 120, 1)
    lo120_p = roll_min(al_u, 120, 1)
    hi180 = roll_max(ah_u, 180, 60)
    lo180 = roll_min(al_u, 180, 60)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd60_s1 = (ac_ff / np.maximum(hi60_c, 1e-6) - 1.0).astype(np.float32)
        dd60_h = (ac_ff / np.maximum(hi60_h, 1e-6) - 1.0).astype(np.float32)
        dd120_s1 = (ac_ff / np.maximum(hi120_c, 1e-6) - 1.0).astype(np.float32)
        dd120_h = (ac_ff / np.maximum(hi120_h, 1e-6) - 1.0).astype(np.float32)
        pos120 = np.where((hi120_p > lo120_p) & np.isfinite(ac_ff), (ac_ff - lo120_p) / np.maximum(hi120_p - lo120_p, 1e-6), np.nan).astype(np.float32)
        pos180 = np.where((hi180 > lo180) & np.isfinite(ac_ff), (ac_ff - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)
        brk180 = np.where((hi180 > 0) & np.isfinite(ac_ff), ac_ff / np.maximum(hi180, 1e-6), np.nan).astype(np.float32)
    del hi60_c, hi60_h, hi120_c, hi120_h, hi120_p, lo120_p, hi180, lo180

    mr40_s1 = roll_max(np.vstack([np.full((15, n_stk), np.nan, dtype=np.float32), r40[:-15]]), 235, 40)
    mr40_s3 = roll_max(r40, 250, 40)
    del r40
    amt_tr = np.where(ht & (amt_y > 0), amt_y, np.nan).astype(np.float32)
    amt_yi_tr = (amt_tr / np.float32(1e8)).astype(np.float32)
    amt20_yi = roll_mean(amt_yi_tr, 20, 10)
    amt60_yi = roll_mean(amt_yi_tr, 60, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        amt20v60 = np.where(amt60_yi > 0, amt20_yi / np.maximum(amt60_yi, 1e-6), np.nan).astype(np.float32)
        amtr20 = np.where(amt20_yi > 0, amt_yi_tr / np.maximum(amt20_yi, 1e-6), np.nan).astype(np.float32)
    amt_med_p = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        amt_med_p[:, c0:c1] = pd.DataFrame(amt_tr[:, c0:c1]).rolling(20, min_periods=10).median().shift(1).to_numpy(np.float32)
    amt_spk = np.where(ht & np.isfinite(amt_med_p), amt_y / np.maximum(amt_med_p, 1.0), np.nan).astype(np.float32)
    upsh1 = np.where(ht, (ah - np.maximum(ao, ac_ff)) / np.maximum(ah - al, 1e-4), np.nan).astype(np.float32)
    ush_s1 = np.where(ht & np.isfinite(ah) & (prev_ac > 0), np.maximum(0.0, ah - np.maximum(ao, ac_ff)) / np.maximum(prev_ac, 1e-6), np.nan).astype(np.float32)
    del amt_tr, amt_yi_tr, amt60_yi, amt_med_p, ah, al, ac, prev_ac

    # S1 Beta 120d
    ok_r = ht & np.isfinite(r1)
    r1_0 = np.where(ok_r, r1, 0.0).astype(np.float32)
    def _beta_reg(r_idx: np.ndarray, cond_extra: np.ndarray, min_p: int) -> np.ndarray:
        ri = r_idx[:, None]
        mc = ok_r & np.isfinite(ri) & cond_extra
        rm = np.where(mc, ri, 0.0).astype(np.float32)
        cnt = roll_sum(mc.astype(np.float32), 120)
        sx, sy = roll_sum(rm, 120), roll_sum(np.where(mc, r1_0, 0.0).astype(np.float32), 120)
        sxx, sxy = roll_sum(rm * rm, 120), roll_sum(rm * r1_0, 120)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx, cxy = sxx / np.maximum(cnt, 1.0) - mx * mx, sxy / np.maximum(cnt, 1.0) - mx * my
        res_b = np.where((cnt >= min_p) & (vx > 1e-7), cxy / np.maximum(vx, 1e-7), np.nan).astype(np.float32)
        del mc, rm, cnt, sx, sy, sxx, sxy, mx, my, vx, cxy
        return res_b
    beta_c3 = _beta_reg(macro["csi300_cc_ret"].astype(np.float32), np.ones_like(ok_r), 30)
    gc.collect()
    beta_st = _beta_reg(macro["star50_cc_ret"].astype(np.float32), macro["star50_cc_ret"][:, None] < 0.0, 8)
    del ok_r, r1_0
    gc.collect()

    lim_ev = np.where(is_st, np.float32(0.05), np.where(is_20cm[None, :], np.float32(0.20), np.float32(0.10)))
    zt_ev = ht & (r1 >= (lim_ev - 0.0025))
    one_zt = ht & (np.abs(ah_u - al_u) <= np.maximum(ah_u * 1e-4, 1e-4)) & (op_ret >= (lim_ev - 0.0025))
    one_dt = ht & (np.abs(ah_u - al_u) <= np.maximum(ah_u * 1e-4, 1e-4)) & (op_ret <= (-lim_ev + 0.0025))
    buyable_day = ht & (~one_zt) & (op_ret < (lim_ev - 0.0025))
    sellable_day = ht & (~one_dt) & (op_ret > (-lim_ev + 0.0025))
    zt_5d_stock = roll_sum(zt_ev.astype(np.float32), 5).astype(np.float32)
    del op_ret, one_dt, lim_ev

    # V6 pure price-volume factors for S3
    px_a = np.where(ht & np.isfinite(amt_y), 0.25 * (ao + ah_u + al_u + ac_ff) * amt_y, 0.0).astype(np.float32)
    amt_n = np.where(ht & np.isfinite(amt_y), amt_y, 0.0).astype(np.float32)
    vwap_20 = roll_sum(px_a, 20) / np.maximum(roll_sum(amt_n, 20), 1.0)
    vw_raw = roll_mean((ac_ff >= vwap_20).astype(np.float32), 20)
    gene_20 = roll_sum((r1 >= 0.065).astype(np.float32), 80)
    wb_raw = np.exp(-((dd120_h + 0.42) ** 2) / (2.0 * 0.14 ** 2)) * (1.0 + 0.2 * np.minimum(gene_20, 6.0))
    e20_raw = is_20cm[None, :].astype(np.float32) * (-dd120_h)
    del px_a, amt_n, vwap_20, gene_20
    gc.collect()

    # Aux feeds
    gov_s1_by_j, gov_nofin = load_gov_all(dates, codes, is_st, eff_cut, feed_status, notice_cutoff_ts=notice_cutoff_ts)
    comm = load_community_matrices(dates, codes, amt_y / np.float32(1e8), fmv, r1, bt, is_20cm, eff_cut, feed_status)
    inst = load_inst_holdings(dates, codes, eff_cut, feed_status)
    em_delta = fetch_em_reports_incremental(eff_cut, feed_status)
    heat = load_sw2_3layer_heat(dates, eff_cut, sw2_names, codes, sw2, em_delta, feed_status)
    us_d = load_us_baskets_r20(dates, eff_cut, feed_status, morning_refresh=morning_refresh)
    us_s4 = load_us_chains_s4(dates, eff_cut, feed_status, morning_refresh=morning_refresh)
    br_ir_s4 = load_broker_and_indrep_s4(dates, eff_cut, codes, sw2, sw2_names, unk2, em_delta, feed_status)
    lhb_t0_lhasa = s2b.load_lhb_t0_lhasa(dates, codes, eff_cut, feed_status)
    s4_kpl_zt = s2b.load_s4_kpl_zt_promo2(dates, codes, eff_cut, feed_status)
    us_s4_thm_ctx = s2b.load_us_s4_thermometer_ctx(eff_cut, win_start=str(dates[0]), allow_live_fetch=morning_refresh)
    gc.collect()

    # S1 SW1/SW2 metrics
    k1, k2 = len(sw1_names), len(sw2_names)
    sw1_amt_sh, sw1_r1 = np.zeros((t_len, k1), np.float32), np.zeros((t_len, k1), np.float32)
    sw2_amt_sh, sw2_r1, sw2_n_liq = np.zeros((t_len, k2), np.float32), np.zeros((t_len, k2), np.float32), np.zeros((t_len, k2), np.int16)
    for ti in range(t_len):
        ok = ht[ti] & (~is_st[ti]) & (dl_mat[ti] >= 60) & np.isfinite(r1[ti])
        if not np.any(ok):
            continue
        amt_t = np.where(ok, np.maximum(amt_y[ti] / 1e8, 0.0), 0.0).astype(np.float64)
        tot_a = float(np.sum(amt_t))
        r1_t = np.where(ok, r1[ti], 0.0).astype(np.float64)
        m1 = ok & (sw1[ti] >= 0) & (sw1[ti] != unk1)
        if np.any(m1) and tot_a > 1.0:
            sw1_amt_sh[ti] = (np.bincount(sw1[ti, m1], weights=amt_t[m1], minlength=k1) / tot_a).astype(np.float32)
            c1_v = np.bincount(sw1[ti, m1], minlength=k1)
            sw1_r1[ti] = np.where(c1_v > 0, np.bincount(sw1[ti, m1], weights=r1_t[m1], minlength=k1) / np.maximum(c1_v, 1), 0.0).astype(np.float32)
        m2 = ok & (sw2[ti] >= 0) & (sw2[ti] != unk2)
        if np.any(m2) and tot_a > 1.0:
            sw2_amt_sh[ti] = (np.bincount(sw2[ti, m2], weights=amt_t[m2], minlength=k2) / tot_a).astype(np.float32)
            c2_v = np.bincount(sw2[ti, m2], minlength=k2)
            sw2_r1[ti] = np.where(c2_v > 0, np.bincount(sw2[ti, m2], weights=r1_t[m2], minlength=k2) / np.maximum(c2_v, 1), 0.0).astype(np.float32)
            m2l = m2 & (amt20_yi[ti] >= 2.0)
            if np.any(m2l):
                sw2_n_liq[ti] = np.bincount(sw2[ti, m2l], minlength=k2).astype(np.int16)

    def _comp_sw(rm: np.ndarray, w: int) -> np.ndarray:
        lg = np.log1p(np.clip(rm.astype(np.float64), -0.3, 0.3))
        cs = np.vstack([np.zeros((1, rm.shape[1]), np.float64), np.cumsum(lg, axis=0)])
        return np.expm1(cs[1:] - cs[np.maximum(0, np.arange(1, t_len + 1) - w)]).astype(np.float32)
    sw1_r5, sw2_r5, sw2_r20 = _comp_sw(sw1_r1, 5), _comp_sw(sw2_r1, 5), _comp_sw(sw2_r1, 20)
    # Exact S1 V3.3 (C_sec_lead_125) SW2 index drawdown & 5d return matching step1_data_and_anatomy.py
    _sw2_r1_64 = sw2_r1.astype(np.float64)
    _sw2_idx = np.ones((t_len, k2), dtype=np.float64) * 100.0
    for _ti in range(1, t_len):
        _sw2_idx[_ti] = _sw2_idx[_ti - 1] * (1.0 + np.clip(_sw2_r1_64[_ti], -0.25, 0.25))
    _sw2_df = pd.DataFrame(_sw2_idx)
    sw2_r5_s1 = (_sw2_df / _sw2_df.shift(5) - 1.0).to_numpy(np.float64)
    _sw2_rmx120 = _sw2_df.rolling(120, min_periods=20).max().to_numpy(np.float64)
    sw2_dd120 = (_sw2_idx / np.maximum(_sw2_rmx120, 1e-6) - 1.0).astype(np.float64)
    del _sw2_r1_64, _sw2_idx, _sw2_df, _sw2_rmx120

    # S2/S3 SW2 desoe + rankings
    d20_rk, d5_rk, zt_5d, k2_aux = _compute_s2_desoe(ht, is_st, r1, r5, r20, amt_y, amt20_yi, amt20v60, fmv, ac_ff, ma20, zt_ev, sw2, unk2, k2)
    del r5, zt_ev
    pool_s2 = ht & (~is_st) & (dl_mat >= 60) & (cl_r >= 1.2) & (amt20_yi >= 2.0)
    elig_s2 = pool_s2 & (~gov_nofin)
    elig_s3 = elig_s2
    elig_v6 = ht & (~is_st) & (~gov_nofin) & (dl_mat >= 120) & (amt20_yi >= 2.0) & (~one_zt) & (cl_r > 1.0)
    hit_w = ((r20 >= 0.25) & (ac_ff > ma60)).astype(np.float32)
    w_cnt = hit_w.copy()
    for kl in range(20, 121, 20):
        w_cnt[kl:] += hit_w[:-kl]
    wave_raw = w_cnt + np.clip(r20 / 0.25, -0.5, 0.95) * 0.4

    us_names = list(US_BASKETS.keys())
    us_to_k = {b: i for i, b in enumerate(us_names)}
    us_tbl = np.column_stack([us_d[bn] for bn in us_names]).astype(np.float32)
    us_idx_sw1 = np.array([us_to_k[SW1_US.get(nm, "US_BROAD")] for nm in sw1_names], dtype=np.int16)
    us_idx_sw2 = np.array([us_to_k[SW2_US[nm]] if nm in SW2_US else -1 for nm in sw2_names], dtype=np.int16)
    us_s4_sw1_cid = np.array([map_sw_to_us_chain_s4(nm, "") for nm in sw1_names], dtype=np.int8)
    us_s4_sw2_cid = np.array([map_sw_to_us_chain_s4("", nm) for nm in sw2_names], dtype=np.int8)

    return {
        "cutoff": eff_cut, "dates": dates, "tickers": tickers, "codes": codes, "bt": bt, "is_20cm": is_20cm,
        "live_names": live_names, "pit_names": load_pit_names(eff_cut), "feed_status": feed_status,
        "sw1": sw1, "sw2": sw2, "sw1_names": sw1_names, "sw2_names": sw2_names, "unk1": unk1, "unk2": unk2,
        "ht": ht, "close_raw": cl_r, "adj_open": ao, "adj_high": ah_u, "ah_raw": ah_raw, "adj_low": al_u, "ac_ff": ac_ff, "ma20": ma20, "ma60": ma60,
        "ma20_sl5": ma20_sl5, "is_st": is_st, "dl": dl_mat, "fmv": fmv, "amt_yi": (amt_y / 1e8).astype(np.float32),
        "amt20_yi": amt20_yi, "amt20v60": amt20v60, "amt_spk": amt_spk, "amtr20": amtr20, "upsh1": upsh1, "ush_s1": ush_s1,
        "r1": r1, "r20": r20, "r60": r60, "dd60_s1": dd60_s1, "dd60_h": dd60_h, "dd120_s1": dd120_s1, "dd120_h": dd120_h, "pos120": pos120, "pos180": pos180, "brk180": brk180,
        "mr40_s1": mr40_s1, "mr40_s3": mr40_s3, "beta_c3": beta_c3, "beta_st": beta_st,
        "buyable_day": buyable_day, "sellable_day": sellable_day, "zt_5d_stock": zt_5d_stock,
        "gov_s1_by_j": gov_s1_by_j, "gov_nofin": gov_nofin, "macro": macro,
        "us_tbl": us_tbl, "us_idx_sw1": us_idx_sw1, "us_idx_sw2": us_idx_sw2,
        "us_s4_sw1_cid": us_s4_sw1_cid, "us_s4_sw2_cid": us_s4_sw2_cid, **us_s4,
        "sw1_amt_sh": sw1_amt_sh, "sw1_r5": sw1_r5, "sw2_amt_sh": sw2_amt_sh, "sw2_r1": sw2_r1, "sw2_r5": sw2_r5, "sw2_r5_s1": sw2_r5_s1, "sw2_dd120": sw2_dd120, "sw2_r20": sw2_r20, "sw2_n_liq": sw2_n_liq,
        "sw2_r5_rk": cs_rank_pct_s2(sw2_r5, np.broadcast_to((np.arange(k2) != unk2)[None, :], (t_len, k2)) & (sw2_n_liq >= 3)),
        "lhb_t0_lhasa": lhb_t0_lhasa, "s4_kpl_zt": s4_kpl_zt, "us_s4_thm_ctx": us_s4_thm_ctx,
        "d20_rk": d20_rk, "d5_rk": d5_rk, "zt_5d": zt_5d, **k2_aux, **heat, **comm, **inst, **br_ir_s4,
        "elig_s2": elig_s2, "elig_s3": elig_s3,
        "rk_wave": cs_rank_pct_s2(wave_raw, pool_s2), "rk_20cm": cs_rank_pct_s2(e20_raw, pool_s2),
        "f_intra_sw2_r20": within_group_rank_pct(r20, sw2, elig_s2, unk2),
        "f_intra_sw2_r60": within_group_rank_pct(r60, sw2, elig_s2, unk2),
        "f_vwap_s20": cs_rank_pct_v6(vw_raw, elig_v6), "d_is_20cm_el": cs_rank_pct_v6(e20_raw, elig_v6), "d_wash_bell": cs_rank_pct_v6(wb_raw, elig_v6),
    }
