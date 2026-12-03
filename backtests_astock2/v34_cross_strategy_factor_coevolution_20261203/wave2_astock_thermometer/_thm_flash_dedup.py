#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_thm_flash_dedup.py — Universal Theme Engine Module 1:
7-day & 20-day Flash News Deduplication + New Increment vs Rehash vs Zero-News.
Strictly separates EOD (<= T 14:45:00) from T+1 09:25 Open (<= T+1 09:25:00).
SQLite opened strictly mode=ro. Zero yfinance (D12).
"""
from __future__ import annotations

import bisect
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
FLASH_DB = SIM / "data/flash_news_5y_pit.db"
FLASH_DELTA_PQ = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet"

RECAP_RE = re.compile(r"(涨停复盘|今日涨停|涨停股|龙虎榜|异常波动|异动公告|连板|封板|主力资金|资金流向|融资融券|收盘点评)")
DENIAL_RE = re.compile(r"(暂未涉及|不涉及|未开展|澄清公告|不属实|无相关业务|无合作|未生产|未供货)")
GEO_NOISE = {
    "上海", "深圳", "浙江", "北京", "湖南", "福建", "江苏", "广东", "成都", "重庆", "海南",
    "新疆", "西藏", "四川", "湖北", "河南", "河北", "山东", "山西", "安徽", "江西", "广西",
    "环保", "物流", "零售", "教育", "农业", "旅游", "医药", "化工", "电力", "汽车", "银行",
    "证券", "保险", "消费", "地产", "水泥", "煤炭", "钢铁", "建筑", "通信", "电子", "传媒",
}
SAFE_2CHAR_THEMES = {
    "5G", "6G", "算力", "芯片", "光伏", "储能", "锂矿", "军工", "液冷", "核电",
    "黄金", "白银", "稀土", "制氢", "氢能", "铜箔", "靶材", "风电", "短剧", "低空",
}


def _text_sig(txt: str) -> frozenset[int]:
    clean = re.sub(r"[\s\W_]+", "", txt[:320])
    if len(clean) < 4:
        return frozenset()
    step = 1 if len(clean) <= 60 else 2
    grams = {((ord(clean[i]) & 0xFFFF) << 16) | (ord(clean[i + 1]) & 0xFFFF) for i in range(0, len(clean) - 1, step)}
    if len(grams) > 28:
        grams = frozenset(sorted(grams)[:28])
    return frozenset(grams)


def _jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return (inter / float(len(a) + len(b) - inter)) if inter else 0.0


def _dedup_and_novel(items_24h: list, items_7d: list) -> tuple[int, int, int, int]:
    dedup = []
    for dt, sig, is_rec, is_den in items_24h:
        if all(_jaccard(sig, d_sig) < 0.45 for _, d_sig, _, _ in dedup):
            dedup.append((dt, sig, is_rec, is_den))
    novel_all, novel_cat, novel_den = 0, 0, 0
    sigs_7d = [s for _, s, _, _ in items_7d]
    for _, sig, is_rec, is_den in dedup:
        if all(_jaccard(sig, s7) < 0.40 for s7 in sigs_7d):
            novel_all += 1
            if is_den:
                novel_den += 1
            elif not is_rec:
                novel_cat += 1
    return len(dedup), novel_all, novel_cat, novel_den


def load_flash_daily_avail(dates: np.ndarray, end_cutoff: str) -> np.ndarray:
    """Strictly causal availability flag: >=50 flash msgs in [t-4..t] up to T 14:45."""
    conn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT substr(pub_datetime_cst,1,10) AS d, COUNT(*) FROM flash_news "
        "WHERE pub_datetime_cst >= '2020-12-10 00:00:00' AND pub_datetime_cst <= ? "
        "GROUP BY 1",
        (f"{end_cutoff} 15:00:00",),
    ).fetchall()
    conn.close()
    cnt_map = {str(d): int(c) for d, c in rows if d}
    if end_cutoff > "2026-11-11" and FLASH_DELTA_PQ.exists():
        fl_d = pd.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst"])
        pdt_s = fl_d["pub_datetime_cst"].astype(str)
        mask_d = (pdt_s > "2026-11-11 21:49:05") & (pdt_s <= f"{end_cutoff} 15:00:00")
        for d_s, grp_c in pdt_s.loc[mask_d].str[:10].value_counts().items():
            cnt_map[str(d_s)] = cnt_map.get(str(d_s), 0) + int(grp_c)
    arr = np.array([cnt_map.get(str(d), 0) for d in dates], dtype=np.int32)
    r5 = pd.Series(arr).rolling(5, min_periods=1).sum().to_numpy(np.int32)
    return (r5 >= 50).astype(np.int8)


def scan_flash_hits_for_keywords(
    stock_kws: set[str],
    theme_kws: set[str],
    end_cutoff: str,
) -> tuple[dict[str, list], dict[str, list], dict[str, list[str]], dict[str, list[str]]]:
    """C Aho-Corasick scan over flash_news <= end_cutoff 15:00:00 for target keywords."""
    import ctypes
    t0 = time.time()
    stk_clean = sorted({k for k in stock_kws if len(k) >= 3})
    thm_clean = sorted({
        t for t in theme_kws
        if t and t not in GEO_NOISE and (len(t) >= 3 or t in SAFE_2CHAR_THEMES)
    })
    stk_set = set(stk_clean)
    thm_set = set(thm_clean)
    all_kws = sorted(stk_set | thm_set)

    stk_hits: dict[str, list[tuple[str, frozenset[int], bool, bool]]] = defaultdict(list)
    thm_hits: dict[str, list[tuple[str, frozenset[int], bool, bool]]] = defaultdict(list)
    if not all_kws or not FLASH_DB.exists():
        return stk_hits, thm_hits, {}, {}

    so_path = SIM / "backtests_astock2/v4_wave0_data_builders/_ac_fast.so"
    lib = ctypes.CDLL(str(so_path))
    lib.ac_create.argtypes = [ctypes.c_int32]; lib.ac_create.restype = ctypes.c_void_p
    lib.ac_add_pattern.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]; lib.ac_add_pattern.restype = ctypes.c_int32
    lib.ac_build.argtypes = [ctypes.c_void_p]; lib.ac_build.restype = ctypes.c_int32
    lib.ac_scan_unique.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]; lib.ac_scan_unique.restype = ctypes.c_int32
    lib.ac_free.argtypes = [ctypes.c_void_p]

    ac = lib.ac_create(len(all_kws) + 4)
    for pid, kw in enumerate(all_kws):
        kb = kw.encode("utf-8")
        lib.ac_add_pattern(ac, kb, len(kb), pid, 0)
    lib.ac_build(ac)
    out_buf = (ctypes.c_int32 * 512)()
    scan_fn = lib.ac_scan_unique

    def _ingest_row(dt_str: str, title: Any, content: Any) -> None:
        txt = f"{title or ''} {content or ''}"
        b = txt[:500].encode("utf-8", errors="ignore")
        nh = scan_fn(ac, b, len(b), out_buf, 512)
        if nh > 0:
            sig = _text_sig(txt)
            is_rec = bool(RECAP_RE.search(txt))
            is_den = bool(DENIAL_RE.search(txt))
            for k_i in range(nh):
                kw = all_kws[out_buf[k_i]]
                if kw in stk_set:
                    stk_hits[kw].append((dt_str, sig, is_rec, is_den))
                if kw in thm_set:
                    thm_hits[kw].append((dt_str, sig, is_rec, is_den))

    conn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    cur = conn.execute(
        "SELECT pub_datetime_cst, title, content FROM flash_news "
        "WHERE pub_datetime_cst >= '2020-12-10 00:00:00' AND pub_datetime_cst <= ? "
        "ORDER BY pub_datetime_cst",
        (f"{end_cutoff} 15:00:00",),
    )
    for dt_str, title, content in cur:
        _ingest_row(dt_str, title, content)
    conn.close()
    if end_cutoff > "2026-11-11" and FLASH_DELTA_PQ.exists():
        fl_d = pd.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst", "title", "content"])
        pdt_s = fl_d["pub_datetime_cst"].astype(str)
        fl_d = fl_d[(pdt_s > "2026-11-11 21:49:05") & (pdt_s <= f"{end_cutoff} 15:00:00")].sort_values("pub_datetime_cst")
        for r_d in fl_d.itertuples(index=False):
            _ingest_row(str(r_d.pub_datetime_cst), r_d.title, r_d.content)
    lib.ac_free(ac)
    stk_dts = {k: [x[0] for x in v] for k, v in stk_hits.items()}
    thm_dts = {k: [x[0] for x in v] for k, v in thm_hits.items()}
    print(f"[_thm_flash_dedup] C-AC scanned flash_news (cutoff={end_cutoff}, {len(stk_clean)} stk, {len(thm_clean)} thm) in {time.time()-t0:.1f}s", flush=True)
    return stk_hits, thm_hits, stk_dts, thm_dts


def compute_flash_features_dual_ts(
    names_clean: list[str],
    primary_themes: list[str],
    t0_dates: list[str],
    t1_dates: list[str],
    dates: np.ndarray,
    d2i: dict[str, int],
    flash_avail_arr: np.ndarray,
    end_cutoff: str,
) -> dict[str, np.ndarray]:
    """Compute strictly separated EOD (<= T 14:45) and T+1 Open (<= T+1 09:25) flash dedup features."""
    stk_kws = {nm for nm in names_clean if nm}
    thm_kws = {th for th in primary_themes if th}
    stk_hits, thm_hits, stk_dts, thm_dts = scan_flash_hits_for_keywords(stk_kws, thm_kws, end_cutoff)

    def _slice(hmap, dmap, key, lo_s, hi_s):
        arr = hmap.get(key)
        if not arr:
            return []
        dts = dmap[key]
        return arr[bisect.bisect_right(dts, lo_s) : bisect.bisect_right(dts, hi_s)]

    stk_cache: dict[tuple[str, str, str], tuple[int, int, int, int, int, int]] = {}
    thm_cache: dict[tuple[str, str, str], tuple[int, int, int, int, int, int]] = {}

    def _eval_stk(cn: str, hi_s: str, lo24: str, lo7: str, lo20: str, mode_k: str):
        ck = (cn, hi_s, mode_k)
        if ck in stk_cache:
            return stk_cache[ck]
        if not cn or cn not in stk_hits:
            val = (0, 0, 0, 0, 0, 0)
            stk_cache[ck] = val
            return val
        s24 = _slice(stk_hits, stk_dts, cn, lo24, hi_s)
        s7 = _slice(stk_hits, stk_dts, cn, lo7, lo24)
        s20 = _slice(stk_hits, stk_dts, cn, lo20, lo24)
        d_cnt, nov, cat, den = _dedup_and_novel(s24, s7) if s24 else (0, 0, 0, 0)
        d7 = len({x[0][:10] for x in s7}) if s7 else 0
        d20 = len({x[0][:10] for x in s20}) if s20 else 0
        val = (d_cnt, nov, cat, den, d7, d20)
        stk_cache[ck] = val
        return val

    def _eval_thm(th: str, hi_s: str, lo24: str, lo7: str, lo20: str, mode_k: str):
        ck = (th, hi_s, mode_k)
        if ck in thm_cache:
            return thm_cache[ck]
        if not th or th not in thm_hits:
            val = (0, 0, 0, 0, 0, 0)
            thm_cache[ck] = val
            return val
        t24 = _slice(thm_hits, thm_dts, th, lo24, hi_s)
        t7 = _slice(thm_hits, thm_dts, th, lo7, lo24)
        t20 = _slice(thm_hits, thm_dts, th, lo20, lo24)
        d_cnt, nov, cat, _ = _dedup_and_novel(t24, t7) if t24 else (0, 0, 0, 0)
        d7 = len({x[0][:10] for x in t7}) if t7 else 0
        d20 = len({x[0][:10] for x in t20}) if t20 else 0
        val = (d_cnt, nov, cat, d7, len(t7), d20)
        thm_cache[ck] = val
        return val

    n = len(t0_dates)
    out = {k: np.zeros(n, dtype=np.float32) for k in (
        "thm_fn_avail", "thm_fn_stk_24h_dedup", "thm_fn_stk_24h_novel", "thm_fn_stk_24h_cat_novel",
        "thm_fn_stk_24h_denial", "thm_fn_stk_7d_days", "thm_fn_stk_20d_days",
        "thm_fn_thm_24h_novel", "thm_fn_thm_24h_cat_novel", "thm_fn_thm_7d_days", "thm_fn_thm_20d_days",
        "thm_fn_fresh_burst", "thm_fn_stale_rehash", "thm_fn_zero_news",
        "t1o_fn_avail", "t1o_fn_stk_24h_novel", "t1o_fn_stk_24h_cat_novel", "t1o_fn_stk_24h_denial",
        "t1o_fn_stk_on_novel", "t1o_fn_thm_24h_novel",
        "t1o_fn_fresh_burst", "t1o_fn_stale_rehash", "t1o_fn_zero_news",
    )}

    for i in range(n):
        t0_d = t0_dates[i]
        ti0 = d2i.get(t0_d, -1)
        if ti0 < 0:
            continue
        av0 = int(flash_avail_arr[ti0])
        out["thm_fn_avail"][i] = float(av0)
        cn = names_clean[i]
        th = primary_themes[i]
        if av0 == 1:
            ptd = str(dates[ti0 - 1]) if ti0 > 0 else (datetime.strptime(t0_d, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
            dt_0 = datetime.strptime(t0_d, "%Y-%m-%d")
            hi0, lo24_0 = f"{t0_d} 14:45:00", f"{ptd} 14:45:00"
            lo7_0 = (dt_0 - timedelta(days=8)).strftime("%Y-%m-%d 00:00:00")
            lo20_0 = (dt_0 - timedelta(days=21)).strftime("%Y-%m-%d 00:00:00")
            s_d, s_nov, s_cat, s_den, s7d, s20d = _eval_stk(cn, hi0, lo24_0, lo7_0, lo20_0, "EOD")
            t_d, t_nov, t_cat, t7d, t7cnt, t20d = _eval_thm(th, hi0, lo24_0, lo7_0, lo20_0, "EOD")
            out["thm_fn_stk_24h_dedup"][i] = s_d; out["thm_fn_stk_24h_novel"][i] = s_nov
            out["thm_fn_stk_24h_cat_novel"][i] = s_cat; out["thm_fn_stk_24h_denial"][i] = s_den
            out["thm_fn_stk_7d_days"][i] = s7d; out["thm_fn_stk_20d_days"][i] = s20d
            out["thm_fn_thm_24h_novel"][i] = t_nov; out["thm_fn_thm_24h_cat_novel"][i] = t_cat
            out["thm_fn_thm_7d_days"][i] = t7d; out["thm_fn_thm_20d_days"][i] = t20d
            if (s_cat >= 1 and s7d <= 2) or (s_nov >= 1 and s_den == 0 and s7d <= 1) or (t_cat >= 2 and t_d > (t7cnt / 7.0) * 1.5 and t7d <= 3):
                out["thm_fn_fresh_burst"][i] = 1.0
            elif s7d >= 3 or (s_d >= 1 and s_nov == 0) or t7d >= 4 or (t20d >= 12 and s_cat == 0):
                out["thm_fn_stale_rehash"][i] = 1.0
            elif s_d == 0 and t_nov == 0:
                out["thm_fn_zero_news"][i] = 1.0

        t1_d = t1_dates[i]
        ti1 = d2i.get(t1_d, -1)
        if ti1 >= 0 and flash_avail_arr[ti1] == 1:
            out["t1o_fn_avail"][i] = 1.0
            dt_1 = datetime.strptime(t1_d, "%Y-%m-%d")
            hi1, lo24_1, lo_on = f"{t1_d} 09:25:00", f"{t0_d} 09:25:00", f"{t0_d} 15:00:00"
            lo7_1 = (dt_1 - timedelta(days=8)).strftime("%Y-%m-%d 00:00:00")
            lo20_1 = (dt_1 - timedelta(days=21)).strftime("%Y-%m-%d 00:00:00")
            s_d1, s_nov1, s_cat1, s_den1, s7d1, _ = _eval_stk(cn, hi1, lo24_1, lo7_1, lo20_1, "T1O")
            _, s_on_nov, _, _, _, _ = _eval_stk(cn, hi1, lo_on, lo7_1, lo20_1, "ON")
            t_d1, t_nov1, t_cat1, t7d1, t7cnt1, t20d1 = _eval_thm(th, hi1, lo24_1, lo7_1, lo20_1, "T1O")
            out["t1o_fn_stk_24h_novel"][i] = s_nov1; out["t1o_fn_stk_24h_cat_novel"][i] = s_cat1
            out["t1o_fn_stk_24h_denial"][i] = s_den1; out["t1o_fn_stk_on_novel"][i] = s_on_nov
            out["t1o_fn_thm_24h_novel"][i] = t_nov1
            if (s_cat1 >= 1 and s7d1 <= 2) or (s_nov1 >= 1 and s_den1 == 0 and s7d1 <= 1) or (t_cat1 >= 2 and t_d1 > (t7cnt1 / 7.0) * 1.5 and t7d1 <= 3):
                out["t1o_fn_fresh_burst"][i] = 1.0
            elif s7d1 >= 3 or (s_d1 >= 1 and s_nov1 == 0) or t7d1 >= 4 or (t20d1 >= 12 and s_cat1 == 0):
                out["t1o_fn_stale_rehash"][i] = 1.0
            elif s_d1 == 0 and t_nov1 == 0:
                out["t1o_fn_zero_news"][i] = 1.0

    return out
