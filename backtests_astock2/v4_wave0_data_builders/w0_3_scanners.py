#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
W0-3 Streaming Subprocess Scanners (Stages 0-3).
Strictly zero yfinance / zero akshare, mode=ro SQLite URIs, < 1.8 GB RSS per process.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import gc
import json
import re
import resource
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

BUILDER_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v4_wave0_data_builders")
if str(BUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(BUILDER_DIR))

import w0_3_theme_dictionary as td

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
CACHE_DIR = Path("/tmp/w0_3_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RE_GOLD = re.compile(r"黄金(?!周|时代|时段|时间|法则|分割|期|交叉)")
RE_CODE6_STRICT = re.compile(r"(?<![\dA-Za-z])((?:00|30|60|68|92|83|87|43)\d{4})(?=\.(?:SZ|SH|BJ)|[）\)])")


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0, 1)


def check_mem_guard(stage: str, limit_mb: float = 1750.0) -> None:
    mb = rss_mb()
    print(f"[MEM] {stage}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb} MB at {stage}")


def sqlite_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def tag_for_cutoff(cutoff: str) -> str:
    return f"cut_{cutoff.replace('-', '')}"


def map_pub_dt_to_idx(pub_arr: np.ndarray, cal_dates: np.ndarray, hhmmss: str) -> np.ndarray:
    """Map pub_datetime_cst array strictly by < T hhmmss -> T, else -> next trading day > D."""
    n = len(pub_arr)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    s = pd.Series(pub_arr, dtype="string").fillna("")
    d_part = s.str.slice(0, 10).to_numpy(dtype=str)
    t_part = s.str.slice(11, 19).fillna("00:00:00").to_numpy(dtype=str)
    t_part = np.where(np.char.str_len(t_part) < 5, "00:00:00", t_part)
    pos_left = np.searchsorted(cal_dates, d_part, side="left")
    pos_right = np.searchsorted(cal_dates, d_part, side="right")
    n_cal = len(cal_dates)
    is_trd = (pos_left < n_cal) & (cal_dates[np.minimum(pos_left, n_cal - 1)] == d_part)
    before_cut = t_part < hhmmss
    return np.where(is_trd & before_cut, pos_left, pos_right).astype(np.int32)


def load_ac_library():
    so_path = BUILDER_DIR / "_ac_fast.so"
    lib = ctypes.CDLL(str(so_path))
    lib.ac_create.argtypes = [ctypes.c_int32]
    lib.ac_create.restype = ctypes.c_void_p
    lib.ac_add_pattern.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.ac_add_pattern.restype = ctypes.c_int32
    lib.ac_build.argtypes = [ctypes.c_void_p]
    lib.ac_build.restype = ctypes.c_int32
    lib.ac_scan_unique.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    lib.ac_scan_unique.restype = ctypes.c_int32
    lib.ac_free.argtypes = [ctypes.c_void_p]
    return lib


def build_ac_matcher(include_sw2_terms: bool, cutoff: str, valid_codes: set[str], sw2_list: list[str], include_stock_names: bool = True):
    """Build C Aho-Corasick automaton and pattern metadata table."""
    lib = load_ac_library()
    term_subs: Dict[str, List[int]] = defaultdict(list)
    for idx, (_tid, _tn, _s1, terms) in enumerate(td.SUB_THEME_DEFS):
        for t in terms:
            if not t.startswith("RAW:"):
                term_subs[t].append(idx)

    term_sw2s: Dict[str, List[int]] = defaultdict(list)
    name_info: Dict[str, Tuple[str, str]] = {}
    if include_sw2_terms:
        sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
        for s2, terms in td.SW2_EXPLICIT_TERMS.items():
            s2_idx = sw2_to_idx[s2]
            for t in terms:
                if not t.startswith("RAW:"):
                    term_sw2s[t].append(s2_idx)
        if include_stock_names and valid_codes:
            name_info, _ = td.build_pit_stock_name_index(cutoff, valid_codes)

    all_pats = sorted(set(term_subs.keys()) | set(term_sw2s.keys()) | set(name_info.keys()))
    ac = lib.ac_create(len(all_pats) + 4)
    pat_meta = []
    for pid, w in enumerate(all_pats):
        wb = w.encode("utf-8")
        is_ascii = 1 if re.fullmatch(r"[A-Za-z0-9\-\+\./ ]+", w) else 0
        if lib.ac_add_pattern(ac, wb, len(wb), pid, is_ascii) != 0:
            raise RuntimeError(f"ac_add_pattern failed for {w}")
        pat_meta.append((tuple(term_subs.get(w, ())), tuple(term_sw2s.get(w, ())), name_info.get(w)))
    if lib.ac_build(ac) != 0:
        raise RuntimeError("ac_build failed")
    return lib, ac, pat_meta


def stage0_calendar_and_sw2_returns(cutoff: str, tag: str) -> None:
    """Build exact trading calendar (2020-07-01..cutoff) and equal-weighted SW2 daily returns (< 450 MB RSS)."""
    import pyarrow.compute as pc

    t0 = time.time()
    sw2_list, _sw2_to_sw1, hist = td.load_pit_sw2_table(cutoff)
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}

    # Convert PIT SW2 history to compact int32 epoch-days lookup per integer stock code
    def date_to_epoch_day(ds: str) -> int:
        return int(np.datetime64(ds, "D").astype("int64"))

    hist_int: Dict[int, List[Tuple[int, int]]] = {}
    for c6, entries in hist.items():
        if c6.isdigit():
            hist_int[int(c6)] = [(date_to_epoch_day(sd), sw2_to_idx[s2]) for sd, s2 in entries]

    min_ts = pa.scalar(pd.Timestamp("2020-06-15"), type=pa.timestamp("ns"))
    max_ts = pa.scalar(pd.Timestamp(cutoff), type=pa.timestamp("ns"))
    start_20200701_day = date_to_epoch_day("2020-07-01")

    day_parts = []
    c6_parts = []
    adj_parts = []
    vol_parts = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close", "volume"]):
            mask = pc.and_(pc.greater_equal(batch["date"], min_ts), pc.less_equal(batch["date"], max_ts))
            fb = batch.filter(mask)
            if fb.num_rows == 0:
                continue
            d_i32 = pc.divide(pc.cast(fb["date"], pa.int64()), 86_400_000_000_000).to_numpy(zero_copy_only=False).astype(np.int32)
            t_arr = pc.utf8_slice_codeunits(fb["ticker"], 0, 6).to_numpy(zero_copy_only=False)
            c_i32 = np.array([int(x) if (x and x.isdigit()) else -1 for x in t_arr], dtype=np.int32)
            adj = fb["adj_close"].to_numpy(zero_copy_only=False).astype(np.float64)
            vol = fb["volume"].to_numpy(zero_copy_only=False).astype(np.float32)
            keep = c_i32 >= 0
            day_parts.append(d_i32[keep])
            c6_parts.append(c_i32[keep])
            adj_parts.append(adj[keep])
            vol_parts.append(vol[keep])
            del fb, d_i32, t_arr, c_i32, adj, vol
            pa.default_memory_pool().release_unused()

    day_arr = np.concatenate(day_parts)
    c6_arr = np.concatenate(c6_parts)
    adj_arr = np.concatenate(adj_parts)
    vol_arr = np.concatenate(vol_parts)
    del day_parts, c6_parts, adj_parts, vol_parts
    gc.collect()

    # Sort by (c6, day) via compact uint64 key: avoids tuple/lexsort overhead
    sort_key = (c6_arr.astype(np.uint64) << 32) | (day_arr.astype(np.uint32).astype(np.uint64))
    order = np.argsort(sort_key, kind="mergesort")
    del sort_key
    day_arr = day_arr[order]
    c6_arr = c6_arr[order]
    adj_arr = adj_arr[order]
    vol_arr = vol_arr[order]
    del order
    gc.collect()

    # Deduplicate (c6, day) keeping first (a_daily before a_delisted)
    dup = np.empty(len(day_arr), dtype=bool)
    dup[0] = False
    dup[1:] = (c6_arr[1:] == c6_arr[:-1]) & (day_arr[1:] == day_arr[:-1])
    if np.any(dup):
        keep = ~dup
        day_arr = day_arr[keep]
        c6_arr = c6_arr[keep]
        adj_arr = adj_arr[keep]
        vol_arr = vol_arr[keep]
    del dup

    unique_days = np.sort(np.unique(day_arr[day_arr >= start_20200701_day]))
    cal_dates = np.array([str(np.datetime64(int(d), "D")) for d in unique_days], dtype=str)
    day_to_di = {int(d): i for i, d in enumerate(unique_days)}

    # Vectorized close-to-close return
    n = len(day_arr)
    ok_ret = np.zeros(n, dtype=bool)
    ok_ret[1:] = (
        (c6_arr[1:] == c6_arr[:-1])
        & (day_arr[1:] >= start_20200701_day)
        & (vol_arr[1:] > 0)
        & (vol_arr[:-1] > 0)
        & (adj_arr[:-1] > 0)
        & (adj_arr[1:] > 0)
        & np.isfinite(adj_arr[:-1])
        & np.isfinite(adj_arr[1:])
    )
    ret1 = np.zeros(n, dtype=np.float32)
    ret1[ok_ret] = np.clip((adj_arr[ok_ret] / adj_arr[np.where(ok_ret)[0] - 1] - 1.0), -0.35, 0.45).astype(np.float32)
    del adj_arr, vol_arr
    gc.collect()

    # Keep only valid return rows and resolve SW2 per contiguous c6 run (ultra fast, O(N_stocks))
    idx_valid = np.where(ok_ret)[0]
    day_v = day_arr[idx_valid]
    c6_v = c6_arr[idx_valid]
    ret_v = ret1[idx_valid]
    del day_arr, c6_arr, ret1, ok_ret, idx_valid
    gc.collect()

    n_d = len(cal_dates)
    n_sw2 = len(sw2_list)
    sum_ret = np.zeros((n_d, n_sw2), dtype=np.float64)
    cnt_ret = np.zeros((n_d, n_sw2), dtype=np.int32)

    # Vectorized map day_v -> di_v via searchsorted
    di_v = np.searchsorted(unique_days, day_v)
    # Contiguous c6 segments
    splits = np.where(c6_v[1:] != c6_v[:-1])[0] + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(c6_v)]))

    sw2_idx_v = np.full(len(c6_v), -1, dtype=np.int16)
    for s0, e0 in zip(starts, ends):
        c6_num = int(c6_v[s0])
        ents = hist_int.get(c6_num)
        if not ents:
            continue
        if len(ents) == 1:
            sd0, w0 = ents[0]
            seg_d = day_v[s0:e0]
            sw2_idx_v[s0:e0] = np.where(seg_d >= sd0, w0, -1)
        else:
            sds = np.array([e[0] for e in ents], dtype=np.int32)
            wids = np.array([e[1] for e in ents], dtype=np.int16)
            pos = np.searchsorted(sds, day_v[s0:e0], side="right") - 1
            sw2_idx_v[s0:e0] = np.where(pos >= 0, wids[np.maximum(pos, 0)], -1)

    good = sw2_idx_v >= 0
    np.add.at(sum_ret, (di_v[good], sw2_idx_v[good]), ret_v[good])
    np.add.at(cnt_ret, (di_v[good], sw2_idx_v[good]), 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        sw2_ret_1d = np.where(cnt_ret > 0, sum_ret / np.maximum(cnt_ret, 1), np.nan).astype(np.float32)

    np.savez_compressed(
        CACHE_DIR / f"stage0_{tag}.npz",
        cal_dates=cal_dates,
        sw2_list=np.array(sw2_list, dtype=object),
        sw2_ret_1d=sw2_ret_1d,
    )
    check_mem_guard(f"Stage0 ({tag})")
    print(f"[Stage0] cal_dates={n_d} ({cal_dates[0]}..{cal_dates[-1]}) in {time.time()-t0:.1f}s", flush=True)


def stage1_scan_flash_news(cutoff: str, tag: str) -> None:
    """Streaming scan of flash_news_5y_pit.db (< 1.8 GB RSS, 100% pub_datetime_cst PIT)."""
    t0 = time.time()
    s0 = np.load(CACHE_DIR / f"stage0_{tag}.npz", allow_pickle=True)
    cal_dates = s0["cal_dates"].astype(str)
    sw2_list = list(s0["sw2_list"])
    n_d = len(cal_dates)
    n_sub = len(td.SUB_THEME_DEFS)
    n_sw2 = len(sw2_list)

    _sw2_list, _sw2_to_sw1, hist = td.load_pit_sw2_table(cutoff)
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    lib, ac, pat_meta = build_ac_matcher(True, cutoff, set(hist.keys()), sw2_list)
    scan_fn = lib.ac_scan_unique
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub = next(i for i, x in enumerate(td.SUB_THEME_DEFS) if x[0] == "SUB_GOLD_PRECIOUS")
    gold_sw2 = sw2_to_idx["贵金属"]

    sub_eod = np.zeros((n_d, n_sub), dtype=np.int32)
    sub_bmo = np.zeros((n_d, n_sub), dtype=np.int32)
    sub_ov = np.zeros((n_d, n_sub), dtype=np.int32)
    sw2_eod = np.zeros((n_d, n_sw2), dtype=np.int32)
    sw2_bmo = np.zeros((n_d, n_sw2), dtype=np.int32)
    sw2_ov = np.zeros((n_d, n_sw2), dtype=np.int32)
    tot_msgs_eod = np.zeros(n_d, dtype=np.int32)
    tot_msgs_ov = np.zeros(n_d, dtype=np.int32)
    matched_sub_msgs_eod = np.zeros(n_d, dtype=np.int32)
    matched_sw2_msgs_eod = np.zeros(n_d, dtype=np.int32)
    yr_counts: Dict[str, int] = defaultdict(int)
    min_dt = ""
    max_dt = ""

    cf = sqlite_ro(DATA_DIR / "flash_news_5y_pit.db")
    cur = cf.execute(
        "SELECT pub_datetime_cst, title, content FROM flash_news "
        "WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst, 1, 10) <= ?",
        (cutoff,),
    )
    batch = cur.fetchmany(15000)
    while batch:
        pdts = np.array([r[0] or "" for r in batch], dtype=object)
        eod_arr = map_pub_dt_to_idx(pdts, cal_dates, "15:00:00")
        bmo_arr = map_pub_dt_to_idx(pdts, cal_dates, "09:20:00")
        for i, (pdt, title, content) in enumerate(batch):
            if pdt:
                if not min_dt or pdt < min_dt:
                    min_dt = pdt
                if pdt > max_dt:
                    max_dt = pdt
                yr_counts[pdt[:4]] += 1
            ei = int(eod_arr[i])
            bi = int(bmo_arr[i])
            is_ov = (ei == bi) and (ei < n_d)
            if ei < n_d:
                tot_msgs_eod[ei] += 1
            if is_ov:
                tot_msgs_ov[ei] += 1
            if ei >= n_d and bi >= n_d:
                continue

            txt = f"{title or ''}\n{content or ''}"
            b = txt.encode("utf-8", errors="ignore")
            n_hits = scan_fn(ac, b, len(b), out_buf, 512)
            subs: set[int] = set()
            sw2s: set[int] = set()
            d_raw = pdt[:10]
            for k in range(n_hits):
                s_ids, w_ids, sinfo = pat_meta[out_buf[k]]
                if s_ids:
                    subs.update(s_ids)
                if w_ids:
                    sw2s.update(w_ids)
                if sinfo and d_raw >= sinfo[1]:
                    s2 = td.resolve_stock_sw2_asof(hist, sinfo[0], d_raw)
                    if s2:
                        sw2s.add(sw2_to_idx[s2])
            if "黄金" in txt and RE_GOLD.search(txt):
                subs.add(gold_sub)
                sw2s.add(gold_sw2)
            if any(ch in txt for ch in ("(", "（", ".S", ".B")):
                for mc in RE_CODE6_STRICT.finditer(txt):
                    s2 = td.resolve_stock_sw2_asof(hist, mc.group(1), d_raw)
                    if s2:
                        sw2s.add(sw2_to_idx[s2])

            if ei < n_d:
                if subs:
                    matched_sub_msgs_eod[ei] += 1
                    for si in subs:
                        sub_eod[ei, si] += 1
                if sw2s:
                    matched_sw2_msgs_eod[ei] += 1
                    for wi in sw2s:
                        sw2_eod[ei, wi] += 1
            if bi < n_d:
                for si in subs:
                    sub_bmo[bi, si] += 1
                for wi in sw2s:
                    sw2_bmo[bi, wi] += 1
            if is_ov:
                for si in subs:
                    sub_ov[ei, si] += 1
                for wi in sw2s:
                    sw2_ov[ei, wi] += 1
        batch = cur.fetchmany(15000)

    cf.close()
    lib.ac_free(ac)

    np.savez_compressed(
        CACHE_DIR / f"stage1_flash_{tag}.npz",
        sub_eod=sub_eod, sub_bmo=sub_bmo, sub_ov=sub_ov,
        sw2_eod=sw2_eod, sw2_bmo=sw2_bmo, sw2_ov=sw2_ov,
        tot_msgs_eod=tot_msgs_eod, tot_msgs_ov=tot_msgs_ov,
        matched_sub_msgs_eod=matched_sub_msgs_eod, matched_sw2_msgs_eod=matched_sw2_msgs_eod,
        meta_json=np.array([json.dumps({"min_dt": min_dt, "max_dt": max_dt, "yr_counts": dict(yr_counts)})], dtype=object),
    )
    check_mem_guard(f"Stage1 Flash ({tag})")
    print(f"[Stage1 Flash] rows={sum(yr_counts.values()):,}, {min_dt}..{max_dt} in {time.time()-t0:.1f}s", flush=True)


def stage2_scan_ir_qa(cutoff: str, tag: str) -> None:
    """Streaming scan of cninfo_ir_qa_5y_pit.db (< 1.8 GB RSS, 100% pub_datetime_cst PIT)."""
    t0 = time.time()
    s0 = np.load(CACHE_DIR / f"stage0_{tag}.npz", allow_pickle=True)
    cal_dates = s0["cal_dates"].astype(str)
    sw2_list = list(s0["sw2_list"])
    n_d = len(cal_dates)
    n_sub = len(td.SUB_THEME_DEFS)
    n_sw2 = len(sw2_list)

    _sw2_list, _sw2_to_sw1, hist = td.load_pit_sw2_table(cutoff)
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    lib, ac, pat_meta = build_ac_matcher(False, cutoff, set(), sw2_list)
    scan_fn = lib.ac_scan_unique
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub = next(i for i, x in enumerate(td.SUB_THEME_DEFS) if x[0] == "SUB_GOLD_PRECIOUS")

    sub_eod = np.zeros((n_d, n_sub), dtype=np.int32)
    sub_ov = np.zeros((n_d, n_sub), dtype=np.int32)
    sw2_eod = np.zeros((n_d, n_sw2), dtype=np.int32)
    sw2_ov = np.zeros((n_d, n_sw2), dtype=np.int32)
    tot_msgs_eod = np.zeros(n_d, dtype=np.int32)
    yr_counts: Dict[str, int] = defaultdict(int)
    min_dt = ""
    max_dt = ""

    ci = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = ci.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
        "WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst, 1, 10) <= ?",
        (cutoff,),
    )
    batch = cur.fetchmany(2000)
    while batch:
        pdts = np.array([r[1] or "" for r in batch], dtype=object)
        eod_arr = map_pub_dt_to_idx(pdts, cal_dates, "15:00:00")
        bmo_arr = map_pub_dt_to_idx(pdts, cal_dates, "09:20:00")
        for i, (code, pdt, title, full_text) in enumerate(batch):
            if pdt:
                if not min_dt or pdt < min_dt:
                    min_dt = pdt
                if pdt > max_dt:
                    max_dt = pdt
                yr_counts[pdt[:4]] += 1
            ei = int(eod_arr[i])
            bi = int(bmo_arr[i])
            if ei >= n_d:
                continue
            is_ov = (ei == bi)
            tot_msgs_eod[ei] += 1

            c6 = str(code or "").zfill(6)
            d_eff = cal_dates[ei]
            s2 = td.resolve_stock_sw2_asof(hist, c6, d_eff)
            if s2:
                wi = sw2_to_idx[s2]
                sw2_eod[ei, wi] += 1
                if is_ov:
                    sw2_ov[ei, wi] += 1

            txt = f"{title or ''}\n{full_text or ''}"
            b = txt.encode("utf-8", errors="ignore")
            n_hits = scan_fn(ac, b, len(b), out_buf, 512)
            subs: set[int] = set()
            for k in range(n_hits):
                s_ids = pat_meta[out_buf[k]][0]
                if s_ids:
                    subs.update(s_ids)
            if "黄金" in txt and RE_GOLD.search(txt):
                subs.add(gold_sub)
            for si in subs:
                sub_eod[ei, si] += 1
                if is_ov:
                    sub_ov[ei, si] += 1
        batch = cur.fetchmany(2000)

    ci.close()
    lib.ac_free(ac)

    np.savez_compressed(
        CACHE_DIR / f"stage2_ir_{tag}.npz",
        sub_eod=sub_eod, sub_ov=sub_ov,
        sw2_eod=sw2_eod, sw2_ov=sw2_ov,
        tot_msgs_eod=tot_msgs_eod,
        meta_json=np.array([json.dumps({"min_dt": min_dt, "max_dt": max_dt, "yr_counts": dict(yr_counts)})], dtype=object),
    )
    check_mem_guard(f"Stage2 IR ({tag})")
    print(f"[Stage2 IR] rows={sum(yr_counts.values()):,}, {min_dt}..{max_dt} in {time.time()-t0:.1f}s", flush=True)


def stage3_scan_retail(cutoff: str, tag: str) -> None:
    """Streaming scan of xueqiu_posts, guba_posts (7.5M), and community_posts with breadth tracking."""
    t0 = time.time()
    s0 = np.load(CACHE_DIR / f"stage0_{tag}.npz", allow_pickle=True)
    cal_dates = s0["cal_dates"].astype(str)
    sw2_list = list(s0["sw2_list"])
    n_d = len(cal_dates)
    n_sub = len(td.SUB_THEME_DEFS)
    n_sw2 = len(sw2_list)

    _sw2_list, _sw2_to_sw1, hist = td.load_pit_sw2_table(cutoff)
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    lib, ac, pat_meta = build_ac_matcher(False, cutoff, set(), sw2_list)
    scan_fn = lib.ac_scan_unique
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub = next(i for i, x in enumerate(td.SUB_THEME_DEFS) if x[0] == "SUB_GOLD_PRECIOUS")

    out_arrays = {}
    meta = {}

    def scan_source(src_key: str, db_path: Path, sql: str, batch_size: int):
        ts = time.time()
        sub_cnt = np.zeros((n_d, n_sub), dtype=np.int32)
        sw2_cnt = np.zeros((n_d, n_sw2), dtype=np.int32)
        posts_per_day = np.zeros(n_d, dtype=np.int32)
        codes_per_day: List[set[str]] = [set() for _ in range(n_d)]
        yr_counts: Dict[str, int] = defaultdict(int)
        min_dt = ""; max_dt = ""

        conn = sqlite_ro(db_path)
        cur = conn.execute(sql, (cutoff,))
        batch = cur.fetchmany(batch_size)
        while batch:
            pdts = np.array([r[1] or "" for r in batch], dtype=object)
            eod_arr = map_pub_dt_to_idx(pdts, cal_dates, "15:00:00")
            for i, (code, pdt, text_body) in enumerate(batch):
                if pdt:
                    if not min_dt or pdt < min_dt:
                        min_dt = pdt
                    if pdt > max_dt:
                        max_dt = pdt
                    yr_counts[pdt[:4]] += 1
                ei = int(eod_arr[i])
                if ei >= n_d:
                    continue
                posts_per_day[ei] += 1
                c6 = str(code or "").strip().zfill(6)
                if len(c6) == 6 and c6.isdigit():
                    codes_per_day[ei].add(c6)
                    s2 = td.resolve_stock_sw2_asof(hist, c6, cal_dates[ei])
                    if s2:
                        sw2_cnt[ei, sw2_to_idx[s2]] += 1
                txt = str(text_body or "")
                if len(txt) >= 2:
                    b = txt.encode("utf-8", errors="ignore")
                    n_hits = scan_fn(ac, b, len(b), out_buf, 512)
                    subs: set[int] = set()
                    for k in range(n_hits):
                        s_ids = pat_meta[out_buf[k]][0]
                        if s_ids:
                            subs.update(s_ids)
                    if "黄金" in txt and RE_GOLD.search(txt):
                        subs.add(gold_sub)
                    for si in subs:
                        sub_cnt[ei, si] += 1
            batch = cur.fetchmany(batch_size)
        conn.close()

        # Store daily distinct codes as flatCSR arrays so rolling 20d unique codes are exact and compact
        all_codes = sorted({c for s in codes_per_day for c in s})
        c_to_int = {c: idx for idx, c in enumerate(all_codes)}
        offsets = np.zeros(n_d + 1, dtype=np.int32)
        flat_codes = []
        for di, s in enumerate(codes_per_day):
            offsets[di] = len(flat_codes)
            for c in s:
                flat_codes.append(c_to_int[c])
        offsets[n_d] = len(flat_codes)

        out_arrays[f"{src_key}_sub"] = sub_cnt
        out_arrays[f"{src_key}_sw2"] = sw2_cnt
        out_arrays[f"{src_key}_posts"] = posts_per_day
        out_arrays[f"{src_key}_code_offsets"] = offsets
        out_arrays[f"{src_key}_code_ids"] = np.array(flat_codes, dtype=np.int32)
        meta[src_key] = {"min_dt": min_dt, "max_dt": max_dt, "yr_counts": dict(yr_counts)}
        print(f"  [Retail {src_key}] rows={sum(yr_counts.values()):,}, {min_dt}..{max_dt} in {time.time()-ts:.1f}s | RSS={rss_mb()} MB", flush=True)

    scan_source(
        "xq",
        DATA_DIR / "xueqiu_guba_5y_pit.db",
        "SELECT symbol, created_time_str, text FROM xueqiu_posts "
        "WHERE created_time_str >= '2020-07-01' AND substr(created_time_str, 1, 10) <= ?",
        10000,
    )
    scan_source(
        "gb",
        DATA_DIR / "xueqiu_guba_5y_pit.db",
        "SELECT sec_code, pub_time, title FROM guba_posts "
        "WHERE pub_time >= '2020-07-01' AND substr(pub_time, 1, 10) <= ?",
        30000,
    )
    scan_source(
        "comm",
        DATA_DIR / "astock_community_5y_pit.db",
        "SELECT symbol, pub_datetime_cst, COALESCE(title, '') || '\n' || COALESCE(text, '') FROM community_posts "
        "WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst, 1, 10) <= ?",
        15000,
    )
    lib.ac_free(ac)
    out_arrays["meta_json"] = np.array([json.dumps(meta)], dtype=object)
    np.savez_compressed(CACHE_DIR / f"stage3_retail_{tag}.npz", **out_arrays)
    check_mem_guard(f"Stage3 Retail ({tag})")
    print(f"[Stage3 Retail] Completed in {time.time()-t0:.1f}s", flush=True)


def stage_scan_broker_reports(cutoff: str, tag: str) -> None:
    """
    Streaming scan of W0-1 broker reports (a_broker_reports_5y_pit.parquet + a_industry_reports_5y_pit.parquet).
    Strict PIT:
      - Filter publish_date <= cutoff
      - Conservative EOD mapping: next_trade_date_if_holiday_else_same_day via np.searchsorted(cal_dates, pub_date, side='left')
      - Individual stock reports: SW2 via sw_2021_pit_clean.parquet as of eod_trade_date; 60 sub-themes via AC matcher on title+name+industry_name
      - Industry reports: SW2 via exact industry_name + AC SW2_EXPLICIT_TERMS on title+industry_name; 60 sub-themes via AC matcher on title+industry_name
    """
    t0 = time.time()
    s0 = np.load(CACHE_DIR / f"stage0_{tag}.npz", allow_pickle=True)
    cal_dates = s0["cal_dates"].astype(str)
    sw2_list = list(s0["sw2_list"])
    n_d = len(cal_dates)
    n_sub = len(td.SUB_THEME_DEFS)
    n_sw2 = len(sw2_list)

    _sw2_list, _sw2_to_sw1, hist = td.load_pit_sw2_table(cutoff)
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    lib, ac, pat_meta = build_ac_matcher(True, cutoff, set(), sw2_list, include_stock_names=False)
    scan_fn = lib.ac_scan_unique
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub = next(i for i, x in enumerate(td.SUB_THEME_DEFS) if x[0] == "SUB_GOLD_PRECIOUS")
    gold_sw2 = sw2_to_idx["贵金属"]

    sub_eod = np.zeros((n_d, n_sub), dtype=np.int32)
    sw2_eod = np.zeros((n_d, n_sw2), dtype=np.int32)
    sub_fc_eod = np.zeros((n_d, n_sub), dtype=np.int32)
    sw2_fc_eod = np.zeros((n_d, n_sw2), dtype=np.int32)
    tot_msgs_eod = np.zeros(n_d, dtype=np.int32)
    tot_fc_eod = np.zeros(n_d, dtype=np.int32)

    yr_counts_stock: Dict[str, int] = defaultdict(int)
    yr_counts_ind: Dict[str, int] = defaultdict(int)
    min_dt = ""
    max_dt = ""
    stock_rows = 0
    ind_rows = 0
    sw2_hit_stock = 0
    sub_hit_stock = 0
    sw2_hit_ind = 0
    sub_hit_ind = 0

    # 1. Individual stock broker reports
    df_st = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "name", "title", "industry_name", "is_first_coverage"],
    )
    df_st["publish_date"] = df_st["publish_date"].astype(str).str.slice(0, 10)
    df_st = df_st[df_st["publish_date"] <= cutoff].reset_index(drop=True)
    pd_st = df_st["publish_date"].to_numpy(dtype=str)
    ei_st = np.searchsorted(cal_dates, pd_st, side="left")

    for i, (pdt, code, nm, title, ind, fc) in enumerate(
        zip(pd_st, df_st["code"], df_st["name"], df_st["title"], df_st["industry_name"], df_st["is_first_coverage"])
    ):
        ei = int(ei_st[i])
        if ei >= n_d:
            continue
        stock_rows += 1
        if not min_dt or pdt < min_dt:
            min_dt = pdt
        if pdt > max_dt:
            max_dt = pdt
        yr_counts_stock[pdt[:4]] += 1
        is_fc = bool(fc)
        tot_msgs_eod[ei] += 1
        if is_fc:
            tot_fc_eod[ei] += 1

        d_eff = cal_dates[ei]
        c6 = str(code or "").strip().zfill(6)
        sw2s: set[int] = set()
        s2 = td.resolve_stock_sw2_asof(hist, c6, d_eff) if (len(c6) == 6 and c6.isdigit()) else None
        if s2:
            sw2s.add(sw2_to_idx[s2])

        ind_s = str(ind or "").strip()
        txt = f"{title or ''}\n{nm or ''}\n{ind_s}"
        b = txt.encode("utf-8", errors="ignore")
        n_hits = scan_fn(ac, b, len(b), out_buf, 512)
        subs: set[int] = set()
        ac_sw2s: set[int] = set()
        for k in range(n_hits):
            s_ids, w_ids, _sinfo = pat_meta[out_buf[k]]
            if s_ids:
                subs.update(s_ids)
            if w_ids:
                ac_sw2s.update(w_ids)
        if "黄金" in txt and RE_GOLD.search(txt):
            subs.add(gold_sub)
            ac_sw2s.add(gold_sw2)
        if not sw2s:
            if ind_s in sw2_to_idx:
                sw2s.add(sw2_to_idx[ind_s])
            elif ac_sw2s:
                sw2s.update(ac_sw2s)

        if sw2s:
            sw2_hit_stock += 1
            for wi in sw2s:
                sw2_eod[ei, wi] += 1
                if is_fc:
                    sw2_fc_eod[ei, wi] += 1
        if subs:
            sub_hit_stock += 1
            for si in subs:
                sub_eod[ei, si] += 1
                if is_fc:
                    sub_fc_eod[ei, si] += 1

    del df_st, pd_st, ei_st
    gc.collect()

    # 2. Industry broker reports
    df_in = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "title", "industry_name", "is_first_coverage"],
    )
    df_in["publish_date"] = df_in["publish_date"].astype(str).str.slice(0, 10)
    df_in = df_in[df_in["publish_date"] <= cutoff].reset_index(drop=True)
    pd_in = df_in["publish_date"].to_numpy(dtype=str)
    ei_in = np.searchsorted(cal_dates, pd_in, side="left")

    for i, (pdt, title, ind, fc) in enumerate(
        zip(pd_in, df_in["title"], df_in["industry_name"], df_in["is_first_coverage"])
    ):
        ei = int(ei_in[i])
        if ei >= n_d:
            continue
        ind_rows += 1
        if not min_dt or pdt < min_dt:
            min_dt = pdt
        if pdt > max_dt:
            max_dt = pdt
        yr_counts_ind[pdt[:4]] += 1
        is_fc = bool(fc)
        tot_msgs_eod[ei] += 1
        if is_fc:
            tot_fc_eod[ei] += 1

        ind_s = str(ind or "").strip()
        sw2s = set()
        if ind_s in sw2_to_idx:
            sw2s.add(sw2_to_idx[ind_s])
        txt = f"{title or ''}\n{ind_s}"
        b = txt.encode("utf-8", errors="ignore")
        n_hits = scan_fn(ac, b, len(b), out_buf, 512)
        subs = set()
        for k in range(n_hits):
            s_ids, w_ids, _sinfo = pat_meta[out_buf[k]]
            if s_ids:
                subs.update(s_ids)
            if w_ids:
                sw2s.update(w_ids)
        if "黄金" in txt and RE_GOLD.search(txt):
            subs.add(gold_sub)
            sw2s.add(gold_sw2)

        if sw2s:
            sw2_hit_ind += 1
            for wi in sw2s:
                sw2_eod[ei, wi] += 1
                if is_fc:
                    sw2_fc_eod[ei, wi] += 1
        if subs:
            sub_hit_ind += 1
            for si in subs:
                sub_eod[ei, si] += 1
                if is_fc:
                    sub_fc_eod[ei, si] += 1

    del df_in, pd_in, ei_in
    lib.ac_free(ac)
    gc.collect()

    meta_obj = {
        "min_dt": min_dt,
        "max_dt": max_dt,
        "stock_rows": stock_rows,
        "ind_rows": ind_rows,
        "total_fc_rows": int(tot_fc_eod.sum()),
        "sw2_hit_rate_stock": round(sw2_hit_stock / max(stock_rows, 1), 4),
        "sub_hit_rate_stock": round(sub_hit_stock / max(stock_rows, 1), 4),
        "sw2_hit_rate_ind": round(sw2_hit_ind / max(ind_rows, 1), 4),
        "sub_hit_rate_ind": round(sub_hit_ind / max(ind_rows, 1), 4),
        "yr_counts_stock": dict(sorted(yr_counts_stock.items())),
        "yr_counts_ind": dict(sorted(yr_counts_ind.items())),
    }
    np.savez_compressed(
        CACHE_DIR / f"stage_broker_{tag}.npz",
        sub_eod=sub_eod,
        sw2_eod=sw2_eod,
        sub_fc_eod=sub_fc_eod,
        sw2_fc_eod=sw2_fc_eod,
        tot_msgs_eod=tot_msgs_eod,
        tot_fc_eod=tot_fc_eod,
        meta_json=np.array([json.dumps(meta_obj, ensure_ascii=False)], dtype=object),
    )
    check_mem_guard(f"StageBroker ({tag})", limit_mb=1200.0)
    print(f"[StageBroker] stock={stock_rows:,}, ind={ind_rows:,}, fc={int(tot_fc_eod.sum()):,}, {min_dt}..{max_dt} in {time.time()-t0:.1f}s", flush=True)
