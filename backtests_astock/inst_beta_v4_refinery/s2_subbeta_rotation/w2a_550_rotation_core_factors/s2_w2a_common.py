#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2a_common.py
Shared low-RSS (<2.0 GB) utilities, strict PIT grid alignment, invariant SW1/2/3 mapper,
cross-sectional & SW rankers, fast vectorized group aggregators, DiskArrayStore, and FactorCollector
for InstBeta V4 Strategy 2 (S2_SubBetaRotation) Wave 2A.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import shutil
import sqlite3
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
W2B_MMAP = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap"
W2B_RAW = W2B_MMAP / "raw"
P4_CACHE = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/p4_v21_final/_cache"
V3_PM_DIR = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127"

RD027_DIR = ROOT / "output/china_policy_macro_rd027_20261125"
RD029_CACHE = RD027_DIR / "rd029_daybyday_etf/cache"
US_DB = DATA_DIR / "us_price_db"
MACRO_DIR = ROOT / "output/macro_valuation_framework_20261125"

REFINERY_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery"
RESEARCH_DIR = REFINERY_ROOT / "research_track"
S1_W1_DIR = REFINERY_ROOT / "s1_policy_bottom/w1_data_and_events"
S2_ROOT = REFINERY_ROOT / "s2_subbeta_rotation"
W2A_DIR = S2_ROOT / "w2a_550_rotation_core_factors"
TMP_SLICE_DIR = W2A_DIR / "_tmp_eval_slices"
TOP60_CACHE_DIR = W2A_DIR / "_cache/w2a_top60_factors"
S2_SHARED_TOP60 = S2_ROOT / "_cache/w2a_top60_factors"

COST_RT = 0.0030
EVAL_START = "2016-01-04"
REBAL_STEP = 5

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
    "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
    "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1950.0) -> float:
    mb = rss_mb()
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb} MB at {tag}")
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    return mb


def sqlite_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def load_grid_context(cutoff: str | None = None) -> dict:
    """Load strictly truncated W2B_RAW grid metadata."""
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    codes_full = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers_full = np.array([str(t) for t in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt_full = np.load(W2B_RAW / "board_type.npy")

    if cutoff is not None:
        t_end = int(np.searchsorted(dates_full, cutoff, side="right"))
        ht_tmp = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")[:t_end]
        col_keep = np.flatnonzero(ht_tmp.any(axis=0))
        del ht_tmp
    else:
        t_end = len(dates_full)
        col_keep = np.arange(len(codes_full), dtype=np.int32)

    dates_all = dates_full[:t_end]
    i15 = int(np.searchsorted(dates_all, "2015-01-05", side="left"))
    i16 = int(np.searchsorted(dates_all, EVAL_START, side="left"))
    dates_ev = dates_all[i16:]
    i21_ev = int(np.searchsorted(dates_ev, "2021-01-01", side="left"))
    codes = codes_full[col_keep]
    tickers = tickers_full[col_keep]
    bt = bt_full[col_keep]

    return {
        "cutoff": cutoff or str(dates_all[-1]),
        "is_truncated": cutoff is not None,
        "t_end": t_end,
        "i15": i15,
        "i16": i16,
        "i21_ev": i21_ev,
        "T_all": len(dates_all),
        "T_ev": len(dates_ev),
        "N": len(codes),
        "col_keep": col_keep,
        "dates_all": dates_all,
        "dates_ev": dates_ev,
        "codes": codes,
        "tickers": tickers,
        "bt": bt,
        "c6_to_j": {str(c): j for j, c in enumerate(codes)},
        "d_all_to_i": {str(d): i for i, d in enumerate(dates_all)},
        "d_ev_to_i": {str(d): i for i, d in enumerate(dates_ev)},
    }


def load_raw_slice(
    ctx: dict,
    name: str,
    eval_only: bool = False,
    start_ev: int | None = None,
    out_idx: np.ndarray | None = None,
) -> np.ndarray:
    mm = np.load(W2B_RAW / f"{name}.npy", mmap_mode="r")
    ck = ctx["col_keep"]
    if out_idx is not None:
        assert eval_only, "out_idx requires eval_only=True"
        rows = ctx["i16"] + out_idx
        if len(ck) == mm.shape[1]:
            return np.array(mm[rows], copy=True)
        return np.array(mm[np.ix_(rows, ck)], copy=True)
    if start_ev is not None:
        r0 = max(0, ctx["i16"] + start_ev)
    else:
        r0 = ctx["i16"] if eval_only else 0
    r1 = ctx["t_end"]
    if len(ck) == mm.shape[1]:
        return np.array(mm[r0:r1], copy=True)
    return np.array(mm[r0:r1, ck], copy=True)


def sel_rows(mat: np.ndarray, out_idx: np.ndarray | None) -> np.ndarray:
    """Slice rows by out_idx when provided, avoiding unnecessary full-matrix copies."""
    return mat if out_idx is None else mat[out_idx]


def load_pit_unprofitable_star(ctx: dict) -> np.ndarray:
    """Load strictly PIT `-U/-UW` STAR mask aligned to (T_ev, N)."""
    u_file = P4_CACHE / ("pit_unprofitable_star_20241231.npy" if ctx["is_truncated"] and ctx["cutoff"] == "2024-12-31" else "pit_unprofitable_star.npy")
    mm = np.load(u_file, mmap_mode="r")
    r0 = ctx["i16"] - ctx["i15"]
    r1 = ctx["t_end"] - ctx["i15"]
    ck = ctx["col_keep"]
    if len(ck) == mm.shape[1]:
        return np.array(mm[r0:r1], copy=True)
    return np.array(mm[r0:r1, ck], copy=True)


def build_sw123_pit(ctx: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Strictly PIT SW1/SW2/SW3 assignment using fixed static `sw_vocab.json`."""
    dates_ev, cutoff, T_ev, N = ctx["dates_ev"], ctx["cutoff"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        vocab_raw = json.load(f)
    l1n, l2n, l3n = vocab_raw["sw1"], vocab_raw["sw2"], vocab_raw["sw3"]
    m1 = {k: i for i, k in enumerate(l1n)}
    m2 = {k: i for i, k in enumerate(l2n)}
    m3 = {k: i for i, k in enumerate(l3n)}
    unk1, unk2, unk3 = vocab_raw["unk1"], vocab_raw["unk2"], vocab_raw["unk3"]

    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"].astype(str).str.slice(0, 10) <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1, s2, s3, icl = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["sw3"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1[i]) or not s1[i]:
            ic = icl[i]
            a, b = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1[i], s2[i], s3[i] = a, b, b
    sw["sw1"], sw["sw2"], sw["sw3"] = s1, s2, s3
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)

    sw1 = np.full((T_ev, N), unk1, dtype=np.int16)
    sw2 = np.full((T_ev, N), unk2, dtype=np.int16)
    sw3 = np.full((T_ev, N), unk3, dtype=np.int16)
    for c6, g in sw.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None:
            continue
        for r in g.itertuples(index=False):
            pos = int(np.searchsorted(dates_ev, str(r.start_date)[:10], side="left"))
            if pos < T_ev:
                sw1[pos:, j] = m1.get(r.sw1, unk1)
                sw2[pos:, j] = m2.get(r.sw2, unk2)
                sw3[pos:, j] = m3.get(r.sw3, unk3)
    vocab = {"sw1": l1n, "sw2": l2n, "sw3": l3n, "unk1": unk1, "unk2": unk2, "unk3": unk3, "m1": m1, "m2": m2, "m3": m3}
    del sw
    gc.collect()
    return sw1, sw2, sw3, vocab


def compute_trad_and_flags(ctx: dict, need_zt: bool = True) -> dict[str, np.ndarray]:
    """Compute core PIT masks (`trad_e`, `listed_e`, `is_20_e`, `is_st_e`, `is_zt_e`, `is_yz_e`, `ac_ff`) with low RSS."""
    dates_all = ctx["dates_all"]
    dates_ev = ctx["dates_ev"]
    tickers = ctx["tickers"]
    bt = ctx["bt"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]

    ht = load_raw_slice(ctx, "has_trade")
    mm_ac = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ck = ctx["col_keep"]
    r1 = ctx["t_end"]
    ac_ff = np.empty((T_all, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]
        sub_ac = np.where(ht[:, c0:c1], np.array(mm_ac[:r1, cols], dtype=np.float32), np.nan)
        for t in range(1, T_all):
            m_nan = np.isnan(sub_ac[t])
            if m_nan.any():
                sub_ac[t, m_nan] = sub_ac[t - 1, m_nan]
        ac_ff[:, c0:c1] = sub_ac
    del mm_ac

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20 = int(np.searchsorted(dates_all, "2020-08-24"))
    ist = int(np.searchsorted(dates_all, "2026-07-06"))
    ibse = int(np.searchsorted(dates_all, "2021-11-15"))

    is_st = load_raw_slice(ctx, "is_st")
    mm_cl = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    mm_dl = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    trad_e = np.zeros((T_ev, N), dtype=bool)
    dl_e = np.zeros((T_ev, N), dtype=np.float32)

    if need_zt:
        mm_op = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
        mm_hi = np.load(W2B_RAW / "high_raw.npy", mmap_mode="r")
        mm_lo = np.load(W2B_RAW / "low_raw.npy", mmap_mode="r")
        mm_qf = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
        is_zt = np.zeros((T_all, N), dtype=bool)
        is_yz_e = np.zeros((T_ev, N), dtype=bool)
    else:
        is_zt = np.zeros((1, 1), dtype=bool)
        is_yz_e = np.zeros((1, 1), dtype=bool)

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]
        sub_ht = ht[:, c0:c1]
        sub_cl_e = np.array(mm_cl[i16:r1, cols], dtype=np.float32)
        sub_dl = np.array(mm_dl[i16:r1, cols], dtype=np.float32)
        dl_e[:, c0:c1] = sub_dl

        bse_c = np.ones((T_ev, c1 - c0), dtype=bool)
        if ibse > i16:
            bse_c[: min(ibse - i16, T_ev), bt[c0:c1] == 2] = False
        trad_e[:, c0:c1] = sub_ht[i16:] & (~is_st[i16:, c0:c1]) & (sub_dl >= 60) & bse_c & (sub_cl_e >= 1.2)

        if need_zt:
            sub_lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
            sub_lim[:, is_kcb[c0:c1]] = 0.20
            if i20 < T_all:
                sub_lim[i20:, is_cyb[c0:c1]] = 0.20
            sub_lim[:, bt[c0:c1] == 2] = 0.30
            if ist > 0:
                end_st = min(ist, T_all)
                sub_lim[:end_st] = np.where((bt[None, c0:c1] == 0) & is_st[:end_st, c0:c1], 0.05, sub_lim[:end_st])

            sub_prev = np.empty((T_all, c1 - c0), dtype=np.float32)
            sub_prev[0] = np.nan
            sub_prev[1:] = ac_ff[:-1, c0:c1]
            sub_qf = np.array(mm_qf[:r1, cols], dtype=np.float32)
            sub_cl = np.array(mm_cl[:r1, cols], dtype=np.float32)
            sub_op = np.array(mm_op[i16:r1, cols], dtype=np.float32)
            sub_hi = np.array(mm_hi[i16:r1, cols], dtype=np.float32)
            sub_lo = np.array(mm_lo[i16:r1, cols], dtype=np.float32)

            zt_px = np.round(sub_prev * sub_qf * (1.0 + sub_lim), 2)
            zt_c = sub_ht & np.isfinite(zt_px) & (sub_cl >= zt_px - 0.01)
            is_zt[:, c0:c1] = zt_c
            zt_e = zt_c[i16:]
            zt_px_e = zt_px[i16:]
            is_yz_e[:, c0:c1] = zt_e & (sub_op >= zt_px_e - 0.01) & (sub_lo >= sub_hi - 0.005)

    del mm_cl, mm_dl
    if need_zt:
        del mm_op, mm_hi, mm_lo, mm_qf
    listed_all = np.cumsum(ht.astype(np.int16), axis=0) > 0

    is_20_e = np.broadcast_to(is_kcb[None, :], (T_ev, N)).copy()
    i20_e = int(np.searchsorted(dates_ev, "2020-08-24"))
    if i20_e < T_ev:
        is_20_e[i20_e:, is_cyb] = True

    is_st_e = is_st[i16:].copy()
    listed_e = listed_all[i16:].copy()
    del is_st, listed_all
    gc.collect()
    return {
        "ht_all": ht,
        "ht_e": ht[i16:].copy(),
        "ac_ff": ac_ff,
        "listed_e": listed_e,
        "trad_e": trad_e,
        "is_st_e": is_st_e,
        "dl_e": dl_e,
        "is_zt_all": is_zt,
        "is_zt_e": is_zt[i16:] if need_zt else is_zt,
        "is_yz_e": is_yz_e,
        "is_20_e": is_20_e,
        "is_kcb": is_kcb,
        "is_cyb": is_cyb,
    }


def lag_mat(arr: np.ndarray, k: int, fill_val: float = np.nan) -> np.ndarray:
    out = np.full_like(arr, fill_val)
    if k == 0:
        return arr.copy()
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def rolling_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).mean().to_numpy(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).sum().to_numpy(np.float32)
    return out


def rolling_std(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).std(ddof=1).to_numpy(np.float32)
    return out


def rolling_max(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).max().to_numpy(np.float32)
    return out


def rolling_min(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).min().to_numpy(np.float32)
    return out


def rolling_median(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).median().to_numpy(np.float32)
    return out


def rolling_rank_pct(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(5, w // 3) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).rank(pct=True).to_numpy(np.float32)
    return out


def cs_rank_pct(mat: np.ndarray, active_mask: np.ndarray, min_n: int = 12) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]))
        k = len(cols)
        if k >= min_n:
            out[t, cols] = (rankdata(mat[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def grouped_rank_pct_vec(g: np.ndarray, v: np.ndarray, min_peers: int = 3) -> np.ndarray:
    n = len(v)
    res = np.full(n, np.nan, dtype=np.float32)
    if n < min_peers:
        return res
    ord_idx = np.lexsort((v, g))
    gs = g[ord_idx]
    vs = v[ord_idx]
    g_brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    g_starts = np.concatenate(([0], g_brk))
    g_ends = np.concatenate((g_brk, [n]))
    g_lens = g_ends - g_starts
    g_id_per_elem = np.repeat(np.arange(len(g_starts)), g_lens)
    elem_glen = g_lens[g_id_per_elem]
    elem_gstart = g_starts[g_id_per_elem]
    ord_rank = (np.arange(n, dtype=np.float64) - elem_gstart) + 1.0
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (gs[1:] == gs[:-1]) & (vs[1:] == vs[:-1])
    if np.any(same_prev):
        tie_starts = np.flatnonzero(~same_prev)
        tie_ends = np.concatenate((tie_starts[1:], [n]))
        cs = np.concatenate(([0.0], np.cumsum(ord_rank)))
        tie_means = (cs[tie_ends] - cs[tie_starts]) / (tie_ends - tie_starts)
        avg_rank = np.repeat(tie_means, tie_ends - tie_starts)
    else:
        avg_rank = ord_rank
    pct = np.where(elem_glen >= min_peers, avg_rank / elem_glen, np.nan).astype(np.float32)
    res[ord_idx] = pct
    return res


def within_sw_rank_pct(mat: np.ndarray, sw_mat: np.ndarray, active_mask: np.ndarray,
                       unk_id: int = -1, min_peers: int = 3) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (sw_mat[t] != unk_id))
        if len(cols) >= min_peers:
            out[t, cols] = grouped_rank_pct_vec(sw_mat[t, cols].astype(np.int32), mat[t, cols].astype(np.float64), min_peers=min_peers)
    return out


def map_pub_dt_to_idx(pub_arr: np.ndarray, cal_dates: np.ndarray, hhmmss: str = "15:00:00") -> np.ndarray:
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


def stream_pit_parquet(
    ctx: dict,
    parquet_path: Path,
    code_col: str,
    dt_col: str,
    cols: list[str],
    max_stale: int = 240,
    eval_only_out: bool = True,
    extra_fn=None,
    raw_cols: list[str] | None = None,
    out_idx: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Low-RSS strictly PIT Parquet -> (T, N) float32 loader using next-day availability (`side='right'`)."""
    import pyarrow.parquet as pq

    cutoff = ctx["cutoff"]
    dates_all = ctx["dates_all"]
    i16, T_all, N = ctx["i16"], ctx["T_all"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    read_cols = list(dict.fromkeys([code_col, dt_col] + (raw_cols if raw_cols is not None else cols)))
    mats = {c: np.full((T_all, N), np.nan, dtype=np.float32) for c in cols}
    best_ntc = np.zeros((T_all, N), dtype=np.int32)

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=250_000, columns=read_cols):
        df = batch.to_pandas()
        s_dt = df[dt_col].astype(str).str.slice(0, 10)
        keep_mask = (s_dt <= cutoff).to_numpy()
        if not keep_mask.any():
            continue
        df = df.iloc[keep_mask].copy()
        s_dt = s_dt.iloc[keep_mask]
        if extra_fn is not None:
            df = extra_fn(df)

        u_dt, dt_inv = np.unique(s_dt.to_numpy(dtype=str), return_inverse=True)
        u_ai = np.searchsorted(dates_all, u_dt, side="right").astype(np.int32)
        u_ntc_int = np.array([int(d.replace("-", "")) for d in u_dt], dtype=np.int32)
        ai_arr = u_ai[dt_inv]
        ntc_arr = u_ntc_int[dt_inv]

        s_cd = df[code_col].astype(str).to_numpy()
        u_cd, cd_inv = np.unique(s_cd, return_inverse=True)
        u_cj = np.array([c6_j.get(str(x).strip().zfill(6), -1) for x in u_cd], dtype=np.int32)
        cj_arr = u_cj[cd_inv]

        ok_idx = np.flatnonzero((ai_arr < T_all) & (cj_arr >= 0))
        if len(ok_idx) == 0:
            continue
        ord_sub = ok_idx[np.argsort(ntc_arr[ok_idx], kind="mergesort")]
        ai_ok = ai_arr[ord_sub]
        cj_ok = cj_arr[ord_sub]
        ntc_ok = ntc_arr[ord_sub]

        prev_ntc = best_ntc[ai_ok, cj_ok]
        upd = ntc_ok >= prev_ntc
        if not upd.any():
            continue
        sel_idx = ord_sub[upd]
        ai_u = ai_ok[upd]
        cj_u = cj_ok[upd]
        best_ntc[ai_u, cj_u] = ntc_ok[upd]

        for col in cols:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)[sel_idx]
            fin = np.isfinite(vals)
            if fin.any():
                mats[col][ai_u[fin], cj_u[fin]] = vals[fin]
    del best_ntc
    pa.default_memory_pool().release_unused()
    gc.collect()

    out = {}
    lim_fill = max(0, max_stale - 1)
    for col in cols:
        m = mats.pop(col)
        if lim_fill > 0:
            for c0 in range(0, N, 400):
                c1 = min(N, c0 + 400)
                m[:, c0:c1] = pd.DataFrame(m[:, c0:c1]).ffill(limit=lim_fill).to_numpy(np.float32)
        if eval_only_out:
            sub = m[i16:]
            out[col] = sub[out_idx].copy() if out_idx is not None else sub.copy()
        else:
            out[col] = m
        del m
    gc.collect()
    return out


class DiskArrayStore:
    """Lossless float32/int/bool array store backed by `.npy` + JSON metadata files."""
    def __init__(self, base_dir: Path | None = None, max_ram_items: int = 2, dir_path: Path | None = None):
        if dir_path is not None:
            self._root = Path(dir_path)
            self._root.mkdir(parents=True, exist_ok=True)
            self._owns_dir = False
        else:
            self._root = Path(tempfile.mkdtemp(prefix="_tmp_s2arr_", dir=str(base_dir) if base_dir else None))
            self._owns_dir = True
        self.max_ram_items = max_ram_items
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._meta: dict[str, object] = {}

    def put(self, key: str, arr: np.ndarray) -> None:
        np.save(self._root / f"{key}.npy", arr)
        self._lru.pop(key, None)

    def exists(self, key: str) -> bool:
        return (self._root / f"{key}.npy").exists() or (self._root / f"_meta_{key}.json").exists() or (key in self._meta)

    def put_meta(self, key: str, obj: object) -> None:
        self._meta[key] = obj
        with open(self._root / f"_meta_{key}.json", "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    def get(self, key: str):
        if key in self._meta:
            return self._meta[key]
        mp = self._root / f"_meta_{key}.json"
        if mp.exists():
            with open(mp, encoding="utf-8") as f:
                obj = json.load(f)
            self._meta[key] = obj
            return obj
        if key in self._lru:
            self._lru.move_to_end(key)
            return self._lru[key]
        arr = np.load(self._root / f"{key}.npy")
        self._lru[key] = arr
        while len(self._lru) > self.max_ram_items:
            self._lru.popitem(last=False)
        return arr

    def __getitem__(self, key: str):
        return self.get(key)

    def pop(self, key: str, default=None):
        self._lru.pop(key, None)
        p = self._root / f"{key}.npy"
        if p.exists():
            p.unlink()
        mp = self._root / f"_meta_{key}.json"
        if mp.exists():
            mp.unlink()
        return self._meta.pop(key, default)

    def close(self) -> None:
        self._lru.clear()
        self._meta.clear()
        if self._owns_dir:
            shutil.rmtree(self._root, ignore_errors=True)

    def __enter__(self) -> "DiskArrayStore":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class FactorCollector:
    def __init__(
        self,
        mode: str,
        out_dir: Path,
        eval_ev_indices: np.ndarray | None = None,
        keep_names: set[str] | None = None,
        cutoff_tag: str = "full",
    ):
        self.mode = mode
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.eval_ev_indices = eval_ev_indices
        self.keep_names = keep_names
        self.cutoff_tag = cutoff_tag
        self.registry: list[dict] = []
        self._seen: set[str] = set()

    def add(
        self,
        name: str,
        domain: str,
        mat_ev: np.ndarray,
        desc: str = "",
        granularity: str = "continuous",
        era_scope: str = "10y_full",
    ) -> None:
        if name in self._seen:
            raise ValueError(f"Duplicate factor name: {name}")
        self._seen.add(name)
        if self.keep_names is not None and name not in self.keep_names:
            return
        self.registry.append({
            "factor": name,
            "domain": domain,
            "desc": desc,
            "granularity": granularity,
            "era_scope": era_scope,
        })
        if self.mode == "slice":
            assert self.eval_ev_indices is not None
            if mat_ev.shape[0] == len(self.eval_ev_indices):
                sl = np.asarray(mat_ev, dtype=np.float32)
            else:
                sl = np.asarray(mat_ev[self.eval_ev_indices], dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            arr = np.asarray(mat_ev, dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", arr)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
