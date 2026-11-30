#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_w2a_common.py
Shared low-RSS (<1.8 GB) utilities, strictly PIT grid alignment, division-QFQ helpers,
causal SW1/2/3 mapper, cross-sectional & intra-SW rankers, streaming PIT valuation loader,
IS-only nonlinear bell/sweet-spot fitter, DiskArrayStore, and FactorCollector
for Strategy 3 (`S3_MainTrendLeader`) Wave 2A (600+ Fundamental/NewFace/Supply/Trend/PEG PIT factors).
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
import pyarrow.parquet as pq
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
V3_PM_DIR = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127"

REFINERY_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery"
S1_W1_DIR = REFINERY_ROOT / "s1_policy_bottom/w1_data_and_events"
S3_ROOT = REFINERY_ROOT / "s3_maintrend_leader"
W2A_DIR = S3_ROOT / "w2a_600_fundamental_chip_factors"
TMP_SLICE_DIR = W2A_DIR / "_tmp_eval_slices"
TOP60_CACHE_DIR = W2A_DIR / "_cache/w2a_top60_factors"
S3_SHARED_TOP60 = S3_ROOT / "_cache/w2a_top60_factors"

COST_RT = 0.0030
EVAL_START = "2016-01-04"
REBAL_STEP = 5
AMT20_FLOOR_YUAN = 2.0e8

ERA_DEFS = [
    ("Era1_16_17_Consumer", "2016-01-04", "2017-12-31"),
    ("Era2_19_20_PharmaCons", "2019-01-02", "2020-12-31"),
    ("Era3_21_NewEnergyCyc", "2021-01-04", "2021-12-31"),
    ("Era4_22_CoalEnergy", "2022-01-04", "2022-12-31"),
    ("Era5_23_DividendSOE", "2023-01-03", "2023-12-31"),
    ("Era6_24_26_TechMfg", "2024-01-02", "2026-12-31"),
]

TECH_TMT_SW1 = frozenset({"电子", "通信", "计算机", "传媒"})
CONSUMER_PHARMA_SW1 = frozenset({"食品饮料", "医药生物", "美容护理", "家用电器", "农林牧渔", "纺织服饰", "轻工制造", "商贸零售", "社会服务"})
HARD_CYCLICAL_SW1 = frozenset({"有色金属", "煤炭", "石油石化", "基础化工", "钢铁", "电力设备", "机械设备", "公用事业", "建筑装饰", "建筑材料", "交通运输", "国防军工", "环保", "汽车"})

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


def check_mem(tag: str, limit_mb: float = 1790.0) -> float:
    mb = rss_mb()
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb} MB at {tag}")
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    return mb


def sqlite_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def date_str_to_int(arr_str: np.ndarray) -> np.ndarray:
    return np.array([int(str(s)[:10].replace("-", "")) for s in arr_str], dtype=np.int32)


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
    codes = codes_full[col_keep]
    tickers = tickers_full[col_keep]
    bt = bt_full[col_keep]

    return {
        "cutoff": cutoff or str(dates_all[-1]),
        "is_truncated": cutoff is not None,
        "t_end": t_end,
        "i15": i15,
        "i16": i16,
        "T_all": len(dates_all),
        "T_ev": len(dates_ev),
        "N": len(codes),
        "col_keep": col_keep,
        "dates_all": dates_all,
        "dates_ev": dates_ev,
        "dates_all_int": date_str_to_int(dates_all),
        "dates_ev_int": date_str_to_int(dates_ev),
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
    r0 = max(0, ctx["i16"] + start_ev) if start_ev is not None else (ctx["i16"] if eval_only else 0)
    r1 = ctx["t_end"]
    if len(ck) == mm.shape[1]:
        return np.array(mm[r0:r1], copy=True)
    return np.array(mm[r0:r1, ck], copy=True)


def sel_rows(mat: np.ndarray, out_idx: np.ndarray | None) -> np.ndarray:
    return mat if out_idx is None else mat[out_idx]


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
    pa.default_memory_pool().release_unused()
    gc.collect()
    return sw1, sw2, sw3, vocab


def compute_trad_and_flags(ctx: dict, need_zt: bool = False) -> dict[str, np.ndarray]:
    """
    Compute strictly <= T causal masks and division-QFQ `adj_close = close_raw / qfq_factor`.
    Enforces: `has_trade`, ex-ST, `days_listed >= 60`, `close_raw >= 1.2`, BSE from 2021-11-15,
    and `amt20 >= 2.0e8` (`trad_amt20_e`). Zero T+1 lookahead inside `trad_amt20_e`.
    """
    dates_all = ctx["dates_all"]
    dates_ev = ctx["dates_ev"]
    tickers = ctx["tickers"]
    bt = ctx["bt"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    ck = ctx["col_keep"]
    r1 = ctx["t_end"]

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    cl_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    a20_mm = np.load(W2B_RAW / "amt20.npy", mmap_mode="r")

    ht_all = np.empty((T_all, N), dtype=bool)
    ac_ff = np.empty((T_all, N), dtype=np.float32)
    trad_base_e = np.zeros((T_ev, N), dtype=bool)
    trad_amt20_e = np.zeros((T_ev, N), dtype=bool)
    dl_e = np.empty((T_ev, N), dtype=np.float32)
    amt20_e = np.empty((T_ev, N), dtype=np.float32)
    is_st_e = np.empty((T_ev, N), dtype=bool)

    ibse = int(np.searchsorted(dates_ev, "2021-11-15"))
    bse_ok = np.ones((T_ev, N), dtype=bool)
    if ibse > 0:
        bse_ok[: min(ibse, T_ev), bt == 2] = False

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20 = int(np.searchsorted(dates_all, "2020-08-24"))
    ist = int(np.searchsorted(dates_all, "2026-07-06"))

    if need_zt:
        mm_op = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
        mm_hi = np.load(W2B_RAW / "high_raw.npy", mmap_mode="r")
        mm_lo = np.load(W2B_RAW / "low_raw.npy", mmap_mode="r")
        is_zt = np.zeros((T_all, N), dtype=bool)
        is_yz_e = np.zeros((T_ev, N), dtype=bool)
    else:
        is_zt = np.zeros((1, 1), dtype=bool)
        is_yz_e = np.zeros((1, 1), dtype=bool)

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]
        sub_ht = np.array(ht_mm[:r1, cols], dtype=bool)
        ht_all[:, c0:c1] = sub_ht

        sub_cl = np.array(cl_mm[:r1, cols], dtype=np.float32)
        sub_qf = np.array(qf_mm[:r1, cols], dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            sub_ac = np.where(sub_ht & np.isfinite(sub_qf) & (sub_qf > 0), sub_cl / sub_qf, np.nan).astype(np.float32)
        for t in range(1, T_all):
            m_nan = np.isnan(sub_ac[t])
            if m_nan.any():
                sub_ac[t, m_nan] = sub_ac[t - 1, m_nan]
        ac_ff[:, c0:c1] = sub_ac

        sub_ht_e = sub_ht[i16:]
        sub_st = np.array(st_mm[:r1, cols], dtype=bool)
        sub_st_e = sub_st[i16:]
        is_st_e[:, c0:c1] = sub_st_e
        sub_dl_e = np.array(dl_mm[i16:r1, cols], dtype=np.float32)
        dl_e[:, c0:c1] = sub_dl_e
        sub_cl_e = sub_cl[i16:]
        sub_a20_e = np.array(a20_mm[i16:r1, cols], dtype=np.float32)
        amt20_e[:, c0:c1] = sub_a20_e

        m_tr = sub_ht_e & (~sub_st_e) & (sub_dl_e >= 60.0) & (sub_cl_e >= 1.2) & bse_ok[:, c0:c1]
        trad_base_e[:, c0:c1] = m_tr
        trad_amt20_e[:, c0:c1] = m_tr & np.isfinite(sub_a20_e) & (sub_a20_e >= AMT20_FLOOR_YUAN)

        if need_zt:
            sub_lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
            sub_lim[:, is_kcb[c0:c1]] = 0.20
            if i20 < T_all:
                sub_lim[i20:, is_cyb[c0:c1]] = 0.20
            sub_lim[:, bt[c0:c1] == 2] = 0.30
            if ist > 0:
                end_st = min(ist, T_all)
                sub_lim[:end_st] = np.where((bt[None, c0:c1] == 0) & sub_st[:end_st], 0.05, sub_lim[:end_st])
            sub_prev = np.empty((T_all, c1 - c0), dtype=np.float32)
            sub_prev[0] = np.nan
            sub_prev[1:] = sub_ac[:-1]
            zt_px = np.round(sub_prev * sub_qf * (1.0 + sub_lim), 2)
            zt_c = sub_ht & np.isfinite(zt_px) & (sub_cl >= zt_px - 0.01)
            is_zt[:, c0:c1] = zt_c
            sub_op = np.array(mm_op[i16:r1, cols], dtype=np.float32)
            sub_hi = np.array(mm_hi[i16:r1, cols], dtype=np.float32)
            sub_lo = np.array(mm_lo[i16:r1, cols], dtype=np.float32)
            is_yz_e[:, c0:c1] = zt_c[i16:] & (sub_op >= zt_px[i16:] - 0.01) & (sub_lo >= sub_hi - 0.005)

    gc.collect()
    return {
        "ht_all": ht_all,
        "ht_e": ht_all[i16:].copy(),
        "ac_ff": ac_ff,
        "trad_base_e": trad_base_e,
        "trad_e": trad_amt20_e,
        "is_st_e": is_st_e,
        "dl_e": dl_e,
        "amt20_e": amt20_e,
        "is_zt_e": is_zt[i16:] if need_zt else is_zt,
        "is_yz_e": is_yz_e,
        "is_kcb": is_kcb,
        "is_cyb": is_cyb,
    }


def stream_pit_valuation_extra(
    ctx: dict,
    cols: tuple[str, ...] = ("pbMRQ_pit", "psTTM_pit", "total_shares"),
    out_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Low-RSS stream of PIT `_pit` valuation & total_shares columns into disk memmaps or arrays."""
    cutoff, dates_all, c6_j = ctx["cutoff"], ctx["dates_all"], ctx["c6_to_j"]
    T_all, N = ctx["T_all"], ctx["N"]
    d_min = str(dates_all[0])
    d_ord = {d: i for i, d in enumerate(dates_all)}

    if out_dir is not None:
        mats = {}
        for c in cols:
            mm = np.lib.format.open_memmap(str(out_dir / f"_mm_{c}.npy"), mode="w+", dtype=np.float32, shape=(T_all, N))
            mm[:] = np.nan
            mats[c] = mm
    else:
        mats = {c: np.full((T_all, N), np.nan, dtype=np.float32) for c in cols}

    pf = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for bi, b in enumerate(pf.iter_batches(batch_size=80_000, columns=["date", "code"] + list(cols), use_threads=False)):
        df = b.to_pandas()
        df["d"] = df["date"].astype(str).str.slice(0, 10)
        df = df[(df["d"] >= d_min) & (df["d"] <= cutoff)]
        if df.empty:
            del df
            continue
        ti = df["d"].map(d_ord).fillna(-1).astype(np.int32).to_numpy()
        cj = df["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32).to_numpy()
        ok = (ti >= 0) & (cj >= 0)
        if ok.any():
            r_i, c_i = ti[ok], cj[ok]
            sub = df.iloc[ok]
            for c in cols:
                mats[c][r_i, c_i] = pd.to_numeric(sub[c], errors="coerce").to_numpy(np.float32)
        del df
        if bi % 10 == 0:
            pa.default_memory_pool().release_unused()
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()
    return mats


def lag_mat(arr: np.ndarray, k: int, fill_val: float = np.nan) -> np.ndarray:
    out = np.full_like(arr, fill_val)
    if k == 0:
        return arr.copy()
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def _roll_op(arr: np.ndarray, w: int, op: str, min_p: int) -> np.ndarray:
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 450):
        c1 = min(N, c0 + 450)
        r = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=min_p)
        if op == "mean":
            v = r.mean()
        elif op == "sum":
            v = r.sum()
        elif op == "std":
            v = r.std(ddof=1)
        elif op == "max":
            v = r.max()
        elif op == "min":
            v = r.min()
        elif op == "median":
            v = r.median()
        elif op == "rank":
            v = r.rank(pct=True)
        else:
            raise ValueError(op)
        out[:, c0:c1] = v.to_numpy(np.float32)
    return out


def rolling_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    return _roll_op(arr, w, "mean", max(1, w // 2) if min_p is None else min_p)


def rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    return _roll_op(arr, w, "sum", max(1, w // 2) if min_p is None else min_p)


def rolling_std(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    return _roll_op(arr, w, "std", max(2, w // 2) if min_p is None else min_p)


def rolling_max(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    return _roll_op(arr, w, "max", max(1, w // 2) if min_p is None else min_p)


def rolling_min(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    return _roll_op(arr, w, "min", max(1, w // 2) if min_p is None else min_p)


def rolling_rank_pct(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    return _roll_op(arr, w, "rank", max(5, w // 3) if min_p is None else min_p)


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
    gs, vs = g[ord_idx], v[ord_idx]
    g_brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    g_starts = np.concatenate(([0], g_brk))
    g_ends = np.concatenate((g_brk, [n]))
    g_lens = g_ends - g_starts
    g_id = np.repeat(np.arange(len(g_starts)), g_lens)
    elem_glen = g_lens[g_id]
    ord_rank = (np.arange(n, dtype=np.float64) - g_starts[g_id]) + 1.0
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (gs[1:] == gs[:-1]) & (vs[1:] == vs[:-1])
    if np.any(same_prev):
        ts = np.flatnonzero(~same_prev)
        te = np.concatenate((ts[1:], [n]))
        cs = np.concatenate(([0.0], np.cumsum(ord_rank)))
        avg_rank = np.repeat((cs[te] - cs[ts]) / (te - ts), te - ts)
    else:
        avg_rank = ord_rank
    res[ord_idx] = np.where(elem_glen >= min_peers, avg_rank / elem_glen, np.nan).astype(np.float32)
    return res


def within_sw_rank_pct(mat: np.ndarray, sw_mat: np.ndarray, active_mask: np.ndarray,
                       unk_id: int = -1, min_peers: int = 3) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (sw_mat[t] != unk_id) & (sw_mat[t] >= 0))
        if len(cols) >= min_peers:
            out[t, cols] = grouped_rank_pct_vec(sw_mat[t, cols].astype(np.int32), mat[t, cols].astype(np.float64), min_peers=min_peers)
    return out


def within_sw_excess(mat: np.ndarray, sw_mat: np.ndarray, active_mask: np.ndarray,
                     unk_id: int = -1, min_peers: int = 3) -> np.ndarray:
    """Industry-neutral demeaned score: stock value minus causal SW peer mean."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    if T == 0:
        return out
    n_groups = int(max(int(np.max(sw_mat)), 0)) + 1
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (sw_mat[t] != unk_id) & (sw_mat[t] >= 0))
        if len(cols) < min_peers:
            continue
        g = sw_mat[t, cols].astype(np.int32)
        v = mat[t, cols].astype(np.float64)
        cnt = np.bincount(g, minlength=n_groups)
        sums = np.bincount(g, weights=v, minlength=n_groups)
        means = np.where(cnt >= min_peers, sums / np.maximum(cnt, 1), np.nan)
        out[t, cols] = (v - means[g]).astype(np.float32)
    return out


def newey_west_tstat(vals: np.ndarray, lag: int = 4) -> tuple[float, float]:
    v = vals[np.isfinite(vals)].astype(np.float64)
    n = len(v)
    if n < 8:
        return np.nan, np.nan
    m = float(np.mean(v))
    d = v - m
    var = float(np.dot(d, d) / n)
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / float(lag + 1)
        var += 2.0 * w * float(np.dot(d[l:], d[:-l]) / n)
    if var <= 1e-18:
        return m, 0.0
    return m, float(m / np.sqrt(var / n))


def fit_is_inverted_u(
    raw_mat: np.ndarray,
    r_mat: np.ndarray,
    ex_mat: np.ndarray,
    eval_pool: np.ndarray,
    is_date_mask: np.ndarray,
    nw_lag: int = 4,
    min_n: int = 40,
) -> dict:
    """Strictly IS (`<= 2023-12-31`) quadratic sweet-spot fitting for A2."""
    is_idxs = np.flatnonzero(is_date_mask)
    T_is = len(is_idxs)
    if T_is < 15:
        return {"valid": False, "mu_IS": 0.55, "q_lo_IS": 0.30, "q_hi_IS": 0.70, "shape_class": "SPARSE"}
    d_means = np.full((T_is, 10), np.nan, dtype=np.float64)
    b1_arr = np.full(T_is, np.nan, dtype=np.float64)
    b2_arr = np.full(T_is, np.nan, dtype=np.float64)

    for pos, t in enumerate(is_idxs):
        m = eval_pool[t] & np.isfinite(r_mat[t]) & np.isfinite(ex_mat[t]) & np.isfinite(raw_mat[t])
        cnt_m = int(m.sum())
        if cnt_m < min_n or len(np.unique(raw_mat[t, m])) < 10:
            continue
        rv = r_mat[t, m].astype(np.float64)
        yv = ex_mat[t, m].astype(np.float64)
        z = rv - 0.5
        if float(np.std(z)) < 0.12:
            continue
        bins = np.clip(np.floor((rv - 1e-7) * 10.0).astype(np.int32), 0, 9)
        bc = np.bincount(bins, minlength=10)
        bs = np.bincount(bins, weights=yv, minlength=10)
        ok_b = bc >= 3
        d_means[pos, ok_b] = bs[ok_b] / bc[ok_b]
        z2 = z * z
        XTX = np.array([
            [float(cnt_m), float(np.sum(z)), float(np.sum(z2))],
            [float(np.sum(z)), float(np.sum(z2)), float(np.sum(z * z2))],
            [float(np.sum(z2)), float(np.sum(z * z2)), float(np.sum(z2 * z2))],
        ], dtype=np.float64)
        XTy = np.array([float(np.sum(yv)), float(np.dot(z, yv)), float(np.dot(z2, yv))], dtype=np.float64)
        try:
            coef = np.linalg.solve(XTX + np.eye(3) * 1e-10, XTy)
            b1_arr[pos], b2_arr[pos] = coef[1], coef[2]
        except np.linalg.LinAlgError:
            pass

    if int(np.isfinite(b2_arr).sum()) < 15:
        return {"valid": False, "mu_IS": 0.55, "q_lo_IS": 0.30, "q_hi_IS": 0.70, "shape_class": "SPARSE"}
    prof_is = np.nanmean(d_means, axis=0)
    b1_m, t_b1 = newey_west_tstat(b1_arr, lag=nw_lag)
    b2_m, t_b2 = newey_west_tstat(b2_arr, lag=nw_lag)
    sm = np.array([np.nanmean(prof_is[max(0, k - 1):min(10, k + 2)]) for k in range(10)], dtype=np.float64)
    k_star = int(np.nanargmax(sm[2:8])) + 2 if np.isfinite(sm[2:8]).any() else 5
    mu_is = round(k_star * 0.10 + 0.05, 2)
    k_lo, k_hi = k_star, k_star
    while k_lo > 1 and (prof_is[k_lo - 1] > 0.0 or (k_star - k_lo) < 1):
        k_lo -= 1
    while k_hi < 8 and (prof_is[k_hi + 1] > 0.0 or (k_hi - k_star) < 1):
        k_hi += 1
    while (k_hi - k_lo) < 2:
        if k_lo > 1:
            k_lo -= 1
        elif k_hi < 8:
            k_hi += 1
        else:
            break
    q_lo = round(k_lo * 0.10, 2)
    q_hi = round((k_hi + 1) * 0.10, 2)
    shape = "INVERTED_U" if (np.isfinite(b2_m) and b2_m < 0 and np.nanmean(prof_is[3:7]) > np.nanmean(prof_is[8:10])) else "LINEAR_OR_MIXED"
    return {
        "valid": True, "shape_class": shape, "mu_IS": mu_is, "q_lo_IS": q_lo, "q_hi_IS": q_hi,
        "beta1": round(float(b1_m), 5) if np.isfinite(b1_m) else None,
        "beta2": round(float(b2_m), 5) if np.isfinite(b2_m) else None,
        "t_beta2": round(float(t_b2), 2) if np.isfinite(t_b2) else None,
    }


def apply_bell_transform(r_mat: np.ndarray, kind: str, mu: float, q_lo: float = 0.30, q_hi: float = 0.70) -> np.ndarray:
    if kind == "bell":
        return (-np.abs(r_mat - np.float32(mu))).astype(np.float32)
    if kind == "sweet_zone_inv":
        hl = np.float32(max(float(mu - q_lo), 0.05))
        hr = np.float32(max(float(q_hi - mu), 0.05))
        m32 = np.float32(mu)
        tent = np.where(r_mat <= m32, np.float32(1.0) - (m32 - r_mat) / hl, np.float32(1.0) - (r_mat - m32) / hr)
        tent = np.clip(tent, np.float32(-2.0), np.float32(1.0))
        return np.where(np.isfinite(r_mat), tent, np.nan).astype(np.float32)
    raise ValueError(kind)


class DiskArrayStore:
    def __init__(self, base_dir: Path | None = None, max_ram_items: int = 2, dir_path: Path | None = None):
        if dir_path is not None:
            self._root = Path(dir_path)
            self._root.mkdir(parents=True, exist_ok=True)
            self._owns_dir = False
        else:
            self._root = Path(tempfile.mkdtemp(prefix="_tmp_s3arr_", dir=str(base_dir) if base_dir else None))
            self._owns_dir = True
        self.max_ram_items = max_ram_items
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._meta: dict[str, object] = {}

    def put(self, key: str, arr: np.ndarray) -> None:
        np.save(self._root / f"{key}.npy", arr)
        self._lru.pop(key, None)

    def put_meta(self, key: str, obj: object) -> None:
        self._meta[key] = obj
        with open(self._root / f"_meta_{key}.json", "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    def pop(self, key: str, default=None):
        self._lru.pop(key, None)
        p = self._root / f"{key}.npy"
        if p.exists():
            p.unlink()
        mp = self._root / f"_meta_{key}.json"
        if mp.exists():
            mp.unlink()
        return self._meta.pop(key, default)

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
            sl = np.asarray(mat_ev if mat_ev.shape[0] == len(self.eval_ev_indices) else mat_ev[self.eval_ev_indices], dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            np.save(self.out_dir / f"{name}.npy", np.asarray(mat_ev, dtype=np.float32))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


class LazyPtrCols:
    """Low-RSS on-demand pointer lookup with small LRU cache for `stmt`/`fp`/`mo` stores."""

    def __init__(self, ds: DiskArrayStore, prefix: str, max_items: int = 8):
        self.vm = ds[f"{prefix}_val_mat"]
        self.idx = ds[f"{prefix}_rep_idx"]
        self.fmap = ds[f"{prefix}_f_idx"]
        self.max_items = max_items
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def __contains__(self, k: str) -> bool:
        return k in self.fmap

    def __getitem__(self, k: str) -> np.ndarray:
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        arr = self.vm[self.idx, self.fmap[k]]
        self._cache[k] = arr
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return arr

    def clear(self) -> None:
        self._cache.clear()
