#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2c_common.py
Shared low-RSS (<2.0 GB) utilities, strict PIT grid alignment, invariant SW1/2/3 mapper,
strict report publishDate -> trading-day causal mapper, cross-sectional & SW rankers,
and FactorCollector for InstBeta V4 Strategy 1 Wave 2C (Broker Reports & Concept Pit).
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())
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
MAINOP_CKPT = SIM / "backtests_astock2/v4_wave0_data_builders/_ckpt_w0_2/mainop_pit_cache.parquet"

RD027_DIR = ROOT / "output/china_policy_macro_rd027_20261125"
RD029_DIR = RD027_DIR / "rd029_daybyday_etf"

REFINERY_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery"
S1_ROOT = REFINERY_ROOT / "s1_policy_bottom"
W1_DIR = S1_ROOT / "w1_data_and_events"
W1B_DIR = S1_ROOT / "w1b_policy_llm_and_pm_leaders"
W2C_DIR = S1_ROOT / "w2c_200_broker_concept_factors"

TMP_SLICE_DIR = W2C_DIR / "_tmp_eval_slices"
TOP40_CACHE_DIR = W2C_DIR / "_cache/w2c_top40_factors"
S1_SHARED_TOP40 = S1_ROOT / "_cache/w2c_top40_factors"

COST_RT = 0.0030
EVAL_START = "2016-01-04"
W2C_START = "2021-01-04"

# Fixed static SW2014 fallback maps (same invariant mapping as W2B)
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

# Fixed static Top-16 active institutional broker research houses
TOP_INST_BROKERS: frozenset[str] = frozenset({
    "中信证券", "中金公司", "华泰证券", "广发证券", "国泰君安", "海通证券",
    "招商证券", "申万宏源", "兴业证券", "长江证券", "东吴证券", "民生证券",
    "国信证券", "中信建投", "浙商证券", "天风证券", "开源证券", "国金证券",
})

# Static EastMoney legacy / bank industry_name -> SW2 mapping
IND_TO_SW2_ALIASES: dict[str, list[str]] = {
    "银行Ⅱ": ["国有大型银行Ⅱ", "股份制银行Ⅱ"],
    "银行": ["国有大型银行Ⅱ", "股份制银行Ⅱ"],
    "材料行业": ["金属新材料", "非金属材料Ⅱ"],
    "电子元件": ["元件", "半导体"],
    "商业百货": ["一般零售"],
    "输配电气": ["电网设备", "其他电源设备Ⅱ"],
    "医药制造": ["化学制药", "生物制品"],
    "汽车行业": ["乘用车", "汽车零部件"],
    "汽车整车": ["乘用车", "商用车"],
    "化工行业": ["化学制品", "化学原料"],
    "机械行业": ["通用设备", "专用设备"],
    "券商信托": ["证券Ⅱ", "多元金融"],
    "互联网服务": ["IT服务Ⅱ", "软件开发"],
    "软件服务": ["软件开发", "IT服务Ⅱ"],
    "通讯行业": ["通信设备", "通信服务"],
    "家用轻工": ["家居用品", "造纸"],
    "电源设备": ["其他电源设备Ⅱ", "电池"],
    "化纤行业": ["化学纤维"],
    "物流行业": ["物流"],
    "交运物流": ["物流"],
    "文化传媒": ["影视院线", "广告营销", "游戏Ⅱ"],
    "旅游酒店": ["旅游及景区", "酒店餐饮"],
    "电力行业": ["电力"],
    "工程建设": ["专业工程", "基础建设"],
    "水泥建材": ["水泥", "装修建材"],
    "石油行业": ["油气开采Ⅱ", "炼化及贸易"],
    "保险": ["保险Ⅱ"],
    "煤炭行业": ["煤炭开采"],
    "酿酒行业": ["白酒Ⅱ", "非白酒"],
    "家电行业": ["白色家电", "黑色家电", "小家电"],
    "食品饮料": ["食品加工", "饮料乳品"],
    "房地产": ["房地产开发"],
    "纺织服装": ["纺织制造", "服装家纺"],
    "航天航空": ["航空装备Ⅱ", "航天装备Ⅱ"],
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
    """
    Load strictly truncated W2B_RAW grid metadata.
    When cutoff is given (e.g. '2024-12-31'), physically removes dates > cutoff AND stocks
    that had zero trades on or before cutoff, ensuring zero future columns/rows leak.
    """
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


def load_raw_slice(ctx: dict, name: str, eval_only: bool = False, start_ev: int | None = None) -> np.ndarray:
    mm = np.load(W2B_RAW / f"{name}.npy", mmap_mode="r")
    if start_ev is not None:
        r0 = max(0, ctx["i16"] + start_ev)
    else:
        r0 = ctx["i16"] if eval_only else 0
    r1 = ctx["t_end"]
    ck = ctx["col_keep"]
    if len(ck) == mm.shape[1]:
        return np.array(mm[r0:r1], copy=True)
    return np.array(mm[r0:r1, ck], copy=True)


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


def compute_trad_and_flags(ctx: dict, start_ev: int = 0) -> dict[str, np.ndarray]:
    """
    Compute core PIT masks starting at event index `start_ev` (`0` = 2016-01-04, or e.g. `i21_ev - 300`
    for 2021+ factors) with ultra-low RSS (< 350 MB).
    """
    dates_all = ctx["dates_all"]
    dates_ev = ctx["dates_ev"]
    tickers = ctx["tickers"]
    bt = ctx["bt"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    s0_all = max(0, i16 + start_ev)
    s0_ev = s0_all - i16
    T_sub_all = T_all - s0_all
    T_sub_ev = T_ev - s0_ev

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    mm_ac = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ck = ctx["col_keep"]
    r1 = ctx["t_end"]

    # Compute exact listed_e from cumulative trade days on minimal bool slice
    listed_sub = np.empty((T_sub_ev, N), dtype=bool)
    ht_sub = np.empty((T_sub_all, N), dtype=bool)
    ac_ff = np.empty((T_sub_all, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]
        ht_full_c = np.array(ht_mm[:r1, cols], dtype=bool)
        listed_sub[:, c0:c1] = (np.cumsum(ht_full_c.astype(np.int16), axis=0) > 0)[i16 + s0_ev :]
        sub_ht = ht_full_c[s0_all:]
        ht_sub[:, c0:c1] = sub_ht
        del ht_full_c
        sub_ac = np.where(sub_ht, np.array(mm_ac[s0_all:r1, cols], dtype=np.float32), np.nan)
        for t in range(1, T_sub_all):
            m_nan = np.isnan(sub_ac[t])
            if m_nan.any():
                sub_ac[t, m_nan] = sub_ac[t - 1, m_nan]
        ac_ff[:, c0:c1] = sub_ac
    del ht_mm, mm_ac

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    ibse = int(np.searchsorted(dates_all, "2021-11-15"))

    mm_st = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    mm_cl = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    mm_dl = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    trad_sub = np.zeros((T_sub_ev, N), dtype=bool)
    is_st_sub = np.zeros((T_sub_ev, N), dtype=bool)
    dl_sub = np.zeros((T_sub_ev, N), dtype=np.float32)

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]
        sub_ht_ev = ht_sub[i16 + s0_ev - s0_all :, c0:c1]
        sub_st_ev = np.array(mm_st[i16 + s0_ev : r1, cols], dtype=bool)
        sub_cl_ev = np.array(mm_cl[i16 + s0_ev : r1, cols], dtype=np.float32)
        sub_dl_ev = np.array(mm_dl[i16 + s0_ev : r1, cols], dtype=np.float32)
        is_st_sub[:, c0:c1] = sub_st_ev
        dl_sub[:, c0:c1] = sub_dl_ev

        bse_c = np.ones((T_sub_ev, c1 - c0), dtype=bool)
        if ibse > i16 + s0_ev:
            bse_c[: min(ibse - (i16 + s0_ev), T_sub_ev), bt[c0:c1] == 2] = False
        trad_sub[:, c0:c1] = sub_ht_ev & (~sub_st_ev) & (sub_dl_ev >= 60) & bse_c & (sub_cl_ev >= 1.2)
    del mm_st, mm_cl, mm_dl

    is_20_sub = np.broadcast_to(is_kcb[None, :], (T_sub_ev, N)).copy()
    i20_e = int(np.searchsorted(dates_ev, "2020-08-24"))
    if i20_e < T_ev:
        loc_20 = max(0, i20_e - s0_ev)
        is_20_sub[loc_20:, is_cyb] = True

    gc.collect()
    return {
        "s0_all": s0_all,
        "s0_ev": s0_ev,
        "ht_all": ht_sub,
        "ac_ff": ac_ff,
        "listed_e": listed_sub,
        "trad_e": trad_sub,
        "is_st_e": is_st_sub,
        "dl_e": dl_sub,
        "is_20_e": is_20_sub,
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
    """Chunked low-RSS (<10MB temp) masked-cumsum causal rolling mean."""
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    k = min(w, T)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = arr[:, c0:c1]
        fin = np.isfinite(sub)
        vals = np.where(fin, sub, 0.0)
        cs_v = np.empty((T + 1, c1 - c0), dtype=np.float64)
        cs_n = np.empty((T + 1, c1 - c0), dtype=np.int32)
        cs_v[0] = 0.0; cs_n[0] = 0
        np.cumsum(vals, axis=0, out=cs_v[1:])
        np.cumsum(fin, axis=0, out=cs_n[1:])
        sv = np.empty((T, c1 - c0), dtype=np.float64)
        sn = np.empty((T, c1 - c0), dtype=np.int32)
        sv[:k] = cs_v[1 : k + 1]; sn[:k] = cs_n[1 : k + 1]
        if T > w:
            sv[w:] = cs_v[w + 1 :] - cs_v[1 : T - w + 1]
            sn[w:] = cs_n[w + 1 :] - cs_n[1 : T - w + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(sn >= mp, sv / np.maximum(sn, 1), np.nan).astype(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    """Chunked low-RSS (<10MB temp) pure-NumPy causal rolling sum."""
    if min_p == 1 and not np.isnan(arr).any():
        T, N = arr.shape
        out = np.empty((T, N), dtype=np.float32)
        k = min(w, T)
        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            cs = np.empty((T + 1, c1 - c0), dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(arr[:, c0:c1], axis=0, out=cs[1:])
            out[:k, c0:c1] = cs[1 : k + 1]
            if T > w:
                out[w:, c0:c1] = cs[w + 1 :] - cs[1 : T - w + 1]
        return out
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).sum().to_numpy(np.float32)
    return out


def rolling_std(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).std(ddof=1).to_numpy(np.float32)
    return out


def rolling_max(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).max().to_numpy(np.float32)
    return out


def rolling_median(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).median().to_numpy(np.float32)
    return out


def rolling_rank_pct(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(5, w // 3) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 200):
        c1 = min(N, c0 + 200)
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
    """For timestamps WITH real HH:MM:SS (e.g. Xueqiu, Guba, Community)."""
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


def map_report_dt_to_idx(pub_date_arr: np.ndarray, pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
    """
    Strictly PIT alignment for sell-side broker & industry reports:
      - Only if `publish_datetime` carries a genuine intraday timestamp `00:00:01 .. 14:59:59`
        on a trading day `T` can it enter `T`;
      - When `publish_datetime` is `00:00:00` (time-of-day unknown in EastMoney API!) or `>= 15:00:00`
        or on a weekend/holiday, strictly shift to next trading day via `side='right'`,
        guaranteeing ZERO post-close/intraday lookahead!
    """
    n = len(pub_date_arr)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    d_part = pd.Series(pub_date_arr, dtype="string").fillna("").str.slice(0, 10).to_numpy(dtype=str)
    t_part = pd.Series(pub_dt_arr, dtype="string").fillna("").str.slice(11, 19).to_numpy(dtype=str)
    pos_left = np.searchsorted(cal_dates, d_part, side="left")
    pos_right = np.searchsorted(cal_dates, d_part, side="right")
    n_cal = len(cal_dates)
    is_trd = (pos_left < n_cal) & (cal_dates[np.minimum(pos_left, n_cal - 1)] == d_part)
    intraday_known = (t_part > "00:00:00") & (t_part < "15:00:00")
    return np.where(is_trd & intraday_known, pos_left, pos_right).astype(np.int32)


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
    out_start_ev: int | None = None,
) -> dict[str, np.ndarray]:
    """Strictly causal PIT Parquet -> (T, N) float32 loader using `side='right'` and minimal row allocation."""
    import pyarrow.parquet as pq

    cutoff = ctx["cutoff"]
    dates_all = ctx["dates_all"]
    i16, T_all, N = ctx["i16"], ctx["T_all"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    if out_start_ev is not None:
        s0_all = max(0, i16 + out_start_ev - max_stale)
        s0_out_all = max(0, i16 + out_start_ev)
    else:
        s0_all = 0
        s0_out_all = i16 if eval_only_out else 0
    T_buf = T_all - s0_all

    read_cols = list(dict.fromkeys([code_col, dt_col] + (raw_cols if raw_cols is not None else cols)))
    mats = {c: np.full((T_buf, N), np.nan, dtype=np.float32) for c in cols}
    best_ntc = np.zeros((T_buf, N), dtype=np.int32)

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=60_000, columns=read_cols):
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
        ai_ok = np.maximum(ai_arr[ord_sub] - s0_all, 0)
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
        pa.default_memory_pool().release_unused()
    del best_ntc
    pa.default_memory_pool().release_unused()
    gc.collect()

    out = {}
    lim_fill = max(0, max_stale - 1)
    cut_rel = s0_out_all - s0_all
    for col in cols:
        m = mats.pop(col)
        if lim_fill > 0:
            for c0 in range(0, N, 500):
                c1 = min(N, c0 + 500)
                m[:, c0:c1] = pd.DataFrame(m[:, c0:c1]).ffill(limit=lim_fill).to_numpy(np.float32)
        out[col] = m[cut_rel:].copy()
        del m
    pa.default_memory_pool().release_unused()
    gc.collect()
    return out


class FactorCollector:
    def __init__(
        self,
        mode: str,
        out_dir: Path,
        eval_ev_indices: np.ndarray | None = None,
        keep_names: set[str] | None = None,
        cutoff_tag: str = "full",
        i21_ev: int = 0,
        T_ev: int = 0,
    ):
        self.mode = mode
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.eval_ev_indices = eval_ev_indices
        self.keep_names = keep_names
        self.cutoff_tag = cutoff_tag
        self.i21_ev = int(i21_ev)
        self.T_ev = int(T_ev)
        self.registry: list[dict] = []
        self._seen: set[str] = set()

    def add(
        self,
        name: str,
        domain: str,
        mat_ev: np.ndarray,
        desc: str = "",
        granularity: str = "continuous",
        era_scope: str = "2021_plus_only",
        hyp_id: str = "",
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
            "hyp_id": hyp_id,
        })
        if self.mode == "slice":
            assert self.eval_ev_indices is not None
            sl = np.asarray(mat_ev[self.eval_ev_indices], dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            arr = np.asarray(mat_ev, dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", arr)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def add_21(
        self,
        name: str,
        domain: str,
        mat_21: np.ndarray,
        desc: str = "",
        granularity: str = "continuous",
        era_scope: str = "2021_plus_only",
        hyp_id: str = "",
    ) -> None:
        """Accepts a `(T_ev - i21_ev, N)` array for 2021+ era, saving zero-padded-NaN `(T_ev, N)` on cache_selected."""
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
            "hyp_id": hyp_id,
        })
        if self.mode == "slice":
            assert self.eval_ev_indices is not None
            idx21 = self.eval_ev_indices - self.i21_ev
            assert (idx21 >= 0).all(), f"eval_ev_indices contains pre-2021 date!"
            sl = np.asarray(mat_21[idx21], dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            assert self.T_ev > self.i21_ev
            full = np.full((self.T_ev, mat_21.shape[1]), np.nan, dtype=np.float32)
            full[self.i21_ev :] = np.asarray(mat_21, dtype=np.float32)
            np.save(self.out_dir / f"{name}.npy", full)
            del full
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
