#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
u_common.py
Shared low-RSS (<1.8 GB) utilities, strictly PIT causal grid loaders, SW1/2/3 mapper,
cross-sectional rankers, Newey-West quadratic regression, IS sweet-spot calibration,
strict PIT nonlinear folding transforms (`bell`, `u`, `sweet_zone`), and OOS evaluator.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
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
RD029_DIR = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf"

REFINERY_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery"
S1_ROOT = REFINERY_ROOT / "s1_policy_bottom"
S1_W1_DIR = S1_ROOT / "w1_data_and_events"
S1_W1B_DIR = S1_ROOT / "w1b_policy_llm_and_pm_leaders"
S2_ROOT = REFINERY_ROOT / "s2_subbeta_rotation"
S2_W1A_DIR = S2_ROOT / "w1a_60m_mainline_dna"
S2_W1B_DIR = S2_ROOT / "a2_w1b_regime_and_defense"

MINE_DIR = REFINERY_ROOT / "nonlinear_u_shape_mine"
CACHE_BANK_DIR = MINE_DIR / "_tmp_bank_slices"
EXPORT_DIR = MINE_DIR / "nonlinear_bell_factors_pit"

S1_CACHES = [
    ("s1_w2a", S1_ROOT / "_cache/w2a_top60_factors"),
    ("s1_w2b", S1_ROOT / "_cache/w2b_top60_factors"),
    ("s1_w2c", S1_ROOT / "_cache/w2c_top40_factors"),
]
S2_CACHES = [
    ("s2_w2a", S2_ROOT / "_cache/w2a_top60_factors"),
]

COST_RT = 0.0030
EVAL_START = "2016-01-04"
REBAL_STEP = 5
AMT20_FLOOR_YUAN = 2.0e8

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

TOP_INST_BROKERS: frozenset[str] = frozenset({
    "中信证券", "中金公司", "华泰证券", "广发证券", "国泰君安", "海通证券",
    "招商证券", "申万宏源", "兴业证券", "长江证券", "东吴证券", "民生证券",
    "国信证券", "中信建投", "浙商证券", "天风证券", "开源证券", "国金证券",
})

IND_TO_SW2_ALIASES: dict[str, list[str]] = {
    "银行Ⅱ": ["国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ"],
    "银行": ["国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ"],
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


def check_mem(tag: str, limit_mb: float = 1780.0) -> float:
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


def compute_trad_and_amt20_T(ctx: dict) -> dict[str, np.ndarray]:
    """
    Compute strictly <= T causal masks and forward-filled `adj_close = close_raw / qfq_factor`.
    Includes delisted stocks up to last trading day AND BSE (`bt==2`) from 2021-11-15 onward.
    Enforces `amt20 >= 2.0e8`, ex-ST, `days_listed >= 60`, `close_raw >= 1.2`.
    """
    dates_all = ctx["dates_all"]
    dates_ev = ctx["dates_ev"]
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
    trad_T = np.zeros((T_ev, N), dtype=bool)
    trad_amt20_T = np.zeros((T_ev, N), dtype=bool)
    amt20_e = np.empty((T_ev, N), dtype=np.float32)

    ibse = int(np.searchsorted(dates_ev, "2021-11-15"))
    bse_ok = np.ones((T_ev, N), dtype=bool)
    if ibse > 0:
        bse_ok[: min(ibse, T_ev), bt == 2] = False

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
        sub_st_e = np.array(st_mm[i16:r1, cols], dtype=bool)
        sub_dl_e = np.array(dl_mm[i16:r1, cols], dtype=np.float32)
        sub_cl_e = sub_cl[i16:]
        sub_a20_e = np.array(a20_mm[i16:r1, cols], dtype=np.float32)
        amt20_e[:, c0:c1] = sub_a20_e

        m_tr = sub_ht_e & (~sub_st_e) & (sub_dl_e >= 60.0) & (sub_cl_e >= 1.2) & bse_ok[:, c0:c1]
        trad_T[:, c0:c1] = m_tr
        trad_amt20_T[:, c0:c1] = m_tr & np.isfinite(sub_a20_e) & (sub_a20_e >= AMT20_FLOOR_YUAN)

    del ht_mm, cl_mm, qf_mm, st_mm, dl_mm, a20_mm, bse_ok
    gc.collect()
    return {
        "ht_all": ht_all,
        "ht_e": ht_all[i16:].copy(),
        "ac_ff": ac_ff,
        "amt20_e": amt20_e,
        "trad_T": trad_T,
        "trad_amt20_T": trad_amt20_T,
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
    k = min(w, T)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = arr[:, c0:c1]
        fin = np.isfinite(sub)
        vals = np.where(fin, sub, 0.0)
        cs_v = np.empty((T + 1, c1 - c0), dtype=np.float64)
        cs_n = np.empty((T + 1, c1 - c0), dtype=np.int32)
        cs_v[0] = 0.0
        cs_n[0] = 0
        np.cumsum(vals, axis=0, out=cs_v[1:])
        np.cumsum(fin, axis=0, out=cs_n[1:])
        sv = np.empty((T, c1 - c0), dtype=np.float64)
        sn = np.empty((T, c1 - c0), dtype=np.int32)
        sv[:k] = cs_v[1 : k + 1]
        sn[:k] = cs_n[1 : k + 1]
        if T > w:
            sv[w:] = cs_v[w + 1 :] - cs_v[1 : T - w + 1]
            sn[w:] = cs_n[w + 1 :] - cs_n[1 : T - w + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(sn >= mp, sv / np.maximum(sn, 1), np.nan).astype(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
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


def rolling_rank_pct(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(5, w // 3) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).rank(pct=True).to_numpy(np.float32)
    return out


def cs_rank_pct(mat: np.ndarray, active_mask: np.ndarray, min_n: int = 20) -> np.ndarray:
    """Daily cross-sectional percentile rank in (0, 1] strictly over `active_mask & isfinite`."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]))
        k = len(cols)
        if k >= min_n:
            out[t, cols] = (rankdata(mat[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def cs_rel_sw2_diff(mat: np.ndarray, sw2_mat: np.ndarray, active_mask: np.ndarray, unk2: int, n_sw2: int) -> np.ndarray:
    """Subtract daily cross-sectional SW2 mean from stock values (purely <= T causal)."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        ok = active_mask[t] & np.isfinite(mat[t]) & (sw2_mat[t] >= 0) & (sw2_mat[t] != unk2)
        if not ok.any():
            continue
        cols = np.flatnonzero(ok)
        g = sw2_mat[t, cols].astype(np.int32)
        v = mat[t, cols].astype(np.float64)
        cnt = np.bincount(g, minlength=n_sw2)
        sums = np.bincount(g, weights=v, minlength=n_sw2)
        means = np.where(cnt >= 3, sums / np.maximum(cnt, 1), np.nan)
        diff = v - means[g]
        out[t, cols] = diff.astype(np.float32)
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


def map_report_dt_to_idx(pub_date_arr: np.ndarray, pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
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


# ---------------------------------------------------------------------------
# Nonlinear U-Shape Statistical Engine
# ---------------------------------------------------------------------------

def newey_west_tstat(vals: np.ndarray, lag: int = 3) -> tuple[float, float]:
    """Compute mean and Newey-West HAC t-stat on a finite 1D time series."""
    v = vals[np.isfinite(vals)].astype(np.float64)
    n = len(v)
    if n < 8:
        return np.nan, np.nan
    m = float(np.mean(v))
    d = v - m
    gamma0 = float(np.dot(d, d) / n)
    var = gamma0
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / float(lag + 1)
        gam = float(np.dot(d[l:], d[:-l]) / n)
        var += 2.0 * w * gam
    if var <= 1e-18:
        return m, 0.0
    se = np.sqrt(var / n)
    return m, float(m / se)


def fit_is_nonlinear(
    raw_mat: np.ndarray,
    r_mat: np.ndarray,
    ex_mat: np.ndarray,
    eval_pool: np.ndarray,
    is_date_mask: np.ndarray,
    nw_lag: int = 3,
    min_n: int = 50,
) -> dict:
    """
    Strictly IS-only calibration of:
      - D1..D10 decile profile `prof_IS`
      - Fama-MacBeth quadratic regression `ex_cs = a + b1*(r-0.5) + b2*(r-0.5)^2`
      - Shape classification: INVERTED_U / POSITIVE_U / LINEAR_DOMINANT / FLAT_OR_SPARSE
      - `mu_IS*`, `q_lo_IS`, `q_hi_IS`, `best_lin_sign`
    """
    is_idxs = np.flatnonzero(is_date_mask)
    T_is = len(is_idxs)
    if T_is < 15:
        return {"valid": False, "reason": "too_few_is_dates", "n_is_dates": T_is}

    d_means = np.full((T_is, 10), np.nan, dtype=np.float64)
    b1_arr = np.full(T_is, np.nan, dtype=np.float64)
    b2_arr = np.full(T_is, np.nan, dtype=np.float64)
    lin_ics = np.full(T_is, np.nan, dtype=np.float64)
    n_uniq_list = []

    for pos, t in enumerate(is_idxs):
        m = eval_pool[t] & np.isfinite(r_mat[t]) & np.isfinite(ex_mat[t]) & np.isfinite(raw_mat[t])
        cnt_m = int(m.sum())
        if cnt_m < min_n:
            continue
        xv_raw = raw_mat[t, m]
        n_uniq = int(len(np.unique(xv_raw)))
        n_uniq_list.append(n_uniq)
        if n_uniq < 10:
            continue
        rv = r_mat[t, m].astype(np.float64)
        yv = ex_mat[t, m].astype(np.float64)
        z = rv - 0.5
        if float(np.std(z)) < 0.12:
            continue

        # 1) Decile profile using fixed rank bins [0,0.1)..[0.9,1.0]
        bins = np.clip(np.floor((rv - 1e-7) * 10.0).astype(np.int32), 0, 9)
        bc = np.bincount(bins, minlength=10)
        bs = np.bincount(bins, weights=yv, minlength=10)
        ok_b = bc >= 3
        d_means[pos, ok_b] = bs[ok_b] / bc[ok_b]

        # 2) OLS quadratic [1, z, z^2]
        z2 = z * z
        s0 = float(cnt_m)
        sz = float(np.sum(z))
        sz2 = float(np.sum(z2))
        sz3 = float(np.sum(z * z2))
        sz4 = float(np.sum(z2 * z2))
        XTX = np.array([[s0, sz, sz2], [sz, sz2, sz3], [sz2, sz3, sz4]], dtype=np.float64)
        XTy = np.array([float(np.sum(yv)), float(np.dot(z, yv)), float(np.dot(z2, yv))], dtype=np.float64)
        try:
            coef = np.linalg.solve(XTX + np.eye(3) * 1e-10, XTy)
            b1_arr[pos] = coef[1]
            b2_arr[pos] = coef[2]
        except np.linalg.LinAlgError:
            pass

        # 3) Spearman Rank IC (linear)
        ry = rankdata(yv, method="average") - (cnt_m + 1.0) / 2.0
        rz = rv - float(np.mean(rv))
        den = np.linalg.norm(rz) * np.linalg.norm(ry)
        if den > 1e-12:
            lin_ics[pos] = float(np.dot(rz, ry) / den)

    n_valid_reg = int(np.isfinite(b2_arr).sum())
    if n_valid_reg < 15:
        return {"valid": False, "reason": "sparse_or_low_uniq", "n_is_dates": n_valid_reg}

    pop_frac = np.mean(np.isfinite(d_means), axis=0)
    n_pop_deciles = int(np.sum(pop_frac >= 0.40))
    prof_is = np.nanmean(d_means, axis=0)

    b1_m, t_b1 = newey_west_tstat(b1_arr, lag=nw_lag)
    b2_m, t_b2 = newey_west_tstat(b2_arr, lag=nw_lag)
    lin_ic_m, t_lin = newey_west_tstat(lin_ics, lag=nw_lag)
    best_lin_sign = 1 if (not np.isfinite(lin_ic_m) or lin_ic_m >= 0.0) else -1

    if n_pop_deciles < 8 or not np.isfinite(b2_m) or not np.isfinite(t_b2):
        return {
            "valid": True,
            "shape_class": "SPARSE_TIED",
            "n_is_dates": n_valid_reg,
            "n_pop_deciles": n_pop_deciles,
            "prof_is": prof_is,
            "beta1": b1_m,
            "t_beta1": t_b1,
            "beta2": b2_m,
            "t_beta2": t_b2,
            "is_lin_ic": lin_ic_m,
            "best_lin_sign": best_lin_sign,
            "mu_IS": 0.55,
            "q_lo_IS": 0.30,
            "q_hi_IS": 0.70,
        }

    mid_m = float(np.nanmean(prof_is[3:7]))
    left_m = float(np.nanmean(prof_is[0:2]))
    right_m = float(np.nanmean(prof_is[8:10]))

    if b2_m < 0.0 and t_b2 <= -2.0 and mid_m > left_m and mid_m > right_m:
        shape_class = "INVERTED_U"
    elif b2_m > 0.0 and t_b2 >= 2.0 and left_m > mid_m and right_m > mid_m:
        shape_class = "POSITIVE_U"
    elif np.isfinite(t_b1) and abs(t_b1) >= 2.0:
        shape_class = "LINEAR_DOMINANT"
    else:
        shape_class = "FLAT_OR_WEAK"

    # Smoothed 3-neighbor IS profile for sweet spot center mu_IS* (ONLY from IS!)
    sm = np.array([np.nanmean(prof_is[max(0, k - 1) : min(10, k + 2)]) for k in range(10)], dtype=np.float64)
    if shape_class == "POSITIVE_U":
        k_star = int(np.nanargmin(sm[2:8])) + 2
    else:
        k_star = int(np.nanargmax(sm[2:8])) + 2
    mu_is = round(k_star * 0.10 + 0.05, 2)

    # Calibrate asymmetric bounds [q_lo_IS, q_hi_IS] purely from IS prof_is
    k_lo, k_hi = k_star, k_star
    if shape_class == "POSITIVE_U":
        while k_lo > 1 and (prof_is[k_lo - 1] < 0.0 or (k_star - k_lo) < 1):
            k_lo -= 1
        while k_hi < 8 and (prof_is[k_hi + 1] < 0.0 or (k_hi - k_star) < 1):
            k_hi += 1
    else:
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
    q_lo_is = round(k_lo * 0.10, 2)
    q_hi_is = round((k_hi + 1) * 0.10, 2)

    return {
        "valid": True,
        "shape_class": shape_class,
        "n_is_dates": n_valid_reg,
        "n_pop_deciles": n_pop_deciles,
        "avg_n_uniq": float(np.mean(n_uniq_list)) if n_uniq_list else 0.0,
        "prof_is": prof_is,
        "beta1": b1_m,
        "t_beta1": t_b1,
        "beta2": b2_m,
        "t_beta2": t_b2,
        "is_lin_ic": lin_ic_m,
        "t_lin_ic": t_lin,
        "best_lin_sign": best_lin_sign,
        "mid_m": mid_m,
        "left_m": left_m,
        "right_m": right_m,
        "mu_IS": mu_is,
        "q_lo_IS": q_lo_is,
        "q_hi_IS": q_hi_is,
    }


def apply_transform(
    r_mat: np.ndarray,
    kind: str,
    mu: float,
    q_lo: float = 0.30,
    q_hi: float = 0.70,
    lin_sign: int = 1,
) -> np.ndarray:
    """
    Strictly PIT deterministic nonlinear folding transforms on cross-sectional rank `r_mat` in (0, 1].
    Kinds:
      - `linear`: `lin_sign * (r - 0.5)`
      - `bell`: `-|r - mu|`
      - `u`: `+|r - mu|`
      - `sweet_zone_inv`: asymmetric tent peaking at +1 at `mu`, 0 at `q_lo`/`q_hi`, <0 outside
      - `sweet_zone_u`: negated asymmetric tent (minimum at -1 at `mu`, >0 in tails outside `[q_lo, q_hi]`)
    """
    if kind == "linear":
        return (float(lin_sign) * (r_mat - np.float32(0.5))).astype(np.float32)
    if kind == "bell":
        return (-np.abs(r_mat - np.float32(mu))).astype(np.float32)
    if kind == "u":
        return (np.abs(r_mat - np.float32(mu))).astype(np.float32)
    if kind in ("sweet_zone_inv", "sweet_zone_u"):
        hl = max(float(mu - q_lo), 0.05)
        hr = max(float(q_hi - mu), 0.05)
        tent = np.where(
            r_mat <= np.float32(mu),
            np.float32(1.0) - (np.float32(mu) - r_mat) / np.float32(hl),
            np.float32(1.0) - (r_mat - np.float32(mu)) / np.float32(hr),
        )
        tent = np.clip(tent, np.float32(-2.0), np.float32(1.0))
        if kind == "sweet_zone_u":
            tent = -tent
        return np.where(np.isfinite(r_mat), tent, np.nan).astype(np.float32)
    raise ValueError(f"Unknown transform kind: {kind}")


def eval_signal_metrics(
    sig_mat: np.ndarray,
    ex_mat: np.ndarray,
    raw_net_mat: np.ndarray,
    eval_pool: np.ndarray,
    date_mask: np.ndarray,
    min_n: int = 30,
) -> dict:
    """Evaluate Rank IC, ICIR, Top10% ex_cs, Top10% raw_net, Top10% WR on given date_mask."""
    idxs = np.flatnonzero(date_mask)
    ics, t10_ex, t10_raw, wr_ex, wr_raw = [], [], [], [], []
    for t in idxs:
        m = eval_pool[t] & np.isfinite(sig_mat[t]) & np.isfinite(ex_mat[t]) & np.isfinite(raw_net_mat[t])
        k = int(m.sum())
        if k < min_n:
            continue
        xv = sig_mat[t, m].astype(np.float64)
        ev = ex_mat[t, m].astype(np.float64)
        rv = raw_net_mat[t, m].astype(np.float64)
        if float(np.std(xv)) < 1e-12:
            continue
        rx = rankdata(xv, method="average") - (k + 1.0) / 2.0
        ry = rankdata(ev, method="average") - (k + 1.0) / 2.0
        den = np.linalg.norm(rx) * np.linalg.norm(ry)
        if den > 1e-12:
            ics.append(float(np.dot(rx, ry) / den))

        # Top 10% portfolio (tie-safe via descending mergesort + rank threshold)
        n_top = max(5, int(np.ceil(k * 0.10)))
        ord_i = np.argsort(-xv, kind="mergesort")[:n_top]
        m_ex = float(np.mean(ev[ord_i]))
        m_rw = float(np.mean(rv[ord_i]))
        t10_ex.append(m_ex)
        t10_raw.append(m_rw)
        wr_ex.append(1.0 if m_ex > 0.0 else 0.0)
        wr_raw.append(1.0 if m_rw > 0.0 else 0.0)

    if len(ics) < 5:
        return {
            "n_dates": len(ics),
            "rank_ic": np.nan,
            "icir": np.nan,
            "top10_ex_pct": np.nan,
            "top10_raw_pct": np.nan,
            "top10_wr_ex_pct": np.nan,
            "top10_wr_raw_pct": np.nan,
        }
    ic_arr = np.array(ics, dtype=np.float64)
    ic_m = float(np.mean(ic_arr))
    ic_s = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else np.nan
    icir = float(ic_m / ic_s * np.sqrt(52.0)) if (np.isfinite(ic_s) and ic_s > 1e-9) else 0.0
    return {
        "n_dates": len(ics),
        "rank_ic": round(ic_m, 5),
        "icir": round(icir, 3),
        "top10_ex_pct": round(float(np.mean(t10_ex)) * 100.0, 3),
        "top10_raw_pct": round(float(np.mean(t10_raw)) * 100.0, 3),
        "top10_wr_ex_pct": round(float(np.mean(wr_ex)) * 100.0, 1),
        "top10_wr_raw_pct": round(float(np.mean(wr_raw)) * 100.0, 1),
    }


def eval_oos_decile_profile(
    r_mat: np.ndarray,
    ex_mat: np.ndarray,
    eval_pool: np.ndarray,
    date_mask: np.ndarray,
    min_n: int = 30,
) -> tuple[np.ndarray, float, float]:
    """Check OOS decile profile and OOS quadratic beta2 (for diagnostic reporting only)."""
    idxs = np.flatnonzero(date_mask)
    d_means = np.full((len(idxs), 10), np.nan, dtype=np.float64)
    b2_list = []
    for pos, t in enumerate(idxs):
        m = eval_pool[t] & np.isfinite(r_mat[t]) & np.isfinite(ex_mat[t])
        cnt_m = int(m.sum())
        if cnt_m < min_n:
            continue
        rv = r_mat[t, m].astype(np.float64)
        yv = ex_mat[t, m].astype(np.float64)
        z = rv - 0.5
        if float(np.std(z)) < 0.12:
            continue
        bins = np.clip(np.floor((rv - 1e-7) * 10.0).astype(np.int32), 0, 9)
        bc = np.bincount(bins, minlength=10)
        bs = np.bincount(bins, weights=yv, minlength=10)
        ok_b = bc >= 2
        d_means[pos, ok_b] = bs[ok_b] / bc[ok_b]
        z2 = z * z
        XTX = np.array(
            [
                [float(cnt_m), float(np.sum(z)), float(np.sum(z2))],
                [float(np.sum(z)), float(np.sum(z2)), float(np.sum(z * z2))],
                [float(np.sum(z2)), float(np.sum(z * z2)), float(np.sum(z2 * z2))],
            ],
            dtype=np.float64,
        )
        XTy = np.array([float(np.sum(yv)), float(np.dot(z, yv)), float(np.dot(z2, yv))], dtype=np.float64)
        try:
            coef = np.linalg.solve(XTX + np.eye(3) * 1e-10, XTy)
            b2_list.append(float(coef[2]))
        except np.linalg.LinAlgError:
            pass
    prof = np.nanmean(d_means, axis=0) if len(idxs) else np.full(10, np.nan)
    b2_m, t_b2 = newey_west_tstat(np.array(b2_list, dtype=np.float64), lag=3)
    return prof, b2_m, t_b2
