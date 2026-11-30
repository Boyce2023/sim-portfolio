#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_common_v3.py
Shared low-RSS (<2.0 GB) utilities & SW2 industry taxonomy for InstBeta V3.0 Pure Long-Hold Strategies.
Enforces:
- Single-thread BLAS/Arrow + float32 + mmap_mode="r"
- ZERO yfinance, ZERO akshare
- Unified (2891 x 5828) grid alignment matching W2B & V2.1
"""
from __future__ import annotations
import os, sys, resource, json
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM}/data"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"

W2A_MMAP = f"{INST_ROOT}/astock_track/wave2_pv_stability/_mmap"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W3_DIR = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"
W3_CACHE = f"{W3_DIR}/_cache"
C1_FAC_DIR = f"{W3_CACHE}/1c_factors"
W3_ALT_DIR = f"{W3_CACHE}/alt_factors"

V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P1_DIR = f"{V2_ROOT}/p1_beta_valve"
P2_DIR = f"{V2_ROOT}/p2_exit_and_entry_floor"
P2_CACHE = f"{P2_DIR}/_cache"
P3_CACHE = f"{V2_ROOT}/p3_scorecards_v2/_cache"
V2_ALT_DIR = f"{P3_CACHE}/alt_v2"
P4_CACHE = f"{V2_ROOT}/p4_v21_final/_cache"
A2_V2_DIR = f"{V2_ROOT}/astock2_v2_track"

V3_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p3_pure_long_hold_strategies"
V3_CACHE = f"{V3_DIR}/_cache"
V3_SCORE_DIR = f"{V3_CACHE}/scores_v3"
P2_AUTOPSY_CACHE = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy/_cache"

for _d in (V3_DIR, V3_CACHE, V3_SCORE_DIR):
    os.makedirs(_d, exist_ok=True)

# Pure SW2 Sector Taxonomy (strictly domain-separated, zero overlap between Growth & Cycle/Aero, zero Insurance/Bank in S1)
GROWTH_TECH_SW2 = {
    "半导体", "元件", "消费电子", "光学光电子", "电子化学品Ⅱ", "其他电子Ⅱ",
    "通信设备", "通信服务", "计算机设备", "软件开发", "IT服务Ⅱ",
    "电池", "光伏设备", "电网设备", "风电设备", "其他电源设备Ⅱ", "电机Ⅱ",
    "自动化设备", "专用设备", "通用设备", "汽车零部件", "乘用车",
    "化学制药", "生物制品", "医疗器械", "医疗服务",
    "游戏Ⅱ", "数字媒体", "军工电子Ⅱ",
}

CYCLE_ENERGY_AERO_SW2 = {
    "小金属", "工业金属", "能源金属", "贵金属",
    "煤炭开采", "油气开采Ⅱ", "油服工程", "炼化及贸易",
    "化学原料", "农化制品",
    "航天装备Ⅱ", "航空装备Ⅱ", "航海装备Ⅱ",
}

EXCLUDED_FIN_RE_SW2 = {
    "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ",
    "保险Ⅱ", "证券Ⅱ", "多元金融",
    "房地产开发", "房地产服务", "未知",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1950.0) -> None:
    mb = rss_mb()
    print(f"[MEM-V3] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb:.1f} MB at {tag}")


def get_grid_meta() -> dict:
    d2b = np.load(f"{W2B_MMAP}/raw/dates.npy")
    i0_2b = int(np.flatnonzero(d2b >= "2015-01-05")[0])
    dates_ev = np.array([str(x) for x in d2b[i0_2b:]], dtype="<U10")
    tickers_2b = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/tickers.npy")], dtype="<U12")
    codes_2b = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")], dtype="<U6")

    tickers_2a = np.array([str(x) for x in np.load(f"{W2A_MMAP}/raw/tickers.npy")], dtype="<U12")
    tk2b_map = {t: j for j, t in enumerate(tickers_2b)}
    map_2a_to_2b = np.array([tk2b_map[t] for t in tickers_2a], dtype=np.int32)

    reg_df = pd.read_parquet(f"{W2B_MMAP}/aligned_regimes.parquet").iloc[i0_2b:].reset_index(drop=True)
    assert np.array_equal(reg_df["date_str"].to_numpy(dtype=str), dates_ev), "Regime date mismatch!"
    return {
        "i0_2b": i0_2b,
        "T_all_2b": len(d2b),
        "T_e": len(dates_ev),
        "N": len(tickers_2b),
        "dates_ev": dates_ev,
        "tickers_2b": tickers_2b,
        "codes_2b": codes_2b,
        "map_2a_to_2b": map_2a_to_2b,
        "reg_df": reg_df,
    }


def build_sw2_class_vec() -> tuple[np.ndarray, list[str], dict]:
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    sw2_list = vocab["sw2"]
    n_sw2 = len(sw2_list) + 1
    cls = np.full(n_sw2, 3, dtype=np.int8)  # default 3 = Quality/Consumer/Industrial
    cls[int(vocab["unk2"])] = 0
    for gid, name in enumerate(sw2_list):
        if name in GROWTH_TECH_SW2:
            cls[gid] = 1
        elif name in CYCLE_ENERGY_AERO_SW2:
            cls[gid] = 2
        elif name in EXCLUDED_FIN_RE_SW2:
            cls[gid] = 0
        else:
            cls[gid] = 3
    return cls, sw2_list, vocab
