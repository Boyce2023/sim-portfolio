#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Shared PIT utilities, SW2021+SW2014 industry resolver, US-chain mapper, and strict memory guard for Module 1C.
Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
TRACK_DIR = SIM / "backtests_astock/inst_beta_20261127/astock2_track"
CACHE_DIR = TRACK_DIR / "_cache_1c"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem_guard(stage: str, limit_mb: float = 1950.0) -> None:
    mb = rss_mb()
    print(f"[MEM-1C] {stage}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded safety guard {limit_mb} MB at {stage}")


def tag_for_cutoff(cutoff: str) -> str:
    return "full" if cutoff >= "2026-11-26" else f"trunc_{cutoff.replace('-', '')}"


# Deterministic static SW2014 prefix -> (sw1, sw2_proxy) for pre-2021 intervals (zero future leak)
SW2014_P4_MAP = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"),
    "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"),
    "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"), "2603": ("机械设备", "轨交设备Ⅱ"),
    "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"),
    "2801": ("汽车", "乘用车"), "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"),
    "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"), "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"),
    "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"),
    "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"), "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"),
    "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"),
    "4101": ("公用事业", "电力"), "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"),
    "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"), "4203": ("交通运输", "航空机场"),
    "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"),
    "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"),
    "4601": ("社会服务", "酒店餐饮"), "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"),
    "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"),
    "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"),
    "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"), "7203": ("传媒", "影视院线"),
    "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}

SW_P2_MAP = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子",
    "28": "汽车", "33": "家用电器", "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造",
    "37": "医药生物", "41": "公用事业", "42": "交通运输", "43": "房地产", "45": "商贸零售",
    "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机",
    "72": "传媒", "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}

# 7 US Supply Chain Groups (0..6) for A-share SW2/SW1 mapping
# 0: AI Compute / Optical / PCB / Server
# 1: Semiconductor Equip / IC / Analog
# 2: Power Grid / Industrial Equip / HVAC
# 3: EV / Solar / Energy Storage
# 4: Consumer Electronics / Apple Chain
# 5: Innovative Pharma / CXO / Biotech
# 6: Copper / Gold / Energy Resources
US_CHAIN_NAMES = [
    "AI_OPTIC_PCB",
    "SEMI_EQUIP_IC",
    "POWER_GRID_IND",
    "EV_SOLAR_ESS",
    "APPLE_ELEC",
    "PHARMA_CXO",
    "METALS_ENERGY",
]


def map_sw_to_us_chain(sw1: str, sw2: str) -> int:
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


def load_pit_industries(cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load strictly PIT SW2021 (with deterministic SW2014 prefix map for pre-2021) + CSRC fallback <= cutoff.
    """
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"] <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic_str"] = sw["industry_code"].astype(str).str.strip()

    # Fill pre-2021 missing sw1/sw2 deterministically from static SW2014 taxonomy
    sw1_list = sw["sw1"].tolist()
    sw2_list = sw["sw2"].tolist()
    sw3_list = sw["sw3"].tolist()
    ic_list = sw["ic_str"].tolist()
    for i in range(len(sw)):
        if pd.isna(sw1_list[i]) or not sw1_list[i]:
            ic = ic_list[i]
            p4, p2 = ic[:4], ic[:2]
            if p4 in SW2014_P4_MAP:
                s1, s2 = SW2014_P4_MAP[p4]
            else:
                s1 = SW_P2_MAP.get(p2, "")
                s2 = s1
            sw1_list[i] = s1 if s1 else None
            sw2_list[i] = s2 if s2 else None
            sw3_list[i] = s2 if s2 else None
    sw["sw1"] = sw1_list
    sw["sw2"] = sw2_list
    sw["sw3"] = sw3_list
    sw = sw[sw["sw1"].notna()].sort_values(["c6", "start_date"]).reset_index(drop=True)

    csrc = pd.read_csv(DATA_DIR / "csrc_industry_pit_clean.csv")
    csrc["c6"] = csrc["sec_code"].astype(str).str.zfill(6)
    csrc["start_dt"] = csrc["start_date"].astype(str).str.slice(0, 10)
    csrc["csrc_ind"] = csrc["industry"].fillna("").astype(str)
    csrc["csrc_prefix"] = csrc["csrc_ind"].str.slice(0, 3)
    csrc = csrc[(csrc["start_dt"] <= cutoff) & (csrc["csrc_ind"] != "")].sort_values(["c6", "start_dt"]).reset_index(drop=True)

    sw1_names = sorted(sw["sw1"].dropna().unique().tolist())
    sw2_names = sorted(sw["sw2"].dropna().unique().tolist())
    sw3_names = sorted(sw["sw3"].dropna().unique().tolist())
    csrc_prefs = sorted(csrc["csrc_prefix"].unique().tolist())

    vocab = {
        "sw1_names": sw1_names,
        "sw2_names": sw2_names,
        "sw3_names": sw3_names,
        "csrc_prefs": csrc_prefs,
        "sw1_to_id": {k: i for i, k in enumerate(sw1_names)},
        "sw2_to_id": {k: i for i, k in enumerate(sw2_names)},
        "sw3_to_id": {k: i for i, k in enumerate(sw3_names)},
        "csrc_to_id": {k: i for i, k in enumerate(csrc_prefs)},
    }
    return sw[["c6", "start_date", "sw1", "sw2", "sw3"]], csrc[["c6", "start_dt", "csrc_prefix"]], vocab


def map_notice_date_to_avail_idx(notice_dt_ser: pd.Series, cal_dates: np.ndarray) -> np.ndarray:
    """
    Strict PIT NOTICE_DATE < trade_date:
    Returns index of FIRST trading day strictly greater than NOTICE_DATE (i.e. NOTICE_DATE <= T-1).
    """
    n_cal = len(cal_dates)
    dt_str = pd.to_datetime(notice_dt_ser).dt.strftime("%Y-%m-%d").to_numpy(dtype=str)
    idx = np.searchsorted(cal_dates, dt_str, side="right").astype(np.int32)
    return np.minimum(idx, n_cal)


def winsorize_cs(arr: np.ndarray, q_low: float = 0.01, q_high: float = 0.99) -> np.ndarray:
    fin = np.isfinite(arr)
    if fin.sum() < 20:
        return arr
    lo, hi = np.quantile(arr[fin], [q_low, q_high])
    return np.clip(arr, lo, hi)
