#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 13 Task 13B: Live 2026-11-27 Sector Regime Map & KS_01..KS_15 Mine-Clearing Scanner
Anchored strictly to 2026-11-27 close (cninfo notices through 2026-11-27 23:59:59 CST;
US/Global series strictly date_us < 2026-11-27; community <= 2026-11-27 15:00:00 CST).

Hard Engineering & Data Iron Laws:
- Single-threaded BLAS/Arrow (OMP/OPENBLAS/MKL=1, pa cpu/io=1), Peak RSS < 2.0 GB
- ZERO akshare, ZERO yfinance
- All SQLite connections strictly ?mode=ro (uri=True)
- Exclude hk_daily.parquet (stale 2026-09-08)
- 100% sector-agnostic, ZERO D8 sell-side target prices or ratings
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
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import resource
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
US_DB_DIR = DATA_DIR / "us_price_db"

SW_PARQ = SIM / "backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
STMT_PARQ = DATA_DIR / "a_three_statements_pit_2015_2026.parquet"
PRE_PARQ = DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet"
IND_REP_PARQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
PM_CONS_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
PM_HOLD_PARQ = DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
ST_JSON = DATA_DIR / "st_universe.json"

CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
XQ_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
ASTOCK_COMM_DB = DATA_DIR / "astock_community_5y_pit.db"

WAVE3_JSON = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave3_cross_and_live/monday_20261130_buyside_deep_vetting.json"
WAVE7_JSON = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave7_fundamentals_and_s1_vetting/monday_20261130_s1_sealed_top10_vetting.json"
KS_RULES_JSON = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave9_killswitch_calendar/pit_kill_switch_rules.json"

OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave13_supply_fcf_and_live_map"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "live_20261127_sector_map.json"
LOG_FILE = OUT_DIR / "log_task13b_live_map.log"

AS_OF_DATE = "2026-11-27"
VALID_PREFIXES = ("000", "001", "002", "003", "600", "601", "603", "605", "300", "301", "302", "688", "689")

# Global 7 Buckets (exact Wave 12B definition)
BUCKETS = [
    {
        "id": 0, "code": "B1_TECH_SEMI", "name_zh": "科技半导体",
        "etfs": ["SOXX", "SMH", "XLK", "IGV", "SKYY", "CIBR", "HACK", "EWT", "EWY"],
        "commodities": [], "macro_anchor": "QQQ",
        "sw1_list": ["电子", "计算机", "通信", "传媒"],
    },
    {
        "id": 1, "code": "B2_PHARMA_MED", "name_zh": "医药医疗",
        "etfs": ["XBI", "IBB", "XLV", "ARKG"],
        "commodities": [], "macro_anchor": "SPY",
        "sw1_list": ["医药生物", "美容护理"],
    },
    {
        "id": 2, "code": "B3_NEW_ENERGY_GRID", "name_zh": "新能源与电网电力",
        "etfs": ["TAN", "ICLN", "QCLN", "LIT", "XLU", "NLR", "URA"],
        "commodities": ["HG_F", "CL_F"], "macro_anchor": "DFII10",
        "sw1_list": ["电力设备", "公用事业", "环保"],
    },
    {
        "id": 3, "code": "B4_METALS_OIL_CHEM", "name_zh": "黄金铜有色与油气资源",
        "etfs": ["GLD", "GDX", "SLV", "SIL", "COPX", "CPER", "PICK", "REMX", "XLE", "XOP", "OIH", "XLB", "DBC"],
        "commodities": ["GC_F", "SI_F", "HG_F", "ALI_F", "CL_F", "BZ_F", "NG_F"], "macro_anchor": "DX-Y_NYB",
        "sw1_list": ["有色金属", "石油石化", "基础化工", "煤炭", "钢铁"],
    },
    {
        "id": 4, "code": "B5_IND_DEFENSE_HOUSING", "name_zh": "工业制造国防与基建地产链",
        "etfs": ["XLI", "ITA", "PPA", "ROBO", "IYT", "XHB", "ITB", "JETS"],
        "commodities": ["HG_F", "ALI_F"], "macro_anchor": "IWM",
        "sw1_list": ["机械设备", "国防军工", "汽车", "交通运输", "建筑材料", "建筑装饰"],
    },
    {
        "id": 5, "code": "B6_CONSUMER_AGRI", "name_zh": "消费零售与农牧",
        "etfs": ["XLY", "XLP", "XRT", "DBA", "KWEB", "FXI"],
        "commodities": ["ZC_F", "ZS_F", "ZW_F", "LE_F", "HE_F"], "macro_anchor": "DEXCHUS",
        "sw1_list": ["食品饮料", "家用电器", "商贸零售", "社会服务", "纺织服饰", "轻工制造", "农林牧渔"],
    },
    {
        "id": 6, "code": "B7_FIN_VALUE_REIT", "name_zh": "金融银行与红利低波",
        "etfs": ["XLF", "KBE", "KRE", "VNQ", "IYR", "IWD", "USMV", "QUAL", "VLUE", "TLT", "HYG"],
        "commodities": [], "macro_anchor": "T10Y2Y",
        "sw1_list": ["银行", "非银金融", "房地产", "综合"],
    },
]
SW1_TO_BKT = {s1: b["id"] for b in BUCKETS for s1 in b["sw1_list"]}

# SW2014 fallback mapping (exact Wave 12B)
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

EM_TO_SW2 = {
    "电子元件": "元件", "输配电气": "电网设备", "券商信托": "证券Ⅱ", "通讯行业": "通信设备",
    "化纤行业": "化学纤维", "水泥建材": "水泥", "汽车整车": "乘用车", "医药制造": "化学制药",
    "中药": "中药Ⅱ", "证券": "证券Ⅱ", "保险": "保险Ⅱ", "保险Ⅱ": "保险Ⅱ", "燃气": "燃气Ⅱ",
    "互联网服务": "IT服务Ⅱ", "文化传媒": "数字媒体", "旅游酒店": "旅游及景区", "物流行业": "物流",
    "交运物流": "物流", "商业百货": "一般零售", "电源设备": "其他电源设备Ⅱ", "电力行业": "电力",
    "煤炭行业": "煤炭开采", "石油行业": "炼化及贸易", "工程建设": "基础建设", "家用轻工": "家居用品",
    "医疗行业": "医疗器械", "环保行业": "环境治理", "航天航空": "航空装备Ⅱ", "文教休闲": "文娱用品",
    "珠宝首饰": "饰品", "化工行业": "化学制品", "汽车行业": "汽车零部件", "机械行业": "通用设备",
    "房地产": "房地产开发", "公用事业": "电力", "美容护理": "个护用品", "材料行业": "非金属材料Ⅱ",
    "有色金属": "工业金属", "食品饮料": "食品加工", "玻璃陶瓷": "玻璃玻纤", "船舶制造": "航海装备Ⅱ",
    "钢铁行业": "普钢", "贵金属": "贵金属", "农牧饲渔": "养殖业", "软件服务": "软件开发",
    "装修装饰": "装修装饰Ⅱ", "多元金融": "多元金融", "造纸印刷": "造纸", "纺织服装": "服装家纺",
    "家电行业": "白色家电", "专用设备": "专用设备", "医疗器械": "医疗器械", "酿酒行业": "白酒Ⅱ",
    "安防设备": "计算机设备", "仪器仪表": "通用设备", "银行Ⅱ": "国有大型银行Ⅱ", "银行": "股份制银行Ⅱ",
}

RX_EUPH = re.compile(
    r"翻倍|起飞|主升|满仓|涨停|发财|暴涨|连板|龙头|十倍|牛市|梭哈|爆发|大肉|吃肉|冲锋|新高|必涨|稳了|加仓|抢筹|妖股|板了|牛股|大涨"
)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')} | RSS={rss_mb():.1f}MB] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")

def clean_num(val, ndigits: int = 4):
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    if isinstance(val, (np.floating, float)):
        if not np.isfinite(val):
            return None
        return round(float(val), ndigits)
    if isinstance(val, (np.integer, int)):
        return int(val)
    return val


def load_sw_causal_on_date(target_date: str) -> dict[str, tuple[str, str, str]]:
    """Causal SW2021 mapping: start_date <= target_date <= end_date."""
    sw = pd.read_parquet(SW_PARQ)
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw[(sw["sd"] <= target_date) & (sw["ed"] >= target_date)].copy()
    sw = sw.sort_values(["code", "sd"]).drop_duplicates("code", keep="last")

    out: dict[str, tuple[str, str, str]] = {}
    for r in sw.itertuples(index=False):
        s1 = r.sw1 if pd.notna(r.sw1) and str(r.sw1).strip() else None
        s2 = r.sw2 if pd.notna(r.sw2) and str(r.sw2).strip() else None
        s3 = r.sw3 if pd.notna(r.sw3) and str(r.sw3).strip() else ""
        if s1 is None or s2 is None:
            ic = str(r.industry_code).strip()
            fb1, fb2 = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1 = s1 or fb1
            s2 = s2 or fb2
        out[r.code] = (str(s1), str(s2), str(s3))
    return out


def load_price_panel_live() -> dict:
    """Stream 2024-06-01 .. 2026-11-27 from a_daily.parquet (plus full listing days count)."""
    t_lo = pd.Timestamp("2024-06-01")
    t_hi = pd.Timestamp(AS_OF_DATE)

    # First pass: count total valid trading days ever (for listing_days >= 120) and discover dates/tickers in window
    date_set = set()
    ticker_set = set()
    life_days: dict[str, int] = {}
    max_ad_date = None

    pf = pq.ParquetFile(PRICE_DIR / "a_daily.parquet")
    for b in pf.iter_batches(batch_size=250_000, columns=["date", "ticker", "close"]):
        df = b.to_pandas()
        d_max = df["date"].max()
        if max_ad_date is None or d_max > max_ad_date:
            max_ad_date = d_max
        sub_all = df[df["date"] <= t_hi]
        vc = sub_all[sub_all["close"].notna()]["ticker"].value_counts()
        for tk, cnt in vc.items():
            if tk[:3] in VALID_PREFIXES:
                life_days[tk] = life_days.get(tk, 0) + int(cnt)

        sub = sub_all[sub_all["date"] >= t_lo]
        if not sub.empty:
            date_set.update(sub["date"].dt.strftime("%Y-%m-%d").unique().tolist())
            ticker_set.update(sub["ticker"].unique().tolist())
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    dates = sorted(date_set)
    tickers = sorted([t for t in ticker_set if t[:3] in VALID_PREFIXES])
    n_s, n_t = len(tickers), len(dates)
    d2t = {d: i for i, d in enumerate(dates)}
    tk2s = {t: i for i, t in enumerate(tickers)}
    t_now = d2t[AS_OF_DATE]
    t_prev = t_now - 1

    raw_o = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_h = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_l = np.full((n_s, n_t), np.nan, dtype=np.float32)
    raw_c = np.full((n_s, n_t), np.nan, dtype=np.float32)
    adj_c = np.full((n_s, n_t), np.nan, dtype=np.float32)
    amt = np.full((n_s, n_t), np.nan, dtype=np.float32)
    turn = np.full((n_s, n_t), np.nan, dtype=np.float32)
    oshare_last = np.full(n_s, np.nan, dtype=np.float64)

    pf = pq.ParquetFile(PRICE_DIR / "a_daily.parquet")
    cols = ["date", "ticker", "open", "high", "low", "close", "amount", "turn", "qfq_factor", "oshare"]
    for b in pf.iter_batches(batch_size=200_000, columns=cols):
        df = b.to_pandas()
        df = df[(df["date"] >= t_lo) & (df["date"] <= t_hi)]
        if df.empty:
            continue
        s = df["ticker"].map(tk2s)
        t = df["date"].dt.strftime("%Y-%m-%d").map(d2t)
        m = s.notna() & t.notna()
        if not m.any():
            continue
        si = s[m].astype(np.int32).to_numpy()
        ti = t[m].astype(np.int32).to_numpy()
        sub = df[m]
        ro = sub["open"].to_numpy(np.float32)
        rc = sub["close"].to_numpy(np.float32)
        qf = sub["qfq_factor"].to_numpy(np.float32)
        ok_q = np.isfinite(qf) & (qf > 0)
        raw_o[si, ti] = ro
        raw_h[si, ti] = sub["high"].to_numpy(np.float32)
        raw_l[si, ti] = sub["low"].to_numpy(np.float32)
        raw_c[si, ti] = rc
        adj_c[si, ti] = np.where(ok_q, rc / qf, np.float32(np.nan))
        amt[si, ti] = sub["amount"].to_numpy(np.float32)
        turn[si, ti] = sub["turn"].to_numpy(np.float32)
        m27 = ti == t_now
        if np.any(m27):
            oshare_last[si[m27]] = sub["oshare"].to_numpy(np.float64)[m27]
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    valid = np.isfinite(adj_c) & (adj_c > 0) & np.isfinite(amt) & (amt > 0)

    # Forward-fill adj_c for non-trading gaps
    ac_ff = np.full((n_s, n_t), np.nan, dtype=np.float32)
    cur = np.full(n_s, np.nan, dtype=np.float32)
    for t in range(n_t):
        v = valid[:, t]
        cur[v] = adj_c[v, t]
        ac_ff[:, t] = cur

    # Limit up detection on 2026-11-27
    is_20cm = np.array([tk[:3] in ("688", "689", "300", "301", "302") for tk in tickers], dtype=bool)
    thr_up = np.where(is_20cm, 1.195, 1.095)
    is_limit_up_now = np.zeros(n_s, dtype=bool)
    pc = raw_c[:, t_prev]
    ok_lu = np.isfinite(pc) & (pc > 0) & np.isfinite(raw_c[:, t_now]) & np.isfinite(raw_h[:, t_now])
    is_limit_up_now[ok_lu] = (raw_c[ok_lu, t_now] >= raw_h[ok_lu, t_now] * 0.999) & (
        raw_c[ok_lu, t_now] >= pc[ok_lu] * thr_up[ok_lu]
    )

    # MAs, returns, pos_120d, amt20_yi, vol_ratio
    ma20_now = np.nanmean(ac_ff[:, t_now - 19 : t_now + 1], axis=1)
    ma60_now = np.nanmean(ac_ff[:, t_now - 59 : t_now + 1], axis=1)
    hi120 = np.nanmax(ac_ff[:, t_now - 119 : t_now + 1], axis=1)
    lo120 = np.nanmin(ac_ff[:, t_now - 119 : t_now + 1], axis=1)
    pos_120d = np.clip((adj_c[:, t_now] - lo120) / np.maximum(hi120 - lo120, 1e-4), 0.0, 1.0)
    hi250 = np.nanmax(ac_ff[:, max(0, t_now - 249) : t_now + 1], axis=1)
    dd_250d = np.where(hi250 > 0, adj_c[:, t_now] / hi250 - 1.0, np.nan)

    ret_1d = np.where(valid[:, t_now] & np.isfinite(ac_ff[:, t_now - 1]), adj_c[:, t_now] / ac_ff[:, t_now - 1] - 1.0, np.nan)
    ret_5d = np.where(valid[:, t_now] & np.isfinite(ac_ff[:, t_now - 5]), adj_c[:, t_now] / ac_ff[:, t_now - 5] - 1.0, np.nan)
    ret_20d = np.where(valid[:, t_now] & np.isfinite(ac_ff[:, t_now - 20]), adj_c[:, t_now] / ac_ff[:, t_now - 20] - 1.0, np.nan)
    ret_60d = np.where(valid[:, t_now] & np.isfinite(ac_ff[:, t_now - 60]), adj_c[:, t_now] / ac_ff[:, t_now - 60] - 1.0, np.nan)
    ret_120d = np.where(valid[:, t_now] & np.isfinite(ac_ff[:, t_now - 120]), adj_c[:, t_now] / ac_ff[:, t_now - 120] - 1.0, np.nan)
    ret_250d = np.where(
        valid[:, t_now] & (t_now >= 250) & np.isfinite(ac_ff[:, t_now - 250]),
        adj_c[:, t_now] / ac_ff[:, t_now - 250] - 1.0,
        np.nan,
    )

    # Full 1d return matrix for last 120 trading days (for sector EW index returns & global corr60)
    ret_1d_mat = np.full((n_s, n_t), np.nan, dtype=np.float32)
    ret_1d_mat[:, 1:] = np.where(
        valid[:, 1:] & np.isfinite(ac_ff[:, :-1]) & (ac_ff[:, :-1] > 0),
        adj_c[:, 1:] / ac_ff[:, :-1] - 1.0,
        np.float32(np.nan),
    )

    amt_clean = np.where(valid & (amt > 0), amt, np.nan)
    amt20_yi = np.nanmean(amt_clean[:, t_now - 19 : t_now + 1], axis=1) / 1e8
    amt60_yi = np.nanmean(amt_clean[:, t_now - 59 : t_now + 1], axis=1) / 1e8
    amt_now_yi = amt_clean[:, t_now] / 1e8
    amt_ratio_20v60 = np.where(amt60_yi > 0, amt20_yi / amt60_yi, np.nan)
    amt_ratio_today_v20 = np.where(amt20_yi > 0, amt_now_yi / amt20_yi, np.nan)

    # First listing date proxy from valuation or price
    codes = [t[:6] for t in tickers]
    l_days = np.array([life_days.get(t, 0) for t in tickers], dtype=np.int32)

    return {
        "max_ad_date": max_ad_date.strftime("%Y-%m-%d"),
        "dates": dates,
        "t_now": t_now,
        "tickers": tickers,
        "codes": codes,
        "n_s": n_s,
        "n_t": n_t,
        "life_days": l_days,
        "valid_now": valid[:, t_now],
        "close_now": raw_c[:, t_now],
        "close_prev": raw_c[:, t_prev],
        "adj_c_now": adj_c[:, t_now],
        "ma20_now": ma20_now,
        "ma60_now": ma60_now,
        "pos_120d": pos_120d,
        "dd_250d": dd_250d,
        "ret_1d": ret_1d,
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "ret_60d": ret_60d,
        "ret_120d": ret_120d,
        "ret_250d": ret_250d,
        "ret_1d_mat": ret_1d_mat,
        "amt20_yi": amt20_yi,
        "amt60_yi": amt60_yi,
        "amt_now_yi": amt_now_yi,
        "amt_ratio_20v60": amt_ratio_20v60,
        "amt_ratio_today_v20": amt_ratio_today_v20,
        "turn_now": turn[:, t_now],
        "is_limit_up_now": is_limit_up_now,
        "oshare_last": oshare_last,
    }


def load_valuation_and_st(codes: list[str], close_now: np.ndarray, oshare_last: np.ndarray) -> tuple[pd.DataFrame, str, str]:
    """Load latest valuation <= 2026-11-26 (verified max date) & scale to 2026-11-27 close + st_universe.json."""
    c_set = set(codes)
    pf = pq.ParquetFile(VAL_PARQ)
    cols = ["date", "code", "close", "float_mv_yi", "total_mv_yi", "isST", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"]
    chunks = []
    max_val_date = ""
    for b in pf.iter_batches(batch_size=250_000, columns=cols):
        df = b.to_pandas()
        dmax = str(df["date"].max())
        if dmax > max_val_date:
            max_val_date = dmax
        df = df[df["date"] >= "2026-11-01"]
        if not df.empty:
            chunks.append(df)
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    vdf = pd.concat(chunks, ignore_index=True)
    vdf["code"] = vdf["code"].astype(str).str.zfill(6)
    vdf = vdf[vdf["code"].isin(c_set)].sort_values(["code", "date"]).drop_duplicates("code", keep="last")
    vdf = vdf.set_index("code").reindex(codes)

    st_raw = json.loads(ST_JSON.read_text(encoding="utf-8"))
    st_asof = st_raw.get("_meta", {}).get("asof", "2026-11-27")
    st_codes = set(str(x).zfill(6) for x in st_raw.get("codes", []))

    c27 = close_now.astype(np.float64)
    c26 = vdf["close"].to_numpy(np.float64)
    ratio = np.where((c26 > 0) & np.isfinite(c26) & np.isfinite(c27) & (c27 > 0), c27 / c26, 1.0)

    fmv26 = vdf["float_mv_yi"].to_numpy(np.float64)
    tmv26 = vdf["total_mv_yi"].to_numpy(np.float64)
    fmv27 = np.where(np.isfinite(oshare_last) & (oshare_last > 0) & np.isfinite(c27), c27 * oshare_last / 1e8, fmv26 * ratio)
    tmv27 = tmv26 * ratio
    pe27 = vdf["peTTM_pit"].to_numpy(np.float64) * ratio
    pb27 = vdf["pbMRQ_pit"].to_numpy(np.float64) * ratio
    ps27 = vdf["psTTM_pit"].to_numpy(np.float64) * ratio
    is_st = ((vdf["isST"].fillna(0).to_numpy(np.int8) == 1) | np.array([c in st_codes for c in codes], dtype=bool)).astype(np.int8)

    res = pd.DataFrame({
        "code": codes,
        "float_mv_yi": fmv27,
        "total_mv_yi": tmv27,
        "float_ratio": np.where(tmv27 > 0, fmv27 / tmv27, np.nan),
        "pe_pit": pe27,
        "pb_pit": pb27,
        "ps_pit": ps27,
        "is_st": is_st,
    })
    return res, max_val_date, st_asof


def load_statements_pit_20261127(codes: list[str]) -> tuple[pd.DataFrame, dict[str, str], dict]:
    """
    Load a_three_statements_pit_2015_2026.parquet strictly NOTICE_DATE <= 2026-11-27.
    De-accumulate YTD flow columns within same FY into single-quarter _q and rolling 4Q TTM.
    Returns latest snapshot per code + stock name dict + table audit metadata.
    """
    cols = [
        "code", "name", "report_date", "NOTICE_DATE", "ORG_TYPE",
        "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY", "MONETARYFUNDS",
        "INVENTORY", "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "contract_liab_eff",
        "FIXED_ASSET", "CIP", "GOODWILL",
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST",
        "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
        "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "RESEARCH_EXPENSE",
    ]
    df = pd.read_parquet(STMT_PARQ, columns=cols)
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["report_date"] = df["report_date"].astype(str).str[:10]
    df["NOTICE_DATE"] = df["NOTICE_DATE"].astype(str).str[:10]
    df = df[(df["NOTICE_DATE"] <= AS_OF_DATE) & (df["report_date"] >= "2023-01-01") & (df["code"].isin(set(codes)))].copy()

    max_rep = str(df["report_date"].max())
    max_nd = str(df["NOTICE_DATE"].max())

    # Stock names from statements
    names_map: dict[str, str] = {}
    for c, nm in zip(df["code"], df["name"]):
        if pd.notna(nm) and str(nm).strip():
            names_map[c] = str(nm).strip()

    # Keep earliest PIT notice per (code, report_date), or latest restated? Wave 9 uses drop_duplicates(["code", "report_date"], keep="first")
    df = df.sort_values(["code", "report_date", "NOTICE_DATE"]).drop_duplicates(["code", "report_date"], keep="first")
    df["ryear"] = df["report_date"].str[:4].astype(int)
    df["q_num"] = df["report_date"].str[5:10].map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4})
    df = df[df["q_num"].notna()].copy()
    df["q_num"] = df["q_num"].astype(int)
    df["q_idx"] = df["ryear"] * 4 + df["q_num"]

    df["rev_ytd"] = df["OPERATE_INCOME"].fillna(df["TOTAL_OPERATE_INCOME"])
    df["cost_ytd"] = df["OPERATE_COST"]
    df["np_ytd"] = df["PARENT_NETPROFIT"]
    df["deduct_np_ytd"] = df["DEDUCT_PARENT_NETPROFIT"]
    df["ocf_ytd"] = df["NETCASH_OPERATE"]
    df["capex_ytd"] = df["CONSTRUCT_LONG_ASSET"].fillna(0.0)
    df["opex_ytd"] = df["SALE_EXPENSE"].fillna(0.0) + df["MANAGE_EXPENSE"].fillna(0.0) + df["RESEARCH_EXPENSE"].fillna(0.0)
    df["cl_eff"] = df["contract_liab_eff"].fillna(df["CONTRACT_LIAB"].fillna(0.0) + df["ADVANCE_RECEIVABLES"].fillna(0.0))

    df = df.sort_values(["code", "q_idx"]).reset_index(drop=True)
    g = df.groupby("code", sort=False)

    same_fy_consec = (df["q_num"] > 1) & (g["ryear"].shift(1) == df["ryear"]) & (g["q_idx"].shift(1) == df["q_idx"] - 1)
    for col in ("rev", "cost", "np", "deduct_np", "ocf", "capex", "opex"):
        ytd = f"{col}_ytd"
        df[f"{col}_q"] = np.where(df["q_num"] == 1, df[ytd], np.where(same_fy_consec, df[ytd] - g[ytd].shift(1), np.nan)).astype(np.float64)

    consec_4 = (df["q_idx"] - g["q_idx"].shift(3)) == 3
    for col in ("rev", "np", "deduct_np", "ocf", "capex"):
        s4 = df[f"{col}_q"] + g[f"{col}_q"].shift(1) + g[f"{col}_q"].shift(2) + g[f"{col}_q"].shift(3)
        df[f"{col}_ttm"] = np.where(consec_4, s4, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        df["gm_q"] = np.where(df["rev_q"] > 0, (df["rev_q"] - df["cost_q"]) / df["rev_q"], np.nan)
        consec_1 = (df["q_idx"] - g["q_idx"].shift(1)) == 1
        consec_4y = (df["q_idx"] - g["q_idx"].shift(4)) == 4

        df["gm_q_prev"] = np.where(consec_1, g["gm_q"].shift(1), np.nan)
        df["gm_q_chg_qoq"] = df["gm_q"] - df["gm_q_prev"]
        df["gm_q_chg_yoy"] = df["gm_q"] - np.where(consec_4y, g["gm_q"].shift(4), np.nan)

        df["opex_ratio_q"] = np.where(df["rev_q"] > 0, df["opex_q"] / df["rev_q"], np.nan)
        df["opex_ratio_q_chg_yoy"] = df["opex_ratio_q"] - np.where(consec_4y, g["opex_ratio_q"].shift(4), np.nan)

        rev_p4 = g["rev_q"].shift(4)
        df["rev_q_yoy"] = np.where(consec_4y & (rev_p4 > 0), df["rev_q"] / rev_p4 - 1.0, np.nan)
        df["np_q_prev4"] = np.where(consec_4y, g["np_q"].shift(4), np.nan)
        df["deduct_np_q_prev4"] = np.where(consec_4y, g["deduct_np_q"].shift(4), np.nan)
        df["np_q_yoy"] = np.where(
            consec_4y & (df["np_q_prev4"].abs() > 1e-6),
            (df["np_q"] - df["np_q_prev4"]) / df["np_q_prev4"].abs(),
            np.nan,
        )
        df["deduct_np_q_yoy"] = np.where(
            consec_4y & (df["deduct_np_q_prev4"].abs() > 1e-6),
            (df["deduct_np_q"] - df["deduct_np_q_prev4"]) / df["deduct_np_q_prev4"].abs(),
            np.nan,
        )
        df["deduct_np_q_prev1"] = np.where(consec_1, g["deduct_np_q"].shift(1), np.nan)
        df["deduct_np_q_qoq"] = np.where(
            consec_1 & (df["deduct_np_q_prev1"] > 0),
            df["deduct_np_q"] / df["deduct_np_q_prev1"] - 1.0,
            np.nan,
        )
        df["np_abs_roll4_lag4"] = (
            g["np_q"].shift(5).abs() + g["np_q"].shift(6).abs() + g["np_q"].shift(7).abs() + g["np_q"].shift(8).abs()
        ) / 4.0

        inv_p4 = np.where(consec_4y, g["INVENTORY"].shift(4), np.nan)
        df["inv_yoy"] = np.where(inv_p4 > 0, df["INVENTORY"] / inv_p4 - 1.0, np.nan)
        df["inv_scissors"] = df["rev_q_yoy"] - df["inv_yoy"]  # positive means rev outpaces inv (Wave 8 negative-inv-scissors!)

        cl_p1 = np.where(consec_1, g["cl_eff"].shift(1), np.nan)
        cl_p4 = np.where(consec_4y, g["cl_eff"].shift(4), np.nan)
        rev_q_p1 = np.where(consec_1, g["rev_q"].shift(1), np.nan)
        df["cl_qoq"] = np.where(cl_p1 > 0, df["cl_eff"] / cl_p1 - 1.0, np.nan)
        df["cl_yoy"] = np.where(cl_p4 > 0, df["cl_eff"] / cl_p4 - 1.0, np.nan)
        df["cl_to_rev_prev1"] = np.where(rev_q_p1 > 0, cl_p1 / rev_q_p1, np.nan)

        df["ocf_q_prev1"] = np.where(consec_1, g["ocf_q"].shift(1), np.nan)
        df["ocf_to_ni_ttm"] = np.where(df["np_ttm"] > 0, df["ocf_ttm"] / df["np_ttm"], np.nan)
        df["fcf_ttm"] = df["ocf_ttm"] - df["capex_ttm"]

        df["gw_to_eq"] = np.where(df["TOTAL_PARENT_EQUITY"] > 0, df["GOODWILL"].fillna(0.0) / df["TOTAL_PARENT_EQUITY"], np.nan)
        df["debt_to_assets"] = np.where(df["TOTAL_ASSETS"] > 0, df["TOTAL_LIABILITIES"] / df["TOTAL_ASSETS"], np.nan)
        df["cash_to_assets"] = np.where(df["TOTAL_ASSETS"] > 0, df["MONETARYFUNDS"].fillna(0.0) / df["TOTAL_ASSETS"], np.nan)
        df["cash_to_liab"] = np.where(df["TOTAL_LIABILITIES"] > 0, df["MONETARYFUNDS"].fillna(0.0) / df["TOTAL_LIABILITIES"], np.nan)
        df["cip_to_fa"] = np.where(df["FIXED_ASSET"] > 0, df["CIP"].fillna(0.0) / df["FIXED_ASSET"], np.nan)
        df["capex_ttm_prev4"] = np.where(consec_4y, g["capex_ttm"].shift(4), np.nan)
        df["fa_prev4"] = np.where(consec_4y, g["FIXED_ASSET"].shift(4), np.nan)

    latest = df.sort_values(["code", "q_idx", "NOTICE_DATE"]).drop_duplicates("code", keep="last").set_index("code").reindex(codes)
    latest["code"] = codes
    return latest, names_map, {"max_report_date": max_rep, "max_notice_date": max_nd}


def load_global_snapshot_and_corr(cn_dates: list[str], sw1_r1: np.ndarray, sw1_vocab: list[str], sw2_r1: np.ndarray, sw2_vocab: list[str], sw2_to_sw1: dict[str, str]) -> dict:
    """
    Recompute Wave 12B global 7-bucket signals strictly with date_us < T_cn (+2 biz-day lag for DEXCHUS/DTWEXBGS).
    Compute live 2026-11-27 bucket metrics, commodity death crosses, and 60d US-China correlations for SW1 & SW2.
    """
    inv = {
        "benchmarks": ["SPY", "QQQ", "DX-Y_NYB", "VIX"],
        "sectors": sorted({e for b in BUCKETS for e in b["etfs"]}),
        "commodities": ["GC_F", "SI_F", "HG_F", "ALI_F", "CL_F", "BZ_F", "NG_F", "ZC_F", "ZS_F", "ZW_F", "LE_F", "HE_F"],
        "macro": ["DFII10", "T10Y2Y", "DEXCHUS", "DTWEXBGS"],
    }
    series_dict = {}
    max_dates_us = {}
    for cat, syms in inv.items():
        for sym in syms:
            fp = US_DB_DIR / cat / f"{sym}.parquet"
            df = pd.read_parquet(fp)
            idx = pd.to_datetime(df.index).tz_localize(None)
            d_str = idx.strftime("%Y-%m-%d")
            col = "value" if cat == "macro" else ("adj_close" if "adj_close" in df.columns else "close")
            s = pd.Series(df[col].to_numpy(dtype=np.float64), index=pd.Index(d_str, name="date"))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            # Enforce strict date_us < AS_OF_DATE
            s = s[s.index < AS_OF_DATE]
            if s.isna().sum() > 0:
                s = s.ffill()
            series_dict[(cat, sym)] = s
            max_dates_us[f"{cat}/{sym}"] = str(s.index.max())

    spy_s = series_dict[("benchmarks", "SPY")]
    spy_s = spy_s[spy_s.index >= "2024-01-01"].copy()
    us_dates = spy_s.index.to_numpy(dtype="<U10")
    n_us = len(us_dates)

    cn_arr = np.array(cn_dates, dtype="<U10")
    us_idx_for_cn = np.searchsorted(us_dates, cn_arr, side="left") - 1
    assert np.all(us_idx_for_cn >= 0) and np.all(us_dates[us_idx_for_cn] < cn_arr), "CRITICAL PIT LEAKAGE: date_us >= T_cn!"

    # Macro snapshot for benchmarks & FRED
    def get_bench_snap(cat: str, sym: str, extra_lag: int = 0) -> dict:
        s = series_dict[(cat, sym)].dropna()
        s = s[s.index < AS_OF_DATE]
        if extra_lag > 0 and len(s) > extra_lag:
            s = s.iloc[:-extra_lag]
        arr = s.to_numpy(dtype=np.float64)
        ma20 = float(np.mean(arr[-20:])) if len(arr) >= 20 else None
        ma60 = float(np.mean(arr[-60:])) if len(arr) >= 60 else None
        r5 = float(arr[-1] / arr[-6] - 1.0) if len(arr) >= 6 else None
        r20 = float(arr[-1] / arr[-21] - 1.0) if len(arr) >= 21 else None
        r60 = float(arr[-1] / arr[-61] - 1.0) if len(arr) >= 61 else None
        return {
            "last_date": str(s.index[-1]),
            "close": clean_num(arr[-1], 4),
            "ret_5d_pct": clean_num(r5 * 100, 2) if r5 is not None else None,
            "ret_20d_pct": clean_num(r20 * 100, 2) if r20 is not None else None,
            "ret_60d_pct": clean_num(r60 * 100, 2) if r60 is not None else None,
            "ma20": clean_num(ma20, 4),
            "ma60": clean_num(ma60, 4),
            "above_ma20": bool(ma20 is not None and arr[-1] > ma20),
            "above_ma60": bool(ma60 is not None and arr[-1] > ma60),
        }

    macro_global = {
        "SPY": get_bench_snap("benchmarks", "SPY"),
        "QQQ": get_bench_snap("benchmarks", "QQQ"),
        "VIX": get_bench_snap("benchmarks", "VIX"),
        "DXY": get_bench_snap("benchmarks", "DX-Y_NYB"),
        "DFII10": get_bench_snap("macro", "DFII10"),
        "DEXCHUS_lag2d": get_bench_snap("macro", "DEXCHUS", extra_lag=2),
        "KWEB": get_bench_snap("sectors", "KWEB"),
    }

    # Build 7 equal-weight global buckets on us_dates
    n_b = len(BUCKETS)
    bkt_r1_us = np.zeros((n_b, n_us), dtype=np.float64)
    bkt_info = {}
    univ_cmd = ["GC_F", "HG_F", "CL_F", "SI_F"]

    for b in BUCKETS:
        bi = b["id"]
        mat_p = np.column_stack([series_dict[("sectors", e)].reindex(us_dates).ffill().to_numpy(np.float64) for e in b["etfs"]])
        mat_r1 = np.zeros_like(mat_p)
        mat_r1[1:] = mat_p[1:] / np.maximum(mat_p[:-1], 1e-8) - 1.0
        ew_r1 = np.nanmean(mat_r1, axis=1)
        bkt_r1_us[bi] = ew_r1
        lvl = pd.Series(np.cumprod(1.0 + ew_r1))
        r5 = float(lvl.pct_change(5).iloc[-1])
        r20 = float(lvl.pct_change(20).iloc[-1])
        r60 = float(lvl.pct_change(60).iloc[-1])
        ma20 = float(lvl.rolling(20, min_periods=15).mean().iloc[-1])
        ma60 = float(lvl.rolling(60, min_periods=40).mean().iloc[-1])
        global_ma20_lt_ma60 = bool(ma20 < ma60)

        cmds = b["commodities"] if len(b["commodities"]) > 0 else univ_cmd
        mat_c = np.column_stack([series_dict[("commodities", c)].reindex(us_dates, method="ffill").to_numpy(np.float64) for c in cmds])
        mat_cr1 = np.zeros_like(mat_c)
        mat_cr1[1:] = mat_c[1:] / np.maximum(mat_c[:-1], 1e-8) - 1.0
        c_lvl = pd.Series(np.cumprod(1.0 + np.nanmean(mat_cr1, axis=1)))
        c_r20 = float(c_lvl.pct_change(20).iloc[-1])
        c_r60 = float(c_lvl.pct_change(60).iloc[-1])
        c_ma20 = float(c_lvl.rolling(20, min_periods=15).mean().iloc[-1])
        c_ma60 = float(c_lvl.rolling(60, min_periods=40).mean().iloc[-1])
        cmd_ma20_lt_ma60 = bool(c_ma20 < c_ma60)

        # Individual commodity anchors death cross breakdown
        cmd_details = {}
        for c in cmds:
            cs = series_dict[("commodities", c)].reindex(us_dates, method="ffill")
            cm20 = float(cs.rolling(20, min_periods=15).mean().iloc[-1])
            cm60 = float(cs.rolling(60, min_periods=40).mean().iloc[-1])
            cr20 = float(cs.pct_change(20).iloc[-1])
            cmd_details[c] = {
                "last_date": str(series_dict[("commodities", c)].index[-1]),
                "ret_20d_pct": clean_num(cr20 * 100, 2),
                "ma20_lt_ma60": bool(cm20 < cm60),
            }

        bkt_info[b["code"]] = {
            "id": bi,
            "code": b["code"],
            "name_zh": b["name_zh"],
            "etfs": b["etfs"],
            "commodities": b["commodities"],
            "last_us_date": str(us_dates[-1]),
            "ret_5d_pct": clean_num(r5 * 100, 2),
            "ret_20d_pct": clean_num(r20 * 100, 2),
            "ret_60d_pct": clean_num(r60 * 100, 2),
            "global_ma20_lt_ma60": global_ma20_lt_ma60,
            "has_dedicated_commodities": len(b["commodities"]) > 0,
            "cmd_ret_20d_pct": clean_num(c_r20 * 100, 2),
            "cmd_ret_60d_pct": clean_num(c_r60 * 100, 2),
            "commodity_ma20_lt_ma60": cmd_ma20_lt_ma60,
            "commodity_details": cmd_details,
        }

    # Align US bucket daily returns onto CN dates strictly date_us < T_cn (last 60 CN days)
    bkt_r1_cn = bkt_r1_us[:, us_idx_for_cn]
    # Note: where consecutive CN days map to same US holiday/weekend, avoid zero-duplication bias? Wave 12B does rolling 60 on aligned cn_dates directly. Let's match Wave 12B exact!
    sw1_corr60 = {}
    for i, s1 in enumerate(sw1_vocab):
        bi = SW1_TO_BKT[s1]
        c = pd.Series(sw1_r1[i, -60:]).corr(pd.Series(bkt_r1_cn[bi, -60:]))
        sw1_corr60[s1] = clean_num(c, 4)

    sw2_corr60 = {}
    for i, s2 in enumerate(sw2_vocab):
        s1 = sw2_to_sw1.get(s2)
        if s1 and s1 in SW1_TO_BKT:
            bi = SW1_TO_BKT[s1]
            c = pd.Series(sw2_r1[i, -60:]).corr(pd.Series(bkt_r1_cn[bi, -60:]))
            sw2_corr60[s2] = clean_num(c, 4)
        else:
            sw2_corr60[s2] = None

    return {
        "max_dates_us": max_dates_us,
        "macro_global": macro_global,
        "buckets": bkt_info,
        "sw1_corr60": sw1_corr60,
        "sw2_corr60": sw2_corr60,
    }


def load_industry_reports_and_heat(sw_map: dict[str, tuple[str, str, str]], cn_dates: list[str]) -> dict:
    """Compute historical 20d/60d industry report percentiles (excl 头豹研究院) and load live heat parquet."""
    df = pd.read_parquet(IND_REP_PARQ, columns=["publish_date", "org_name", "industry_name", "code", "is_first_coverage"])
    df = df[df["org_name"] != "头豹研究院"].copy()
    df["d"] = df["publish_date"].astype(str).str[:10]
    df = df[(df["d"] >= "2021-01-01") & (df["d"] <= AS_OF_DATE)].copy()
    max_rep_date = str(df["d"].max())

    # Map industry_name -> sw2 -> sw1
    sw2_to_sw1 = {v[1]: v[0] for v in sw_map.values()}
    sw2_set = set(sw2_to_sw1.keys())

    def map_sw2(ind_name: str, code_val) -> str | None:
        nm = str(ind_name).strip() if pd.notna(ind_name) else ""
        if nm in sw2_set:
            return nm
        if nm in EM_TO_SW2:
            m = EM_TO_SW2[nm]
            if m in sw2_set:
                return m
        c6 = str(code_val).zfill(6) if pd.notna(code_val) else ""
        if c6 in sw_map:
            return sw_map[c6][1]
        return None

    df["sw2_mapped"] = [map_sw2(n, c) for n, c in zip(df["industry_name"], df["code"])]
    df["sw1_mapped"] = df["sw2_mapped"].map(sw2_to_sw1)

    # Stock-level 30d/60d report count (since 30 trading days ~ 45 calendar days)
    d_30_cut = cn_dates[-30] if len(cn_dates) >= 30 else "2026-10-15"
    d_60_cut = cn_dates[-60] if len(cn_dates) >= 60 else "2026-08-25"
    df_stk = df[df["code"].notna()].copy()
    df_stk["code6"] = df_stk["code"].astype(str).str.zfill(6)
    stk_rep_30d = df_stk[df_stk["d"] >= d_30_cut].groupby("code6").size().to_dict()
    stk_rep_60d = df_stk[df_stk["d"] >= d_60_cut].groupby("code6").size().to_dict()

    # Historical daily counts per sw2 and sw1 mapped onto all CN dates from 2021-01-01..2026-11-27
    all_pb = pd.read_parquet(PB_PARQ, columns=["date"])
    hist_dates = sorted([d for d in all_pb["date"].astype(str).str[:10].tolist() if "2021-01-01" <= d <= AS_OF_DATE])
    hd2i = {d: i for i, d in enumerate(hist_dates)}
    # Map non-trading publish_dates to next trading date >= d
    hist_arr = np.array(hist_dates, dtype="<U10")
    raw_d = df["d"].to_numpy(dtype="<U10")
    pos = np.searchsorted(hist_arr, raw_d, side="left")
    pos = np.clip(pos, 0, len(hist_arr) - 1)
    df["td"] = hist_arr[pos]

    def calc_pct_stats(grp_col: str) -> dict[str, dict]:
        piv = df[df[grp_col].notna()].groupby(["td", grp_col]).size().unstack(fill_value=0).reindex(hist_dates, fill_value=0)
        r20 = piv.rolling(20, min_periods=20).sum()
        r60 = piv.rolling(60, min_periods=60).sum()
        out_stats = {}
        for col in piv.columns:
            s20 = r20[col].dropna()
            s60 = r60[col].dropna()
            v20 = int(s20.iloc[-1]) if len(s20) > 0 else 0
            v60 = int(s60.iloc[-1]) if len(s60) > 0 else 0
            p20 = float((s20 <= v20).mean() * 100.0) if len(s20) > 0 else 0.0
            p60 = float((s60 <= v60).mean() * 100.0) if len(s60) > 0 else 0.0
            # Note: if v20 == 0, percentile should be 0.0 (not 100% if always 0)
            if v20 == 0:
                p20 = 0.0
            if v60 == 0:
                p60 = 0.0
            out_stats[col] = {
                "cnt_20d": v20,
                "cnt_60d": v60,
                "pct_20d": round(p20, 1),
                "pct_60d": round(p60, 1),
                "alarm_95": bool((p20 >= 95.0 and v20 >= 3) or (p60 >= 95.0 and v60 >= 6)),
            }
        return out_stats

    sw2_rep = calc_pct_stats("sw2_mapped")
    sw1_rep = calc_pct_stats("sw1_mapped")

    # Heat parquet on 2026-11-27
    hdf = pd.read_parquet(HEAT_PARQ)
    hdf["td"] = hdf["trade_date"].astype(str).str[:10]
    max_heat_date = str(hdf["td"].max())
    h_now = hdf[hdf["td"] == max_heat_date]
    heat_sw2 = {}
    for r in h_now[h_now["theme_layer"] == "SW2"].itertuples(index=False):
        heat_sw2[str(r.theme_name)] = {
            "ir_cnt_5d": clean_num(r.ir_cnt_5d, 1),
            "ir_cnt_20d": clean_num(r.ir_cnt_20d, 1),
            "ir_surge_z_60d": clean_num(r.ir_surge_z_60d, 3),
            "broker_report_share_z_60d": clean_num(r.broker_report_share_z_60d, 3),
            "inst_ind_lead_z_3layer": clean_num(r.inst_ind_lead_z_3layer, 3),
            "retail_lag_z": clean_num(r.retail_lag_z, 3),
            "early_inst_golden_flag": clean_num(r.early_inst_golden_flag, 1),
        }

    return {
        "max_rep_date": max_rep_date,
        "max_heat_date": max_heat_date,
        "sw1_rep": sw1_rep,
        "sw2_rep": sw2_rep,
        "heat_sw2": heat_sw2,
        "stk_rep_30d": stk_rep_30d,
        "stk_rep_60d": stk_rep_60d,
    }


def load_community_live(codes: list[str], cn_dates: list[str]) -> dict:
    """
    Strictly read-only mode=ro queries:
    - xueqiu_guba_5y_pit.db: NEVER filter by d1_date! Strictly created_time_str <= '2026-11-27 15:00:00' and pub_time <= '2026-11-27 15:00:00'
    - astock_community_5y_pit.db: pub_datetime_cst <= '2026-11-27 15:00:00' (live through 2026-11-27!)
    """
    c_set = set(codes)
    d_5_cut = cn_dates[-5]
    d_20_cut = cn_dates[-20]

    # 1. xueqiu_guba_5y_pit.db (for strict KS_15 check + verified max date logging)
    con_xq = sqlite3.connect(f"file:{XQ_DB}?mode=ro", uri=True)
    xq_max = con_xq.execute(
        "SELECT MAX(created_time_str) FROM xueqiu_posts WHERE created_time_str <= '2026-11-27 15:00:00'"
    ).fetchone()[0]
    guba_max = con_xq.execute(
        "SELECT MAX(pub_time) FROM guba_posts WHERE pub_time <= '2026-11-27 15:00:00'"
    ).fetchone()[0]
    # Trailing 5 trading days from 2026-11-27 (and also check last 5 active days in xq if stale)
    xq_5d_df = pd.read_sql_query(
        f"SELECT symbol, COUNT(*) as cnt FROM xueqiu_posts WHERE created_time_str >= '{d_5_cut} 00:00:00' AND created_time_str <= '2026-11-27 15:00:00' GROUP BY symbol",
        con_xq,
    )
    con_xq.close()
    xq_db_5d = {str(r.symbol).zfill(6): int(r.cnt) for r in xq_5d_df.itertuples(index=False)}

    # 2. astock_community_5y_pit.db (live through 2026-11-27!)
    con_ac = sqlite3.connect(f"file:{ASTOCK_COMM_DB}?mode=ro", uri=True)
    ac_max = con_ac.execute(
        "SELECT MAX(pub_datetime_cst) FROM community_posts WHERE pub_datetime_cst <= '2026-11-27 15:00:00'"
    ).fetchone()[0]
    ac_df = pd.read_sql_query(
        f"""
        SELECT source, symbol, pub_datetime_cst, title, text
        FROM community_posts
        WHERE pub_datetime_cst >= '{d_20_cut} 00:00:00'
          AND pub_datetime_cst <= '2026-11-27 15:00:00'
        """,
        con_ac,
    )
    con_ac.close()

    ac_df["code"] = ac_df["symbol"].astype(str).str.extract(r"(\d{6})")[0].fillna("")
    ac_df = ac_df[ac_df["code"].isin(c_set)].copy()
    ac_df["d"] = ac_df["pub_datetime_cst"].astype(str).str[:10]
    ac_df["txt_all"] = ac_df["title"].fillna("").astype(str) + " " + ac_df["text"].fillna("").astype(str)
    ac_df["is_euph"] = ac_df["txt_all"].str.contains(RX_EUPH, regex=True)
    ac_df["is_5d"] = ac_df["d"] >= d_5_cut

    stk_comm_5d = ac_df[ac_df["is_5d"]].groupby("code").size().to_dict()
    stk_comm_20d = ac_df.groupby("code").size().to_dict()
    stk_euph_5d = ac_df[ac_df["is_5d"] & ac_df["is_euph"]].groupby("code").size().to_dict()
    stk_euph_20d = ac_df[ac_df["is_euph"]].groupby("code").size().to_dict()
    stk_xq_live_5d = ac_df[ac_df["is_5d"] & (ac_df["source"] == "xueqiu")].groupby("code").size().to_dict()

    # Merge xq_db_5d and stk_xq_live_5d for KS_15
    stk_xq_5d_for_ks15 = {}
    for c in c_set:
        stk_xq_5d_for_ks15[c] = max(xq_db_5d.get(c, 0), stk_xq_live_5d.get(c, 0))

    return {
        "xq_db_max": str(xq_max),
        "guba_db_max": str(guba_max),
        "astock_comm_max": str(ac_max),
        "stk_comm_5d": stk_comm_5d,
        "stk_comm_20d": stk_comm_20d,
        "stk_euph_5d": stk_euph_5d,
        "stk_euph_20d": stk_euph_20d,
        "stk_xq_live_5d": stk_xq_live_5d,
        "stk_xq_5d_for_ks15": stk_xq_5d_for_ks15,
    }


def load_notices_2026_pit(codes: list[str]) -> tuple[pd.DataFrame, dict[str, str], dict]:
    """
    Strictly filter pub_datetime_cst <= '2026-11-27 23:59:59' (mode=ro).
    Explicitly captures Friday 2026-11-27 post-close notices (known before Monday 2026-11-30 open!).
    """
    c_set = set(codes)
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    max_pub = con.execute(
        "SELECT MAX(pub_datetime_cst) FROM notices WHERE pub_datetime_cst <= '2026-11-27 23:59:59'"
    ).fetchone()[0]
    cn = pd.read_sql_query(
        """
        SELECT sec_code, sec_name, title, ann_type, pub_datetime_cst, trade_date_avail
        FROM notices
        WHERE pub_datetime_cst >= '2026-01-01 00:00:00'
          AND pub_datetime_cst <= '2026-11-27 23:59:59'
        """,
        con,
    )
    con.close()
    cn["code"] = cn["sec_code"].astype(str).str.zfill(6)
    cn = cn[cn["code"].isin(c_set)].copy()

    cn_names = {}
    for c, nm in zip(cn["code"], cn["sec_name"]):
        if pd.notna(nm) and str(nm).strip():
            cn_names[c] = str(nm).strip()

    reg = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    reg["code"] = reg["sec_code"].astype(str).str.zfill(6)
    reg["pub_datetime_cst"] = reg["pub_datetime_cst"].astype(str)
    max_reg_pub = str(reg[reg["pub_datetime_cst"] <= "2026-11-27 23:59:59"]["pub_datetime_cst"].max())
    reg = reg[(reg["pub_datetime_cst"] >= "2026-01-01 00:00:00") & (reg["pub_datetime_cst"] <= "2026-11-27 23:59:59") & (reg["code"].isin(c_set))].copy()
    reg["ann_type"] = ""

    merged = pd.concat([
        cn[["code", "pub_datetime_cst", "title", "ann_type"]],
        reg[["code", "pub_datetime_cst", "title", "ann_type"]],
    ], ignore_index=True)
    merged["pub_date"] = merged["pub_datetime_cst"].str[:10]
    merged = merged.drop_duplicates(["code", "pub_datetime_cst", "title"], keep="first").sort_values(["code", "pub_datetime_cst"]).reset_index(drop=True)
    return merged, cn_names, {"cninfo_max_pub_cst": str(max_pub), "reg_tox_max_pub_cst": max_reg_pub}


def load_pm_2026q3(codes: list[str], sw_map: dict[str, tuple[str, str, str]]) -> dict:
    """Strictly pit_avail_date <= 2026-11-27, pool_type == prev_year_top50_pit."""
    pm = pd.read_parquet(PM_CONS_PARQ)
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str) <= AS_OF_DATE)].copy()
    pm["code"] = pm["stock_code"].astype(str).str.zfill(6)
    pm_max_avail = str(pm["pit_avail_date"].max())

    # Get 2026-Q3 and 2026-Q2
    q3 = pm[pm["quarter"] == "2026-Q3"].set_index("code")
    q2 = pm[pm["quarter"] == "2026-Q2"].set_index("code")

    pm_names = {}
    for c, nm in zip(pm["code"], pm["stock_name"]):
        if pd.notna(nm) and str(nm).strip():
            pm_names[c] = str(nm).strip()

    stk_pm = {}
    for c in codes:
        if c in q3.index:
            r3 = q3.loc[c]
            n3 = int(r3["n_top_pm_hold"])
            w3 = float(r3["sum_nav_weight"])
            wchg = float(r3["sum_weight_chg_pp"])
            mv3 = float(r3["sum_mv_wan"]) / 1e4  # 亿元
            n_nh3 = int(r3["n_top_pm_new_or_heavy_add"])
        else:
            n3, w3, wchg, mv3, n_nh3 = 0, 0.0, 0.0, 0.0, 0
        if c in q2.index:
            r2 = q2.loc[c]
            n2 = int(r2["n_top_pm_hold"])
            w2 = float(r2["sum_nav_weight"])
        else:
            n2, w2 = 0, 0.0
        # If dropped from Q3 completely, wchg is -w2
        if c not in q3.index and n2 > 0:
            wchg = -w2
        stk_pm[c] = {
            "n_hold_q3": n3,
            "n_hold_q2": n2,
            "n_chg": n3 - n2,
            "sum_wt_q3": round(w3, 2),
            "sum_wt_q2": round(w2, 2),
            "sum_wt_chg_pp": round(wchg, 2),
            "mv_yi_q3": round(mv3, 2),
            "n_new_heavy_q3": n_nh3,
        }

    # Check PM holdings parquet max pit_avail_date too
    pm_h = pq.ParquetFile(PM_HOLD_PARQ)
    max_h_avail = ""
    for b in pm_h.iter_batches(batch_size=100_000, columns=["pit_avail_date"]):
        d = b.to_pandas()["pit_avail_date"].astype(str)
        d = d[d <= AS_OF_DATE]
        if not d.empty:
            mx = str(d.max())
            if mx > max_h_avail:
                max_h_avail = mx
    del pm_h

    return {
        "pm_cons_max_avail": pm_max_avail,
        "pm_hold_max_avail": max_h_avail,
        "pm_names": pm_names,
        "stk_pm": stk_pm,
    }


def evaluate_ks_live(
    df_stk: pd.DataFrame,
    notices: pd.DataFrame,
    pre_df: pd.DataFrame,
    xq_5d_ks15: dict[str, int],
) -> tuple[dict[str, list[str]], dict[str, dict], dict[str, list[str]]]:
    """
    Faithfully execute ALL KS_01..KS_15 rules from pit_kill_switch_rules.json on AS_OF_DATE = 2026-11-27.
    Returns:
      - ks_flags: code -> list of triggered rule_ids (all 15)
      - notices_audit_90d: code -> {total_90d, fri_postclose, alerts}
      - ks_hard_flags: code -> list of HARD_VETO rule_ids
    """
    HARD_RULES = {
        "KS_01", "KS_02", "KS_03", "KS_04", "KS_07", "KS_08",
        "KS_09", "KS_10", "KS_11", "KS_12", "KS_13", "KS_15",
    }

    codes = df_stk["code"].tolist()
    ks_flags: dict[str, list[str]] = {c: [] for c in codes}
    ks_hard_flags: dict[str, list[str]] = {c: [] for c in codes}

    def add_flag(c: str, rid: str):
        ks_flags[c].append(rid)
        if rid in HARD_RULES:
            ks_hard_flags[c].append(rid)

    # Pre-group notices by code
    # Cutoffs relative to 2026-11-27
    dt_60d_ago = "2026-09-28"   # ~60 calendar days (or ~40 trading days)
    dt_90d_ago = "2026-08-29"   # 90 calendar days
    dt_180d_ago = "2026-05-31"  # 180 calendar days

    re_impair = re.compile(r"计提.*减值|资产减值|商誉减值")
    re_resign = re.compile(r"辞职|离任")
    re_resign_excl = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|退休|工作调动|独立非执行董事")
    re_resign_exec = re.compile(r"财务总监|财务负责人|CFO|核心技术|总工程师|副总经理|副总裁|总经理|总裁|董事长|高级管理人员|高管|董事|董事会秘书|生产总监|技术总监")
    re_resign_crit = re.compile(r"财务总监|财务负责人|CFO|核心技术|总工程师|生产总监|技术总监")

    re_red_plan = re.compile(r"减持.*(计划|预披露)")
    re_red_done = re.compile(r"减持.*(结果|完成|完毕|届满|终止|实施情况)")
    re_red_excl = re.compile(r"不减持|承诺不减持|增持|回购")
    re_red_ctrl = re.compile(r"实控人|实际控制人|控股股东|第一大股东|5%以上|董事|高管|高级管理人员")

    re_reg_hard = re.compile(r"立案调查|立案告知书|中国证监会立案|警示函|监管函|监管工作函|监管关注|实施退市风险警示|退市风险")
    re_reg_inq = re.compile(r"问询函|关注函")
    re_reg_fin_inq = re.compile(r"向特定对象发行|再融资|可转债|发行股份|IPO|首发|创业板|北交所")

    re_lockup = re.compile(r"限售股.*上市流通|首次公开发行.*上市流通|限售股份上市流通")
    re_ma_term = re.compile(r"终止.*重大资产重组|终止.*发行股份购买|终止.*重组|终止.*并购")
    re_pledge_stress = re.compile(r"补充质押|冻结|轮候|平仓|违约|50%|60%|70%|80%")
    re_pledge_rel = re.compile(r"解除质押")

    notices_by_code = {c: grp for c, grp in notices.groupby("code", sort=False)}
    notices_audit_90d: dict[str, dict] = {}

    # Preannounce lookup (latest positive/negative amp_mid)
    pre_by_code = {}
    if not pre_df.empty:
        for r in pre_df.itertuples(index=False):
            pre_by_code[r.code] = (str(r.NOTICE_DATE), str(r.PREDICT_TYPE), float(r.amp_mid) if pd.notna(r.amp_mid) else np.nan)

    for row in df_stk.itertuples(index=False):
        c = row.code
        sw1 = row.sw1
        org_gen = (str(row.ORG_TYPE) == "通用")
        gm_q = row.gm_q
        gm_prev = row.gm_q_prev
        gm_qoq = row.gm_q_chg_qoq
        gm_yoy = row.gm_q_chg_yoy
        dnp_q = row.deduct_np_q
        dnp_prev1 = row.deduct_np_q_prev1
        dnp_yoy = row.deduct_np_q_yoy
        dnp_qoq = row.deduct_np_q_qoq
        np_q_yoy = row.np_q_yoy
        np_p4 = row.np_q_prev4
        dnp_p4 = row.deduct_np_q_prev4
        np_roll4 = row.np_abs_roll4_lag4
        rev_yoy = row.rev_q_yoy
        inv_yoy = row.inv_yoy
        ocf_q = row.ocf_q
        ocf_prev1 = row.ocf_q_prev1
        ocf_ytd = row.ocf_ytd
        ocf_ttm = row.ocf_ttm
        np_ttm = row.np_ttm
        dnp_ttm = row.deduct_np_ttm
        ocf_ni = row.ocf_to_ni_ttm
        cl_qoq = row.cl_qoq
        cl_yoy = row.cl_yoy
        cl_rev_p1 = row.cl_to_rev_prev1
        gw_eq = row.gw_to_eq
        debt_a = row.debt_to_assets
        cash_a = row.cash_to_assets
        cash_l = row.cash_to_liab
        q_num = row.q_num
        prior_r120 = row.ret_120d
        ma20_below = bool(np.isfinite(row.adj_c_now) and np.isfinite(row.ma20_now) and row.adj_c_now < row.ma20_now)

        # KS_01: Single_Quarter_Gross_Margin_Cliff
        if (
            sw1 not in {"银行", "非银金融", "房地产", "建筑装饰"}
            and org_gen
            and np.isfinite(gm_qoq) and gm_qoq <= -0.06
            and np.isfinite(gm_yoy) and gm_yoy <= -0.03
            and np.isfinite(gm_prev) and gm_prev > 0.0
            and np.isfinite(gm_q) and gm_q > -0.50
            and not (np.isfinite(dnp_q) and dnp_q > 0 and np.isfinite(dnp_prev1) and dnp_prev1 < 0)
        ):
            add_flag(c, "KS_01")

        # KS_02: Low_Base_Fake_Boom_Illusion
        low_base = (
            (np.isfinite(np_p4) and np_p4 <= 0)
            or (np.isfinite(dnp_p4) and dnp_p4 <= 0)
            or (np.isfinite(np_p4) and np.isfinite(np_roll4) and abs(np_p4) < 0.15 * np_roll4)
        )
        if (
            sw1 not in {"银行", "非银金融", "农林牧渔"}
            and np.isfinite(np_q_yoy) and np_q_yoy >= 2.0
            and low_base
            and np.isfinite(dnp_qoq) and dnp_qoq < -0.25
            and np.isfinite(gm_qoq) and gm_qoq < -0.04
            and (pd.notna(q_num) and int(q_num) != 1)
            and np.isfinite(prior_r120) and prior_r120 >= 0.0
        ):
            add_flag(c, "KS_02")

        # KS_03: Dead_Inventory_Surge_Plus_Cash_Burn
        if (
            sw1 not in {"房地产", "建筑装饰", "国防军工", "银行", "非银金融"}
            and np.isfinite(inv_yoy) and inv_yoy > 0.35
            and np.isfinite(rev_yoy) and (inv_yoy - rev_yoy) > 0.20
            and ((np.isfinite(ocf_ni) and ocf_ni < 0.35) or (np.isfinite(ocf_ttm) and ocf_ttm < 0))
            and np.isfinite(gm_qoq) and gm_qoq < -0.015
        ):
            add_flag(c, "KS_03")

        # KS_04: Severe_Cash_Flow_Bleeding
        if (
            sw1 not in {"银行", "非银金融", "建筑装饰", "房地产", "国防军工"}
            and org_gen
            and np.isfinite(ocf_q) and ocf_q < 0
            and np.isfinite(ocf_prev1) and ocf_prev1 < 0
            and np.isfinite(ocf_ytd) and ocf_ytd < 0
            and np.isfinite(ocf_ttm) and ocf_ttm < 0
            and np.isfinite(np_ttm) and np_ttm > 0
        ):
            add_flag(c, "KS_04")

        # KS_05: Contract_Liabilities_Prepaid_Order_Collapse (DOWNGRADE_HALF)
        healthy_conv = bool(np.isfinite(rev_yoy) and rev_yoy >= 0.30 and np.isfinite(gm_qoq) and gm_qoq >= 0.0)
        if (
            sw1 not in {"银行", "非银金融", "美容护理", "纺织服饰", "商贸零售", "社会服务", "交通运输", "公用事业", "石油石化", "钢铁", "煤炭", "有色金属", "农林牧渔"}
            and np.isfinite(cl_qoq) and cl_qoq <= -0.35
            and np.isfinite(cl_yoy) and cl_yoy <= -0.15
            and np.isfinite(cl_rev_p1) and cl_rev_p1 >= 0.02
            and not healthy_conv
        ):
            add_flag(c, "KS_05")

        # KS_06: Non_Recurring_Profit_Subsidy_Illusion (DOWNGRADE_HALF)
        sq_turning = bool(np.isfinite(dnp_q) and dnp_q > 0 and np.isfinite(dnp_qoq) and dnp_qoq > 0.25)
        ks06_exempt = (
            sw1 in {"银行", "非银金融"}
            or (sw1 in {"公用事业", "交通运输", "环保"} and np.isfinite(ocf_ni) and ocf_ni >= 1.0)
            or sq_turning
        )
        if (
            not ks06_exempt
            and org_gen
            and np.isfinite(np_ttm) and np_ttm > 0
            and ((not np.isfinite(dnp_ttm)) or dnp_ttm <= 0 or (dnp_ttm / np_ttm) < 0.30)
            and np.isfinite(ocf_ni) and ocf_ni < 0.80
        ):
            add_flag(c, "KS_06")

        # KS_08: Debt_Liquidity_Solvency_Stress
        if (
            sw1 not in {"银行", "非银金融", "公用事业", "建筑装饰", "交通运输", "房地产"}
            and org_gen
            and np.isfinite(debt_a) and debt_a >= 0.75
            and np.isfinite(cash_a) and cash_a < 0.08
            and ((np.isfinite(ocf_ttm) and ocf_ttm < 0) or (np.isfinite(cash_l) and cash_l < 0.12))
        ):
            add_flag(c, "KS_08")

        # Notice-based checks: KS_07, KS_09, KS_10, KS_11, KS_12, KS_13
        grp = notices_by_code.get(c)
        impair_60d = False
        resign_90d_list = []
        resign_60d_crit = False
        open_red_active = False
        reg_hard_60d = False
        reg_inq_60d = False
        lockup_60d = False
        ma_term_60d = False
        pledge_60d_cnt = 0
        pledge_stress_60d = False

        fri_postclose = []
        alerts_90d = []
        ks09_titles = []
        ks11_titles = []
        ks13_titles = []
        total_90d = 0

        if grp is not None:
            for nr in grp.itertuples(index=False):
                dt_str = str(nr.pub_datetime_cst)
                d_str = dt_str[:10]
                ts = str(nr.title)
                as_ = str(nr.ann_type)

                if d_str >= dt_90d_ago:
                    total_90d += 1
                    if dt_str >= "2026-11-27 15:00:00":
                        fri_postclose.append(f"{dt_str[11:16]} {ts}")

                # KS_07 impairment 60d
                if d_str >= dt_60d_ago and re_impair.search(ts):
                    impair_60d = True
                    alerts_90d.append(f"[减值 {d_str}] {ts}")

                # KS_09 resignations 90d (and critical within 60d/90d)
                if d_str >= dt_90d_ago and re_resign.search(ts):
                    if not re_resign_excl.search(ts) and re_resign_exec.search(ts):
                        is_crit = bool(re_resign_crit.search(ts))
                        resign_90d_list.append((d_str, is_crit, ts))
                        if is_crit and d_str >= dt_60d_ago:
                            resign_60d_crit = True
                        ks09_titles.append(f"{dt_str[:16]} {ts}")
                        alerts_90d.append(f"[辞职 {dt_str[:16]}] {ts}")

                # KS_10 reduction plan state machine (180d window)
                if d_str >= dt_180d_ago and ("减持" in ts or "减持" in as_) and not re_red_excl.search(ts):
                    if re_red_done.search(ts):
                        open_red_active = False
                    elif re_red_plan.search(ts) and (re_red_ctrl.search(ts) or as_ in ("股东/实际控制人股份减持", "高管人员持股变动")):
                        open_red_active = True
                        if d_str >= dt_90d_ago:
                            alerts_90d.append(f"[减持计划 {d_str}] {ts}")

                # KS_11 regulatory 60d
                if d_str >= dt_60d_ago:
                    if re_reg_hard.search(ts):
                        reg_hard_60d = True
                        ks11_titles.append(f"{d_str} {ts}")
                        alerts_90d.append(f"[监管 {d_str}] {ts}")
                    elif re_reg_inq.search(ts) and not re_reg_fin_inq.search(ts):
                        reg_inq_60d = True
                        ks11_titles.append(f"{d_str} {ts}")
                        alerts_90d.append(f"[问询 {d_str}] {ts}")

                # KS_12 lockup 60d
                if d_str >= dt_60d_ago and (re_lockup.search(ts) or as_ == "限售股份上市流通"):
                    lockup_60d = True
                    alerts_90d.append(f"[解禁 {d_str}] {ts}")

                # KS_13 MA termination / pledge crisis 60d
                if d_str >= dt_60d_ago:
                    if re_ma_term.search(ts):
                        ma_term_60d = True
                        ks13_titles.append(f"{d_str} {ts}")
                        alerts_90d.append(f"[终止重组 {d_str}] {ts}")
                    if ("质押" in ts or as_ == "股份质押、冻结") and not re_pledge_rel.search(ts):
                        pledge_60d_cnt += 1
                        if re_pledge_stress.search(ts):
                            pledge_stress_60d = True
                        if d_str >= dt_90d_ago:
                            ks13_titles.append(f"{d_str} {ts}")
                            alerts_90d.append(f"[质押 {d_str}] {ts}")

        notices_audit_90d[c] = {
            "total_90d": total_90d,
            "fri_postclose": fri_postclose,
            "alerts_90d": alerts_90d[:6],
            "ks09_titles": ks09_titles,
            "ks11_titles": ks11_titles,
            "ks13_titles": ks13_titles,
            "open_red_active": open_red_active,
        }

        # KS_07
        ks07_exempt = (
            sw1 in {"银行", "非银金融"}
            or (sw1 in {"石油石化", "公用事业", "食品饮料", "家用电器"} and np.isfinite(ocf_ni) and ocf_ni >= 1.0)
        )
        if not ks07_exempt:
            gw_trig = bool(np.isfinite(gw_eq) and gw_eq >= 0.30 and np.isfinite(dnp_yoy) and dnp_yoy <= -0.25)
            imp_trig = bool(impair_60d and np.isfinite(gm_qoq) and gm_qoq < 0)
            if gw_trig or imp_trig:
                add_flag(c, "KS_07")

        # KS_09
        ks09_exempt = bool(sw1 in {"银行", "非银金融", "公用事业", "交通运输"} and np.isfinite(row.total_mv_yi) and row.total_mv_yi >= 500)
        if not ks09_exempt and (len(resign_90d_list) >= 2 or resign_60d_crit):
            add_flag(c, "KS_09")

        # KS_10
        weak_cond = bool((np.isfinite(gm_qoq) and gm_qoq < -0.03) or (ma20_below and np.isfinite(gm_qoq) and gm_qoq < -0.015))
        strong_accel = bool(np.isfinite(gm_qoq) and gm_qoq >= 0.02 and np.isfinite(rev_yoy) and rev_yoy >= 0.25)
        if open_red_active and weak_cond and not strong_accel:
            add_flag(c, "KS_10")

        # KS_11
        if reg_hard_60d or (reg_inq_60d and ((np.isfinite(ocf_ni) and ocf_ni < 0.80) or (np.isfinite(gm_qoq) and gm_qoq < 0))):
            add_flag(c, "KS_11")

        # KS_12
        fr = row.float_ratio
        ld = row.life_days
        pe = row.pe_pit
        ipo_cliff = bool(
            200 <= ld <= 265
            and (
                (np.isfinite(pe) and (pe > 40.0 or pe < 0))
                or (np.isfinite(ocf_ni) and ocf_ni < 0.60)
            )
        )
        if np.isfinite(fr) and fr < 0.25 and (lockup_60d or ipo_cliff):
            add_flag(c, "KS_12")

        # KS_13
        exempt_ma = bool(
            np.isfinite(row.total_mv_yi) and row.total_mv_yi >= 300
            and np.isfinite(ocf_ni) and ocf_ni >= 1.0
            and np.isfinite(debt_a) and debt_a < 0.50
        )
        if (ma_term_60d and not exempt_ma) or pledge_stress_60d or pledge_60d_cnt >= 2:
            add_flag(c, "KS_13")

        # KS_14 (DOWNGRADE_HALF)
        pm_h = row.n_hold_q3
        pm_wchg = row.sum_wt_chg_pp
        pm_nchg = row.n_chg_q3
        ks14_crack = bool(
            (np.isfinite(pm_wchg) and pm_wchg < 0)
            or (pm_nchg < 0)
            or (np.isfinite(inv_yoy) and np.isfinite(rev_yoy) and (inv_yoy - rev_yoy) > 0.15)
            or (np.isfinite(cl_qoq) and cl_qoq <= -0.15)
        )
        ks14_exempt = (
            sw1 == "银行"
            or (np.isfinite(row.pb_pit) and row.pb_pit <= 1.2 and np.isfinite(cl_qoq) and cl_qoq >= 0.15)
            or (np.isfinite(gm_yoy) and gm_yoy > 0.02)
        )
        if (
            not ks14_exempt
            and np.isfinite(pe) and 0 < pe < 20.0
            and ((np.isfinite(rev_yoy) and rev_yoy > 0.50) or (np.isfinite(np_q_yoy) and np_q_yoy > 0.50))
            and np.isfinite(gm_qoq) and gm_qoq < -0.02
            and np.isfinite(prior_r120) and prior_r120 >= 0.15
            and ks14_crack
        ):
            add_flag(c, "KS_14")

        # KS_15 (HARD_VETO)
        xq5 = xq_5d_ks15.get(c, 0)
        crowd_exit = bool(pm_h >= 12 and np.isfinite(pm_wchg) and pm_wchg < -1.0)
        retail_spike = bool(row.is_limit_up_now and xq5 >= 2)
        low_pos_turn = bool(
            np.isfinite(prior_r120) and prior_r120 < 0.20
            and np.isfinite(gm_qoq) and gm_qoq >= 0.02
            and np.isfinite(ocf_ni) and ocf_ni >= 0.80
            and pm_h < 12
        )
        if (crowd_exit or retail_spike) and not low_pos_turn:
            add_flag(c, "KS_15")

    return ks_flags, notices_audit_90d, ks_hard_flags


def run_all() -> None:
    LOG_FILE.write_text("", encoding="utf-8")
    t0 = time.time()
    log("Starting Wave 13 Task 13B: Live 2026-11-27 Sector Map & KS_01..KS_15 Audit...")

    # 1. Load price panel up to 2026-11-27
    px = load_price_panel_live()
    codes = px["codes"]
    n_s = px["n_s"]
    log(f"Price panel ready: n_s={n_s}, max_ad_date={px['max_ad_date']}, t_now={px['dates'][px['t_now']]}")

    # 2. Load valuation & ST
    val_df, max_val_date, st_asof = load_valuation_and_st(codes, px["close_now"], px["oshare_last"])
    log(f"Valuation ready: max_val_date={max_val_date}, st_asof={st_asof}")

    # 3. Causal SW2021 mapping on 2026-11-27
    sw_map = load_sw_causal_on_date(AS_OF_DATE)

    # 4. Statements PIT <= 2026-11-27
    stmt_df, stmt_names, stmt_meta = load_statements_pit_20261127(codes)
    log(f"Statements PIT ready: max_rep={stmt_meta['max_report_date']}, max_nd={stmt_meta['max_notice_date']}")

    # 5. Preannounce PIT <= 2026-11-27
    pre = pd.read_parquet(
        PRE_PARQ,
        columns=["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "SECURITY_NAME_ABBR"],
    )
    pre = pre[pre["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    pre["code"] = pre["SECURITY_CODE"].astype(str).str.zfill(6)
    pre["NOTICE_DATE"] = pre["NOTICE_DATE"].astype(str).str[:10]
    pre["REPORT_DATE"] = pre["REPORT_DATE"].astype(str).str[:10]
    pre_max_nd = str(pre[pre["NOTICE_DATE"] <= AS_OF_DATE]["NOTICE_DATE"].max())
    pre_names = {str(r.code): str(r.SECURITY_NAME_ABBR).strip() for r in pre.itertuples(index=False) if pd.notna(r.SECURITY_NAME_ABBR)}
    pre = pre[(pre["NOTICE_DATE"] <= AS_OF_DATE) & (pre["NOTICE_DATE"] >= "2026-07-01") & (pre["code"].isin(set(codes)))].copy()
    pre = pre.sort_values(["code", "NOTICE_DATE", "REPORT_DATE"]).drop_duplicates(["code"], keep="last")
    pre["amp_mid"] = pre[["ADD_AMP_LOWER", "ADD_AMP_UPPER"]].mean(axis=1)

    # 6. Top 50 PM 2026-Q3
    pm_data = load_pm_2026q3(codes, sw_map)
    log(f"PM 2026-Q3 ready: cons_avail={pm_data['pm_cons_max_avail']}, hold_avail={pm_data['pm_hold_max_avail']}")

    # 7. Notices PIT <= 2026-11-27 23:59:59
    notices, cn_names, not_meta = load_notices_2026_pit(codes)
    log(f"Notices ready: cninfo_max={not_meta['cninfo_max_pub_cst']}, rows={len(notices):,}")

    # 8. Industry reports & live heat
    rep_heat = load_industry_reports_and_heat(sw_map, px["dates"])
    log(f"Industry reports max={rep_heat['max_rep_date']}, heat max={rep_heat['max_heat_date']}")

    # 9. Community live & xueqiu_guba_5y_pit
    comm = load_community_live(codes, px["dates"])
    log(f"Community ready: xq_db_max={comm['xq_db_max']}, guba_db_max={comm['guba_db_max']}, astock_comm_max={comm['astock_comm_max']}")

    # Build unified stock DataFrame
    names_final = []
    sw1_l, sw2_l, sw3_l, bkt_l = [], [], [], []
    pm_h_l, pm_h2_l, pm_nchg_l, pm_wt_l, pm_wchg_l, pm_mv_l, pm_nh_l = [], [], [], [], [], [], []
    comm5_l, comm20_l, euph5_l, euph20_l = [], [], [], []
    for c in codes:
        nm = cn_names.get(c) or stmt_names.get(c) or pm_data["pm_names"].get(c) or pre_names.get(c) or c
        names_final.append(nm)
        s1, s2, s3 = sw_map.get(c, ("未知", "未知", ""))
        sw1_l.append(s1)
        sw2_l.append(s2)
        sw3_l.append(s3)
        bi = SW1_TO_BKT.get(s1, -1)
        bkt_l.append(BUCKETS[bi]["code"] if bi >= 0 else "UNKNOWN")

        pmr = pm_data["stk_pm"][c]
        pm_h_l.append(pmr["n_hold_q3"])
        pm_h2_l.append(pmr["n_hold_q2"])
        pm_nchg_l.append(pmr["n_chg"])
        pm_wt_l.append(pmr["sum_wt_q3"])
        pm_wchg_l.append(pmr["sum_wt_chg_pp"])
        pm_mv_l.append(pmr["mv_yi_q3"])
        pm_nh_l.append(pmr["n_new_heavy_q3"])

        comm5_l.append(comm["stk_comm_5d"].get(c, 0))
        comm20_l.append(comm["stk_comm_20d"].get(c, 0))
        euph5_l.append(comm["stk_euph_5d"].get(c, 0))
        euph20_l.append(comm["stk_euph_20d"].get(c, 0))

    df = pd.DataFrame({
        "code": codes,
        "ticker": px["tickers"],
        "name": names_final,
        "sw1": sw1_l,
        "sw2": sw2_l,
        "sw3": sw3_l,
        "global_bucket": bkt_l,
        "life_days": px["life_days"],
        "valid_now": px["valid_now"],
        "close_now": px["close_now"],
        "close_prev": px["close_prev"],
        "adj_c_now": px["adj_c_now"],
        "ma20_now": px["ma20_now"],
        "ma60_now": px["ma60_now"],
        "pos_120d": px["pos_120d"],
        "dd_250d": px["dd_250d"],
        "ret_1d": px["ret_1d"],
        "ret_5d": px["ret_5d"],
        "ret_20d": px["ret_20d"],
        "ret_60d": px["ret_60d"],
        "ret_120d": px["ret_120d"],
        "ret_250d": px["ret_250d"],
        "amt20_yi": px["amt20_yi"],
        "amt60_yi": px["amt60_yi"],
        "amt_now_yi": px["amt_now_yi"],
        "amt_ratio_20v60": px["amt_ratio_20v60"],
        "amt_ratio_today_v20": px["amt_ratio_today_v20"],
        "turn_now": px["turn_now"],
        "is_limit_up_now": px["is_limit_up_now"],
        "float_mv_yi": val_df["float_mv_yi"].to_numpy(),
        "total_mv_yi": val_df["total_mv_yi"].to_numpy(),
        "float_ratio": val_df["float_ratio"].to_numpy(),
        "pe_pit": val_df["pe_pit"].to_numpy(),
        "pb_pit": val_df["pb_pit"].to_numpy(),
        "ps_pit": val_df["ps_pit"].to_numpy(),
        "is_st": val_df["is_st"].to_numpy(),
        "n_hold_q3": pm_h_l,
        "n_hold_q2": pm_h2_l,
        "n_chg_q3": pm_nchg_l,
        "sum_wt_q3": pm_wt_l,
        "sum_wt_chg_pp": pm_wchg_l,
        "pm_mv_yi_q3": pm_mv_l,
        "pm_nh_q3": pm_nh_l,
        "comm_5d": comm5_l,
        "comm_20d": comm20_l,
        "euph_5d": euph5_l,
        "euph_20d": euph20_l,
    })

    # Attach statement columns
    stmt_cols = [
        "report_date", "NOTICE_DATE", "ORG_TYPE", "q_num",
        "rev_q", "rev_q_yoy", "np_q_yoy", "deduct_np_q", "deduct_np_q_prev1", "deduct_np_q_yoy", "deduct_np_q_qoq",
        "np_q_prev4", "deduct_np_q_prev4", "np_abs_roll4_lag4",
        "gm_q", "gm_q_prev", "gm_q_chg_qoq", "gm_q_chg_yoy",
        "opex_ratio_q", "opex_ratio_q_chg_yoy",
        "inv_yoy", "inv_scissors", "ocf_q", "ocf_q_prev1", "ocf_ytd", "ocf_ttm", "np_ttm", "deduct_np_ttm", "ocf_to_ni_ttm",
        "capex_ttm", "capex_ttm_prev4", "fcf_ttm", "FIXED_ASSET", "fa_prev4", "CIP", "cip_to_fa",
        "cl_eff", "cl_qoq", "cl_yoy", "cl_to_rev_prev1",
        "TOTAL_ASSETS", "TOTAL_LIABILITIES", "MONETARYFUNDS", "gw_to_eq", "debt_to_assets", "cash_to_assets", "cash_to_liab",
    ]
    for col in stmt_cols:
        df[col] = stmt_df[col].to_numpy()

    # FCF_TTM / EV (in same yi units: fcf_ttm / 1e8, ev_yi = total_mv_yi + max(0, (TOTAL_LIABILITIES - MONETARYFUNDS)/1e8))
    ev_yi = df["total_mv_yi"] + np.maximum(0.0, (df["TOTAL_LIABILITIES"].fillna(0.0) - df["MONETARYFUNDS"].fillna(0.0)) / 1e8)
    df["ev_yi"] = ev_yi
    df["fcf_ttm_yi"] = df["fcf_ttm"] / 1e8
    df["fcf_ttm_to_ev"] = np.where((ev_yi > 0) & np.isfinite(df["fcf_ttm_yi"]), df["fcf_ttm_yi"] / ev_yi, np.nan)
    df["capex_to_rev_ttm"] = np.where(df["rev_q"] > 0, df["capex_ttm"] / (df["rev_q"] * 4.0), np.nan)  # approx or use rev_ttm
    df["ind_rep_30d"] = df["code"].map(rep_heat["stk_rep_30d"]).fillna(0).astype(int)

    # Active valid stock filter: non-ST, listing_days >= 120, valid price on 2026-11-27, known SW1
    df["is_valid_pool"] = (df["valid_now"]) & (df["is_st"] == 0) & (df["life_days"] >= 120) & (df["sw1"] != "未知")
    df["is_liquid_2yi"] = df["is_valid_pool"] & np.isfinite(df["amt20_yi"]) & (df["amt20_yi"] >= 2.0)

    # Evaluate KS_01..KS_15 across entire valid pool (and audit specifically on amt20 >= 2 亿)
    ks_flags, notices_audit_90d, ks_hard_flags = evaluate_ks_live(df, notices, pre, comm["stk_xq_5d_for_ks15"])
    df["ks_all"] = [ks_flags[c] for c in codes]
    df["ks_hard"] = [ks_hard_flags[c] for c in codes]
    df["ks_all_cnt"] = [len(ks_flags[c]) for c in codes]
    df["ks_hard_cnt"] = [len(ks_hard_flags[c]) for c in codes]

    # Audit KS counts on amt20 >= 2 亿
    liq_df = df[df["is_liquid_2yi"]].copy()
    n_liq = len(liq_df)
    n_hard_veto_stocks = int((liq_df["ks_hard_cnt"] > 0).sum())
    n_any_flag_stocks = int((liq_df["ks_all_cnt"] > 0).sum())
    n_clean_survivors = int((liq_df["ks_all_cnt"] == 0).sum())

    ks_rule_defs = {r["rule_id"]: r for r in json.loads(KS_RULES_JSON.read_text(encoding="utf-8"))}
    per_rule_counts = {}
    for i in range(1, 16):
        rid = f"KS_{i:02d}"
        cnt = int(sum(1 for lst in liq_df["ks_all"] if rid in lst))
        ex_codes = liq_df[liq_df["ks_all"].apply(lambda x: rid in x)].sort_values("amt20_yi", ascending=False).head(5)
        per_rule_counts[rid] = {
            "name": ks_rule_defs[rid]["name"],
            "severity": ks_rule_defs[rid]["severity"],
            "veto_count": cnt,
            "veto_pct_of_liquid": round(cnt / n_liq * 100.0, 2) if n_liq else 0.0,
            "top_amt_examples": [f"{r.code} {r.name}" for r in ex_codes.itertuples(index=False)],
        }

    ks_audit_summary = {
        "universe_filter": "valid_20261127 & isST==0 & life_days>=120 & amt20_yi>=2.0",
        "total_valid_stocks": int(df["is_valid_pool"].sum()),
        "liquid_2yi_count": n_liq,
        "hard_veto_stock_count": n_hard_veto_stocks,
        "any_ks_flag_stock_count": n_any_flag_stocks,
        "clean_survivor_0_15_count": n_clean_survivors,
        "clean_survivor_rate_pct": round(n_clean_survivors / n_liq * 100.0, 2) if n_liq else 0.0,
        "per_rule_counts": per_rule_counts,
    }
    log(f"KS Audit (amt20>=2yi): total={n_liq}, hard_veto={n_hard_veto_stocks}, any_flag={n_any_flag_stocks}, clean_0_15={n_clean_survivors}")

    # Compute Sector EW daily returns (last 60 days) for SW1 and SW2 -> Global correlations
    valid_pool_mask = df["is_valid_pool"].to_numpy()
    ret_1d_mat = px["ret_1d_mat"]
    t_now = px["t_now"]

    sw1_vocab = sorted([s for s in df.loc[valid_pool_mask, "sw1"].unique().tolist() if s != "未知"])
    sw2_vocab = sorted([s for s in df.loc[valid_pool_mask, "sw2"].unique().tolist() if s != "未知"])
    sw2_to_sw1 = {r.sw2: r.sw1 for r in df.loc[valid_pool_mask, ["sw1", "sw2"]].drop_duplicates().itertuples(index=False)}

    def build_sector_ew_r1(vocab: list[str], col_vals: pd.Series) -> tuple[np.ndarray, dict[str, dict]]:
        n_g = len(vocab)
        r1_mat = np.zeros((n_g, px["n_t"]), dtype=np.float64)
        ret_stats = {}
        vals_arr = col_vals.to_numpy()
        for gi, gname in enumerate(vocab):
            m = valid_pool_mask & (vals_arr == gname)
            if not np.any(m):
                continue
            sub_r = np.clip(ret_1d_mat[m], -0.25, 0.25)
            ew_r = np.nanmean(sub_r, axis=0)
            ew_r = np.where(np.isfinite(ew_r), ew_r, 0.0)
            r1_mat[gi] = ew_r
            lvl = np.cumprod(1.0 + ew_r)
            ma20_g = float(np.mean(lvl[t_now - 19 : t_now + 1]))
            ma60_g = float(np.mean(lvl[t_now - 59 : t_now + 1]))
            ret_stats[gname] = {
                "ret_1d_pct": round(float(ew_r[t_now]) * 100.0, 2),
                "ret_5d_pct": round(float(lvl[t_now] / lvl[t_now - 5] - 1.0) * 100.0, 2),
                "ret_20d_pct": round(float(lvl[t_now] / lvl[t_now - 20] - 1.0) * 100.0, 2),
                "ret_60d_pct": round(float(lvl[t_now] / lvl[t_now - 60] - 1.0) * 100.0, 2),
                "ew_above_ma20": bool(lvl[t_now] > ma20_g),
                "ew_above_ma60": bool(lvl[t_now] > ma60_g),
            }
        return r1_mat, ret_stats

    sw1_r1, sw1_ret_stats = build_sector_ew_r1(sw1_vocab, df["sw1"])
    sw2_r1, sw2_ret_stats = build_sector_ew_r1(sw2_vocab, df["sw2"])

    # Global snapshot + correlations
    glob = load_global_snapshot_and_corr(px["dates"], sw1_r1, sw1_vocab, sw2_r1, sw2_vocab, sw2_to_sw1)
    log(f"Global cross-asset snapshot ready (last US date: {glob['macro_global']['SPY']['last_date']})")

    # Macro & Market Snapshot
    pb = pd.read_parquet(PB_PARQ)
    pb["d"] = pb["date"].astype(str).str[:10]
    pb_last = pb[pb["d"] <= AS_OF_DATE].iloc[-1]
    vp_df = df[df["is_valid_pool"]]
    total_mkt_amt20_yi = float(vp_df["amt20_yi"].sum())
    total_mkt_amt_1127_yi = float(vp_df["amt_now_yi"].sum())

    market_macro_snapshot = {
        "as_of_date": AS_OF_DATE,
        "csi300": {
            "close": clean_num(pb_last["csi300_close"], 2),
            "ret_1d_pct": clean_num(pb_last["csi300_cc_ret"] * 100, 2),
            "ret_5d_pct": clean_num(pb_last["csi300_ret5d"] * 100, 2),
            "ret_20d_pct": clean_num(pb_last["csi300_ret20d"] * 100, 2),
            "ret_60d_pct": clean_num(pb_last["csi300_ret60d"] * 100, 2),
            "above_ma20": bool(pb_last["csi300_gt_ma20"] == 1),
            "above_ma60": bool(pb_last["csi300_gt_ma60"] == 1),
        },
        "chinext": {
            "close": clean_num(pb_last["chinext_close"], 2),
            "ret_1d_pct": clean_num(pb_last["chinext_cc_ret"] * 100, 2),
            "ret_5d_pct": clean_num(pb_last["chinext_ret5d"] * 100, 2),
            "ret_20d_pct": clean_num(pb_last["chinext_ret20d"] * 100, 2),
            "ret_60d_pct": clean_num(pb_last["chinext_ret60d"] * 100, 2),
            "above_ma20": bool(pb_last["chinext_gt_ma20"] == 1),
            "above_ma60": bool(pb_last["chinext_gt_ma60"] == 1),
        },
        "full_market_breadth": {
            "up_ratio_pct": clean_num(pb_last["up_ratio"] * 100, 2),
            "zt_cnt": int(pb_last["zt_cnt"]),
            "dt_cnt": int(pb_last["dt_cnt"]),
            "ew_cc_ret_1d_pct": clean_num(pb_last["ew_cc_ret"] * 100, 2),
            "ew_ret_20d_pct": clean_num(pb_last["ew_ret20"] * 100, 2),
            "ew_dd60_pct": clean_num(pb_last["ew_dd60"] * 100, 2),
            "valid_pool_n": int(len(vp_df)),
            "valid_pool_above_ma20_pct": round(float((vp_df["adj_c_now"] > vp_df["ma20_now"]).mean() * 100), 1),
            "valid_pool_above_ma60_pct": round(float((vp_df["adj_c_now"] > vp_df["ma60_now"]).mean() * 100), 1),
            "valid_pool_median_pos_120d": round(float(vp_df["pos_120d"].median()), 3),
        },
        "amt_and_policy_regime": {
            "total_mkt_amt_1127_yi": round(total_mkt_amt_1127_yi, 1),
            "total_mkt_amt20_yi": round(total_mkt_amt20_yi, 1),
            "mkt_amt_ma5_yi": clean_num(pb_last["mkt_amt_ma5"], 1),
            "mkt_amt_ma20_prev_yi": clean_num(pb_last["mkt_amt_ma20_prev"], 1),
            "mkt_amt_ratio20": clean_num(pb_last["mkt_amt_ratio20"], 3),
            "mkt_amt_pct250": clean_num(pb_last["mkt_amt_pct250"] * 100, 1),
            "mkt_amt_pct3y": clean_num(pb_last["mkt_amt_pct3y"] * 100, 1),
            "days_since_hard_rescue": int(pb_last["days_since_hard_rescue"]),
            "days_since_top_rescue": int(pb_last["days_since_top_rescue"]),
            "wave8_regime_note": "days_since_hard_rescue=4 (0-20d pulse window), mkt_amt_pct250=35.2% (30-70% moderate expansion sweet spot); CSI300 & ChiNext both >MA20 and <MA60 (bottom reversal quadrant, historical S3 conversion peak 6.07‰).",
        },
        "global_cross_asset_strict_lt_1127": glob["macro_global"],
        "global_7_buckets": glob["buckets"],
    }

    # Build sector exam helper for SW1 (all 31) and SW2 (>= 5 stocks)
    def build_sector_exam(group_col: str, name_list: list[str], ret_stats_dict: dict, corr_dict: dict, is_sw2: bool) -> list[dict]:
        rows_out = []
        # Precompute sector community baseline percentiles? Here we compute euph_5v20_ratio and euph_share
        for gname in name_list:
            sub = vp_df[vp_df[group_col] == gname]
            n_tot = len(sub)
            if is_sw2 and n_tot < 5:
                continue
            sub_liq = sub[sub["is_liquid_2yi"]]
            n_liq_s = len(sub_liq)

            s1_parent = sw2_to_sw1.get(gname, gname) if is_sw2 else gname
            bi_code = BUCKETS[SW1_TO_BKT[s1_parent]]["code"] if s1_parent in SW1_TO_BKT else "UNKNOWN"
            b_info = glob["buckets"].get(bi_code, {})

            rs = ret_stats_dict.get(gname, {})
            med_pos120 = float(sub["pos_120d"].median()) if n_tot > 0 else np.nan
            pct_ab_ma20 = float((sub["adj_c_now"] > sub["ma20_now"]).mean() * 100.0)
            pct_ab_ma60 = float((sub["adj_c_now"] > sub["ma60_now"]).mean() * 100.0)
            amt20_sum = float(sub["amt20_yi"].sum())
            amt60_sum = float(sub["amt60_yi"].sum())
            amt20_share = (amt20_sum / total_mkt_amt20_yi * 100.0) if total_mkt_amt20_yi > 0 else 0.0
            vol_ratio_20v60 = (amt20_sum / amt60_sum) if amt60_sum > 0 else np.nan

            # Wave 8 fundamentals
            has_stmt = sub["rev_q_yoy"].notna()
            neg_inv_sc = (sub["inv_scissors"] > 0) & (sub["rev_q_yoy"] > 0)
            strong_neg_inv = (sub["inv_scissors"] >= 0.10) & (sub["rev_q_yoy"] > 0)
            gm_inf = (sub["gm_q_chg_yoy"] > 0) & (sub["gm_q_chg_qoq"] > 0)
            w8_combo = strong_neg_inv & (sub["gm_q_chg_qoq"] >= 0.01)

            pct_neg_inv = float(neg_inv_sc[has_stmt].mean() * 100.0) if has_stmt.sum() > 0 else 0.0
            pct_strong_neg_inv = float(strong_neg_inv[has_stmt].mean() * 100.0) if has_stmt.sum() > 0 else 0.0
            has_gm = sub["gm_q_chg_qoq"].notna() & sub["gm_q_chg_yoy"].notna()
            pct_gm_inf = float(gm_inf[has_gm].mean() * 100.0) if has_gm.sum() > 0 else 0.0
            pct_w8_combo = float(w8_combo[has_stmt & has_gm].mean() * 100.0) if (has_stmt & has_gm).sum() > 0 else 0.0

            med_rev_yoy = float(sub["rev_q_yoy"].median() * 100.0) if sub["rev_q_yoy"].notna().sum() > 0 else np.nan
            med_dnp_yoy = float(sub["deduct_np_q_yoy"].median() * 100.0) if sub["deduct_np_q_yoy"].notna().sum() > 0 else np.nan
            med_gm_q = float(sub["gm_q"].median() * 100.0) if sub["gm_q"].notna().sum() > 0 else np.nan
            if s1_parent in {"银行", "非银金融"}:
                med_fcf_ev = None
            else:
                fcf_ev_vals = sub["fcf_ttm_to_ev"].dropna()
                med_fcf_ev = float(fcf_ev_vals.median() * 100.0) if len(fcf_ev_vals) > 0 else np.nan

            # Sector CapEx / FIXED_ASSET YoY contraction
            cap_sub = sub[sub["capex_ttm"].notna() & sub["capex_ttm_prev4"].notna() & (sub["FIXED_ASSET"] > 0) & (sub["fa_prev4"] > 0)]
            if len(cap_sub) >= 3 and s1_parent not in {"银行", "非银金融"}:
                cap_now_s = float(cap_sub["capex_ttm"].sum())
                cap_p4_s = float(cap_sub["capex_ttm_prev4"].sum())
                fa_now_s = float(cap_sub["FIXED_ASSET"].sum())
                fa_p4_s = float(cap_sub["fa_prev4"].sum())
                cap_fa_now = cap_now_s / fa_now_s
                cap_fa_p4 = cap_p4_s / fa_p4_s
                cap_fa_chg_pp = (cap_fa_now - cap_fa_p4) * 100.0
                cap_yoy_pct = (cap_now_s / cap_p4_s - 1.0) * 100.0 if cap_p4_s > 0 else np.nan
                capex_contraction = bool(cap_fa_chg_pp < -0.5 or (np.isfinite(cap_yoy_pct) and cap_yoy_pct < -3.0))
            else:
                cap_fa_now = np.nan
                cap_fa_chg_pp = np.nan
                cap_yoy_pct = np.nan
                capex_contraction = False

            # Top50 PM positioning (2026-Q3 vs Q2)
            pm_q3_wt = float(sub["sum_wt_q3"].sum())
            pm_q3_mv = float(sub["pm_mv_yi_q3"].sum())
            pm_q3_chg = float(sub["sum_wt_chg_pp"].sum())
            pm_stealth_cnt = int(((sub["n_hold_q3"] >= 1) & (sub["n_hold_q3"] <= 5)).sum())
            pm_crowded_cnt = int((sub["n_hold_q3"] >= 6).sum())
            pm_extreme_cnt = int((sub["n_hold_q3"] >= 11).sum())
            pm_retreat_stocks = sub[(sub["n_hold_q3"] >= 6) & (sub["sum_wt_chg_pp"] < -1.0)]
            pm_crowded_retreat = bool(len(pm_retreat_stocks) >= 1 or (pm_q3_wt >= 40.0 and pm_q3_chg <= -10.0))

            # Industry report percentile & heat
            rep_dict = rep_heat["sw2_rep"] if is_sw2 else rep_heat["sw1_rep"]
            rep_s = rep_dict.get(gname, {"cnt_20d": 0, "cnt_60d": 0, "pct_20d": 0.0, "pct_60d": 0.0, "alarm_95": False})
            heat_s = rep_heat["heat_sw2"].get(gname, {}) if is_sw2 else {}

            # Community euphoria (astock_community live <= 11-27 15:00)
            c5 = int(sub["comm_5d"].sum())
            c20 = int(sub["comm_20d"].sum())
            e5 = int(sub["euph_5d"].sum())
            e20 = int(sub["euph_20d"].sum())
            euph_5v20 = (e5 / (e20 / 4.0)) if e20 >= 8 else (1.0 if e5 == 0 else float(e5))
            euph_rate_5d = (e5 / c5 * 100.0) if c5 > 0 else 0.0

            # Global coupling
            corr60 = corr_dict.get(gname)
            g_r20 = b_info.get("ret_20d_pct")
            s_r20 = rs.get("ret_20d_pct")
            ex_scissors = round(float(g_r20 - s_r20), 2) if (g_r20 is not None and s_r20 is not None) else None
            g_death_cross = bool(b_info.get("global_ma20_lt_ma60", False))
            cmd_r20 = b_info.get("cmd_ret_20d_pct")
            cmd_death_cross = bool(b_info.get("has_dedicated_commodities", False) and b_info.get("commodity_ma20_lt_ma60", False))
            is_cmd_sector = s1_parent in {"有色金属", "石油石化", "基础化工", "煤炭", "钢铁", "农林牧渔"}
            decoupled = bool(corr60 is not None and corr60 <= 0.05)

            # Kill-Switch rate in liquid pool
            ks_hard_cnt = int((sub_liq["ks_hard_cnt"] > 0).sum()) if n_liq_s > 0 else 0
            ks_any_cnt = int((sub_liq["ks_all_cnt"] > 0).sum()) if n_liq_s > 0 else 0
            ks_hard_rate = (ks_hard_cnt / n_liq_s * 100.0) if n_liq_s > 0 else 0.0
            ks_any_rate = (ks_any_cnt / n_liq_s * 100.0) if n_liq_s > 0 else 0.0

            # Trigger counts for top KS rules in this sector
            ks_tots = {}
            for lst in sub_liq["ks_all"]:
                for rid in lst:
                    ks_tots[rid] = ks_tots.get(rid, 0) + 1
            ks_top = sorted(ks_tots.items(), key=lambda x: -x[1])[:3]

            # Deterministic Regime Tagging: GOLDEN / NEUTRAL / DANGER
            danger_reasons = []
            headwind_notes = []
            if pm_crowded_retreat:
                danger_reasons.append("机构拥挤撤退")
            if rep_s["alarm_95"]:
                danger_reasons.append(f"研报20/60d达{max(rep_s['pct_20d'], rep_s['pct_60d']):.0f}%分位拥挤")
            if is_cmd_sector and cmd_death_cross and (cmd_r20 is not None and cmd_r20 <= -5.0):
                if pct_gm_inf < 40.0 or pct_neg_inv < 40.0:
                    danger_reasons.append(f"直接锚定大宗商品MA20<MA60死叉(20d {cmd_r20:+.1f}%)")
                else:
                    headwind_notes.append(f"锚定商品MA20<MA60死叉(20d {cmd_r20:+.1f}%)")
            elif cmd_death_cross:
                headwind_notes.append("关联大宗商品MA20<MA60")
            if g_death_cross:
                headwind_notes.append(f"海外ETF桶({bi_code})MA20<MA60(20d {g_r20:+.1f}%)")
            if decoupled and ((ex_scissors is not None and ex_scissors < -12.0) or pct_gm_inf < 35.0):
                danger_reasons.append(f"中外脱钩(corr60={corr60:+.2f})且剪刀差{ex_scissors:+.1f}pp")
            elif decoupled:
                headwind_notes.append(f"低相关性(corr60={corr60:+.2f})")
            if n_liq_s >= 3 and ks_hard_rate >= 30.0:
                danger_reasons.append(f"硬否决排雷率高达{ks_hard_rate:.1f}%")
            if np.isfinite(med_rev_yoy) and med_rev_yoy < 0 and pct_gm_inf < 28.0 and pct_neg_inv < 30.0:
                danger_reasons.append("营收负增且毛利库存双弱")
            if g_death_cross and (g_r20 is not None and g_r20 <= -10.0) and pct_gm_inf < 30.0 and pct_neg_inv < 32.0:
                danger_reasons.append("海外桶大跌叠加本土基本面缺拐点")

            # Golden Score (pure fundamentals + stealth + supply + global tailwind)
            g_score = 0.0
            g_score += min(pct_neg_inv, 60.0) * 0.40
            g_score += min(pct_gm_inf, 60.0) * 0.40
            g_score += min(pct_w8_combo, 35.0) * 0.45
            if np.isfinite(med_rev_yoy):
                g_score += np.clip(med_rev_yoy, -15.0, 30.0) * 0.4
            if capex_contraction:
                g_score += 8.0
            if pm_stealth_cnt >= 1:
                g_score += min(pm_stealth_cnt, 5) * 2.5
            if pm_q3_chg > 0:
                g_score += min(pm_q3_chg, 20.0) * 0.4
            if ex_scissors is not None and ex_scissors > 0 and not decoupled:
                g_score += min(ex_scissors, 15.0) * 0.5
            if corr60 is not None and corr60 >= 0.15:
                g_score += 5.0
            if med_fcf_ev is not None and np.isfinite(med_fcf_ev) and med_fcf_ev > 1.0:
                g_score += min(med_fcf_ev, 5.0) * 1.2
            g_score -= ks_hard_rate * 0.35
            if len(danger_reasons) > 0:
                g_score -= 18.0 * len(danger_reasons)

            # Classify regime
            if len(danger_reasons) >= 1:
                regime = "DANGER"
            elif (
                pct_neg_inv >= 34.0
                and pct_gm_inf >= 34.0
                and (pm_stealth_cnt >= 1 or pm_q3_chg > 0 or capex_contraction)
                and (n_liq_s == 0 or ks_hard_rate < 29.0)
                and g_score >= 30.0
            ):
                regime = "GOLDEN"
            else:
                regime = "NEUTRAL"

            rows_out.append({
                "industry": gname,
                "sw1_parent": s1_parent,
                "global_bucket": bi_code,
                "regime": regime,
                "golden_score": round(float(g_score), 2),
                "danger_reasons": danger_reasons,
                "headwind_notes": headwind_notes,
                "n_valid_stocks": int(n_tot),
                "n_liquid_2yi": int(n_liq_s),
                "price_structure": {
                    "ew_ret_1d_pct": rs.get("ret_1d_pct"),
                    "ew_ret_5d_pct": rs.get("ret_5d_pct"),
                    "ew_ret_20d_pct": rs.get("ret_20d_pct"),
                    "ew_ret_60d_pct": rs.get("ret_60d_pct"),
                    "ew_above_ma20": rs.get("ew_above_ma20"),
                    "ew_above_ma60": rs.get("ew_above_ma60"),
                    "median_pos_120d": clean_num(med_pos120, 3),
                    "pct_above_ma20": round(pct_ab_ma20, 1),
                    "pct_above_ma60": round(pct_ab_ma60, 1),
                    "amt20_sum_yi": round(amt20_sum, 1),
                    "amt20_share_pct": round(amt20_share, 2),
                    "vol_ratio_20v60": clean_num(vol_ratio_20v60, 3),
                },
                "wave8_fundamentals": {
                    "pct_neg_inv_scissors": round(pct_neg_inv, 1),
                    "pct_strong_neg_inv_10pp": round(pct_strong_neg_inv, 1),
                    "pct_gm_inflection": round(pct_gm_inf, 1),
                    "pct_wave8_combo_winner_dna": round(pct_w8_combo, 1),
                    "median_rev_q_yoy_pct": clean_num(med_rev_yoy, 2),
                    "median_deduct_np_q_yoy_pct": clean_num(med_dnp_yoy, 2),
                    "median_gm_q_pct": clean_num(med_gm_q, 2),
                    "median_fcf_ttm_to_ev_pct": clean_num(med_fcf_ev, 2),
                    "capex_to_fa_ttm_pct": clean_num(cap_fa_now * 100, 2) if np.isfinite(cap_fa_now) else None,
                    "capex_to_fa_yoy_chg_pp": clean_num(cap_fa_chg_pp, 2),
                    "capex_ttm_yoy_pct": clean_num(cap_yoy_pct, 2),
                    "capex_contraction_flag": capex_contraction,
                },
                "pm_2026q3_positioning": {
                    "total_nav_wt_pct": round(pm_q3_wt, 2),
                    "total_mv_yi": round(pm_q3_mv, 2),
                    "qoq_wt_chg_pp": round(pm_q3_chg, 2),
                    "stealth_1_5_cnt": pm_stealth_cnt,
                    "crowded_ge6_cnt": pm_crowded_cnt,
                    "extreme_ge11_cnt": pm_extreme_cnt,
                    "crowded_retreat_alarm": pm_crowded_retreat,
                },
                "crowding_and_euphoria": {
                    "ind_rep_20d_cnt": rep_s["cnt_20d"],
                    "ind_rep_60d_cnt": rep_s["cnt_60d"],
                    "ind_rep_20d_pct": rep_s["pct_20d"],
                    "ind_rep_60d_pct": rep_s["pct_60d"],
                    "ind_rep_95_alarm": rep_s["alarm_95"],
                    "comm_5d_posts": c5,
                    "comm_20d_posts": c20,
                    "euph_5d_posts": e5,
                    "euph_20d_posts": e20,
                    "euph_5v20_ratio": round(float(euph_5v20), 2),
                    "euph_rate_5d_pct": round(euph_rate_5d, 1),
                    "heat_snapshot_1127": heat_s,
                },
                "wave12b_global_coupling": {
                    "corr60": corr60,
                    "bucket_ret_20d_pct": g_r20,
                    "bucket_ret_60d_pct": b_info.get("ret_60d_pct"),
                    "ex_scissors_20d_pp": ex_scissors,
                    "global_ma20_lt_ma60": g_death_cross,
                    "commodity_ma20_lt_ma60": cmd_death_cross,
                    "decoupled_flag": decoupled,
                },
                "wave9_kill_switch": {
                    "liquid_2yi_cnt": n_liq_s,
                    "hard_veto_cnt": ks_hard_cnt,
                    "hard_veto_rate_pct": round(ks_hard_rate, 1),
                    "any_ks_cnt": ks_any_cnt,
                    "any_ks_rate_pct": round(ks_any_rate, 1),
                    "top_triggers": [{"rule": k, "cnt": v} for k, v in ks_top],
                },
            })

        rows_out.sort(key=lambda x: (-x["golden_score"], x["industry"]))
        return rows_out

    sw1_exam = build_sector_exam("sw1", sw1_vocab, sw1_ret_stats, glob["sw1_corr60"], is_sw2=False)
    sw2_exam = build_sector_exam("sw2", sw2_vocab, sw2_ret_stats, glob["sw2_corr60"], is_sw2=True)
    log(f"Sector exam complete: sw1={len(sw1_exam)} (expect 31), sw2={len(sw2_exam)} (>=5 stocks)")

    sw2_regime_map = {r["industry"]: r["regime"] for r in sw2_exam}
    sw2_exam_map = {r["industry"]: r for r in sw2_exam}

    # Load Wave 3 & Wave 7 overlap maps
    w3_raw = json.loads(WAVE3_JSON.read_text(encoding="utf-8"))
    w3_tags = {}
    for c_item in w3_raw.get("candidates", []):
        w3_tags[str(c_item["code"]).zfill(6)] = f"Wave3_{c_item['vetting_tier']}(Rank{c_item.get('rank', '?')})"
    w7_raw = json.loads(WAVE7_JSON.read_text(encoding="utf-8"))
    w7_tags = {}
    for c_item in w7_raw.get("candidates", []):
        w7_tags[str(c_item["code"]).zfill(6)] = f"Wave7_{c_item['verdict_tier']}(S1_Rank{c_item.get('battle_card_rank', '?')})"

    # Select Top 20 Buy-Side Watchlist from CLEAN 0/15 survivors in amt20 >= 2 亿
    clean_pool = liq_df[liq_df["ks_all_cnt"] == 0].copy()

    # Additional live diligence filter for Top 20 quality: must have Q3/latest statement, positive rev_q_yoy,
    # non-negative gm_q_chg_qoq, no hidden Friday post-close resignation/reduction/warning, no open reduction plan
    clean_pool["has_open_red"] = [notices_audit_90d[c]["open_red_active"] for c in clean_pool["code"]]
    clean_pool["has_fri_bomb"] = [len(notices_audit_90d[c]["fri_postclose"]) > 0 for c in clean_pool["code"]]
    clean_pool["sw2_regime"] = clean_pool["sw2"].map(sw2_regime_map).fillna("NEUTRAL")

    # Compute 100% sector-agnostic Buy-Side Conviction Score
    scores = []
    archetypes = []
    for r in clean_pool.itertuples(index=False):
        sc = 0.0
        # 1. Wave 8 inflection (max ~45)
        inv_sc = r.inv_scissors if np.isfinite(r.inv_scissors) else -0.5
        gm_qoq = r.gm_q_chg_qoq if np.isfinite(r.gm_q_chg_qoq) else -0.05
        gm_yoy = r.gm_q_chg_yoy if np.isfinite(r.gm_q_chg_yoy) else -0.05
        ry = r.rev_q_yoy if np.isfinite(r.rev_q_yoy) else -0.10
        dny = r.deduct_np_q_yoy if np.isfinite(r.deduct_np_q_yoy) else -0.20
        ocf_ni = r.ocf_to_ni_ttm if np.isfinite(r.ocf_to_ni_ttm) else 0.0
        fcf_ev = r.fcf_ttm_to_ev if np.isfinite(r.fcf_ttm_to_ev) else -0.05

        if inv_sc >= 0.10 and ry > 0:
            sc += 14.0
        elif inv_sc > 0 and ry > 0:
            sc += 8.0
        if gm_qoq >= 0.015:
            sc += 11.0
        elif gm_qoq >= 0.0:
            sc += 5.0
        if gm_yoy >= 0.02:
            sc += 6.0
        if 0.15 <= ry <= 1.00:
            sc += 8.0
        elif ry > 1.00:
            sc += 5.0
        if 0.30 <= dny <= 3.00:
            sc += 8.0
        elif dny > 0.10:
            sc += 4.0
        if ocf_ni >= 0.80:
            sc += 6.0
        if fcf_ev >= 0.02:
            sc += 6.0
        elif fcf_ev > 0.0:
            sc += 3.0

        # 2. Wave 12A Archetype & PM stealth (max ~20)
        p120 = r.pos_120d if np.isfinite(r.pos_120d) else 0.5
        r60 = r.ret_60d if np.isfinite(r.ret_60d) else 0.0
        ab_ma20 = bool(np.isfinite(r.adj_c_now) and np.isfinite(r.ma20_now) and r.adj_c_now > r.ma20_now)
        pm_h = r.n_hold_q3
        pm_h2 = r.n_hold_q2
        pm_wc = r.sum_wt_chg_pp

        if 1 <= pm_h <= 5 and pm_h2 <= 5:
            sc += 13.0 + (3.0 if pm_wc > 0 else 0.0)
            arch = f"True New Face (1-5 PM: {pm_h}家, Q2:{pm_h2}家)"
        elif 1 <= pm_h <= 5 and pm_h2 >= 6:
            sc += 5.0
            arch = f"De-crowding Ex-Consensus (Q2:{pm_h2}->Q3:{pm_h}家)"
        elif 0.15 <= p120 <= 0.45 and ab_ma20:
            sc += 11.0
            arch = "True Wave-2 (15-45% 低位重燃)"
        elif pm_h == 0 and p120 <= 0.65 and ab_ma20:
            sc += 7.0
            arch = "Zero-Top50 Inflection (机构未拥挤)"
        elif 6 <= pm_h <= 11:
            sc += 5.0 if pm_wc > 0 else -4.0
            arch = f"Mid-Ownership Trend ({pm_h}家)"
        elif pm_h == 0 and p120 > 0.65 and ab_ma20:
            sc += 4.0
            arch = f"Zero-Top50 High-Momentum (pos120={p120:.2f})"
        elif pm_h == 0 and not ab_ma20:
            sc += 2.0
            arch = f"Zero-Top50 Defensive/Value (pos120={p120:.2f})"
        else:
            sc -= 8.0
            arch = f"Crowded ({pm_h}家)" if pm_h >= 12 else f"Zero-Top50 Reversal (pos120={p120:.2f})"

        # 3. Sweet-spot liquidity, float_mv, valuation & non-chasing price position
        fmv = r.float_mv_yi if np.isfinite(r.float_mv_yi) else 0.0
        if 80.0 <= fmv <= 500.0:
            sc += 6.0
        elif fmv > 500.0:
            sc += 3.0
        if np.isfinite(r.amt20_yi) and r.amt20_yi >= 5.0:
            sc += 3.0
        pe = r.pe_pit
        if np.isfinite(pe) and 10.0 <= pe <= 45.0:
            sc += 4.0

        # 4. Sector regime & Global Wave 12B alignment
        s_reg = r.sw2_regime
        if s_reg == "GOLDEN":
            sc += 12.0
        elif s_reg == "DANGER":
            sc -= 40.0
        se = sw2_exam_map.get(r.sw2, {})
        c60 = se.get("wave12b_global_coupling", {}).get("corr60")
        ex_sc = se.get("wave12b_global_coupling", {}).get("ex_scissors_20d_pp")
        if c60 is not None and c60 >= 0.15 and ex_sc is not None and ex_sc > 0:
            sc += 5.0

        # Penalties: open reduction plan, extreme 1d surge >12% (chase risk), report crowding >=5, missing Q3
        if r.has_open_red:
            sc -= 20.0
        if r.ind_rep_30d >= 6:
            sc -= 6.0
        if r.report_date != "2026-09-30":
            sc -= 30.0
        if not np.isfinite(ry) or ry <= 0 or not np.isfinite(gm_qoq) or gm_qoq < 0:
            sc -= 20.0
        if not np.isfinite(dny) or dny <= 0:
            sc -= 15.0
        if not np.isfinite(r.deduct_np_q) or r.deduct_np_q <= 0:
            sc -= 15.0
        if r.sw1 in {"银行", "非银金融"} and (not np.isfinite(ry) or ry < 0.05):
            sc -= 15.0
        # Friday bomb title check
        if r.has_fri_bomb:
            fb_txt = " ".join(notices_audit_90d[r.code]["fri_postclose"])
            if re.search(r"辞职|减持|问询|警示|立案|事故|终止|违规", fb_txt):
                sc -= 100.0

        scores.append(round(sc, 2))
        archetypes.append(arch)

    clean_pool["conv_score"] = scores
    clean_pool["archetype"] = archetypes

    # Sort descending and enforce diversification: max 2 per SW2, ZERO sector bias, exact 20 stocks
    clean_sorted = clean_pool.sort_values(["conv_score", "amt20_yi"], ascending=[False, False])
    top20_rows = []
    sw2_counts = {}
    for r in clean_sorted.itertuples(index=False):
        if len(top20_rows) >= 20:
            break
        if sw2_counts.get(r.sw2, 0) >= 2:
            continue
        # Ensure clean fundamentals
        if r.report_date != "2026-09-30":
            continue
        sw2_counts[r.sw2] = sw2_counts.get(r.sw2, 0) + 1
        se = sw2_exam_map.get(r.sw2, {})
        w12b = se.get("wave12b_global_coupling", {})
        naud = notices_audit_90d[r.code]
        ov_tags = [t for t in (w3_tags.get(r.code), w7_tags.get(r.code)) if t]

        # Watch-out risks
        watch_outs = []
        if np.isfinite(r.ret_1d) and r.ret_1d >= 0.08:
            watch_outs.append(f"周五已大涨{r.ret_1d*100:+.1f}%，周一严禁追>=+3%高开缺口")
        else:
            watch_outs.append("严守周一09:25竞价规则，防open_gap>=+3%脉冲透支")
        if np.isfinite(r.ocf_to_ni_ttm) and r.ocf_to_ni_ttm < 0.60:
            watch_outs.append(f"TTM现金净利比仅{r.ocf_to_ni_ttm:.2f}x(<0.60)，需盯回款与垫资")
        if np.isfinite(r.fcf_ttm_to_ev) and r.fcf_ttm_to_ev < 0:
            watch_outs.append(f"CapEx扩产期致FCF/EV暂负({r.fcf_ttm_to_ev*100:.1f}%)")
        if naud["open_red_active"]:
            watch_outs.append("存在180日内未完结减持计划窗口，虽毛利加速豁免KS_10仍需防大宗减持")
        if naud["alerts_90d"]:
            watch_outs.append(f"近90日公告提示: {naud['alerts_90d'][0]}")
        if r.n_hold_q3 == 0:
            watch_outs.append("前50公募Q3零重仓，属机构尚未覆盖的左侧拐点")
        if r.sw2_regime == "DANGER":
            watch_outs.append(f"所属二级行业({r.sw2})处DANGER区({','.join(se.get('danger_reasons', []))})，仅作个股阿尔法参考并降仓")

        if naud["fri_postclose"]:
            notice_status = f"周五盘后({naud['fri_postclose'][0][:5]})有常规公告，90日内共{naud['total_90d']}条无毒药"
        elif naud["alerts_90d"]:
            notice_status = f"90日{naud['total_90d']}条含提示({len(naud['alerts_90d'])}条)，零硬毒药"
        else:
            notice_status = f"CLEAN (90日{naud['total_90d']}条零风险预警)"

        top20_rows.append({
            "rank": len(top20_rows) + 1,
            "code": r.code,
            "name": r.name,
            "sw1": r.sw1,
            "sw2": r.sw2,
            "sw2_regime": r.sw2_regime,
            "close_20261127": clean_num(r.close_now, 2),
            "ret_1d_pct": clean_num(r.ret_1d * 100, 2),
            "ret_5d_pct": clean_num(r.ret_5d * 100, 2),
            "ret_20d_pct": clean_num(r.ret_20d * 100, 2),
            "ret_60d_pct": clean_num(r.ret_60d * 100, 2),
            "pos_120d": clean_num(r.pos_120d, 3),
            "above_ma20": bool(r.adj_c_now > r.ma20_now),
            "above_ma60": bool(r.adj_c_now > r.ma60_now),
            "float_mv_yi": clean_num(r.float_mv_yi, 1),
            "amt20_yi": clean_num(r.amt20_yi, 2),
            "pe_ttm_pit_1127": clean_num(r.pe_pit, 2),
            "pb_mrq_pit_1127": clean_num(r.pb_pit, 2),
            "q3_2026_fundamentals": {
                "notice_date": r.NOTICE_DATE,
                "rev_q_yoy_pct": clean_num(r.rev_q_yoy * 100, 2),
                "deduct_np_q_yoy_pct": clean_num(r.deduct_np_q_yoy * 100, 2),
                "gm_q_pct": clean_num(r.gm_q * 100, 2),
                "gm_q_chg_qoq_pp": clean_num(r.gm_q_chg_qoq * 100, 2),
                "gm_q_chg_yoy_pp": clean_num(r.gm_q_chg_yoy * 100, 2),
                "inv_scissors_rev_minus_inv_pp": clean_num(r.inv_scissors * 100, 2),
                "ocf_to_ni_ttm": clean_num(r.ocf_to_ni_ttm, 2),
                "fcf_ttm_to_ev_pct": clean_num(r.fcf_ttm_to_ev * 100, 2),
            },
            "top50_pm_26q3": {
                "n_hold_q3": int(r.n_hold_q3),
                "n_hold_q2": int(r.n_hold_q2),
                "sum_wt_pct": float(r.sum_wt_q3),
                "sum_wt_chg_pp": float(r.sum_wt_chg_pp),
            },
            "wave12a_archetype": r.archetype,
            "wave12b_global": {
                "bucket": r.global_bucket,
                "sw2_corr60": w12b.get("corr60"),
                "ex_scissors_20d_pp": w12b.get("ex_scissors_20d_pp"),
            },
            "ks_status": "0/15 PASS",
            "cninfo_90d_audit": {
                "status": notice_status,
                "fri_postclose_notices": naud["fri_postclose"],
                "alerts_90d": naud["alerts_90d"],
            },
            "wave3_7_overlap": ov_tags if ov_tags else ["New_Live_Discovery"],
            "conviction_score": float(r.conv_score),
            "monday_watch_outs": watch_outs,
        })

    assert len(top20_rows) == 20, f"Expected 20 Top20 rows, got {len(top20_rows)}"
    log(f"Top 20 Watchlist locked: {len(top20_rows)} stocks across {len(sw2_counts)} SW2s")

    # Build 15 High-Turnover Minefield / Veto Alerts (KS failed or Friday evening bomb or DANGER trap)
    # Prioritize: (a) Wave 3/7 known VETO names if in liquid pool, (b) Friday evening bomb stocks, (c) highest amt20 failing hard KS
    mine_candidates = liq_df[(liq_df["ks_hard_cnt"] > 0) | (liq_df["ks_all_cnt"] >= 2)].copy()
    mine_candidates["fri_bomb"] = [len(notices_audit_90d[c]["fri_postclose"]) > 0 for c in mine_candidates["code"]]
    mine_candidates["is_w37_veto"] = mine_candidates["code"].isin({"688146", "301308", "688328", "300821", "300042", "688825"})
    mine_candidates = mine_candidates.sort_values(["is_w37_veto", "fri_bomb", "amt20_yi"], ascending=[False, False, False])

    mine_examples = []
    seen_mine_sw2 = {}
    for r in mine_candidates.itertuples(index=False):
        if len(mine_examples) >= 15:
            break
        # Keep diversity unless Wave 3/7 veto
        if not r.is_w37_veto and seen_mine_sw2.get(r.sw2, 0) >= 2:
            continue
        seen_mine_sw2[r.sw2] = seen_mine_sw2.get(r.sw2, 0) + 1
        naud = notices_audit_90d[r.code]
        se = sw2_exam_map.get(r.sw2, {})
        reason_bits = []
        if "KS_01" in r.ks_all:
            reason_bits.append(f"KS_01毛利悬崖(环比{r.gm_q_chg_qoq*100:+.2f}pp)")
        if "KS_02" in r.ks_all:
            reason_bits.append(f"KS_02低基数假暴增(同比{r.np_q_yoy*100:+.0f}%但扣非环比{r.deduct_np_q_qoq*100:+.1f}%)")
        if "KS_03" in r.ks_all:
            reason_bits.append(f"KS_03死库存+失血(库存同比{r.inv_yoy*100:+.1f}%, OCF/NI={r.ocf_to_ni_ttm:.2f})")
        if "KS_04" in r.ks_all:
            reason_bits.append(f"KS_04连续两季经营现金流净流出(OCF_TTM={r.ocf_ttm/1e8:.2f}亿)")
        if "KS_05" in r.ks_all:
            reason_bits.append(f"KS_05合同负债环比腰斩({r.cl_qoq*100:+.1f}%)")
        if "KS_06" in r.ks_all:
            reason_bits.append("KS_06非经常性损益补贴虚胖")
        if "KS_07" in r.ks_all:
            reason_bits.append("KS_07商誉/资产减值压顶")
        if "KS_08" in r.ks_all:
            reason_bits.append(f"KS_08高负债现金短缺(负债率{r.debt_to_assets*100:.1f}%)")
        if "KS_09" in r.ks_all:
            res_str = naud["ks09_titles"][-1] if naud["ks09_titles"] else "核心高管辞职"
            reason_bits.append(f"KS_09高管/核心技术离任({res_str})")
        if "KS_10" in r.ks_all:
            reason_bits.append("KS_10实控人/大股东在途减持+毛利走弱")
        if "KS_11" in r.ks_all:
            reg_str = naud["ks11_titles"][-1] if naud["ks11_titles"] else "监管立案/警示/问询"
            reason_bits.append(f"KS_11监管问询/警示毒药({reg_str})")
        if "KS_12" in r.ks_all:
            reason_bits.append(f"KS_12低流通盘解禁压顶(流通比{r.float_ratio*100:.1f}%)")
        if "KS_13" in r.ks_all:
            k13_str = naud["ks13_titles"][-1] if naud["ks13_titles"] else "终止重组或高质押危机"
            reason_bits.append(f"KS_13终止重组/高质押危机({k13_str})")
        if "KS_14" in r.ks_all:
            reason_bits.append("KS_14周期低PE高YoY价值陷阱")
        if "KS_15" in r.ks_all:
            reason_bits.append(f"KS_15机构拥挤撤退/涨停散户爆量(Q3持仓{r.n_hold_q3}家, 权重变动{r.sum_wt_chg_pp:+.2f}pp)")

        mine_examples.append({
            "code": r.code,
            "name": r.name,
            "sw1": r.sw1,
            "sw2": r.sw2,
            "sw2_regime": se.get("regime", "NEUTRAL"),
            "close_20261127": clean_num(r.close_now, 2),
            "ret_1d_pct": clean_num(r.ret_1d * 100, 2),
            "amt20_yi": clean_num(r.amt20_yi, 2),
            "failed_rules": r.ks_all,
            "hard_veto_rules": r.ks_hard,
            "fri_postclose_notices": naud["fri_postclose"],
            "wave3_7_overlap": [t for t in (w3_tags.get(r.code), w7_tags.get(r.code)) if t],
            "veto_diagnosis": "；".join(reason_bits),
        })

    # Also add notable DANGER-sector extreme crowded/decoupled leaders if space, or keep top 15 clean KS failures
    log(f"Danger minefield examples built: {len(mine_examples)}")

    golden_sw2s = [r for r in sw2_exam if r["regime"] == "GOLDEN"]
    danger_sw2s = [r for r in sw2_exam if r["regime"] == "DANGER"]

    out_payload = {
        "schema_version": "inst_beta_v4_task13b_live_20261127_map",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of_date": AS_OF_DATE,
        "verified_table_max_dates": {
            "a_daily.parquet": px["max_ad_date"],
            "a_valuation_isst_pit_2015_2026.parquet": max_val_date,
            "st_universe.json": st_asof,
            "a_three_statements_pit_2015_2026.parquet": stmt_meta,
            "a_earnings_preannounce_pit_2015_2026.parquet": pre_max_nd,
            "a_industry_reports_5y_pit.parquet": rep_heat["max_rep_date"],
            "pit_flash_ir_industry_heat_2021_2026.parquet": rep_heat["max_heat_date"],
            "top50_pm_quarterly_consensus_2016_2026.parquet": pm_data["pm_cons_max_avail"],
            "top50_pm_holdings_2016_2026_pit.parquet": pm_data["pm_hold_max_avail"],
            "cninfo_notices_5y_pit.db": not_meta["cninfo_max_pub_cst"],
            "pit_reg_tox_notices_5y_complete.parquet": not_meta["reg_tox_max_pub_cst"],
            "xueqiu_guba_5y_pit.db_xueqiu_max": comm["xq_db_max"],
            "xueqiu_guba_5y_pit.db_guba_max": comm["guba_db_max"],
            "astock_community_5y_pit.db": comm["astock_comm_max"],
            "policy_bottom_daily_pit_2016_2026.parquet": str(pb_last["d"]),
            "us_price_db_benchmarks_max_lt_1127": glob["macro_global"]["SPY"]["last_date"],
            "us_price_db_dxy_vix_max_lt_1127": glob["macro_global"]["VIX"]["last_date"],
            "us_price_db_fred_dfii10_max_lt_1127": glob["macro_global"]["DFII10"]["last_date"],
            "hk_daily.parquet": "EXCLUDED (stale 2026-09-08)",
        },
        "pit_cutoffs": {
            "cn_price_eod": "2026-11-27 close",
            "cninfo_notices": "pub_datetime_cst <= 2026-11-27 23:59:59 CST (captures Friday evening post-close announcements)",
            "community_posts": "created_time_str / pub_time / pub_datetime_cst <= 2026-11-27 15:00:00 CST",
            "us_global_series": "strictly date_us < 2026-11-27 (+2 biz-day lag on DEXCHUS/DTWEXBGS)",
            "statements_pit": "NOTICE_DATE <= 2026-11-27 (de-accumulated to single-quarter _q & rolling 4Q TTM)",
        },
        "market_macro_snapshot": market_macro_snapshot,
        "sw1_summary": {
            "total_sw1": len(sw1_exam),
            "golden_cnt": sum(1 for r in sw1_exam if r["regime"] == "GOLDEN"),
            "neutral_cnt": sum(1 for r in sw1_exam if r["regime"] == "NEUTRAL"),
            "danger_cnt": sum(1 for r in sw1_exam if r["regime"] == "DANGER"),
        },
        "sw1_full_31_exam": sw1_exam,
        "sw2_summary": {
            "total_sw2_ge5": len(sw2_exam),
            "golden_cnt": len(golden_sw2s),
            "neutral_cnt": sum(1 for r in sw2_exam if r["regime"] == "NEUTRAL"),
            "danger_cnt": len(danger_sw2s),
            "golden_sw2_names": [r["industry"] for r in golden_sw2s],
            "danger_sw2_names": [r["industry"] for r in danger_sw2s],
        },
        "sw2_key_exam": sw2_exam,
        "ks_audit_summary": ks_audit_summary,
        "top20_buyside_watchlist": top20_rows,
        "danger_minefield_examples": mine_examples,
        "engineering_telemetry": {
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
    }

    OUT_JSON.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB). Peak RSS={rss_mb():.1f} MB, Elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_all()
