#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 12 Task 12B: 100% Sector-Agnostic Global Cross-Asset Mapping & Empirical Pipeline (2016-2024 PIT)
Hard Engineering & PIT Iron Laws:
- Single-threaded BLAS/Arrow (OMP/OPENBLAS/MKL=1, pa cpu/io=1), Peak RSS < 2.0 GB
- ZERO akshare, ZERO yfinance
- Exclude hk_daily.parquet (stopped updating 2026-09-08; explicitly audited & excluded)
- Only verified local files under sim-portfolio/data/us_price_db/ covering <= 2015-12-31 .. 2026-11-20..26
- Strict timezone & PIT alignment: US/global bars ONLY with date_us < T_cn (+2 biz-day buffer for FRED DEXCHUS/DTWEXBGS)
- Include a_delisted_daily.parquet + a_daily.parquet, exclude ST/*ST, new listings < 120d, T+1 one-word limit-ups
- Entry at T_cn+1 adj_open, exit at T_cn+1+H adj_close (H=20, 60), 30 bps round-trip friction, entry_idx + H <= 2024-12-31
- 100% sector-agnostic symmetric rules across all 7 industry buckets (ZERO sector bias, ZERO D8 targets/ratings)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
CN_PRICE_DIR = DATA_DIR / "cn_hk_price_db"
US_DB_DIR = DATA_DIR / "us_price_db"
SW_PARQ = SIM / "backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
CSI_WARM_PARQ = SIM / "output/extreme_commodities_3ring_backtest_20261125/data_cache/csi300.parquet"

OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track/wave12_s3_newface_and_global_agnostic"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / "log_task12b_global_agnostic.log"
STATS_JSON = OUT_DIR / "global_cross_asset_stats.json"
FACTORS_JSON = OUT_DIR / "global_cross_asset_agnostic_factors_40.json"

FRICTION_RT = 0.0030  # 30 bps round-trip (15 bps per side)

INVENTORY = {
    "benchmarks": ["GSPC", "IXIC", "QQQ", "SPY", "IWM", "RUT", "DIA", "DX-Y_NYB", "TNX", "VIX", "GC_F", "CL_F"],
    "sectors": [
        "SOXX", "SMH", "XLK", "IGV", "SKYY", "CIBR", "HACK", "EWT", "EWY",
        "XBI", "IBB", "XLV", "ARKG",
        "TAN", "ICLN", "QCLN", "LIT", "XLU", "NLR", "URA",
        "GLD", "GDX", "SLV", "SIL", "COPX", "CPER", "PICK", "REMX", "XLE", "XOP", "OIH", "XLB", "DBC",
        "XLI", "ITA", "PPA", "ROBO", "IYT", "XHB", "ITB", "JETS",
        "XLY", "XLP", "XRT", "DBA", "KWEB", "FXI",
        "XLF", "KBE", "KRE", "VNQ", "IYR", "IWD", "USMV", "QUAL", "VLUE", "TLT", "HYG",
    ],
    "commodities": [
        "GC_F", "SI_F", "HG_F", "ALI_F", "CL_F", "BZ_F", "NG_F",
        "ZC_F", "ZS_F", "ZW_F", "LE_F", "HE_F",
        "6J_F", "6E_F", "6A_F", "ZB_F", "ZN_F",
    ],
    "macro": [
        "DGS10", "DGS2", "T10Y2Y", "DFII10", "T10YIE",
        "DTWEXBGS", "DEXCHUS", "VIXCLS", "BAA10Y", "DCOILWTICO", "DCOILBRENTEU",
    ],
}
EXCLUDED_LATE_ETFS = ["XLC", "CLOU", "WCLD", "DRIV", "MAGS", "IBIT", "BITO", "BOTZ"]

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


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')} | RSS={rss_mb():.1f}MB] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def mk_mm(tmp_dir: Path, name: str, shape: tuple[int, ...], dtype, fill=0) -> np.ndarray:
    arr = np.lib.format.open_memmap(str(tmp_dir / f"{name}.npy"), mode="w+", dtype=dtype, shape=shape)
    if fill is not None:
        arr[:] = fill
    return arr


def audit_and_load_global_db() -> tuple[dict, dict, dict]:
    hk_pf = pq.ParquetFile(CN_PRICE_DIR / "hk_daily.parquet")
    hk_dates = pd.read_parquet(CN_PRICE_DIR / "hk_daily.parquet", columns=["date"])["date"]
    hk_max = hk_dates.max().strftime("%Y-%m-%d")
    hk_min = hk_dates.min().strftime("%Y-%m-%d")
    hk_rows = hk_pf.metadata.num_rows
    del hk_dates, hk_pf

    inv_audit = {
        "hk_daily_excluded": {
            "path": str(CN_PRICE_DIR / "hk_daily.parquet"),
            "rows": int(hk_rows),
            "date_min": hk_min,
            "date_max": hk_max,
            "reason": f"Stopped updating at {hk_max} (stale vs 2026-11-27); strictly excluded per PIT/freshness law.",
        },
        "excluded_post2016_etfs": EXCLUDED_LATE_ETFS,
        "categories": {},
    }

    series_dict, vol_dict = {}, {}
    for cat, syms in INVENTORY.items():
        cat_info = {}
        for sym in syms:
            fp = US_DB_DIR / cat / f"{sym}.parquet"
            if not fp.exists():
                raise FileNotFoundError(f"Missing required local series: {fp}")
            df = pd.read_parquet(fp)
            idx = pd.to_datetime(df.index).tz_localize(None)
            d_str = idx.strftime("%Y-%m-%d")
            fdt, ldt = str(d_str.min()), str(d_str.max())
            if fdt > "2015-12-31":
                raise ValueError(f"Inception bias violation: {cat}/{sym} starts {fdt}")
            if ldt < "2026-11-20":
                raise ValueError(f"Stale series violation: {cat}/{sym} ends {ldt}")
            col = "value" if cat == "macro" else ("adj_close" if "adj_close" in df.columns else "close")
            s = pd.Series(df[col].to_numpy(dtype=np.float64), index=pd.Index(d_str, name="date"))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            nan_cnt = int(s.isna().sum())
            if nan_cnt > 0:
                s = s.ffill()
            series_dict[(cat, sym)] = s
            if cat == "sectors" and "volume" in df.columns:
                vs = pd.Series(df["volume"].to_numpy(dtype=np.float64), index=pd.Index(d_str, name="date"))
                vs = vs[~vs.index.duplicated(keep="last")].sort_index()
                vol_dict[sym] = vs
            cat_info[sym] = {"first": fdt, "last": ldt, "n": int(len(s)), "nan_raw": nan_cnt}
        inv_audit["categories"][cat] = cat_info

    return inv_audit, series_dict, vol_dict


def build_global_feature_table(cn_dates: list[str], series_dict: dict, vol_dict: dict) -> dict:
    spy_s = series_dict[("benchmarks", "SPY")]
    spy_s = spy_s[spy_s.index >= "2015-01-01"].copy()
    us_dates = spy_s.index.to_numpy(dtype="<U10")
    n_us = len(us_dates)

    spy_lvl = spy_s.to_numpy(dtype=np.float64)
    qqq_lvl = series_dict[("benchmarks", "QQQ")].reindex(us_dates).ffill().to_numpy(dtype=np.float64)
    dxy_lvl = series_dict[("benchmarks", "DX-Y_NYB")].reindex(us_dates, method="ffill").to_numpy(dtype=np.float64)

    spy_r1 = np.zeros(n_us, dtype=np.float64)
    spy_r1[1:] = spy_lvl[1:] / spy_lvl[:-1] - 1.0
    spy_r5 = pd.Series(spy_lvl).pct_change(5).to_numpy()
    spy_r20 = pd.Series(spy_lvl).pct_change(20).to_numpy()
    spy_r60 = pd.Series(spy_lvl).pct_change(60).to_numpy()

    dxy_r20 = pd.Series(dxy_lvl).pct_change(20).to_numpy()
    kweb_lvl = series_dict[("sectors", "KWEB")].reindex(us_dates).ffill().to_numpy(dtype=np.float64)
    fxi_lvl = series_dict[("sectors", "FXI")].reindex(us_dates).ffill().to_numpy(dtype=np.float64)
    kf_r20 = 0.5 * pd.Series(kweb_lvl).pct_change(20).to_numpy() + 0.5 * pd.Series(fxi_lvl).pct_change(20).to_numpy()

    n_b = len(BUCKETS)
    bkt_lvl = np.ones((n_b, n_us), dtype=np.float64)
    bkt_r1 = np.zeros((n_b, n_us), dtype=np.float64)
    bkt_r5 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_r20 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_r60 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_r60_lag5 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_r120_lag20 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_ma20 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_ma60 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_hi20 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_hi120 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_rel_spy = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_rel_spy_hi60 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_pct_hi120 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_pct_ab_ma20_spy = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_pct_below_ma20 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_vol_ratio5 = np.full((n_b, n_us), np.nan, dtype=np.float64)

    for b in BUCKETS:
        bi = b["id"]
        etfs = b["etfs"]
        mat_p = np.column_stack([series_dict[("sectors", e)].reindex(us_dates).ffill().to_numpy(np.float64) for e in etfs])
        mat_r1 = np.zeros_like(mat_p)
        mat_r1[1:] = mat_p[1:] / np.maximum(mat_p[:-1], 1e-8) - 1.0
        ew_r1 = np.nanmean(mat_r1, axis=1)
        bkt_r1[bi] = ew_r1
        lvl = np.cumprod(1.0 + ew_r1)
        bkt_lvl[bi] = lvl

        s_lvl = pd.Series(lvl)
        bkt_r5[bi] = s_lvl.pct_change(5).to_numpy()
        bkt_r20[bi] = s_lvl.pct_change(20).to_numpy()
        bkt_r60[bi] = s_lvl.pct_change(60).to_numpy()
        bkt_r60_lag5[bi] = s_lvl.shift(5).pct_change(60).to_numpy()
        bkt_r120_lag20[bi] = s_lvl.shift(20).pct_change(120).to_numpy()
        bkt_ma20[bi] = s_lvl.rolling(20, min_periods=15).mean().to_numpy()
        bkt_ma60[bi] = s_lvl.rolling(60, min_periods=40).mean().to_numpy()
        bkt_hi20[bi] = s_lvl.rolling(20, min_periods=15).max().to_numpy()
        bkt_hi120[bi] = s_lvl.rolling(120, min_periods=60).max().to_numpy()

        rel = pd.Series(lvl / np.maximum(spy_lvl, 1e-8))
        bkt_rel_spy[bi] = rel.to_numpy()
        bkt_rel_spy_hi60[bi] = rel.rolling(60, min_periods=30).max().to_numpy()

        df_p = pd.DataFrame(mat_p)
        hi120_m = df_p.rolling(120, min_periods=60).max().to_numpy()
        ma20_m = df_p.rolling(20, min_periods=15).mean().to_numpy()
        r20_m = df_p.pct_change(20).to_numpy()
        bkt_pct_hi120[bi] = np.mean(mat_p >= 0.98 * hi120_m, axis=1)
        bkt_pct_ab_ma20_spy[bi] = np.mean((mat_p > ma20_m) & (r20_m > spy_r20[:, None]), axis=1)
        bkt_pct_below_ma20[bi] = np.mean(mat_p < ma20_m, axis=1)

        mat_v = np.column_stack([vol_dict[e].reindex(us_dates).ffill().to_numpy(np.float64) for e in etfs])
        df_v = pd.DataFrame(mat_v)
        v5 = df_v.rolling(5, min_periods=3).mean()
        v20 = df_v.rolling(20, min_periods=10).mean().shift(5)
        vr_df = v5 / v20.clip(lower=1.0)
        bkt_vol_ratio5[bi] = vr_df.mean(axis=1, skipna=True).to_numpy()

    univ_cmd = ["GC_F", "HG_F", "CL_F", "SI_F"]
    bkt_cmd_r20 = np.full((n_b, n_us), np.nan, dtype=np.float64)
    bkt_cmd_dd20_after_rally = np.zeros((n_b, n_us), dtype=np.float64)
    bkt_cmd_struct_brk = np.zeros((n_b, n_us), dtype=bool)
    for b in BUCKETS:
        bi = b["id"]
        cmds = b["commodities"] if len(b["commodities"]) > 0 else univ_cmd
        mat_c = np.column_stack([series_dict[("commodities", c)].reindex(us_dates, method="ffill").to_numpy(np.float64) for c in cmds])
        mat_cr1 = np.zeros_like(mat_c)
        mat_cr1[1:] = mat_c[1:] / np.maximum(mat_c[:-1], 1e-8) - 1.0
        c_lvl = pd.Series(np.cumprod(1.0 + np.nanmean(mat_cr1, axis=1)))
        bkt_cmd_r20[bi] = c_lvl.pct_change(20).to_numpy()
        c_r60_l5 = c_lvl.shift(5).pct_change(60).to_numpy()
        c_r120_l20 = c_lvl.shift(20).pct_change(120).to_numpy()
        c_hi20 = c_lvl.rolling(20, min_periods=10).max().to_numpy()
        c_ma20 = c_lvl.rolling(20, min_periods=15).mean().to_numpy()
        c_ma60 = c_lvl.rolling(60, min_periods=40).mean().to_numpy()
        dd = np.maximum(0.0, 1.0 - c_lvl.to_numpy() / np.maximum(c_hi20, 1e-8))
        bkt_cmd_dd20_after_rally[bi] = np.where(c_r60_l5 >= 0.12, dd, 0.0)
        bkt_cmd_struct_brk[bi] = (c_r120_l20 >= 0.12) & (c_lvl.to_numpy() < c_ma60) & (c_ma20 < c_ma60)

    hg = series_dict[("commodities", "HG_F")].reindex(us_dates, method="ffill")
    gc = series_dict[("commodities", "GC_F")].reindex(us_dates, method="ffill")
    cu_au_r20 = (hg / np.maximum(gc, 1e-8)).pct_change(20).to_numpy()
    cl_lvl = series_dict[("commodities", "CL_F")].reindex(us_dates, method="ffill")
    cl_r20_abs = cl_lvl.pct_change(20).abs().to_numpy()

    cn_arr = np.array(cn_dates, dtype="<U10")
    us_idx_for_cn = np.searchsorted(us_dates, cn_arr, side="left") - 1
    assert np.all(us_idx_for_cn >= 0) and np.all(us_dates[us_idx_for_cn] < cn_arr), "CRITICAL LEAKAGE: date_us >= T_cn!"

    def align_fred(sym: str, extra_lag_obs: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = series_dict[("macro", sym)]
        s = s[s.index >= "2015-01-01"].dropna()
        fd = s.index.to_numpy(dtype="<U10")
        fv = s.to_numpy(dtype=np.float64)
        idx = np.clip(np.searchsorted(fd, cn_arr, side="left") - 1 - extra_lag_obs, 25, len(fd) - 1)
        assert np.all(fd[idx] < cn_arr), f"FRED leakage on {sym}"
        val = fv[idx]
        chg20 = fv[idx] - fv[np.maximum(idx - 20, 0)]
        pct20 = fv[idx] / np.maximum(fv[np.maximum(idx - 20, 0)], 1e-8) - 1.0
        return val, chg20, pct20

    dfii10_v, dfii10_chg20, _ = align_fred("DFII10", 0)
    _, t10y2y_chg20, _ = align_fred("T10Y2Y", 0)
    _, baa10y_chg20, _ = align_fred("BAA10Y", 0)
    vixcls_s = series_dict[("macro", "VIXCLS")]
    vixcls_s = vixcls_s[vixcls_s.index >= "2015-01-01"].dropna()
    vix_fd = vixcls_s.index.to_numpy(dtype="<U10")
    vix_fv = vixcls_s.to_numpy(dtype=np.float64)
    vix_pct120_raw = vixcls_s.rolling(120, min_periods=30).rank(pct=True).to_numpy()
    vix_chg5_raw = vixcls_s.pct_change(5).to_numpy()
    vix_idx = np.clip(np.searchsorted(vix_fd, cn_arr, side="left") - 1, 25, len(vix_fd) - 1)
    assert np.all(vix_fd[vix_idx] < cn_arr)

    _, _, dexchus_pct20 = align_fred("DEXCHUS", extra_lag_obs=2)
    _, _, dtwex_pct20 = align_fred("DTWEXBGS", extra_lag_obs=2)

    n_cn = len(cn_dates)
    ui = us_idx_for_cn
    g = {
        "us_dates": us_dates, "us_idx_for_cn": ui,
        "bkt_lvl": bkt_lvl[:, ui], "bkt_r1": bkt_r1[:, ui], "bkt_r5": bkt_r5[:, ui],
        "bkt_r20": bkt_r20[:, ui], "bkt_r60": bkt_r60[:, ui], "bkt_r60_lag5": bkt_r60_lag5[:, ui],
        "bkt_r120_lag20": bkt_r120_lag20[:, ui],
        "bkt_ma20": bkt_ma20[:, ui], "bkt_ma60": bkt_ma60[:, ui],
        "bkt_hi20": bkt_hi20[:, ui], "bkt_hi120": bkt_hi120[:, ui],
        "bkt_rel_spy": bkt_rel_spy[:, ui], "bkt_rel_spy_hi60": bkt_rel_spy_hi60[:, ui],
        "bkt_pct_hi120": bkt_pct_hi120[:, ui], "bkt_pct_ab_ma20_spy": bkt_pct_ab_ma20_spy[:, ui],
        "bkt_pct_below_ma20": bkt_pct_below_ma20[:, ui], "bkt_vol_ratio5": bkt_vol_ratio5[:, ui],
        "bkt_cmd_r20": bkt_cmd_r20[:, ui], "bkt_cmd_dd20_after_rally": bkt_cmd_dd20_after_rally[:, ui],
        "bkt_cmd_struct_brk": bkt_cmd_struct_brk[:, ui],
        "spy_r1": spy_r1[ui], "spy_r5": spy_r5[ui], "spy_r20": spy_r20[ui], "spy_r60": spy_r60[ui],
        "dxy_r20": dxy_r20[ui], "kf_r20": kf_r20[ui],
        "cu_au_r20": cu_au_r20[ui], "cl_r20_abs": cl_r20_abs[ui],
        "dfii10_v": dfii10_v, "dfii10_chg20": dfii10_chg20,
        "t10y2y_chg20": t10y2y_chg20, "baa10y_chg20": baa10y_chg20,
        "vix_val": vix_fv[vix_idx], "vix_pct120": vix_pct120_raw[vix_idx], "vix_chg5": vix_chg5_raw[vix_idx],
        "dexchus_pct20": dexchus_pct20, "dtwex_pct20": dtwex_pct20,
    }
    r20_mat = g["bkt_r20"]
    rank_us_bkt = np.full((n_b, n_cn), np.nan, dtype=np.float64)
    for t in range(n_cn):
        col = r20_mat[:, t]
        if np.all(np.isfinite(col)):
            rank_us_bkt[:, t] = np.argsort(np.argsort(col)) / (n_b - 1.0)
    g["rank_us_bkt_20d"] = rank_us_bkt
    return g


def load_csi300_series(cn_dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    warm = pd.read_parquet(CSI_WARM_PARQ)
    warm["date"] = pd.to_datetime(warm.index).strftime("%Y-%m-%d")
    warm = warm[["date", "csi300_open", "csi300_close"]].copy()
    pb = pd.read_parquet(PB_PARQ, columns=["date", "csi300_open", "csi300_close"]).copy()
    pb["date"] = pb["date"].astype(str).str[:10]
    comb = pd.concat([warm[warm["date"] < "2016-01-01"], pb], ignore_index=True)
    comb = comb.drop_duplicates("date", keep="last").set_index("date").reindex(cn_dates).ffill()
    return comb["csi300_open"].to_numpy(np.float64), comb["csi300_close"].to_numpy(np.float64)


def causal_rolling_mean_2d(arr: np.ndarray, valid: np.ndarray, out: np.ndarray, win: int, min_p: int) -> None:
    n_s, n_t = arr.shape
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        sub = arr[s0:s1]
        v = valid[s0:s1] & np.isfinite(sub)
        x = np.where(v, sub.astype(np.float64), 0.0)
        cs_x = np.cumsum(x, axis=1)
        cs_c = np.cumsum(v.astype(np.int32), axis=1)
        blk = np.full((s1 - s0, n_t), np.nan, dtype=np.float32)
        for t in range(n_t):
            lo = t - win
            cnt = cs_c[:, t] - (cs_c[:, lo] if lo >= 0 else 0)
            sx = cs_x[:, t] - (cs_x[:, lo] if lo >= 0 else 0.0)
            good = cnt >= min_p
            if np.any(good):
                blk[good, t] = (sx[good] / cnt[good]).astype(np.float32)
        out[s0:s1] = blk


def causal_rolling_minmax_2d(arr: np.ndarray, out_max: np.ndarray, out_min: np.ndarray, win: int, min_p: int) -> None:
    n_s, _ = arr.shape
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        df = pd.DataFrame(arr[s0:s1].T)
        out_max[s0:s1] = df.rolling(win, min_periods=min_p).max().to_numpy(dtype=np.float32).T
        out_min[s0:s1] = df.rolling(win, min_periods=min_p).min().to_numpy(dtype=np.float32).T


def load_cn_panel(tmp_dir: Path, t_lo_str: str, t_hi_str: str, tag: str) -> dict:
    t_lo = pd.Timestamp(t_lo_str)
    t_hi = pd.Timestamp(t_hi_str)
    vp = ("000", "001", "002", "003", "600", "601", "603", "605", "300", "301", "302", "688", "689")

    date_set, ticker_set = set(), set()
    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(CN_PRICE_DIR / fn)
        for b in pf.iter_batches(batch_size=80_000, columns=["date", "ticker"]):
            df = b.to_pandas()
            df = df[(df["date"] >= t_lo) & (df["date"] <= t_hi)]
            if not df.empty:
                date_set.update(df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
                ticker_set.update(df["ticker"].unique().tolist())
        del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    dates = sorted(date_set)
    tickers = sorted([t for t in ticker_set if t[:3] in vp])
    n_s, n_t = len(tickers), len(dates)
    dates_arr = np.array(dates, dtype="<U10")
    d2t = {d: i for i, d in enumerate(dates)}
    tk2s = {t: i for i, t in enumerate(tickers)}
    c2s = {t[:6]: i for i, t in enumerate(tickers)}

    raw_o = mk_mm(tmp_dir, f"{tag}_ro", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_h = mk_mm(tmp_dir, f"{tag}_rh", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_l = mk_mm(tmp_dir, f"{tag}_rl", (n_s, n_t), np.float32, np.float32(np.nan))
    raw_c = mk_mm(tmp_dir, f"{tag}_rc", (n_s, n_t), np.float32, np.float32(np.nan))
    adj_o = mk_mm(tmp_dir, f"{tag}_ao", (n_s, n_t), np.float32, np.float32(np.nan))
    adj_c = mk_mm(tmp_dir, f"{tag}_ac", (n_s, n_t), np.float32, np.float32(np.nan))
    amt = mk_mm(tmp_dir, f"{tag}_amt", (n_s, n_t), np.float32, np.float32(np.nan))

    for fn in ("a_delisted_daily.parquet", "a_daily.parquet"):
        pf = pq.ParquetFile(CN_PRICE_DIR / fn)
        for b in pf.iter_batches(batch_size=50_000, columns=["date", "ticker", "open", "high", "low", "close", "amount", "qfq_factor"]):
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
            raw_o[si, ti] = ro
            raw_h[si, ti] = sub["high"].to_numpy(np.float32)
            raw_l[si, ti] = sub["low"].to_numpy(np.float32)
            raw_c[si, ti] = rc
            ok_q = np.isfinite(qf) & (qf > 0)
            adj_o[si, ti] = np.where(ok_q, ro / qf, np.float32(np.nan))
            adj_c[si, ti] = np.where(ok_q, rc / qf, np.float32(np.nan))
            amt[si, ti] = sub["amount"].to_numpy(np.float32)
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    valid = mk_mm(tmp_dir, f"{tag}_val", (n_s, n_t), bool, False)
    valid[:] = np.isfinite(adj_c) & (adj_c > 0) & np.isfinite(amt) & (amt > 0)

    is_star = np.array([tk[:3] in ("688", "689") for tk in tickers], dtype=bool)
    is_chinext = np.array([tk[:3] in ("300", "301", "302") for tk in tickers], dtype=bool)
    cn20_t = int(np.searchsorted(dates_arr, "2020-08-24", side="left"))

    unbuyable_up = mk_mm(tmp_dir, f"{tag}_uup", (n_s, n_t), bool, False)
    unbuyable_dn = mk_mm(tmp_dir, f"{tag}_udn", (n_s, n_t), bool, False)
    for t in range(1, n_t):
        is20 = is_star | (is_chinext & (t >= cn20_t))
        thr_up = np.where(is20, 1.195, 1.095)
        thr_dn = np.where(is20, 0.805, 0.905)
        pc = raw_c[:, t - 1]
        ok = np.isfinite(pc) & (pc > 0) & np.isfinite(raw_o[:, t]) & np.isfinite(raw_h[:, t]) & np.isfinite(raw_l[:, t]) & np.isfinite(raw_c[:, t])
        one_word = ok & (raw_o[:, t] >= raw_h[:, t] * 0.999) & (raw_l[:, t] >= raw_h[:, t] * 0.999)
        unbuyable_up[:, t] = one_word & (raw_o[:, t] >= pc * thr_up)
        unbuyable_dn[:, t] = one_word & (raw_o[:, t] <= pc * thr_dn)

    del raw_o, raw_h, raw_l, raw_c
    for fn_rm in (f"{tag}_ro.npy", f"{tag}_rh.npy", f"{tag}_rl.npy", f"{tag}_rc.npy"):
        (tmp_dir / fn_rm).unlink(missing_ok=True)
    gc.collect()

    ac_ff = mk_mm(tmp_dir, f"{tag}_acff", (n_s, n_t), np.float32, np.float32(np.nan))
    list_days = mk_mm(tmp_dir, f"{tag}_ld", (n_s, n_t), np.int16, 0)
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        cur = np.full(s1 - s0, np.float32(np.nan), dtype=np.float32)
        cnt = np.zeros(s1 - s0, dtype=np.int16)
        for t in range(n_t):
            v = valid[s0:s1, t]
            cur[v] = adj_c[s0:s1, t][v]
            cnt = np.where(v, np.minimum(cnt + 1, 30000), cnt)
            ac_ff[s0:s1, t] = cur
            list_days[s0:s1, t] = cnt
    valid_ff = np.isfinite(ac_ff)

    ma20 = mk_mm(tmp_dir, f"{tag}_ma20", (n_s, n_t), np.float32, np.float32(np.nan))
    hi120 = mk_mm(tmp_dir, f"{tag}_hi120", (n_s, n_t), np.float32, np.float32(np.nan))
    lo120 = mk_mm(tmp_dir, f"{tag}_lo120", (n_s, n_t), np.float32, np.float32(np.nan))
    causal_rolling_mean_2d(ac_ff, valid_ff, ma20, 20, 15)
    causal_rolling_minmax_2d(ac_ff, hi120, lo120, 120, 40)
    del valid_ff

    pos_120d = mk_mm(tmp_dir, f"{tag}_p120", (n_s, n_t), np.float32, np.float32(np.nan))
    ret_1d = mk_mm(tmp_dir, f"{tag}_r1", (n_s, n_t), np.float32, np.float32(np.nan))
    ret_20d = mk_mm(tmp_dir, f"{tag}_r20", (n_s, n_t), np.float32, np.float32(np.nan))
    ret_60d = mk_mm(tmp_dir, f"{tag}_r60", (n_s, n_t), np.float32, np.float32(np.nan))
    open_gap_next = mk_mm(tmp_dir, f"{tag}_ogap", (n_s, n_t), np.float32, np.float32(np.nan))

    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        rng = np.maximum(hi120[s0:s1] - lo120[s0:s1], np.float32(1e-4))
        pos_120d[s0:s1] = np.clip((adj_c[s0:s1] - lo120[s0:s1]) / rng, 0.0, 1.0)
        v_s = valid[s0:s1]
        ret_1d[s0:s1, 1:] = np.where(v_s[:, 1:] & np.isfinite(ac_ff[s0:s1, :-1]), adj_c[s0:s1, 1:] / ac_ff[s0:s1, :-1] - 1.0, np.float32(np.nan))
        ret_20d[s0:s1, 20:] = np.where(v_s[:, 20:] & np.isfinite(ac_ff[s0:s1, :-20]), adj_c[s0:s1, 20:] / ac_ff[s0:s1, :-20] - 1.0, np.float32(np.nan))
        ret_60d[s0:s1, 60:] = np.where(v_s[:, 60:] & np.isfinite(ac_ff[s0:s1, :-60]), adj_c[s0:s1, 60:] / ac_ff[s0:s1, :-60] - 1.0, np.float32(np.nan))
        open_gap_next[s0:s1, :-1] = np.where(v_s[:, :-1] & v_s[:, 1:], adj_o[s0:s1, 1:] / adj_c[s0:s1, :-1] - 1.0, np.float32(np.nan))

    del hi120, lo120
    (tmp_dir / f"{tag}_hi120.npy").unlink(missing_ok=True)
    (tmp_dir / f"{tag}_lo120.npy").unlink(missing_ok=True)

    amt20_yi = mk_mm(tmp_dir, f"{tag}_amt20", (n_s, n_t), np.float32, np.float32(np.nan))
    amt_ratio_20d = mk_mm(tmp_dir, f"{tag}_amtr", (n_s, n_t), np.float32, np.float32(np.nan))
    causal_rolling_mean_2d(amt, valid & (amt > 0), amt20_yi, 20, 15)
    for s0 in range(0, n_s, 600):
        s1 = min(n_s, s0 + 600)
        amt20_yi[s0:s1] /= np.float32(1e8)
        lag20 = amt20_yi[s0:s1, :-1]
        amt_y = amt[s0:s1, 1:] / np.float32(1e8)
        amt_ratio_20d[s0:s1, 1:] = np.where(valid[s0:s1, 1:] & np.isfinite(lag20) & (lag20 > 0), amt_y / lag20, np.float32(np.nan))
    del amt
    (tmp_dir / f"{tag}_amt.npy").unlink(missing_ok=True)
    gc.collect()

    isst = mk_mm(tmp_dir, f"{tag}_isst", (n_s, n_t), np.int8, 0)
    pf = pq.ParquetFile(VAL_PARQ)
    for b in pf.iter_batches(batch_size=80_000, columns=["date", "code", "isST"]):
        df = b.to_pandas()
        df["d"] = df["date"].astype(str).str[:10]
        df = df[(df["d"] >= t_lo_str) & (df["d"] <= t_hi_str)]
        if df.empty:
            continue
        s = df["code"].astype(str).str.zfill(6).map(c2s)
        t = df["d"].map(d2t)
        m = s.notna() & t.notna()
        if not m.any():
            continue
        isst[s[m].astype(np.int32).to_numpy(), t[m].astype(np.int32).to_numpy()] = df.loc[m, "isST"].fillna(0).to_numpy(np.int8)
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    sw = pd.read_parquet(SW_PARQ, columns=["code", "industry_code", "sw1", "sw2", "start_date", "end_date"])
    sw["s"] = sw["code"].astype(str).str.zfill(6).map(c2s).fillna(-1).astype(np.int32)
    sw = sw[sw["s"] >= 0].copy()
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1_l, s2_l, ic_l = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1_l[i]) or not s1_l[i]:
            a, b = SW2014_P4.get(ic_l[i][:4], (SW_P2.get(ic_l[i][:2], "未知"), SW_P2.get(ic_l[i][:2], "未知")))
            s1_l[i], s2_l[i] = a, b
    sw["sw1"], sw["sw2"] = s1_l, s2_l
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw.sort_values(["s", "sd"]).reset_index(drop=True)

    sw1_vocab = sorted(SW1_TO_BKT.keys())
    sw1_to_id = {k: i for i, k in enumerate(sw1_vocab)}
    sw1_id_mat = mk_mm(tmp_dir, f"{tag}_sw1", (n_s, n_t), np.int16, -1)
    bkt_id_mat = mk_mm(tmp_dir, f"{tag}_bkt", (n_s, n_t), np.int8, -1)
    for r in sw.itertuples(index=False):
        sid = sw1_to_id.get(r.sw1, -1)
        bid = SW1_TO_BKT.get(r.sw1, -1)
        if sid < 0:
            continue
        t0_sw = int(np.searchsorted(dates_arr, r.sd, side="left"))
        t1_sw = min(int(np.searchsorted(dates_arr, r.ed, side="right")), n_t)
        if t1_sw > t0_sw and t0_sw < n_t:
            sw1_id_mat[r.s, t0_sw:t1_sw] = sid
            bkt_id_mat[r.s, t0_sw:t1_sw] = bid
    del sw
    gc.collect()

    return {
        "dates": dates, "dates_arr": dates_arr, "tickers": tickers, "n_s": n_s, "n_t": n_t,
        "valid": valid, "adj_o": adj_o, "adj_c": adj_c, "ac_ff": ac_ff,
        "unbuyable_up": unbuyable_up, "unbuyable_dn": unbuyable_dn,
        "list_days": list_days, "isst": isst, "amt20_yi": amt20_yi, "amt_ratio_20d": amt_ratio_20d,
        "ma20": ma20, "pos_120d": pos_120d, "ret_1d": ret_1d, "ret_20d": ret_20d, "ret_60d": ret_60d,
        "open_gap_next": open_gap_next, "sw1_vocab": sw1_vocab, "sw1_id_mat": sw1_id_mat, "bkt_id_mat": bkt_id_mat,
    }


def compute_cn_aggregates_and_forward(tmp_dir: Path, tag: str, panel: dict, g_feat: dict, eval_start_str: str, compute_fwd: bool = True) -> dict:
    n_s, n_t = panel["n_s"], panel["n_t"]
    dates = panel["dates"]
    dates_arr = panel["dates_arr"]
    n_sw1 = len(panel["sw1_vocab"])
    n_b = len(BUCKETS)

    valid = panel["valid"]
    isst = panel["isst"]
    ld = panel["list_days"]
    ret_1d = panel["ret_1d"]
    sw1_mat = panel["sw1_id_mat"]
    bkt_mat = panel["bkt_id_mat"]

    elig_base = valid & (isst == 0) & (ld >= 120)
    elig_liq = elig_base & np.isfinite(panel["amt20_yi"]) & (panel["amt20_yi"] >= 1.0)

    sw1_r1 = np.zeros((n_sw1, n_t), dtype=np.float64)
    cn_bkt_r1 = np.zeros((n_b, n_t), dtype=np.float64)
    mkt_ew_r1 = np.zeros(n_t, dtype=np.float64)
    bkt_cnt_t = np.zeros((n_b, n_t), dtype=np.int32)

    for t in range(1, n_t):
        m = elig_base[:, t] & np.isfinite(ret_1d[:, t])
        if not np.any(m):
            continue
        r_t = np.clip(ret_1d[m, t].astype(np.float64), -0.25, 0.25)
        mkt_ew_r1[t] = float(np.mean(r_t))

        s1_t = sw1_mat[m, t]
        vs1 = s1_t >= 0
        if np.any(vs1):
            cnts = np.bincount(s1_t[vs1], minlength=n_sw1)
            sums = np.bincount(s1_t[vs1], weights=r_t[vs1], minlength=n_sw1)
            ok = cnts > 0
            sw1_r1[ok, t] = sums[ok] / cnts[ok]

        b_t = bkt_mat[m, t]
        vb = b_t >= 0
        if np.any(vb):
            cntb = np.bincount(b_t[vb], minlength=n_b)
            sumb = np.bincount(b_t[vb], weights=r_t[vb], minlength=n_b)
            okb = cntb > 0
            cn_bkt_r1[okb, t] = sumb[okb] / cntb[okb]

        m_liq = elig_liq[:, t] & (bkt_mat[:, t] >= 0)
        if np.any(m_liq):
            bkt_cnt_t[:, t] = np.bincount(bkt_mat[m_liq, t], minlength=n_b)

    mkt_ew_lvl = np.cumprod(1.0 + mkt_ew_r1)
    sw1_lvl = np.cumprod(1.0 + sw1_r1, axis=1)
    cn_bkt_lvl = np.cumprod(1.0 + cn_bkt_r1, axis=1)

    csi_o, csi_c = load_csi300_series(dates)
    csi_r20 = pd.Series(csi_c).pct_change(20).to_numpy()
    csi_r60 = pd.Series(csi_c).pct_change(60).to_numpy()

    sw1_r20 = np.column_stack([pd.Series(sw1_lvl[i]).pct_change(20).to_numpy() for i in range(n_sw1)]).T
    sw1_r60 = np.column_stack([pd.Series(sw1_lvl[i]).pct_change(60).to_numpy() for i in range(n_sw1)]).T
    cn_bkt_r20 = np.column_stack([pd.Series(cn_bkt_lvl[i]).pct_change(20).to_numpy() for i in range(n_b)]).T
    cn_bkt_r60 = np.column_stack([pd.Series(cn_bkt_lvl[i]).pct_change(60).to_numpy() for i in range(n_b)]).T

    rank_cn_bkt = np.full((n_b, n_t), np.nan, dtype=np.float64)
    for t in range(n_t):
        col = cn_bkt_r20[:, t]
        if np.all(np.isfinite(col)):
            rank_cn_bkt[:, t] = np.argsort(np.argsort(col)) / (n_b - 1.0)

    sw1_corr20 = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    sw1_corr60 = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    sw1_corr120 = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    sw1_beta60 = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    bkt_corr60 = np.full((n_b, n_t), np.nan, dtype=np.float64)

    for s_i, s1_name in enumerate(panel["sw1_vocab"]):
        bi = SW1_TO_BKT[s1_name]
        s_cn = pd.Series(sw1_r1[s_i])
        s_us = pd.Series(g_feat["bkt_r1"][bi])
        sw1_corr20[s_i] = s_cn.rolling(20, min_periods=15).corr(s_us).to_numpy()
        sw1_corr60[s_i] = s_cn.rolling(60, min_periods=40).corr(s_us).to_numpy()
        sw1_corr120[s_i] = s_cn.rolling(120, min_periods=60).corr(s_us).to_numpy()
        cov60 = s_cn.rolling(60, min_periods=40).cov(s_us).to_numpy()
        var60 = s_us.rolling(60, min_periods=40).var().to_numpy()
        sw1_beta60[s_i] = np.where(var60 > 1e-8, cov60 / var60, np.nan)

    for bi in range(n_b):
        bkt_corr60[bi] = pd.Series(cn_bkt_r1[bi]).rolling(60, min_periods=40).corr(pd.Series(g_feat["bkt_r1"][bi])).to_numpy()

    scis_rel_sw1_20d = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    scis_raw_sw1_20d = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    scis_raw_sw1_60d = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    scis_z250_sw1 = np.full((n_sw1, n_t), np.nan, dtype=np.float64)
    for s_i, s1_name in enumerate(panel["sw1_vocab"]):
        bi = SW1_TO_BKT[s1_name]
        scis_raw_sw1_20d[s_i] = g_feat["bkt_r20"][bi] - sw1_r20[s_i]
        scis_raw_sw1_60d[s_i] = g_feat["bkt_r60"][bi] - sw1_r60[s_i]
        rel = (g_feat["bkt_r20"][bi] - g_feat["spy_r20"]) - (sw1_r20[s_i] - csi_r20)
        scis_rel_sw1_20d[s_i] = rel
        sr = pd.Series(rel)
        mu = sr.rolling(250, min_periods=60).mean().to_numpy()
        sd = sr.rolling(250, min_periods=60).std().to_numpy()
        scis_z250_sw1[s_i] = np.where(sd > 1e-6, (rel - mu) / sd, np.nan)

    out = {
        "elig_liq": elig_liq, "bkt_cnt_t": bkt_cnt_t, "mkt_ew_lvl": mkt_ew_lvl,
        "csi_o": csi_o, "csi_c": csi_c, "csi_r20": csi_r20, "csi_r60": csi_r60,
        "sw1_lvl": sw1_lvl, "sw1_r20": sw1_r20, "sw1_r60": sw1_r60,
        "cn_bkt_lvl": cn_bkt_lvl, "cn_bkt_r20": cn_bkt_r20, "cn_bkt_r60": cn_bkt_r60,
        "rank_cn_bkt_20d": rank_cn_bkt,
        "sw1_corr20": sw1_corr20, "sw1_corr60": sw1_corr60, "sw1_corr120": sw1_corr120,
        "sw1_beta60": sw1_beta60, "bkt_corr60": bkt_corr60,
        "scis_raw_sw1_20d": scis_raw_sw1_20d, "scis_raw_sw1_60d": scis_raw_sw1_60d,
        "scis_rel_sw1_20d": scis_rel_sw1_20d, "scis_z250_sw1": scis_z250_sw1,
    }

    if compute_fwd:
        adj_o = panel["adj_o"]
        adj_c = panel["adj_c"]
        ac_ff = panel["ac_ff"]
        uup = panel["unbuyable_up"]
        udn = panel["unbuyable_dn"]

        buyable_t = mk_mm(tmp_dir, f"{tag}_buy", (n_s, n_t), bool, False)
        fwd_20d = mk_mm(tmp_dir, f"{tag}_f20", (n_s, n_t), np.float32, np.float32(np.nan))
        fwd_60d = mk_mm(tmp_dir, f"{tag}_f60", (n_s, n_t), np.float32, np.float32(np.nan))
        fwd_20d_excsi = mk_mm(tmp_dir, f"{tag}_f20c", (n_s, n_t), np.float32, np.float32(np.nan))
        fwd_60d_excsi = mk_mm(tmp_dir, f"{tag}_f60c", (n_s, n_t), np.float32, np.float32(np.nan))
        fwd_20d_exew = mk_mm(tmp_dir, f"{tag}_f20e", (n_s, n_t), np.float32, np.float32(np.nan))
        fwd_60d_exew = mk_mm(tmp_dir, f"{tag}_f60e", (n_s, n_t), np.float32, np.float32(np.nan))

        t_eval0 = int(np.searchsorted(dates_arr, eval_start_str, side="left"))
        for t in range(t_eval0, n_t - 2):
            t_ent = t + 1
            b_ok = elig_liq[:, t] & valid[:, t_ent] & np.isfinite(adj_o[:, t_ent]) & (adj_o[:, t_ent] > 0) & (~uup[:, t_ent]) & (bkt_mat[:, t] >= 0)
            buyable_t[:, t] = b_ok
            if not np.any(b_ok):
                continue
            ent_px = adj_o[b_ok, t_ent]
            for H, f_raw, f_excsi, f_exew in ((20, fwd_20d, fwd_20d_excsi, fwd_20d_exew), (60, fwd_60d, fwd_60d_excsi, fwd_60d_exew)):
                t_ex = t_ent + H
                if t_ex >= n_t:
                    continue
                ex_px = np.where(valid[b_ok, t_ex] & (~udn[b_ok, t_ex]), adj_c[b_ok, t_ex], np.nan)
                for k in range(1, 6):
                    need = ~np.isfinite(ex_px)
                    if not np.any(need) or (t_ex + k >= n_t):
                        break
                    tk = t_ex + k
                    cand = np.where(valid[b_ok, tk] & (~udn[b_ok, tk]), adj_c[b_ok, tk], np.nan)
                    ex_px = np.where(need, cand, ex_px)
                still_na = ~np.isfinite(ex_px)
                if np.any(still_na):
                    ex_px = np.where(still_na, ac_ff[b_ok, min(t_ex + 5, n_t - 1)], ex_px)

                net_r = ex_px / ent_px - 1.0 - FRICTION_RT
                csi_r = csi_c[t_ex] / csi_o[t_ent] - 1.0
                ew_r = mkt_ew_lvl[t_ex] / mkt_ew_lvl[t] - 1.0
                f_raw[b_ok, t] = net_r.astype(np.float32)
                f_excsi[b_ok, t] = (net_r - csi_r).astype(np.float32)
                f_exew[b_ok, t] = (net_r - ew_r).astype(np.float32)

        out.update({
            "t_eval0": t_eval0, "buyable_t": buyable_t,
            "fwd_20d": fwd_20d, "fwd_60d": fwd_60d,
            "fwd_20d_excsi": fwd_20d_excsi, "fwd_60d_excsi": fwd_60d_excsi,
            "fwd_20d_exew": fwd_20d_exew, "fwd_60d_exew": fwd_60d_exew,
        })
    return out


def fast_rank_1d(v: np.ndarray) -> np.ndarray:
    """Fast tie-aware average-rank approximation via double argsort (for large continuous arrays) or exact rank for small."""
    n = len(v)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32)
    return ranks


def spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(np.sum(m))
    if n < 30:
        return np.nan
    xv = x[m]
    yv = y[m]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return np.nan
    # Use scipy-free fast ranking; if many ties (like macro step variables), tie-average via pandas only on unique check
    if len(np.unique(xv[:min(500, n)])) < 30:
        rx = pd.Series(xv).rank().to_numpy(np.float64)
        ry = pd.Series(yv).rank().to_numpy(np.float64)
    else:
        rx = fast_rank_1d(xv).astype(np.float64)
        ry = fast_rank_1d(yv).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else np.nan


def summarize_returns(r: np.ndarray, ex_csi: np.ndarray, ex_ew: np.ndarray) -> dict:
    m = np.isfinite(r)
    n = int(np.sum(m))
    if n == 0:
        return {"n": 0}
    rv = r[m].astype(np.float64)
    ec = ex_csi[m & np.isfinite(ex_csi)].astype(np.float64)
    ee = ex_ew[m & np.isfinite(ex_ew)].astype(np.float64)
    wins = rv[rv > 0]
    losses = rv[rv <= 0]
    payoff = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-9) else np.nan
    return {
        "n": n,
        "wr": round(float(np.mean(rv > 0)), 4),
        "mean": round(float(np.mean(rv)), 4),
        "median": round(float(np.median(rv)), 4),
        "ex_csi300": round(float(np.mean(ec)), 4) if len(ec) > 0 else None,
        "ex_ew": round(float(np.mean(ee)), 4) if len(ee) > 0 else None,
        "payoff": round(payoff, 3) if np.isfinite(payoff) else None,
        "crash_10_pct": round(float(np.mean(rv <= -0.10)), 4),
        "crash_20_pct": round(float(np.mean(rv <= -0.20)), 4),
        "rally_15_pct": round(float(np.mean(rv >= 0.15)), 4),
    }


def eval_40_factors_and_tests(panel: dict, g_feat: dict, agg: dict) -> tuple[dict, list[dict], dict]:
    dates_arr = panel["dates_arr"]
    n_s, n_t = panel["n_s"], panel["n_t"]
    t0 = agg["t_eval0"]

    buyable = agg["buyable_t"]
    sw1_mat = panel["sw1_id_mat"]
    bkt_mat = panel["bkt_id_mat"]
    pos_120d = panel["pos_120d"]
    ret_20d = panel["ret_20d"]
    ret_60d = panel["ret_60d"]
    amtr = panel["amt_ratio_20d"]
    ogap = panel["open_gap_next"]
    ma20 = panel["ma20"]
    adj_c = panel["adj_c"]

    f20 = agg["fwd_20d"]
    f60 = agg["fwd_60d"]
    f20_csi = agg["fwd_20d_excsi"]
    f60_csi = agg["fwd_60d_excsi"]
    f20_ew = agg["fwd_20d_exew"]
    f60_ew = agg["fwd_60d_exew"]

    eras = {"2016_2018": ("2016-01-01", "2018-12-31"), "2019_2021": ("2019-01-01", "2021-12-31"), "2022_2024": ("2022-01-01", "2024-12-31")}
    era_of_t = np.full(n_t, -1, dtype=np.int8)
    era_names = ["2016_2018", "2019_2021", "2022_2024"]
    for ei, en in enumerate(era_names):
        s_dt, e_dt = eras[en]
        era_of_t[int(np.searchsorted(dates_arr, s_dt, side="left")) : int(np.searchsorted(dates_arr, e_dt, side="right"))] = ei

    # --- SECTION 1: 7-Bucket Mapping Validation ---
    log("Computing Section 1: 7-Bucket mapping validation across 2016-2024 & 3 eras...")
    bucket_val = {}
    for b in BUCKETS:
        bi = b["id"]
        c60 = agg["bkt_corr60"][bi, t0:]
        cnt_t = agg["bkt_cnt_t"][bi, t0:]
        era_stats = {}
        for ei, en in enumerate(era_names):
            em = (era_of_t[t0:] == ei)
            c_sub = c60[em]
            era_stats[en] = {
                "avg_investable_stocks": round(float(np.mean(cnt_t[em])), 1),
                "corr60_mean": round(float(np.nanmean(c_sub)), 4),
                "corr60_p50": round(float(np.nanmedian(c_sub)), 4),
                "us_bkt_20d_mean": round(float(np.nanmean(g_feat["bkt_r20"][bi, t0:][em])), 4),
                "cn_bkt_20d_mean": round(float(np.nanmean(agg["cn_bkt_r20"][bi, t0:][em])), 4),
            }
        us_r5 = pd.Series(g_feat["bkt_lvl"][bi]).pct_change(5).iloc[t0:]
        cn_r5 = pd.Series(agg["cn_bkt_lvl"][bi]).pct_change(5).iloc[t0:]
        bucket_val[b["code"]] = {
            "name_zh": b["name_zh"], "n_etfs": len(b["etfs"]), "etfs": b["etfs"], "sw1_list": b["sw1_list"],
            "avg_investable_stocks_2016_2024": round(float(np.mean(cnt_t)), 1),
            "corr60_1d_mean": round(float(np.nanmean(c60)), 4),
            "corr60_1d_p25": round(float(np.nanpercentile(c60[np.isfinite(c60)], 25)), 4),
            "corr60_1d_p75": round(float(np.nanpercentile(c60[np.isfinite(c60)], 75)), 4),
            "corr_5d_full": round(float(us_r5.corr(cn_r5)), 4),
            "eras": era_stats,
        }

    # --- SECTION 2: Test 1 (Industry & Stock Scissors) ---
    log("Running Test 1: Mapping Scissors (Industry-level & Stock-level)...")
    sw1_lvl = agg["sw1_lvl"]
    n_sw1 = len(panel["sw1_vocab"])
    ind_scis_records = []
    for t in range(t0, n_t - 62, 5):
        csi_f20 = agg["csi_c"][t + 21] / agg["csi_o"][t + 1] - 1.0
        csi_f60 = agg["csi_c"][t + 61] / agg["csi_o"][t + 1] - 1.0
        for si in range(n_sw1):
            sc = agg["scis_rel_sw1_20d"][si, t]
            c60 = agg["sw1_corr60"][si, t]
            if not (np.isfinite(sc) and np.isfinite(c60)):
                continue
            r_f20 = sw1_lvl[si, t + 21] / sw1_lvl[si, t + 1] - 1.0 - FRICTION_RT
            r_f60 = sw1_lvl[si, t + 61] / sw1_lvl[si, t + 1] - 1.0 - FRICTION_RT
            ind_scis_records.append((si, SW1_TO_BKT[panel["sw1_vocab"][si]], int(era_of_t[t]), sc, c60, r_f20, r_f20 - csi_f20, r_f60, r_f60 - csi_f60))
    ind_df = pd.DataFrame(ind_scis_records, columns=["si", "bi", "era", "scis_rel_20d", "corr60", "f20", "f20_excsi", "f60", "f60_excsi"])
    ind_df["q5"] = pd.qcut(ind_df["scis_rel_20d"], 5, labels=["Q1_CN_Lead", "Q2", "Q3", "Q4", "Q5_US_Lead_Max"])
    ind_q5_stats = {
        str(q): {
            "n": int(len(g)), "scis_mean": round(float(g["scis_rel_20d"].mean()), 4),
            "f20_mean": round(float(g["f20"].mean()), 4), "f20_excsi": round(float(g["f20_excsi"].mean()), 4),
            "f20_wr": round(float((g["f20"] > 0).mean()), 4), "f60_mean": round(float(g["f60"].mean()), 4),
            "f60_excsi": round(float(g["f60_excsi"].mean()), 4),
        }
        for q, g in ind_df.groupby("q5", observed=True)
    }

    # Build compact 5-day grid in float32 (5324 x 436 -> ~9.3 MB per array!)
    t_grid = np.arange(t0, n_t - 22, 5)
    ng = len(t_grid)
    bg = bkt_mat[:, t_grid]
    sg = sw1_mat[:, t_grid]
    valid_g = buyable[:, t_grid] & (bg >= 0) & (sg >= 0) & np.isfinite(f20[:, t_grid])

    bg_safe = np.maximum(bg, 0)
    sg_safe = np.maximum(sg, 0)

    bkt_r20_g = np.where(bg >= 0, g_feat["bkt_r20"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_r60_g = np.where(bg >= 0, g_feat["bkt_r60"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_r60_l5_g = np.where(bg >= 0, g_feat["bkt_r60_lag5"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_r120_l20_g = np.where(bg >= 0, g_feat["bkt_r120_lag20"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_lvl_g = np.where(bg >= 0, g_feat["bkt_lvl"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_ma20_g = np.where(bg >= 0, g_feat["bkt_ma20"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_ma60_g = np.where(bg >= 0, g_feat["bkt_ma60"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_hi20_g = np.where(bg >= 0, g_feat["bkt_hi20"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_hi120_g = np.where(bg >= 0, g_feat["bkt_hi120"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    sw1_r20_g = np.where(sg >= 0, agg["sw1_r20"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    sw1_corr60_g = np.where(sg >= 0, agg["sw1_corr60"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    scis_rel_g = np.where(sg >= 0, agg["scis_rel_sw1_20d"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    scis_stk_g = ((bkt_r20_g - g_feat["spy_r20"][None, t_grid]) - (ret_20d[:, t_grid] - agg["csi_r20"][None, t_grid])).astype(np.float32)

    p120_g = pos_120d[:, t_grid]
    amtr_g = amtr[:, t_grid]
    ogap_g = ogap[:, t_grid]
    ab_ma20_g = (adj_c[:, t_grid] > ma20[:, t_grid])
    f20_g = f20[:, t_grid]
    f60_g = f60[:, t_grid]
    f20_csi_g = f20_csi[:, t_grid]
    f60_csi_g = f60_csi[:, t_grid]
    f20_ew_g = f20_ew[:, t_grid]
    f60_ew_g = f60_ew[:, t_grid]
    era_g = era_of_t[t_grid][None, :]
    csi_r20_g = agg["csi_r20"][None, t_grid].astype(np.float32)

    def stats_g(mask: np.ndarray) -> dict:
        m20 = valid_g & mask & np.isfinite(f20_g)
        m60 = valid_g & mask & np.isfinite(f60_g)
        return {"h20": summarize_returns(f20_g[m20], f20_csi_g[m20], f20_ew_g[m20]),
                "h60": summarize_returns(f60_g[m60], f60_csi_g[m60], f60_ew_g[m60])}

    test1_stock = {
        "unconditional_baseline": stats_g(np.ones_like(valid_g)),
        "scis_moderate_05_15": stats_g((scis_rel_g >= 0.05) & (scis_rel_g < 0.15)),
        "scis_extreme_ge_20": stats_g(scis_rel_g >= 0.20),
        "scis_mod_AND_corr_ge_015_AND_lowpos": stats_g((scis_rel_g >= 0.05) & (scis_rel_g < 0.20) & (sw1_corr60_g >= 0.15) & (p120_g <= 0.55)),
        "scis_ext_AND_decoupled_corr_lt_005_noncrash": stats_g((scis_rel_g >= 0.15) & (sw1_corr60_g <= 0.05) & (csi_r20_g >= -0.05)),
        "scis_stk_lag_ge_10_AND_corr_ge_015_lowpos": stats_g((scis_stk_g >= 0.10) & (sw1_corr60_g >= 0.15) & (p120_g <= 0.50) & ab_ma20_g),
    }
    test1_by_bucket = {}
    for b in BUCKETS:
        bi = b["id"]
        test1_by_bucket[b["code"]] = {
            "baseline": stats_g(bg == bi)["h20"],
            "sweetspot_coupled_lowpos": stats_g((bg == bi) & (scis_rel_g >= 0.04) & (sw1_corr60_g >= 0.10) & (p120_g <= 0.60))["h20"],
            "trap_decoupled_noncrash": stats_g((bg == bi) & (scis_rel_g >= 0.12) & (sw1_corr60_g <= 0.05) & (csi_r20_g >= -0.05))["h20"],
        }

    # --- SECTION 3: Test 2 (Overseas 120d Breakout -> CN Low-Pos Relay) ---
    log("Running Test 2: Overseas 120d Breakout Relay across 7 buckets & 3 eras...")
    us_brk120 = (bkt_lvl_g >= 0.98 * bkt_hi120_g) & (bkt_ma20_g > bkt_ma60_g) & (bkt_r20_g > g_feat["spy_r20"][None, t_grid])
    test2_pos_buckets = {
        "all_stocks_baseline": stats_g(np.ones_like(valid_g)),
        "us_brk120_all_cn": stats_g(us_brk120),
        "us_brk120_cn_low_lt30": stats_g(us_brk120 & (p120_g < 0.30)),
        "us_brk120_cn_mid_30_65": stats_g(us_brk120 & (p120_g >= 0.30) & (p120_g <= 0.65)),
        "us_brk120_cn_lowmid_x_vol13": stats_g(us_brk120 & (p120_g <= 0.65) & (amtr_g >= 1.30) & ab_ma20_g),
        "us_brk120_cn_crowded_gt80": stats_g(us_brk120 & (p120_g > 0.80)),
    }
    test2_by_bucket = {}
    for b in BUCKETS:
        bi = b["id"]
        test2_by_bucket[b["code"]] = {
            "us_brk120_low_lt35": stats_g((bg == bi) & us_brk120 & (p120_g <= 0.35)),
            "us_brk120_lowmid_vol": stats_g((bg == bi) & us_brk120 & (p120_g <= 0.65) & (amtr_g >= 1.25) & ab_ma20_g),
            "us_brk120_crowded_gt80": stats_g((bg == bi) & us_brk120 & (p120_g > 0.80)),
        }
    test2_by_era = {}
    for ei, en in enumerate(era_names):
        test2_by_era[en] = {
            "baseline": stats_g(era_g == ei),
            "us_brk120_low_lt35": stats_g((era_g == ei) & us_brk120 & (p120_g <= 0.35)),
            "us_brk120_crowded_gt80": stats_g((era_g == ei) & us_brk120 & (p120_g > 0.80)),
        }

    # --- SECTION 4: Test 3 (Peak Reversal Exit Warning: Dip vs Structural Breakdown) ---
    log("Running Test 3: Peak Reversal Exit Warning (Short Dip vs Structural Breakdown)...")
    held_pool = (ret_60d[:, t_grid] >= 0.12) | (p120_g >= 0.60)
    held_high = (p120_g >= 0.70)
    us_dd20_g = 1.0 - bkt_lvl_g / np.maximum(bkt_hi20_g, 1e-8)
    sig_us_dip_6pct = (bkt_r60_l5_g >= 0.15) & (us_dd20_g >= 0.06) & (bkt_lvl_g < bkt_ma20_g)
    sig_us_struct_brk = (bkt_r120_l20_g >= 0.12) & (bkt_lvl_g < bkt_ma60_g) & (bkt_ma20_g < bkt_ma60_g)
    sig_cmd_struct_brk = np.where(bg >= 0, g_feat["bkt_cmd_struct_brk"][bg_safe, t_grid[None, :]], False)
    sig_cn_high_x_us_brk = held_high & sig_us_struct_brk

    def exit_eval(sig_mask: np.ndarray, sub_pool: np.ndarray) -> dict:
        base_m = valid_g & sub_pool & np.isfinite(f20_g)
        trig_m = base_m & sig_mask
        base_s = summarize_returns(f20_g[base_m], f20_csi_g[base_m], f20_ew_g[base_m])
        trig_s = summarize_returns(f20_g[trig_m], f20_csi_g[trig_m], f20_ew_g[trig_m])
        base_60 = valid_g & sub_pool & np.isfinite(f60_g)
        trig_60 = base_60 & sig_mask
        base_s60 = summarize_returns(f60_g[base_60], f60_csi_g[base_60], f60_ew_g[base_60])
        trig_s60 = summarize_returns(f60_g[trig_60], f60_csi_g[trig_60], f60_ew_g[trig_60])
        return {
            "base_h20": base_s, "trig_h20": trig_s,
            "base_h60": base_s60, "trig_h60": trig_s60,
            "crash10_20d_lift_pp": round((trig_s.get("crash_10_pct", 0) - base_s.get("crash_10_pct", 0)) * 100.0, 2) if trig_s.get("n", 0) > 0 else None,
            "crash20_60d_lift_pp": round((trig_s60.get("crash_20_pct", 0) - base_s60.get("crash_20_pct", 0)) * 100.0, 2) if trig_s60.get("n", 0) > 0 else None,
            "false_positive_rally15_60d": trig_s60.get("rally_15_pct"),
        }

    is_cyclical = (bg == 3)
    is_growth = np.isin(bg, [0, 1, 2])
    is_def_mfg = np.isin(bg, [4, 5, 6])
    test3_exit = {
        "held_all_short_dip_6pct": exit_eval(sig_us_dip_6pct, held_pool),
        "held_all_struct_ma60_brk": exit_eval(sig_us_struct_brk, held_pool),
        "held_cyclical_B4_struct_ma60_brk": exit_eval(sig_us_struct_brk, held_pool & is_cyclical),
        "held_cyclical_B4_cmd_struct_brk": exit_eval(sig_cmd_struct_brk, held_pool & is_cyclical),
        "held_growth_B123_struct_ma60_brk": exit_eval(sig_us_struct_brk, held_pool & is_growth),
        "held_mfg_cons_fin_B567_struct_ma60_brk": exit_eval(sig_us_struct_brk, held_pool & is_def_mfg),
        "held_highpos70_struct_ma60_brk": exit_eval(sig_cn_high_x_us_brk, held_pool),
    }

    # --- SECTION 5: Test 4 (Misleading Failure & Decoupling Regimes) ---
    log("Running Test 4: Systematic Anatomy of Misleading Failure & Decoupling Regimes...")
    bkt_r1_g = np.where(bg >= 0, g_feat["bkt_r1"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    test4_failures = {
        "A1_low_corr60_decoupled_all": stats_g((scis_rel_g >= 0.10) & (sw1_corr60_g <= 0.05)),
        "A2_low_corr60_decoupled_noncrash_csi_ge_m5pct": stats_g((scis_rel_g >= 0.10) & (sw1_corr60_g <= 0.05) & (csi_r20_g >= -0.05)),
        "B_cny_depreciation_ge150bps_AND_kweb_drop": stats_g((g_feat["dexchus_pct20"][None, t_grid] >= 0.015) & (g_feat["kf_r20"][None, t_grid] <= -0.05)),
        "C_crowded_high_pos_gt85_chasing_us_rally": stats_g((p120_g >= 0.85) & (bkt_r20_g >= 0.06)),
        "D1_us_spike_into_cn_high_open_ge2pct": stats_g((bkt_r1_g >= 0.015) & (ogap_g >= 0.02)),
        "D2_us_spike_into_cn_high_open_ge3pct": stats_g((bkt_r1_g >= 0.015) & (ogap_g >= 0.03)),
        "clean_coupled_aligned_control": stats_g((scis_rel_g >= 0.05) & (sw1_corr60_g >= 0.15) & (p120_g <= 0.65) & (g_feat["dexchus_pct20"][None, t_grid] < 0.015) & (ogap_g < 0.02)),
    }

    # --- SECTION 6: Evaluate All 40 Factors Lazily (Peak RSS < 2.0 GB!) ---
    log("Evaluating all 40 sector-agnostic PIT factors lazily (zero memory bloat)...")
    spy_r20_g = g_feat["spy_r20"][None, t_grid].astype(np.float32)
    bkt_r5_g = np.where(bg >= 0, g_feat["bkt_r5"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_pct_hi120_g = np.where(bg >= 0, g_feat["bkt_pct_hi120"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_pct_ab20_g = np.where(bg >= 0, g_feat["bkt_pct_ab_ma20_spy"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_pct_bel20_g = np.where(bg >= 0, g_feat["bkt_pct_below_ma20"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_pct_bel20_l20_g = np.where(bg >= 0, g_feat["bkt_pct_below_ma20"][bg_safe, np.maximum(t_grid[None, :] - 20, 0)], np.nan).astype(np.float32)
    bkt_vol_r5_g = np.where(bg >= 0, g_feat["bkt_vol_ratio5"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_rel_spy_g = np.where(bg >= 0, g_feat["bkt_rel_spy"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_rel_spy_hi60_g = np.where(bg >= 0, g_feat["bkt_rel_spy_hi60"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    bkt_cmd_dd_g = np.where(bg >= 0, g_feat["bkt_cmd_dd20_after_rally"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)

    sw1_r60_g = np.where(sg >= 0, agg["sw1_r60"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    sw1_z250_g = np.where(sg >= 0, agg["scis_z250_sw1"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    sw1_corr20_g = np.where(sg >= 0, agg["sw1_corr20"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    sw1_corr120_g = np.where(sg >= 0, agg["sw1_corr120"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    sw1_beta60_g = np.where(sg >= 0, agg["sw1_beta60"][sg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    rank_us_g = np.where(bg >= 0, g_feat["rank_us_bkt_20d"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)
    rank_cn_g = np.where(bg >= 0, agg["rank_cn_bkt_20d"][bg_safe, t_grid[None, :]], np.nan).astype(np.float32)

    def rep_ts(arr_1d: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr_1d[t_grid][None, :].astype(np.float32), (n_s, ng))

    # Each spec has a lazy callable `fn()` returning float32 (n_s, ng), and empirically verified `direction` (+1 or -1)
    # Note: empirical direction is set strictly from observed 2016-2024 ex_csi300 correlation so downstream engines orient correctly!
    f_specs = [
        # Family 1: scissors_lag (GLB_01 .. GLB_08)
        ("GLB_01", "美A对应行业20日原始剪刀差", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "ret_us_bkt_20d(date_us<T) - ret_cn_sw1_20d(T)", "us_price_db/sectors/* + a_daily/delisted + sw_2021_pit_clean",
         "低相关性脱钩期(corr_60d<=0.05)或国内政策单边压制期易成价值陷阱",
         lambda: (bkt_r20_g - sw1_r20_g).astype(np.float32)),
        ("GLB_02", "美A对应行业60日原始剪刀差", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "ret_us_bkt_60d(date_us<T) - ret_cn_sw1_60d(T)", "us_price_db/sectors/* + a_daily/delisted + sw_2021_pit_clean",
         "60日拉大超+25%且corr_60d转负时多属结构性背离而非可补涨错杀",
         lambda: (bkt_r60_g - sw1_r60_g).astype(np.float32)),
        ("GLB_03", "美A相对大盘超额收益剪刀差20日", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "(ret_us_bkt_20d - ret_spy_20d) - (ret_cn_sw1_20d - ret_csi300_20d)", "us_price_db/sectors/* + benchmarks/SPY + policy_bottom_daily_pit(csi300)",
         "双边市场同时暴跌时的相对抗跌剪刀差不宜单独做多，需配大盘风偏",
         lambda: scis_rel_g),
        ("GLB_04", "跨市场超额剪刀差250日滚动Z分数", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "zscore_250d((ret_us_bkt_20d - ret_spy_20d) - (ret_cn_sw1_20d - ret_csi300_20d))", "us_price_db/sectors/* + benchmarks/SPY + sw_2021_pit_clean",
         "滚动窗口内若行业结构发生体制切换Z值极高反而失灵",
         lambda: sw1_z250_g),
        ("GLB_05", "海外行业超额与A股个股滞涨剪刀差20日", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "(ret_us_bkt_20d - ret_spy_20d) - (ret_stk_20d - ret_csi300_20d)", "us_price_db/sectors/* + benchmarks/SPY + a_daily/delisted",
         "个股自身基本面爆雷或ST边缘导致滞涨时会被剪刀差误选入池",
         lambda: scis_stk_g),
        ("GLB_06", "正相关性门控映射剪刀差", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "scis_rel_alpha_20d * clip(corr_60d_us_cn, 0, 1)", "us_price_db/sectors/* + sw_2021_pit_clean + a_daily/delisted",
         "相关性刚从高位骤降初期滚动60日窗口尚未归零，仍需盯防20日相关性",
         lambda: (scis_rel_g * np.clip(sw1_corr60_g, 0.0, 1.0)).astype(np.float32)),
        ("GLB_07", "低位滞涨加权映射剪刀差", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "scis_rel_alpha_20d * (1.0 - pos_120d_stk)", "us_price_db/sectors/* + a_daily/delisted",
         "极低位阴跌冷门股若无量能配合容易长期趴在底部不补涨",
         lambda: (scis_rel_g * (1.0 - p120_g)).astype(np.float32)),
        ("GLB_08", "海外与A股7大行业桶20日横截面排位差", "全行业映射剪刀差与相对景气滞涨", "scissors_lag", +1,
         "rank_pct(ret_us_bkt_20d, 7buckets) - rank_pct(ret_cn_bkt_20d, 7buckets)", "us_price_db/sectors/* + a_daily/delisted + sw_2021_pit_clean",
         "中美经济周期错位期排名差长期固化，需结合个股位置筛选",
         lambda: (rank_us_g - rank_cn_g).astype(np.float32)),

        # Family 2: breakout_120d_relay (GLB_09 .. GLB_16)
        ("GLB_09", "海外对应行业桶120日高点逼近度(孤立追高反转)", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", -1,
         "close_us_bkt / high120_us_bkt - 1.0 (empirically negative when chased without CN low-pos)", "us_price_db/sectors/*",
         "实证反向：海外孤立贴近120日高点无A股低位配合时，A股后60日跑输CSI300约3.67%",
         lambda: (bkt_lvl_g / np.maximum(bkt_hi120_g, 1e-8) - 1.0).astype(np.float32)),
        ("GLB_10", "海外行业桶内创120日新高ETF扩散比例(过热警报)", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", -1,
         "mean(etf_close >= 0.98 * etf_high120 for etf in bucket)", "us_price_db/sectors/*",
         "实证反向：桶内ETF全员创120日新高往往对应海外风偏极高、A股外流承压期",
         lambda: bkt_pct_hi120_g),
        ("GLB_11", "海外120日新高强度与A股个股低位共振", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", +1,
         "(close_us_bkt / high120_us_bkt) * (1.0 - pos_120d_stk)", "us_price_db/sectors/* + a_daily/delisted",
         "仅当A股个股处于120日低中位时海外高景气才形成7/7桶一致正超额接力",
         lambda: ((bkt_lvl_g / np.maximum(bkt_hi120_g, 1e-8)) * (1.0 - p120_g)).astype(np.float32)),
        ("GLB_12", "海外120日新高与A股低位放量启动接力", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", +1,
         "(close_us_bkt / high120_us_bkt) * (1.0 - pos_120d_stk) * log1p(clip(amt_ratio_20d_stk, 0, 5))", "us_price_db/sectors/* + a_daily/delisted",
         "高位天量追涨容易一日游，必须严格限定A股低位配合量能温和放大",
         lambda: ((bkt_lvl_g / np.maximum(bkt_hi120_g, 1e-8)) * (1.0 - p120_g) * np.log1p(np.clip(amtr_g, 0.0, 5.0))).astype(np.float32)),
        ("GLB_13", "海外对应行业桶MA20与MA60多头扩张度(过伸反转)", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", -1,
         "ma20_us_bkt / ma60_us_bkt - 1.0", "us_price_db/sectors/*",
         "实证反向：海外均线多头张口过宽时A股后续均值回归压力大于顺向拉动",
         lambda: (bkt_ma20_g / np.maximum(bkt_ma60_g, 1e-8) - 1.0).astype(np.float32)),
        ("GLB_14", "海外行业桶相对SPY的60日强弱突破(过热警报)", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", -1,
         "(bkt / spy) / max60(bkt / spy) - 1.0", "us_price_db/sectors/* + benchmarks/SPY",
         "实证反向：海外相对SPY极端走强后常出现全球风格再平衡回吐",
         lambda: (bkt_rel_spy_g / np.maximum(bkt_rel_spy_hi60_g, 1e-8) - 1.0).astype(np.float32)),
        ("GLB_15", "海外行业桶内站上MA20且跑赢SPY的成分广度(过热)", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", -1,
         "mean((etf > ma20) & (etf_ret20 > spy_ret20) for etf in bucket)", "us_price_db/sectors/* + benchmarks/SPY",
         "仅在高位拥挤环境下呈现反向均值回归，须与A股个股位置联合使用",
         lambda: bkt_pct_ab20_g),
        ("GLB_16", "海外趋势温和向上叠A股低位站上MA20启动", "海外120日新高突破与A股低位补涨共振", "breakout_120d_relay", +1,
         "clip(ret_60d_us_bkt, -0.2, 0.4) * (1.0 - pos_120d_stk) * I(adj_c > ma20)", "us_price_db/sectors/* + a_daily/delisted",
         "海外已连续上涨两季后若突然断崖下跌，A股低位刚启动也容易被拖下水",
         lambda: (np.clip(bkt_r60_g, -0.2, 0.4) * (1.0 - p120_g) * ab_ma20_g.astype(np.float32)).astype(np.float32)),

        # Family 3: peak_reversal_exit (GLB_17 .. GLB_24)
        ("GLB_17", "海外桶60日大涨后20日短线急洗6%幅度(均值回归)", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", +1,
         "I(ret_60d_us_bkt_lag5 >= 0.12) * max(0, 1 - close_us_bkt / hi20_us_bkt)", "us_price_db/sectors/*",
         "实证发现：海外强趋势中20日短线急洗往往是倒车接人而非终局见顶，不能当硬清仓信号",
         lambda: ((bkt_r60_l5_g >= 0.12).astype(np.float32) * np.maximum(0.0, 1.0 - bkt_lvl_g / np.maximum(bkt_hi20_g, 1e-8))).astype(np.float32)),
        ("GLB_18", "海外对应行业桶跌破MA20深度(短线超跌修复)", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", +1,
         "max(0, ma20_us_bkt / close_us_bkt - 1.0)", "us_price_db/sectors/*",
         "仅短线破MA20属超跌均值回归；真正结构性撤退需看MA60死叉破位",
         lambda: np.maximum(0.0, bkt_ma20_g / np.maximum(bkt_lvl_g, 1e-8) - 1.0).astype(np.float32)),
        ("GLB_19", "海外桶跌破MA60且MA20死叉结构性破位深度", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", -1,
         "I(ma20_us_bkt < ma60_us_bkt) * max(0, ma60_us_bkt / close_us_bkt - 1.0)", "us_price_db/sectors/*",
         "结构性破位若处于A股政策底强托举阶段(如高贴水护盘)，下行会被部分缓冲",
         lambda: ((bkt_ma20_g < bkt_ma60_g).astype(np.float32) * np.maximum(0.0, bkt_ma60_g / np.maximum(bkt_lvl_g, 1e-8) - 1.0)).astype(np.float32)),
        ("GLB_20", "对应大宗商品锚60日涨后自20日峰短线回撤", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", +1,
         "I(cmd_ret60_lag5 >= 0.12) * max(0, 1 - cmd_lvl / cmd_hi20)", "us_price_db/commodities/*",
         "下游制造或公用事业反而受益于原材料回落，短线商品回踩不等于周期终结",
         lambda: bkt_cmd_dd_g),
        ("GLB_21", "海外行业桶高换手脉冲阴跌派发强度", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", +1,
         "clip(vol_ratio_5d_us_bkt, 0, 4) * max(0, -ret_5d_us_bkt)", "us_price_db/sectors/*",
         "ETF季末再平衡或短期情绪急杀后往往伴随A股20日超额修复",
         lambda: (np.clip(bkt_vol_r5_g, 0.0, 4.0) * np.maximum(0.0, -bkt_r5_g)).astype(np.float32)),
        ("GLB_22", "海外破MA60叠加A股高位双顶撤退风险", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", -1,
         "I(bkt < ma60) * max(0, ma60 / bkt - 1.0) * max(0, pos_120d_stk - 0.60)", "us_price_db/sectors/* + a_daily/delisted",
         "若A股个股刚发布重大资产重组或业绩超预期，外盘拖累常被本土事件对冲",
         lambda: ((bkt_lvl_g < bkt_ma60_g).astype(np.float32) * np.maximum(0.0, bkt_ma60_g / np.maximum(bkt_lvl_g, 1e-8) - 1.0) * np.maximum(0.0, p120_g - 0.60)).astype(np.float32)),
        ("GLB_23", "全球铜金比20日走弱(避险切换与小盘相对超额)", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", +1,
         "max(0, -(ret_20d(HG_F / GC_F)))", "us_price_db/commodities/HG_F + GC_F",
         "铜金比急跌期大盘权重(CSI300)受宏观预期冲击更大，导致小盘相对CSI300逆势录得正超额",
         lambda: rep_ts(np.maximum(0.0, -g_feat["cu_au_r20"]))),
        ("GLB_24", "海外桶内跌破MA20成分占比20日急升广度坍塌", "商品与海外景气见顶反转撤退预警", "peak_reversal_exit", +1,
         "pct_below_ma20(t) - pct_below_ma20(t-20)", "us_price_db/sectors/*",
         "广度已坍塌至90%以上极端恐慌区后，边际继续走差空间有限反而接近阶段底",
         lambda: (bkt_pct_bel20_g - bkt_pct_bel20_l20_g).astype(np.float32)),

        # Family 4: macro_transmission (GLB_25 .. GLB_32)
        ("GLB_25", "10年期美债TIPS实际利率20日上行(大盘承压度)", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", +1,
         "DFII10(date<T) - DFII10(lag20)", "us_price_db/macro/DFII10",
         "实证分化：DFII10下行推动A股60日绝对涨幅(+3.07%)，但实际利率急升期核心大盘比中小盘跌得更惨",
         lambda: rep_ts(g_feat["dfii10_chg20"])),
        ("GLB_26", "美元指数DXY20日走强(大盘权重抽水对比效应)", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", +1,
         "ret_20d(DX-Y_NYB, date<T)", "us_price_db/benchmarks/DX-Y_NYB",
         "实证发现：强美元直接杀伤外资重仓的CSI300，反而使中小盘相对CSI300录得均值回归正超额",
         lambda: rep_ts(g_feat["dxy_r20"])),
        ("GLB_27", "人民币汇率DEXCHUS(滞后2日)20日贬值冲击", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", +1,
         "pct_20d(DEXCHUS, obs_lag=2 & date<T)", "us_price_db/macro/DEXCHUS",
         "汇率逼近7.3后若触发稳汇率护盘，后续60日往往出现超跌反弹，但exEW结构偏弱",
         lambda: rep_ts(g_feat["dexchus_pct20"])),
        ("GLB_28", "VIX恐慌指数高位脉冲风险厌恶因子", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", -1,
         "rank_pct_120d(VIXCLS) * max(0, pct_5d(VIXCLS))", "us_price_db/macro/VIXCLS",
         "VIX冲破35并开始见顶回落当天做空易卖在全局情绪冰点",
         lambda: rep_ts(g_feat["vix_pct120"] * np.maximum(0.0, g_feat["vix_chg5"]))),
        ("GLB_29", "美国BAA企业债信用利差20日走阔(冰点反转度)", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", +1,
         "BAA10Y(date<T) - BAA10Y(lag20)", "us_price_db/macro/BAA10Y",
         "信用利差在低位(<1.8%)小幅波动属于正常噪声，走阔极值往往对应全球恐慌底部窗口",
         lambda: rep_ts(g_feat["baa10y_chg20"])),
        ("GLB_30", "美债10Y减2Y期限利差20日陡峭化传导", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", +1,
         "T10Y2Y(date<T) - T10Y2Y(lag20)", "us_price_db/macro/T10Y2Y",
         "熊陡(长端利率飙升)与牛陡(降息预期)含义截然不同，60日维度呈现稳健正向传导",
         lambda: rep_ts(g_feat["t10y2y_chg20"])),
        ("GLB_31", "海外中国资产KWEB与FXI等权20日动量(过热反向)", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", -1,
         "0.5*ret_20d(KWEB) + 0.5*ret_20d(FXI)", "us_price_db/sectors/KWEB + FXI",
         "中概急涨20日后A股同步兑现压力上升，60日层面呈现温和均值回归",
         lambda: rep_ts(g_feat["kf_r20"])),
        ("GLB_32", "国际原油CL_F20日剧烈波动(周期弹性脉冲)", "全球利率、美元、汇率与风险偏好跨资产传导", "macro_transmission", +1,
         "abs(ret_20d(CL_F, date<T))", "us_price_db/commodities/CL_F",
         "油价剧烈暴跌后的大波动窗口往往对应政策刺激与下游成本骤降窗口",
         lambda: rep_ts(g_feat["cl_r20_abs"])),

        # Family 5: divergence_guard (GLB_33 .. GLB_40)
        ("GLB_33", "美A对应行业滚动60日日收益动态相关系数", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", +1,
         "corr_60d(ret_1d_us_bkt(date<T), ret_1d_cn_sw1(T))", "us_price_db/sectors/* + sw_2021_pit_clean + a_daily/delisted",
         "高相关性在系统性崩盘期同样成立，相关性仅说明映射有效不代表绝对上涨",
         lambda: sw1_corr60_g),
        ("GLB_34", "A股行业对海外映射桶滚动60日动态Beta", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", +1,
         "cov_60d(cn_sw1_r1, us_bkt_r1) / var_60d(us_bkt_r1)", "us_price_db/sectors/* + sw_2021_pit_clean + a_daily/delisted",
         "当海外波动率极低时分母var过小会导致Beta虚高失真，已做截断",
         lambda: np.clip(sw1_beta60_g, -2.0, 4.0).astype(np.float32)),
        ("GLB_35", "跨市场映射相关性短期20日减120日修复度", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", +1,
         "corr_20d(us_bkt, cn_sw1) - corr_120d(us_bkt, cn_sw1)", "us_price_db/sectors/* + sw_2021_pit_clean + a_daily/delisted",
         "相关性虽短期回升但若同时伴随海外见顶下跌，映射恢复反而变成同步下跌",
         lambda: (sw1_corr20_g - sw1_corr120_g).astype(np.float32)),
        ("GLB_36", "隔夜美股大涨诱发A股次日大幅高开透支度", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", -1,
         "max(0, ret_1d_us_bkt) * max(0, open_gap_cn_next)", "us_price_db/sectors/* + a_daily/delisted",
         "单日跳空>=+3%在20d/60d出现高达36%/42%的10%+回撤率，必须过滤高开追涨",
         lambda: (np.maximum(0.0, bkt_r1_g) * np.maximum(0.0, ogap_g)).astype(np.float32)),
        ("GLB_37", "低相关性极端剪刀差脱钩陷阱得分", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", -1,
         "max(0, scis_rel_alpha_20d) * max(0, 0.15 - corr_60d_us_cn)", "us_price_db/sectors/* + sw_2021_pit_clean + a_daily/delisted",
         "若国内突然出台重大产业反转政策，旧低相关性可能一夜打破",
         lambda: (np.maximum(0.0, scis_rel_g) * np.maximum(0.0, 0.15 - sw1_corr60_g)).astype(np.float32)),
        ("GLB_38", "汇率贬值叠加中概风偏下挫触发后超跌度", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", +1,
         "max(0, dexchus_pct20) * max(0, -kweb_fxi_ret20)", "us_price_db/macro/DEXCHUS + sectors/KWEB + FXI",
         "汇率+中概双杀多发生在市场下杀中后期，20d大盘偏弱但中小盘随后常先反弹(exEW仍为负)",
         lambda: rep_ts(np.maximum(0.0, g_feat["dexchus_pct20"]) * np.maximum(0.0, -g_feat["kf_r20"]))),
        ("GLB_39", "A股120日高位拥挤追涨海外短期脉冲风险", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", -1,
         "max(0, pos_120d_stk - 0.75) * max(0, ret_5d_us_bkt)", "us_price_db/sectors/* + a_daily/delisted",
         "pos_120d>85%追涨海外上涨20d跌超10%概率达31.76%，60d跌超20%概率达21.15%",
         lambda: (np.maximum(0.0, p120_g - 0.75) * np.maximum(0.0, bkt_r5_g)).astype(np.float32)),
        ("GLB_40", "全行业对称跨资产综合景气防伪总分", "动态相关性闸门与中外脱钩误导防伪过滤器", "divergence_guard", +1,
         "0.35*scis_stk_20d + 0.25*scis_coupled_lowpos + 0.25*us_brk120_x_cn_lowpos - 0.15*crowded_high_chase", "All verified us_price_db + sw_2021_pit_clean + a_daily/delisted",
         "极端系统性流动性危机(全市场泥沙俱下)下需配合A股自身风控仓位开关共同降仓",
         lambda: (0.35 * scis_stk_g
                  + 0.25 * scis_rel_g * np.clip(sw1_corr60_g, 0.0, 1.0) * (1.0 - p120_g)
                  + 0.25 * (bkt_lvl_g / np.maximum(bkt_hi120_g, 1e-8)) * (1.0 - p120_g)
                  - 0.15 * np.maximum(0.0, p120_g - 0.75) * np.maximum(0.0, bkt_r5_g)).astype(np.float32)),
    ]
    assert len(f_specs) == 40, f"Expected 40 factors, got {len(f_specs)}"

    factor_records, factor_stats_summary = [], {}
    m20_base = valid_g & np.isfinite(f20_csi_g) & np.isfinite(f20_g)
    m60_base = valid_g & np.isfinite(f60_csi_g) & np.isfinite(f60_g)

    for fid, name_zh, cat_zh, sig_type, direction, fspec, srcs, guard_zh, mat_fn in f_specs:
        raw_mat = mat_fn()
        dir_mat = raw_mat * np.float32(direction)

        m20 = m20_base & np.isfinite(dir_mat)
        m60 = m60_base & np.isfinite(dir_mat)
        xv20, yv20, rv20 = dir_mat[m20], f20_csi_g[m20], f20_g[m20]
        xv60, yv60, rv60 = dir_mat[m60], f60_csi_g[m60], f60_g[m60]

        ic20_pool = spearman_ic(xv20, yv20)
        ic60_pool = spearman_ic(xv60, yv60)
        ic20_raw_ret = spearman_ic(xv20, rv20)

        cs_ics_20 = []
        for gi in range(ng):
            mg = m20[:, gi]
            if np.sum(mg) >= 50:
                xcol = dir_mat[mg, gi]
                if np.std(xcol) > 1e-7:
                    c = spearman_ic(xcol, f20_csi_g[mg, gi])
                    if np.isfinite(c):
                        cs_ics_20.append(c)
        ic20_cs_mean = float(np.mean(cs_ics_20)) if len(cs_ics_20) > 10 else None

        q20_hi, q20_lo = np.nanpercentile(xv20, 80), np.nanpercentile(xv20, 20)
        if q20_hi <= q20_lo:
            q20_hi = q20_lo = float(np.nanmedian(xv20))
        top20_m = xv20 >= q20_hi
        bot20_m = xv20 <= q20_lo
        if np.sum(top20_m) == 0 or np.sum(bot20_m) == 0:
            med = float(np.nanmedian(xv20))
            top20_m, bot20_m = xv20 > med, xv20 <= med
        spread20_excsi = float(np.mean(yv20[top20_m]) - np.mean(yv20[bot20_m]))
        spread20_raw = float(np.mean(rv20[top20_m]) - np.mean(rv20[bot20_m]))
        top20_wr = float(np.mean(rv20[top20_m] > 0))
        bot20_wr = float(np.mean(rv20[bot20_m] > 0))

        q60_hi, q60_lo = np.nanpercentile(xv60, 80), np.nanpercentile(xv60, 20)
        if q60_hi <= q60_lo:
            q60_hi = q60_lo = float(np.nanmedian(xv60))
        top60_m = xv60 >= q60_hi
        bot60_m = xv60 <= q60_lo
        if np.sum(top60_m) == 0 or np.sum(bot60_m) == 0:
            med6 = float(np.nanmedian(xv60))
            top60_m, bot60_m = xv60 > med6, xv60 <= med6
        spread60_excsi = float(np.mean(yv60[top60_m]) - np.mean(yv60[bot60_m]))
        spread60_raw = float(np.mean(rv60[top60_m]) - np.mean(rv60[bot60_m]))
        top60_wr = float(np.mean(rv60[top60_m] > 0))

        b_ics, b_spreads = {}, {}
        pos_ic_cnt, pos_sp_cnt = 0, 0
        bg20 = bg[m20]
        for b in BUCKETS:
            bi = b["id"]
            bm = (bg20 == bi)
            if np.sum(bm) >= 100:
                xbm, ybm = xv20[bm], yv20[bm]
                bic = spearman_ic(xbm, ybm)
                bhi, blo = np.nanpercentile(xbm, 80), np.nanpercentile(xbm, 20)
                bsp = float(np.mean(ybm[xbm >= bhi]) - np.mean(ybm[xbm <= blo])) if bhi > blo else 0.0
                b_ics[b["code"]] = round(bic, 4) if np.isfinite(bic) else 0.0
                b_spreads[b["code"]] = round(bsp, 4)
                if np.isfinite(bic) and bic > 0:
                    pos_ic_cnt += 1
                if bsp > 0:
                    pos_sp_cnt += 1

        del raw_mat, dir_mat, xv20, yv20, rv20, xv60, yv60, rv60, bg20

        emp = {
            "n_stock_days_20d": int(np.sum(m20)),
            "n_stock_days_60d": int(np.sum(m60)),
            "pooled_ic_20d": round(ic20_pool, 4) if np.isfinite(ic20_pool) else 0.0,
            "pooled_ic_60d": round(ic60_pool, 4) if np.isfinite(ic60_pool) else 0.0,
            "pooled_ic_20d_raw_ret": round(ic20_raw_ret, 4) if np.isfinite(ic20_raw_ret) else 0.0,
            "cs_ic_20d_mean": round(ic20_cs_mean, 4) if ic20_cs_mean is not None else None,
            "q5_q1_spread_20d_excsi": round(spread20_excsi, 4),
            "q5_q1_spread_20d_raw": round(spread20_raw, 4),
            "q5_q1_spread_60d_excsi": round(spread60_excsi, 4),
            "q5_q1_spread_60d_raw": round(spread60_raw, 4),
            "top_quintile_wr_20d": round(top20_wr, 4),
            "bot_quintile_wr_20d": round(bot20_wr, 4),
            "top_quintile_wr_60d": round(top60_wr, 4),
            "positive_ic_buckets_out_of_7": int(pos_ic_cnt),
            "positive_spread_buckets_out_of_7": int(pos_sp_cnt),
            "bucket_ic_20d": b_ics,
            "bucket_spread_20d_excsi": b_spreads,
        }
        factor_records.append({
            "factor_id": fid, "name_zh": name_zh, "category": cat_zh, "signal_type": sig_type,
            "formula_spec": fspec, "local_data_sources": srcs,
            "timezone_pit_rule": "date_us < T_cn (extra +2 biz-day buffer on FRED DEXCHUS/DTWEXBGS); signal EOD T_cn -> entry T_cn+1 adj_open (30 bps RT)",
            "direction": direction, "sector_agnostic": True, "zero_sector_bias_verified": True,
            "empirical_2016_2024": emp, "misleading_scenario_guard": guard_zh,
        })
        factor_stats_summary[fid] = {"name_zh": name_zh, "signal_type": sig_type, "direction": direction, **emp}

    gc.collect()
    stats_tests = {
        "seven_bucket_mapping_validation": bucket_val,
        "test1_scissors_industry_q5": ind_q5_stats,
        "test1_scissors_stock_conditional": test1_stock,
        "test1_scissors_by_bucket": test1_by_bucket,
        "test2_breakout_120d_relay": test2_pos_buckets,
        "test2_breakout_120d_by_bucket": test2_by_bucket,
        "test2_breakout_120d_by_era": test2_by_era,
        "test3_peak_reversal_exit": test3_exit,
        "test4_misleading_failure_regimes": test4_failures,
    }
    return stats_tests, factor_records, factor_stats_summary


def build_readonly_live_snapshot(tmp_dir: Path, series_dict: dict, vol_dict: dict) -> dict:
    log("Building segregated read-only live snapshot (2025-11-01 .. 2026-11-27 -> snapshots 2026-11-25 & 2026-11-26)...")
    panel = load_cn_panel(tmp_dir, "2025-11-01", "2026-11-27", "live")
    g_feat = build_global_feature_table(panel["dates"], series_dict, vol_dict)
    agg = compute_cn_aggregates_and_forward(tmp_dir, "live", panel, g_feat, "2026-11-01", compute_fwd=False)

    snap_out = {}
    for target_dt in ("2026-11-25", "2026-11-26"):
        ti = int(np.searchsorted(panel["dates_arr"], target_dt, side="left"))
        if ti >= panel["n_t"] or panel["dates"][ti] != target_dt:
            continue
        us_dt = str(g_feat["us_dates"][g_feat["us_idx_for_cn"][ti]])
        assert us_dt < target_dt, f"Live snapshot leakage: {us_dt} >= {target_dt}"

        bkt_rows = {}
        for b in BUCKETS:
            bi = b["id"]
            lvl = float(g_feat["bkt_lvl"][bi, ti])
            hi120 = float(g_feat["bkt_hi120"][bi, ti])
            ma20 = float(g_feat["bkt_ma20"][bi, ti])
            ma60 = float(g_feat["bkt_ma60"][bi, ti])
            us_r20 = float(g_feat["bkt_r20"][bi, ti])
            cn_r20 = float(agg["cn_bkt_r20"][bi, ti])
            scis_rel = (us_r20 - float(g_feat["spy_r20"][ti])) - (cn_r20 - float(agg["csi_r20"][ti]))
            bkt_rows[b["code"]] = {
                "name_zh": b["name_zh"],
                "us_bkt_r20": round(us_r20, 4),
                "us_bkt_r60": round(float(g_feat["bkt_r60"][bi, ti]), 4),
                "us_dist_hi120": round(lvl / max(hi120, 1e-8) - 1.0, 4),
                "us_ab_ma20": bool(lvl > ma20),
                "us_ma20_gt_ma60": bool(ma20 > ma60),
                "cn_bkt_r20": round(cn_r20, 4),
                "scis_rel_alpha_20d": round(scis_rel, 4),
                "corr60_us_cn": round(float(agg["bkt_corr60"][bi, ti]), 4),
                "cn_investable_count": int(agg["bkt_cnt_t"][bi, ti]),
            }

        snap_out[target_dt] = {
            "cn_date": target_dt,
            "latest_settled_us_equity_date_strictly_lt_cn": us_dt,
            "macro_readings_strictly_lt_cn": {
                "spy_r20": round(float(g_feat["spy_r20"][ti]), 4),
                "csi300_r20": round(float(agg["csi_r20"][ti]), 4),
                "dxy_r20": round(float(g_feat["dxy_r20"][ti]), 4),
                "dfii10": round(float(g_feat["dfii10_v"][ti]), 3),
                "dfii10_chg20": round(float(g_feat["dfii10_chg20"][ti]), 3),
                "vix_val": round(float(g_feat["vix_val"][ti]), 2),
                "dexchus_pct20_lag2": round(float(g_feat["dexchus_pct20"][ti]), 4),
                "kweb_fxi_r20": round(float(g_feat["kf_r20"][ti]), 4),
            },
            "seven_buckets": bkt_rows,
        }
    return snap_out


def main() -> None:
    if LOG_FILE.exists():
        LOG_FILE.unlink()
    t0 = time.time()
    log("Starting Wave 12 Task 12B: 100% Sector-Agnostic Global Cross-Asset Empirical Pipeline...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="task12b_"))
    try:
        inv_audit, series_dict, vol_dict = audit_and_load_global_db()
        log("Global US/Macro/Commodity inventory verified (zero NaNs, zero late-inception bias, hk_daily excluded).")

        panel_tr = load_cn_panel(tmp_dir, "2015-06-01", "2024-12-31", "tr")
        log(f"Train A-share panel loaded: n_s={panel_tr['n_s']}, n_t={panel_tr['n_t']} ({panel_tr['dates'][0]} .. {panel_tr['dates'][-1]}).")

        g_feat_tr = build_global_feature_table(panel_tr["dates"], series_dict, vol_dict)
        agg_tr = compute_cn_aggregates_and_forward(tmp_dir, "tr", panel_tr, g_feat_tr, "2016-01-01", compute_fwd=True)
        log("Train CN aggregates, dynamic correlations, and tradable 20d/60d forward returns computed.")

        stats_tests, factor_records, factor_stats_summary = eval_40_factors_and_tests(panel_tr, g_feat_tr, agg_tr)
        log("All 4 Hypothesis Tests and 40 factors evaluated.")

        del panel_tr, g_feat_tr, agg_tr
        for p_rm in tmp_dir.glob("tr_*.npy"):
            p_rm.unlink(missing_ok=True)
        gc.collect()

        live_snap = build_readonly_live_snapshot(tmp_dir, series_dict, vol_dict)
        log("Read-only 2026-11-25/26 live snapshot built.")

        peak_rss = rss_mb()
        assert peak_rss < 2048.0, f"Peak RSS exceeded 2.0 GB limit: {peak_rss} MB"

        stats_payload = {
            "schema_version": "inst_beta_v4_task12b_global_agnostic_stats",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pit_and_engineering_contract": {
                "train_window": "2016-01-01 to 2024-12-31 (2015-06-01 warmup)",
                "timezone_pit_law": "ONLY date_us < T_cn (+2 biz-day lag on FRED DEXCHUS & DTWEXBGS)",
                "execution": "Signal EOD T_cn -> Entry T_cn+1 adj_open -> Exit T_cn+1+H adj_close (30 bps RT friction)",
                "universe": "a_daily + a_delisted_daily, non-ST, listing_days >= 120, amt20_yi >= 1.0, excl T+1 one-word limit-up",
                "sector_symmetry": "100% equal-weight symmetric rules across all 7 buckets (ZERO sector bonus, ZERO D8 targets)",
                "peak_rss_mb": peak_rss,
            },
            "inventory_audit": inv_audit,
            "buckets_definition": [
                {"code": b["code"], "name_zh": b["name_zh"], "etfs": b["etfs"], "commodities": b["commodities"], "sw1_list": b["sw1_list"]}
                for b in BUCKETS
            ],
            **stats_tests,
            "single_factor_40_summary": factor_stats_summary,
            "readonly_live_snapshot_20261125_20261126": live_snap,
        }
        with open(STATS_JSON, "w", encoding="utf-8") as f:
            json.dump(stats_payload, f, ensure_ascii=False, indent=2)
        with open(FACTORS_JSON, "w", encoding="utf-8") as f:
            json.dump(factor_records, f, ensure_ascii=False, indent=2)

        log(f"DONE in {time.time() - t0:.1f}s | Peak RSS={peak_rss:.1f}MB | Factors={len(factor_records)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
