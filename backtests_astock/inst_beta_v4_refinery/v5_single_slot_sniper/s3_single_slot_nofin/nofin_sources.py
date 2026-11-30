#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Pure non-financial, price-volume-structure PIT data loaders for V5.1-S3."""
from __future__ import annotations

import gc
import re
import resource
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
CNDB_DIR = DATA_DIR / "cn_hk_price_db"
USDB_DIR = DATA_DIR / "us_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
PM_DIR = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
REGIME_PARQ = REFINERY / "s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
POL_PARQ = REFINERY / "s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
TODAY_FEAT_PARQ = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"

SW2014_P4 = {
    "1104": "农林牧渔", "1105": "农林牧渔", "1106": "农林牧渔", "1107": "农林牧渔",
    "2101": "石油石化", "2102": "煤炭", "2103": "钢铁", "2104": "石油石化",
    "2201": "石油石化", "2203": "基础化工", "2204": "基础化工", "2205": "基础化工",
    "2206": "基础化工", "2207": "基础化工", "2301": "钢铁", "2302": "钢铁",
    "2401": "有色金属", "2402": "基础化工", "2405": "有色金属",
    "2501": "建筑材料", "2502": "建筑装饰", "2601": "机械设备", "2602": "机械设备",
    "2603": "机械设备", "2604": "电力设备", "2605": "机械设备",
    "2701": "电子", "2702": "电子", "2705": "电子", "2801": "汽车",
    "2802": "汽车", "2803": "汽车", "3101": "汽车", "3102": "汽车",
    "3103": "国防军工", "3104": "汽车", "3201": "通信", "3202": "计算机",
    "3301": "家用电器", "3401": "食品饮料", "3402": "食品饮料",
    "3403": "食品饮料", "3404": "食品饮料", "3501": "纺织服饰", "3502": "纺织服饰",
    "3601": "轻工制造", "3602": "轻工制造", "3603": "轻工制造", "3604": "社会服务",
    "3701": "医药生物", "3703": "医药生物", "3704": "医药生物",
    "3705": "医药生物", "3706": "医药生物", "4101": "公用事业",
    "4102": "环保", "4104": "环保", "4201": "交通运输", "4202": "交通运输",
    "4203": "交通运输", "4204": "交通运输", "4205": "交通运输", "4206": "交通运输",
    "4207": "交通运输", "4208": "交通运输", "4302": "房地产",
    "4401": "银行", "4402": "非银金融", "4403": "非银金融", "4404": "非银金融",
    "4501": "商贸零售", "4505": "商贸零售", "4601": "社会服务",
    "4602": "社会服务", "4603": "社会服务", "4604": "社会服务", "4605": "社会服务",
    "4701": "通信", "4702": "传媒", "4703": "计算机", "4704": "传媒",
    "4801": "银行", "4903": "非银金融", "6203": "建筑装饰", "6205": "建筑装饰",
    "6302": "电力设备", "6303": "电力设备", "6304": "电力设备",
    "6401": "机械设备", "6402": "机械设备", "6403": "机械设备", "6404": "机械设备",
    "7101": "计算机", "7102": "计算机", "7201": "传媒", "7202": "传媒",
    "7203": "传媒", "7301": "通信", "7302": "通信",
}
SW_P2 = {
    "11": "农林牧渔", "21": "煤炭", "22": "基础化工", "23": "钢铁", "24": "有色金属",
    "25": "建筑材料", "26": "机械设备", "27": "电子", "28": "汽车", "31": "汽车",
    "32": "通信", "33": "家用电器", "34": "食品饮料", "35": "纺织服饰",
    "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "44": "非银金融", "45": "商贸零售", "46": "社会服务",
    "47": "计算机", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工",
    "71": "计算机", "72": "传媒", "73": "通信", "74": "煤炭", "75": "石油石化",
    "76": "环保", "77": "美容护理",
}

EM_IND_TO_SW2 = {
    "中药": "中药Ⅱ", "互联网服务": "IT服务Ⅱ", "交运物流": "物流", "保险": "保险Ⅱ",
    "公用事业": "电力", "券商信托": "证券Ⅱ", "证券": "证券Ⅱ", "化工行业": "化学制品",
    "化纤行业": "化学纤维", "医疗行业": "医疗服务", "医药制造": "化学制药",
    "商业百货": "一般零售", "家用轻工": "家居用品", "工程建设": "基础建设",
    "房地产": "房地产开发", "文化传媒": "广告营销", "文教休闲": "教育",
    "旅游酒店": "旅游及景区", "有色金属": "工业金属", "机械行业": "通用设备",
    "材料行业": "非金属材料Ⅱ", "水泥建材": "水泥", "汽车整车": "乘用车",
    "汽车行业": "汽车零部件", "煤炭行业": "煤炭开采", "燃气": "燃气Ⅱ",
    "物流行业": "物流", "环保行业": "环境治理", "珠宝首饰": "饰品",
    "电力行业": "电力", "电子元件": "元件", "电源设备": "电池",
    "石油行业": "油气开采Ⅱ", "美容护理": "化妆品", "航天航空": "航空装备Ⅱ",
    "输配电气": "电网设备", "通讯行业": "通信设备", "银行": "银行",
    "银行Ⅱ": "银行", "食品饮料": "食品加工",
}

# Symmetric sector-neutral US cross-asset price ticker mapping (price-only, zero single-sector bias)
SW1_TO_US_PROXY = {
    "电子": ("sectors/SMH.parquet", "sectors/XLK.parquet"),
    "通信": ("sectors/XLK.parquet", "benchmarks/QQQ.parquet"),
    "计算机": ("sectors/XLK.parquet", "benchmarks/QQQ.parquet"),
    "传媒": ("benchmarks/QQQ.parquet", "sectors/XLK.parquet"),
    "电力设备": ("sectors/TAN.parquet", "sectors/XLI.parquet"),
    "有色金属": ("sectors/COPX.parquet", "commodities/HG_F.parquet"),
    "煤炭": ("sectors/XLE.parquet", "commodities/CL_F.parquet"),
    "石油石化": ("sectors/XLE.parquet", "commodities/CL_F.parquet"),
    "基础化工": ("sectors/XLB.parquet", "sectors/XLE.parquet"),
    "钢铁": ("sectors/XLB.parquet", "commodities/HG_F.parquet"),
    "建筑材料": ("sectors/XLB.parquet", "sectors/XLI.parquet"),
    "机械设备": ("sectors/XLI.parquet", "benchmarks/SPY.parquet"),
    "国防军工": ("sectors/XLI.parquet", "benchmarks/SPY.parquet"),
    "建筑装饰": ("sectors/XLI.parquet", "benchmarks/SPY.parquet"),
    "交通运输": ("sectors/XLI.parquet", "benchmarks/SPY.parquet"),
    "环保": ("sectors/XLI.parquet", "sectors/XLU.parquet"),
    "公用事业": ("sectors/XLU.parquet", "benchmarks/SPY.parquet"),
    "医药生物": ("sectors/XLV.parquet", "sectors/XBI.parquet"),
    "食品饮料": ("sectors/XLP.parquet", "benchmarks/SPY.parquet"),
    "家用电器": ("sectors/XLY.parquet", "benchmarks/SPY.parquet"),
    "汽车": ("sectors/XLY.parquet", "sectors/DRIV.parquet"),
    "商贸零售": ("sectors/XLY.parquet", "sectors/XLP.parquet"),
    "社会服务": ("sectors/XLY.parquet", "benchmarks/SPY.parquet"),
    "美容护理": ("sectors/XLP.parquet", "sectors/XLY.parquet"),
    "纺织服饰": ("sectors/XLY.parquet", "sectors/XLP.parquet"),
    "轻工制造": ("sectors/XLY.parquet", "sectors/XLB.parquet"),
    "农林牧渔": ("sectors/DBA.parquet", "sectors/XLP.parquet"),
    "银行": ("sectors/XLF.parquet", "benchmarks/SPY.parquet"),
    "非银金融": ("sectors/XLF.parquet", "benchmarks/SPY.parquet"),
    "房地产": ("sectors/XLRE.parquet", "benchmarks/SPY.parquet"),
    "综合": ("benchmarks/SPY.parquet", "benchmarks/QQQ.parquet"),
}

EUPHORIA_RE = re.compile(
    r"(翻倍|起飞|目标|暴涨|牛市|龙头|千亿|万亿|涨停|连板|主升浪|大牛|必涨|锁仓|不卖|格局|爆赚|买爆|起爆|妖股|十倍)"
)
RE_DETENTION_CASE = re.compile(
    r"被留置|留置调查|留置.*公告|立案调查|立案告知书|中国证监会立案|涉嫌.*违法违规|重大违法强制退市"
)
RE_DETENTION_CLEAR = re.compile(r"解除留置|立案调查.*(结束|结案|完毕)|不予立案")
RE_DELIST_WARN = re.compile(
    r"实施退市风险警示|实施其他风险警示|被实施.*风险警示|即将被实施.*风险警示|可能被实施.*风险警示|终止上市风险提示|暂停上市风险提示|退市风险"
)
RE_DELIST_CLEAR = re.compile(r"撤销.*风险警示|申请撤销|争取撤销")


def assert_hygiene_and_rss(limit_mb: float = 1800.0, tag: str = "") -> float:
    for mod in ("akshare", "yfinance"):
        assert mod not in sys.modules, f"Forbidden import detected: {mod}"
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    if rss >= limit_mb:
        gc.collect()
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    assert rss < limit_mb, f"RSS exceeded at [{tag}]: {rss:.1f} MB >= {limit_mb:.1f} MB"
    return round(rss, 1)


def norm_code6(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split(".").str[0].str.strip().str.zfill(6)


def date_to_int(s: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(s, errors="coerce")
    vals = (
        dt.dt.year.fillna(0).astype(np.int32) * 10000
        + dt.dt.month.fillna(0).astype(np.int32) * 100
        + dt.dt.day.fillna(0).astype(np.int32)
    )
    return vals.to_numpy(dtype=np.int32)


class FlatAsofStore:
    """Compact contiguous as-of lookup store (<30 MB RAM)."""

    def __init__(
        self,
        avail_int: np.ndarray,
        mat: np.ndarray,
        cols: list[str],
        slices: dict[str, list[int]],
        default_avail_int: np.ndarray | None = None,
    ):
        self.avail_int = avail_int
        self.mat = mat
        self.cols = cols
        self.col_to_j = {c: j for j, c in enumerate(cols)}
        self.slices = slices
        self.default_avail_int = default_avail_int

    def lookup(self, code6: str, kd_int: np.ndarray, out_cols: list[str], fill_zero: bool = False) -> dict[str, np.ndarray]:
        n = len(kd_int)
        sl = self.slices.get(code6)
        out: dict[str, np.ndarray] = {}
        if sl is None or sl[1] <= sl[0]:
            for c in out_cols:
                out[c] = np.zeros(n, dtype=np.float32) if fill_zero else np.full(n, np.nan, dtype=np.float32)
            av_out = np.zeros(n, dtype=np.int32)
            if self.default_avail_int is not None and len(self.default_avail_int) > 0:
                idx_d = np.searchsorted(self.default_avail_int, kd_int, side="right") - 1
                v_d = idx_d >= 0
                if v_d.any():
                    av_out[v_d] = self.default_avail_int[idx_d[v_d]]
            out["_avail_int"] = av_out
            return out
        s0, s1 = sl[0], sl[1]
        av = self.avail_int[s0:s1]
        idx = np.searchsorted(av, kd_int, side="right") - 1
        valid = idx >= 0
        g_idx = s0 + idx[valid]
        for c in out_cols:
            arr = np.zeros(n, dtype=np.float32) if fill_zero else np.full(n, np.nan, dtype=np.float32)
            j = self.col_to_j.get(c, -1)
            if j >= 0 and valid.any():
                arr[valid] = self.mat[g_idx, j]
            out[c] = arr
        av_out = np.zeros(n, dtype=np.int32)
        if valid.any():
            av_out[valid] = self.avail_int[g_idx]
        out["_avail_int"] = av_out
        return out

    @classmethod
    def from_map(
        cls,
        src_map: dict[str, dict[str, np.ndarray]],
        avail_key: str,
        cols: list[str],
        default_avail: np.ndarray | None = None,
    ) -> "FlatAsofStore":
        tot = sum(len(d[avail_key]) for d in src_map.values())
        avail_int = np.empty(tot, dtype=np.int32)
        mat = np.empty((tot, len(cols)), dtype=np.float32)
        slices: dict[str, list[int]] = {}
        pos = 0
        for c6, d in src_map.items():
            m = len(d[avail_key])
            avail_int[pos : pos + m] = d[avail_key]
            for j, c in enumerate(cols):
                mat[pos : pos + m, j] = d[c]
            slices[c6] = [pos, pos + m]
            pos += m
        return cls(avail_int, mat, cols, slices, default_avail_int=default_avail)


def load_stock_names() -> dict[str, str]:
    """Load complete Chinese stock names mapping code6 -> name."""
    names: dict[str, str] = {}
    ob_path = PATCH_DIR / "_cache_org_basicinfo.parquet"
    if ob_path.exists():
        ob = pd.read_parquet(ob_path, columns=["code", "SECURITY_NAME_ABBR"])
        for c, nm in zip(norm_code6(ob["code"]), ob["SECURITY_NAME_ABBR"]):
            if pd.notna(nm) and str(nm).strip():
                names[str(c)] = str(nm).strip()
    if TODAY_FEAT_PARQ.exists():
        tf = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name"])
        for c, nm in zip(norm_code6(tf["c6"]), tf["name"]):
            if pd.notna(nm) and str(nm).strip():
                names[str(c)] = str(nm).strip()
    return names


def load_exchange_dates(cutoff_date: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (dates_all >= 2015-01-05, dates_trade >= 2016-01-04) strictly <= cutoff_date."""
    tbl = pq.read_table(CNDB_DIR / "a_daily.parquet", columns=["date"])
    uniq = pd.to_datetime(tbl["date"].unique().to_pandas()).dt.strftime("%Y-%m-%d").tolist()
    del tbl
    gc.collect()
    dates = np.array(sorted(set(uniq)), dtype=object)
    if cutoff_date:
        dates = dates[dates <= cutoff_date]
    return dates[dates >= "2015-01-05"], dates[dates >= "2016-01-04"]


def load_sw2021_map(cutoff_date: str | None) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Causal per-code6 arrays (start_int, sw1_arr, sw2_arr, sw3_arr) strictly <= cutoff_date."""
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw["code6"] = norm_code6(sw["code"])
    sw["start_str"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    if cutoff_date:
        sw = sw[sw["start_str"] <= cutoff_date].copy()
    sw["start_int"] = date_to_int(sw["start_str"])
    ic_arr = sw["industry_code"].fillna("").astype(str).tolist()
    s1_raw, s2_raw, s3_raw = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["sw3"].tolist()
    s1_c, s2_c, s3_c = [], [], []
    for ic, s1, s2, s3 in zip(ic_arr, s1_raw, s2_raw, s3_raw):
        v1 = str(s1).strip() if (pd.notna(s1) and str(s1).strip()) else SW2014_P4.get(ic[:4], SW_P2.get(ic[:2], "未知"))
        v2 = str(s2).strip() if (pd.notna(s2) and str(s2).strip()) else v1
        v3 = str(s3).strip() if (pd.notna(s3) and str(s3).strip()) else v2
        s1_c.append(v1)
        s2_c.append(v2)
        s3_c.append(v3)
    sw["sw1_eff"], sw["sw2_eff"], sw["sw3_eff"] = s1_c, s2_c, s3_c
    sw = sw.sort_values(["code6", "start_int"]).drop_duplicates(["code6", "start_int"], keep="last")
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, g in sw.groupby("code6", sort=False):
        out[str(c6)] = (
            g["start_int"].to_numpy(dtype=np.int32),
            g["sw1_eff"].to_numpy(dtype=object),
            g["sw2_eff"].to_numpy(dtype=object),
            g["sw3_eff"].to_numpy(dtype=object),
        )
    del sw
    gc.collect()
    return out


def load_top50_pm_store(cutoff_date: str | None) -> FlatAsofStore:
    """Strictly causal prev_year_top50_pit uniform Top-10 holdings consensus store (zero financials)."""
    pm_cols = [
        "fund_code", "year", "quarter", "report_date", "pit_avail_date",
        "rank_in_fund", "stock_code", "is_ashare", "nav_weight_pct", "shares_wan",
        "is_new_entry", "shares_qoq_pct", "weight_chg_pp", "is_heavy_add",
    ]
    pm_main = pd.read_parquet(DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet", columns=pm_cols)
    pm_aux = pd.read_parquet(PM_DIR / "aux_2015_pm_holdings_pit.parquet", columns=pm_cols)
    pm = pd.concat([pm_main, pm_aux], ignore_index=True)
    del pm_main, pm_aux
    pm["pit_avail_date"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        pm = pm[pm["pit_avail_date"] <= cutoff_date].copy()
    pm = pm[pm["is_ashare"].astype(bool)].copy()
    pm["code6"] = norm_code6(pm["stock_code"])
    pm["fund_code"] = pm["fund_code"].astype(str).str.strip().str.zfill(6)
    pm["q_num"] = pm["quarter"].str.slice(-1).astype(np.int32)
    pm["q_idx"] = pm["year"].astype(np.int32) * 4 + pm["q_num"]
    pm["avail_int"] = date_to_int(pm["pit_avail_date"])
    pm = pm.sort_values(["q_idx", "fund_code", "code6", "rank_in_fund"]).drop_duplicates(
        ["q_idx", "fund_code", "code6"], keep="first"
    )

    r_main = pd.read_parquet(DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet", columns=["year", "fund_code"])
    r_aux = pd.read_parquet(PM_DIR / "aux_2015_top50_pm_roster.parquet", columns=["year", "fund_code"])
    roster_df = pd.concat([r_aux, r_main], ignore_index=True)
    roster_by_yr = {
        int(y): set(g["fund_code"].astype(str).str.strip().str.zfill(6))
        for y, g in roster_df.groupby("year")
    }
    del r_main, r_aux, roster_df

    pm_cal = pm[["q_idx", "year", "avail_int"]].drop_duplicates("q_idx").sort_values(["avail_int", "q_idx"])
    pm_q_list = pm_cal["q_idx"].to_numpy(dtype=np.int32)
    pm_avail_list = pm_cal["avail_int"].to_numpy(dtype=np.int32)

    holdings_by_qf: dict[tuple[int, str], dict[str, tuple[float, float, float, float, int, int]]] = {}
    for (qi, fc_id), g in pm.groupby(["q_idx", "fund_code"], sort=False):
        d_stock = {}
        for c6, wt, sh, wchg, sqoq, ine, iha in zip(
            g["code6"], g["nav_weight_pct"], g["shares_wan"],
            g["weight_chg_pp"], g["shares_qoq_pct"], g["is_new_entry"], g["is_heavy_add"]
        ):
            d_stock[c6] = (
                float(wt) if np.isfinite(wt) else 0.0,
                float(sh) if np.isfinite(sh) else 0.0,
                float(wchg) if np.isfinite(wchg) else np.nan,
                float(sqoq) if np.isfinite(sqoq) else np.nan,
                int(bool(ine)),
                int(bool(iha)),
            )
        holdings_by_qf[(int(qi), str(fc_id))] = d_stock
    del pm
    gc.collect()

    q_stock_stats: dict[int, dict[str, tuple[float, ...]]] = {}
    for qi in pm_q_list:
        yr = int((qi - 1) // 4)
        if yr < 2015:
            continue
        roster_prev = roster_by_yr.get(2015 if yr == 2015 else yr - 1, set())
        stocks_act: set[str] = set()
        for f in roster_prev:
            if (int(qi), f) in holdings_by_qf:
                stocks_act.update(holdings_by_qf[(int(qi), f)].keys())
            if (int(qi - 1), f) in holdings_by_qf:
                stocks_act.update(holdings_by_qf[(int(qi - 1), f)].keys())
        stats_q: dict[str, tuple[float, ...]] = {}
        for c6 in stocks_act:
            cnt = prev_cnt = red_cnt = add_cnt = new_cnt = hvy_cnt = 0
            wt_sum = wt_chg_f = 0.0
            for f in roster_prev:
                cur = holdings_by_qf.get((int(qi), f), {}).get(c6)
                prv = holdings_by_qf.get((int(qi - 1), f), {}).get(c6)
                if prv is not None:
                    prev_cnt += 1
                if cur is not None:
                    cnt += 1
                    wt, sh, _, sqoq, ine, iha = cur
                    wt_sum += wt
                    if prv is not None:
                        p_wt, p_sh, _, _, _, _ = prv
                        wt_chg_f += (wt - p_wt)
                        if (p_sh > 0 and sh < p_sh - 1e-6) or (np.isfinite(sqoq) and sqoq < -0.5):
                            red_cnt += 1
                        elif (p_sh > 0 and sh > p_sh + 1e-6) or (np.isfinite(sqoq) and sqoq > 0.5):
                            add_cnt += 1
                    else:
                        wt_chg_f += wt
                        new_cnt += 1
                        add_cnt += 1
                    if iha:
                        hvy_cnt += 1
                elif prv is not None:
                    p_wt, _, _, _, _, _ = prv
                    wt_chg_f -= p_wt
                    red_cnt += 1
            stats_q[c6] = (
                float(cnt), float(wt_sum), float(wt_chg_f),
                float(red_cnt - add_cnt), float(new_cnt), float(hvy_cnt), float(cnt - prev_cnt),
            )
        q_stock_stats[int(qi)] = stats_q
    del holdings_by_qf
    gc.collect()

    pm_q_keep = [int(q) for q in pm_q_list if int((q - 1) // 4) >= 2016]
    pm_av_keep = [int(a) for q, a in zip(pm_q_list, pm_avail_list) if int((q - 1) // 4) >= 2016]
    all_codes = sorted({c for dq in q_stock_stats.values() for c in dq.keys()})
    avail_arr = np.array(pm_av_keep, dtype=np.int32)
    nq = len(pm_q_keep)
    pm_cols_out = [
        "pm_cnt", "pm_wt_sum", "pm_wt_chg_pp", "pm_net_reduce_cnt",
        "pm_new_cnt", "pm_heavy_add_cnt", "pm_cnt_qoq", "pm_prev4q_max", "pm_is_fresh_face",
    ]
    pm_map: dict[str, dict[str, np.ndarray]] = {}
    for c6 in all_codes:
        cnt_a = np.zeros(nq, dtype=np.float32)
        wt_a = np.zeros(nq, dtype=np.float32)
        wchg_a = np.zeros(nq, dtype=np.float32)
        nred_a = np.zeros(nq, dtype=np.float32)
        new_a = np.zeros(nq, dtype=np.float32)
        hvy_a = np.zeros(nq, dtype=np.float32)
        qoq_a = np.zeros(nq, dtype=np.float32)
        p4_a = np.zeros(nq, dtype=np.float32)
        for j, qi in enumerate(pm_q_keep):
            tup = q_stock_stats[qi].get(c6)
            if tup is not None:
                cnt_a[j], wt_a[j], wchg_a[j], nred_a[j], new_a[j], hvy_a[j], qoq_a[j] = tup
            p4_vals = [float(q_stock_stats.get(int(qi) - k, {}).get(c6, (0.0,))[0]) for k in range(1, 5)]
            p4_a[j] = np.float32(max(p4_vals) if p4_vals else 0.0)
        fresh_a = ((cnt_a >= 1.0) & (p4_a <= 0.0)).astype(np.float32)
        pm_map[c6] = {
            "avail_int": avail_arr,
            "pm_cnt": cnt_a, "pm_wt_sum": wt_a, "pm_wt_chg_pp": wchg_a,
            "pm_net_reduce_cnt": nred_a, "pm_new_cnt": new_a, "pm_heavy_add_cnt": hvy_a,
            "pm_cnt_qoq": qoq_a, "pm_prev4q_max": p4_a, "pm_is_fresh_face": fresh_a,
        }
    return FlatAsofStore.from_map(pm_map, "avail_int", pm_cols_out, default_avail=avail_arr)


def load_us_cross_asset_by_sw1(dates_all: np.ndarray, cutoff_date: str | None) -> dict[str, dict[str, np.ndarray]]:
    """Load strictly causal US cross-asset 20d/60d price momentum (date_us < T_cn) mapped symmetrically by SW1."""
    unique_files = sorted({fp for pair in SW1_TO_US_PROXY.values() for fp in pair})
    proxy_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rel in unique_files:
        df = pd.read_parquet(USDB_DIR / rel)
        idx_dt = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d")
        s = pd.Series(df["adj_close"].to_numpy(dtype=np.float64), index=idx_dt)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if cutoff_date:
            s = s[s.index < cutoff_date]
        r20 = (s / s.shift(20) - 1.0).to_numpy(dtype=np.float64)
        ab20 = (s > s.rolling(20, min_periods=15).mean()).astype(np.float64).to_numpy()
        d_arr = s.index.to_numpy("<U10")
        # Strictly causal shift: on CN date T, find last US date strictly < T
        cn_arr = dates_all.astype("<U10")
        pos = np.searchsorted(d_arr, cn_arr, side="left") - 1
        ok = pos >= 0
        out_r20 = np.zeros(len(cn_arr), dtype=np.float32)
        out_ab20 = np.zeros(len(cn_arr), dtype=np.float32)
        if ok.any():
            v_r20 = r20[pos[ok]]
            v_ab = ab20[pos[ok]]
            out_r20[ok] = np.where(np.isfinite(v_r20), v_r20, 0.0).astype(np.float32)
            out_ab20[ok] = np.where(np.isfinite(v_ab), v_ab, 0.0).astype(np.float32)
        proxy_series[rel] = (out_r20, out_ab20)

    out_by_sw1: dict[str, dict[str, np.ndarray]] = {}
    for sw1, (f1, f2) in SW1_TO_US_PROXY.items():
        r1, a1 = proxy_series[f1]
        r2, a2 = proxy_series[f2]
        out_by_sw1[sw1] = {
            "us_r20": (0.65 * r1 + 0.35 * r2).astype(np.float32),
            "us_ab20": (0.65 * a1 + 0.35 * a2).astype(np.float32),
        }
    return out_by_sw1
