#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_zflib_core.py — Core Pure Zero-Financial PIT Data Hub & V3.3 Gene Extractor.
100% Zero Financials, Zero Valuations (PE/PB/PS/ROE), Zero Preannouncements,
Zero Mutual Fund Quarterly Holdings (top50_pm / a_fund_holdings), Zero yfinance (D12).
Supports strict `end_cutoff` physical truncation parity and low Peak RSS (<1500 MB).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import resource
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
V3_DEPS = DATA_DIR / "v3_deps"
LIB_DIR = Path(__file__).resolve().parent

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
BJ_PARQ = DATA_DIR / "cn_hk_price_db/bj_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"  # ONLY isST & float_mv_yi
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
SW_PARQ = V3_DEPS / "sw_2021_pit_clean.parquet"
SW_CODE_XLS = SIM / "backtest/2026-10-08-sector/sw_code.xls"
CSRC_PIT_CSV = DATA_DIR / "csrc_industry_pit_clean.csv"
PB_PARQ = V3_DEPS / "policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = V3_DEPS / "w1b_daily_pit_panel_2016_2026.parquet"
DMP_V2_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
CSI300_TR3_PARQ = SIM / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
US_ALL_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"
US_SPY_PARQ = DATA_DIR / "us_price_db/benchmarks/SPY.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
ETF_PARQ = SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet"

BJ_OPEN_DATE = "2021-11-15"
BJ_MAX_DATE = "2026-09-08"

BANNED_COL_RE = re.compile(
    r"(?:^|_)(?:pb|pe|ps|pcf|peg|roe|roa|eps|bps|ebitda|preann|earn|profit|revenue|rev_pct|"
    r"gross_margin|mainop_pct|fund_pct|fund_hold|top50_pm|pm50|pm_prev|fh_pct|fh_crowded|nav_weight|erp|div_yield)(?:_|$)",
    re.IGNORECASE,
)
STRICT_NO_INST_CNT_RE = re.compile(
    r"(?:^|_)(?:fund_cnt|pm_hold|pm_new|pm_heavy|pm_prev4q|fh_sweet|d11_)(?:_|$)",
    re.IGNORECASE,
)

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC_TUP = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC_TUP = ("回复", "取消", "撤销", "解除", "不予")

US_CHAINS_S4: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}

US_BASKETS: dict[str, list[str]] = {
    "US_AI_SEMI": ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE", "FN", "SMCI"],
    "US_CLOUD_SW": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "ORCL", "CRM", "PLTR", "CRWD", "PANW"],
    "US_DC_POWER": ["VRT", "ETN", "PWR", "GE", "CEG", "VST"],
    "US_ENERGY": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG"],
    "US_MAT": ["FCX", "NEM", "AA", "ALB", "SQM"],
    "US_PHARMA": ["LLY", "NVO", "AMGN", "GILD", "REGN", "TMO", "DHR", "ISRG", "ABBV"],
    "US_FIN": ["JPM", "GS", "MS", "BLK", "SCHW", "BAC"],
    "US_IND_DEF": ["LMT", "RTX", "NOC", "BA", "CAT", "DE"],
    "US_EV": ["TSLA", "ALB", "SQM"],
}

SW1_US_BASKET = {
    "电子": "US_AI_SEMI", "通信": "US_AI_SEMI", "计算机": "US_CLOUD_SW", "传媒": "US_CLOUD_SW",
    "电力设备": "US_DC_POWER", "机械设备": "US_IND_DEF", "国防军工": "US_IND_DEF",
    "汽车": "US_EV", "医药生物": "US_PHARMA", "石油石化": "US_ENERGY", "煤炭": "US_ENERGY",
    "有色金属": "US_MAT", "基础化工": "US_MAT", "银行": "US_FIN", "非银金融": "US_FIN",
}

SW2_TO_ETF = {
    "半导体": "512480", "消费电子": "159732", "元件": "515260", "光学光电子": "515260",
    "其他电子Ⅱ": "515260", "电子化学品Ⅱ": "516710", "通信设备": "515880", "通信服务": "515050",
    "计算机设备": "512720", "IT服务Ⅱ": "512720", "软件开发": "515230", "广告营销": "512980",
    "影视院线": "516620", "出版": "512980", "游戏Ⅱ": "159869", "数字媒体": "512980",
    "通用设备": "159667", "专用设备": "516320", "自动化设备": "562500", "工程机械": "560280",
    "轨交设备Ⅱ": "516320", "航空装备Ⅱ": "159638", "航天装备Ⅱ": "159638", "航海装备Ⅱ": "512660",
    "地面兵装Ⅱ": "512660", "军工电子Ⅱ": "512660", "汽车零部件": "516110", "乘用车": "515030",
    "商用车": "516110", "电池": "159755", "光伏设备": "515790", "风电设备": "516160",
    "电网设备": "159326", "其他电源设备Ⅱ": "159566", "电机Ⅱ": "562500", "电力": "159611",
    "燃气Ⅱ": "561360", "工业金属": "560860", "贵金属": "517520", "小金属": "516150",
    "能源金属": "512400", "金属新材料": "516710", "非金属材料Ⅱ": "516710", "煤炭开采": "515220",
    "焦炭Ⅱ": "515220", "普钢": "515210", "特钢Ⅱ": "515210", "油气开采Ⅱ": "561360",
    "油服工程": "561360", "炼化及贸易": "561360", "化学原料": "516020", "化学制品": "516020",
    "化学纤维": "516020", "塑料": "516020", "橡胶": "516020", "农化制品": "516020",
    "装修建材": "159745", "水泥": "159745", "玻璃玻纤": "159745", "房地产开发": "512200",
    "基础建设": "516950", "专业工程": "516950", "环境治理": "512580", "环保设备Ⅱ": "512580",
    "物流": "516910", "航运港口": "561320", "航空机场": "561320", "白酒Ⅱ": "512690",
    "饮料乳品": "515170", "休闲食品": "515170", "食品加工": "515170", "一般零售": "159928",
    "白色家电": "159996", "黑色家电": "159996", "小家电": "159996", "家居用品": "515730",
    "造纸": "159928", "纺织制造": "159928", "服装家纺": "159928", "证券Ⅱ": "512000",
    "保险Ⅱ": "512070", "国有大型银行Ⅱ": "512800", "股份制银行Ⅱ": "512800",
    "化学制药": "512010", "生物制品": "159992", "医疗器械": "159883", "中药Ⅱ": "560080",
    "医疗服务": "512170", "养殖业": "159865", "种植业": "159825", "饲料": "159865",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def assert_zero_fin_compliance(cols_or_df: pd.DataFrame | list[str] | set[str], allow_inst_holdings: bool = False) -> None:
    """Code-level hard enforcement: zero financials, zero valuations, zero preann (and optional whitelisted inst-cnt)."""
    assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported"
    cols = list(cols_or_df.columns) if isinstance(cols_or_df, pd.DataFrame) else list(cols_or_df)
    violations = [c for c in cols if BANNED_COL_RE.search(str(c))]
    if not allow_inst_holdings:
        violations.extend([c for c in cols if STRICT_NO_INST_CNT_RE.search(str(c)) and c not in violations])
    if violations:
        raise ValueError(f"ZERO-FIN COMPLIANCE VIOLATION: banned columns detected -> {violations}")


def map_sw_to_us_chain_s4(sw1: str, sw2: str) -> int:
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


def classify_board_id(ticker: str) -> int:
    if ticker.endswith(".BJ"):
        return 4
    c = ticker[:6]
    if c.startswith(("688", "689")):
        return 3
    if c.startswith(("300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return (np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0).astype(np.float32)


def roll_mean(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, t_len + 1) - win)
    hi = np.arange(1, t_len + 1)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        sc = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(sc >= mp, (cs_v[hi] - cs_v[lo]) / np.maximum(sc, 1), np.nan).astype(np.float32)
    return out


def roll_sum(mat: np.ndarray, win: int) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, t_len + 1) - win)
    hi = np.arange(1, t_len + 1)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        out[:, c0:c1] = np.where((cs_c[hi] - cs_c[lo]) > 0, cs_v[hi] - cs_v[lo], np.nan).astype(np.float32)
    return out


def roll_max(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=mp).max().to_numpy(np.float32)
    return out


def roll_min(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=mp).min().to_numpy(np.float32)
    return out


def ffill_chunked(mat: np.ndarray, limit: int | None = None) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.empty((t_len, n_stk), dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).ffill(limit=limit).to_numpy(np.float32)
    return out


def _cs_rank_pct(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti])
        cnt = int(ok.sum())
        if cnt < 10:
            continue
        out[ti, ok] = ((rankdata(mat[ti, ok].astype(np.float64), method="average") - 0.5) / float(cnt)).astype(np.float32)
    return out


def _within_group_rank_pct(mat: np.ndarray, grp: np.ndarray, mask: np.ndarray, unk_id: int) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti]) & (grp[ti] != unk_id) & (grp[ti] >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        g = grp[ti, idx]
        v = mat[ti, idx].astype(np.float64)
        order = np.lexsort((v, g))
        gs, vs = g[order], v[order]
        brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
        starts, ends = np.r_[0, brk], np.r_[brk, len(gs)]
        r_sorted = np.full(len(gs), 0.5, dtype=np.float64)
        for st, en in zip(starts, ends):
            m = en - st
            if m <= 1:
                continue
            rk = np.arange(m, dtype=np.float64)
            i = 0
            while i < m:
                j = i + 1
                while j < m and vs[st + j] == vs[st + i]:
                    j += 1
                if j - i > 1:
                    rk[i:j] = 0.5 * (i + j - 1)
                i = j
            r_sorted[st:en] = rk / (m - 1)
        out[ti, idx[order]] = r_sorted.astype(np.float32)
    return out


def _load_sw_pit_matrices(dates: np.ndarray, codes: np.ndarray, end_cutoff: str) -> dict[str, Any]:
    T, N = len(dates), len(codes)
    c2j = {str(c): j for j, c in enumerate(codes)}

    code_to_sw2: dict[str, str] = {}
    if SW_CODE_XLS.exists():
        try:
            swc = pd.read_csv(SW_CODE_XLS, sep="\t")
        except Exception:
            swc = pd.read_excel(SW_CODE_XLS)
        for r in swc.itertuples(index=False):
            ic = str(r[0]).strip().zfill(6)
            nm2 = str(r[2]).strip() if len(r) > 2 and pd.notna(r[2]) else ""
            if nm2 and nm2 != "nan":
                code_to_sw2[ic] = nm2

    sw = pd.read_parquet(SW_PARQ, columns=["code", "industry_code", "sw1", "sw2", "start_date"])
    sw["c6"] = sw["code"].astype(str).str[:6].str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["sw2_eff"] = sw["sw2"].where(
        sw["sw2"].notna() & (~sw["sw2"].astype(str).isin(["None", "nan", ""])),
        sw["industry_code"].astype(str).str.zfill(6).map(code_to_sw2),
    )
    sw = sw[sw["c6"].isin(c2j) & (sw["sd"] <= end_cutoff)].sort_values(["c6", "sd"]).reset_index(drop=True)

    sw1_vocab = sorted({str(x) for x in sw["sw1"].dropna() if str(x) not in ("None", "nan", "")} | {"未知"})
    sw2_vocab = sorted({str(x) for x in sw["sw2_eff"].dropna() if str(x) not in ("None", "nan", "")} | {"未知"})
    sw1_to_id = {nm: i for i, nm in enumerate(sw1_vocab)}
    sw2_to_id = {nm: i for i, nm in enumerate(sw2_vocab)}
    unk1, unk2 = sw1_to_id["未知"], sw2_to_id["未知"]

    sw1_mat = np.full((T, N), unk1, dtype=np.int16)
    sw2_mat = np.full((T, N), unk2, dtype=np.int16)
    for c6, grp in sw.groupby("c6", sort=False):
        j = c2j[str(c6)]
        evs = []
        for r in grp.itertuples(index=False):
            ti_s = int(np.searchsorted(dates, r.sd, side="left"))
            if ti_s < T:
                s1v = sw1_to_id.get(str(r.sw1), unk1)
                s2v = sw2_to_id.get(str(r.sw2_eff), unk2)
                evs.append((ti_s, s1v, s2v))
        for k_idx, (ti_s, s1v, s2v) in enumerate(evs):
            hi_ti = evs[k_idx + 1][0] if k_idx + 1 < len(evs) else T
            sw1_mat[ti_s:hi_ti, j] = s1v
            sw2_mat[ti_s:hi_ti, j] = s2v

    # CSRC industry PIT clean fallback tag (compact int16 id instead of object array)
    csrc_names: list[str] = ["UNK"]
    csrc_to_id: dict[str, int] = {"UNK": 0}
    csrc_id = np.zeros((T, N), dtype=np.int16)
    if CSRC_PIT_CSV.exists():
        csrc = pd.read_csv(CSRC_PIT_CSV, usecols=["sec_code", "industry", "start_date"], dtype=str).fillna("")
        csrc["c6"] = csrc["sec_code"].str.strip().str.zfill(6)
        csrc["sd"] = csrc["start_date"].str[:10]
        csrc = csrc[csrc["c6"].isin(c2j) & (csrc["sd"] <= end_cutoff) & (csrc["industry"] != "")].sort_values(["c6", "sd"])
        for c6, grp in csrc.groupby("c6", sort=False):
            j = c2j[str(c6)]
            evs = [(int(np.searchsorted(dates, r.sd, side="left")), str(r.industry)[:3]) for r in grp.itertuples(index=False)]
            for k_idx, (ti_s, ind3) in enumerate(evs):
                if ti_s < T:
                    cid = csrc_to_id.get(ind3)
                    if cid is None:
                        cid = len(csrc_names)
                        csrc_to_id[ind3] = cid
                        csrc_names.append(ind3)
                    hi_ti = evs[k_idx + 1][0] if k_idx + 1 < len(evs) else T
                    csrc_id[ti_s:hi_ti, j] = cid

    return {
        "sw1": sw1_mat, "sw2": sw2_mat,
        "sw1_names": sw1_vocab, "sw2_names": sw2_vocab,
        "unk1": unk1, "unk2": unk2,
        "csrc_id": csrc_id, "csrc_names": csrc_names,
    }


def _load_us_chain_matrices(dates: np.ndarray, end_cutoff: str) -> dict[str, Any]:
    """Load strictly causal US chains (us_date < a_date) from local us_price_db without yfinance."""
    t_ev = len(dates)
    min_d = str(pd.Timestamp(str(dates[0])) - pd.Timedelta(days=140))[:10]
    chain_tks = sorted({t for lst in US_CHAINS_S4.values() for t in lst} | {t for lst in US_BASKETS.values() for t in lst})

    frames = []
    if US_ALL_PARQ.exists():
        pf = pq.ParquetFile(US_ALL_PARQ)
        tk_pa = pa.array(chain_tks)
        ts_lo = pa.scalar(pd.Timestamp(min_d), type=pa.timestamp("ns"))
        ts_hi = pa.scalar(pd.Timestamp(end_cutoff), type=pa.timestamp("ns"))
        chunks = []
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
            sub_b = batch.filter(pc.and_(pc.is_in(batch["ticker"], value_set=tk_pa), pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi))))
            if sub_b.num_rows > 0:
                bdf = sub_b.to_pandas()
                bdf["us_dt"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
                chunks.append(bdf[["us_dt", "ticker", "adj_close"]])
        if chunks:
            frames.append(pd.concat(chunks, ignore_index=True))
        del chunks, pf
        pa.default_memory_pool().release_unused()

    if US_SPY_PARQ.exists():
        b = pd.read_parquet(US_SPY_PARQ).reset_index()
        dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
        sdt = pd.to_datetime(b[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
        b = b[(b["us_dt"] >= min_d) & (b["us_dt"] <= end_cutoff)].copy()
        pxc = "adj_close" if "adj_close" in b.columns else "close"
        b["ticker"] = "SPY"
        frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["us_dt", "ticker", "adj_close"])
    del frames

    aligned: dict[str, dict[str, np.ndarray]] = {}
    if not df.empty:
        df = df.sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"], keep="last").reset_index(drop=True)
        for tk, sub in df.groupby("ticker", sort=False):
            sub = sub.sort_values("us_dt").reset_index(drop=True)
            ac_s = pd.to_numeric(sub["adj_close"], errors="coerce")
            r5_s = (ac_s / ac_s.shift(5) - 1.0).to_numpy(np.float32)
            r20_s = (ac_s / ac_s.shift(20) - 1.0).to_numpy(np.float32)
            r60_s = (ac_s / ac_s.shift(60) - 1.0).to_numpy(np.float32)
            u_dates = sub["us_dt"].to_numpy("<U10")
            # Strictly us_date < a_date
            idx_lt = np.searchsorted(u_dates, dates, side="left") - 1
            ok_idx = idx_lt >= 0
            safe_i = np.clip(idx_lt, 0, max(len(u_dates) - 1, 0))
            aligned[str(tk)] = {
                "r5": np.where(ok_idx, r5_s[safe_i], np.nan).astype(np.float32),
                "r20": np.where(ok_idx, r20_s[safe_i], np.nan).astype(np.float32),
                "r60": np.where(ok_idx, r60_s[safe_i], np.nan).astype(np.float32),
            }

    spy_r20 = aligned["SPY"]["r20"] if "SPY" in aligned else np.full(t_ev, np.nan, dtype=np.float32)
    chain_r5 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    chain_r20 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    chain_r60 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    chain_ex20 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    for cid, mbs in US_CHAINS_S4.items():
        m5 = [aligned[t]["r5"] for t in mbs if t in aligned]
        m20 = [aligned[t]["r20"] for t in mbs if t in aligned]
        m60 = [aligned[t]["r60"] for t in mbs if t in aligned]
        with np.errstate(all="ignore"):
            if m5:
                chain_r5[:, cid] = np.nanmean(np.vstack(m5), axis=0).astype(np.float32)
            if m20:
                chain_r20[:, cid] = np.nanmean(np.vstack(m20), axis=0).astype(np.float32)
            if m60:
                chain_r60[:, cid] = np.nanmean(np.vstack(m60), axis=0).astype(np.float32)
        chain_ex20[:, cid] = (chain_r20[:, cid] - spy_r20).astype(np.float32)

    b_names = sorted(US_BASKETS.keys())
    b_r20 = np.full((t_ev, len(b_names)), np.nan, dtype=np.float32)
    for bi, bnm in enumerate(b_names):
        m20 = [aligned[t]["r20"] for t in US_BASKETS[bnm] if t in aligned]
        if m20:
            with np.errstate(all="ignore"):
                b_r20[:, bi] = np.nanmean(np.vstack(m20), axis=0).astype(np.float32)

    return {
        "us_s4_r5": chain_r5, "us_s4_r20": chain_r20, "us_s4_r60": chain_r60, "us_s4_ex20": chain_ex20,
        "spy_r20": spy_r20, "us_basket_names": b_names, "us_basket_r20": b_r20,
    }


def _load_sw2_3layer_heat_matrix(dates: np.ndarray, sw2_names: list[str], end_cutoff: str) -> dict[str, np.ndarray]:
    """Load strictly PIT 3-layer SW2 institutional lead & retail lag heat up to end_cutoff."""
    T, K2 = len(dates), len(sw2_names)
    d2i = {str(d): i for i, d in enumerate(dates)}
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}

    ih = pd.read_parquet(
        HEAT_PARQ,
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "inst_lead_minus_retail_lag_3layer_t1", "broker_report_share_z_60d_t1",
            "retail_lag_pct_rank", "early_inst_golden_flag_t1",
            "mainline_20d_z120", "top3_streak_days_t1",
            "flash_share_5d_t1", "ir_share_5d", "inst_ind_lead_z_t1", "heat_z_20d",
        ],
    )
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= str(dates[0])) & (ih["d"] <= end_cutoff)]

    keys = [
        "k_inst3_t1", "k_br_z60_t1", "k_ret_pct_t1", "k_gold_1d_t1",
        "k_ml_z120", "k_strk_t1", "k_flash_5d_t1", "k_ir_5d", "k_inst_lead_z_t1", "k_heat_z20",
    ]
    mats = {k: np.full((T, K2), np.nan, dtype=np.float32) for k in keys}
    ret_curr = np.full((T, K2), np.nan, dtype=np.float32)

    for r in ih.itertuples(index=False):
        ti = d2i.get(str(r.d), -1)
        ki = s2i.get(str(r.theme_name), -1)
        if ti < 0 or ki < 0:
            continue
        if pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
            mats["k_inst3_t1"][ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
        if pd.notna(r.broker_report_share_z_60d_t1):
            mats["k_br_z60_t1"][ti, ki] = float(r.broker_report_share_z_60d_t1)
        if pd.notna(r.retail_lag_pct_rank):
            ret_curr[ti, ki] = float(r.retail_lag_pct_rank)
        if pd.notna(r.early_inst_golden_flag_t1):
            mats["k_gold_1d_t1"][ti, ki] = float(r.early_inst_golden_flag_t1)
        if pd.notna(r.mainline_20d_z120):
            mats["k_ml_z120"][ti, ki] = float(r.mainline_20d_z120)
        if pd.notna(r.top3_streak_days_t1):
            mats["k_strk_t1"][ti, ki] = float(r.top3_streak_days_t1)
        if pd.notna(r.flash_share_5d_t1):
            mats["k_flash_5d_t1"][ti, ki] = float(r.flash_share_5d_t1)
        if pd.notna(r.ir_share_5d):
            mats["k_ir_5d"][ti, ki] = float(r.ir_share_5d)
        if pd.notna(r.inst_ind_lead_z_t1):
            mats["k_inst_lead_z_t1"][ti, ki] = float(r.inst_ind_lead_z_t1)
        if pd.notna(r.heat_z_20d):
            mats["k_heat_z20"][ti, ki] = float(r.heat_z_20d)
    del ih

    mats["k_ret_pct_t1"][1:] = ret_curr[:-1]
    # Causal forward fill <= 5 days for trailing boundary (e.g. 2026-11-28..2026-12-02)
    for k in keys:
        mats[k] = pd.DataFrame(mats[k]).ffill(limit=5).to_numpy(dtype=np.float32)
    mats["k_gold_20d_t1"] = pd.DataFrame(np.nan_to_num(mats["k_gold_1d_t1"], nan=0.0)).rolling(20, min_periods=1).max().to_numpy(np.float32)
    return mats


def _load_macro_nonfin_panel(dates: np.ndarray, end_cutoff: str) -> dict[str, np.ndarray]:
    """Load strictly non-financial macro, broad index, and W1B LLM policy columns up to end_cutoff."""
    T = len(dates)
    pb_cols = ["date", "csi300_close", "csi1000_close", "chinext_close", "star50_close", "sh_comp_close",
               "v3_score_eod", "etf22_amt_spike", "etf22_wflow_5d", "nt_consec_buy_days_calc"]
    pb = pd.read_parquet(PB_PARQ, columns=[c for c in pb_cols if True])
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb[pb["date"] <= end_cutoff].sort_values("date").drop_duplicates("date")

    w1b_cols = [
        "date", "up_ratio", "w1b_amt_ratio20", "bench_dd_60d", "w1b_bench_dd60_min5d",
        "w1b_v3_max5_eod_or_live", "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d",
        "llm_is_rescue_5d", "llm_is_crackdown_1d", "w1b_dt_converge_ratio",
        "S1_EOD_ge60_w", "S2_4Gate_H60_w",
        "llm_ns_semi_ai_tech_10d", "llm_sc_tech_innovation_support_10d",
        "llm_ns_broker_fintech_10d", "llm_ns_new_energy_bio_10d",
        "llm_ns_cons_re_10d", "llm_ns_micro_neg_10d",
    ]
    w1b = pd.read_parquet(W1B_PARQ, columns=w1b_cols)
    w1b["date"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["date"] <= end_cutoff].sort_values("date").drop_duplicates("date")

    dmp = pd.read_parquet(DMP_V2_PARQ, columns=["date", "csi300_close", "csi1000_close", "chinext_close", "star50_close", "sh_comp_close", "up_ratio", "total_amount_yi", "v3_score_eod"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp[dmp["date"] <= end_cutoff].sort_values("date").drop_duplicates("date")

    cal = pd.DataFrame({"date": [str(d) for d in dates]})
    cal = cal.merge(dmp, on="date", how="left")
    pb_extra = pb[[c for c in pb.columns if c not in ("csi300_close", "csi1000_close", "chinext_close", "star50_close", "sh_comp_close", "v3_score_eod")]]
    cal = cal.merge(pb_extra, on="date", how="left")
    w1b_extra = w1b[[c for c in w1b.columns if c != "up_ratio"]]
    cal = cal.merge(w1b_extra, on="date", how="left")

    # Ensure CSI300 exact parity on latest dates via IDX_5Y_JSON & CSI300_TR3
    c300 = cal["csi300_close"].to_numpy(np.float64)
    if CSI300_TR3_PARQ.exists():
        c3d = pd.read_parquet(CSI300_TR3_PARQ, columns=["date", "csi300_close"])
        c3d["date"] = c3d["date"].astype(str).str[:10]
        c3m = c3d[c3d["date"] <= end_cutoff].set_index("date")["csi300_close"].to_dict()
        for i, ds in enumerate(cal["date"]):
            if not np.isfinite(c300[i]) and ds in c3m:
                c300[i] = float(c3m[ds])
    if IDX_5Y_JSON.exists():
        i5y = json.loads(IDX_5Y_JSON.read_text(encoding="utf-8")).get("sh000300", {})
        for i, ds in enumerate(cal["date"]):
            if ds <= end_cutoff and ds in i5y:
                c300[i] = float(i5y[ds])
    cal["csi300_close"] = pd.Series(c300).ffill().bfill().to_numpy(np.float64)

    for col in cal.columns:
        if col != "date":
            cal[col] = pd.to_numeric(cal[col], errors="coerce").ffill().fillna(0.0)

    c3s = cal["csi300_close"]
    c1ks = cal["csi1000_close"]
    chxs = cal["chinext_close"]
    out = {
        "csi300_c": c3s.to_numpy(np.float64),
        "csi1000_c": c1ks.to_numpy(np.float64),
        "chinext_c": chxs.to_numpy(np.float64),
        "csi300_r1": c3s.pct_change(1).fillna(0.0).to_numpy(np.float32),
        "csi300_r5": c3s.pct_change(5).fillna(0.0).to_numpy(np.float32),
        "csi300_r20": c3s.pct_change(20).fillna(0.0).to_numpy(np.float32),
        "csi300_dd120": (c3s / c3s.rolling(120, min_periods=20).max() - 1.0).fillna(0.0).to_numpy(np.float32),
        "csi1000_r5": c1ks.pct_change(5).fillna(0.0).to_numpy(np.float32),
        "csi1000_r10": c1ks.pct_change(10).fillna(0.0).to_numpy(np.float32),
        "csi1000_dd20": (c1ks / c1ks.rolling(20, min_periods=5).max() - 1.0).fillna(0.0).to_numpy(np.float32),
        "csi1000_vs_ma20": (c1ks / c1ks.rolling(20, min_periods=5).mean() - 1.0).fillna(0.0).to_numpy(np.float32),
        "chinext_vs_ma20": (chxs / chxs.rolling(20, min_periods=5).mean() - 1.0).fillna(0.0).to_numpy(np.float32),
        "chinext_vs_ma60": (chxs / chxs.rolling(60, min_periods=20).mean() - 1.0).fillna(0.0).to_numpy(np.float32),
        "csi300_vs_ma60": (c3s / c3s.rolling(60, min_periods=20).mean() - 1.0).fillna(0.0).to_numpy(np.float32),
    }
    for col in [
        "up_ratio", "total_amount_yi", "v3_score_eod", "etf22_amt_spike", "etf22_wflow_5d",
        "nt_consec_buy_days_calc", "w1b_amt_ratio20", "bench_dd_60d", "w1b_v3_max5_eod_or_live",
        "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d", "llm_is_rescue_5d",
        "llm_is_crackdown_1d", "w1b_dt_converge_ratio", "S1_EOD_ge60_w", "S2_4Gate_H60_w",
        "llm_ns_semi_ai_tech_10d", "llm_sc_tech_innovation_support_10d",
        "llm_ns_broker_fintech_10d", "llm_ns_new_energy_bio_10d",
        "llm_ns_cons_re_10d", "llm_ns_micro_neg_10d",
    ]:
        out[col] = cal[col].to_numpy(np.float32)
    return out


def build_shared_pit_hub(
    start_slice: str = "2020-01-02",
    end_cutoff: str = "2026-12-02",
    include_bj: bool = True,
) -> dict[str, Any]:
    """
    Build unified, memory-lean, strictly PIT zero-financial daily hub (2019-06-01 .. end_cutoff).
    Includes A-share + delisted + BSE 30cm, V3.3 C_sec_lead, sw2_3layer_heat, S5a, US chains,
    severe abnormal volatility headroom, RD049/RD035 ecology, and reg/tox notices.
    """
    t0 = time.time()
    t_cut_d = np.datetime64(start_slice, "D")
    t_end_d = np.datetime64(end_cutoff, "D")
    t_bjo_d = np.datetime64(BJ_OPEN_DATE, "D")
    src_list = [AD_PARQ, DELIST_PARQ] + ([BJ_PARQ] if include_bj else [])

    # Pass 1: streaming scan of ONLY (date, ticker) to construct axes & prior_counts with minimal RSS
    prior_counts: dict[str, int] = {}
    date_set: set[int] = set()
    tk_set: set[str] = set()
    for p in src_list:
        is_bj_file = (p == BJ_PARQ)
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=500_000, columns=["date", "ticker"]):
            dt_d = batch["date"].to_numpy(zero_copy_only=False).astype("datetime64[D]")
            tks = batch["ticker"].to_numpy(zero_copy_only=False)
            if is_bj_file:
                ok_d = (dt_d >= t_bjo_d) & (dt_d <= t_end_d)
                for tk in tks[ok_d]:
                    if classify_board_id(str(tk)) > 0:
                        tk_set.add(str(tk))
                for d_i in np.unique(dt_d[ok_d].view(np.int64)):
                    date_set.add(int(d_i))
            else:
                pre_m = dt_d < t_cut_d
                if pre_m.any():
                    u_pre, cnt_pre = np.unique(tks[pre_m], return_counts=True)
                    for tk, cc in zip(u_pre, cnt_pre):
                        s_tk = str(tk)
                        if classify_board_id(s_tk) > 0:
                            prior_counts[s_tk] = prior_counts.get(s_tk, 0) + int(cc)
                ok_d = (dt_d >= t_cut_d) & (dt_d <= t_end_d)
                if ok_d.any():
                    u_dt = np.unique(dt_d[ok_d].view(np.int64))
                    for d_i in u_dt:
                        date_set.add(int(d_i))
                    for tk in np.unique(tks[ok_d]):
                        s_tk = str(tk)
                        if classify_board_id(s_tk) > 0:
                            tk_set.add(s_tk)
        del pf
        pa.default_memory_pool().release_unused()

    dates_d64 = np.array(sorted(date_set), dtype="int64").view("datetime64[D]")
    dates_i64 = dates_d64.view(np.int64)
    dates = np.array([str(x) for x in dates_d64], dtype="<U10")
    tickers = np.array(sorted(tk_set), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype="<U6")
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    board_id = np.array([classify_board_id(t) for t in tickers], dtype=np.int8)

    open_raw = np.full((T, N), np.nan, dtype=np.float32)
    high_raw = np.full((T, N), np.nan, dtype=np.float32)
    low_raw = np.full((T, N), np.nan, dtype=np.float32)
    close_raw = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    qfq = np.full((T, N), np.nan, dtype=np.float32)
    vol = np.zeros((T, N), dtype=np.float32)
    seen = np.zeros((T, N), dtype=bool)

    cols_2a = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"]
    ts_end = pa.scalar(pd.Timestamp(end_cutoff), type=pa.timestamp("ns"))
    for p in src_list:
        is_bj_file = (p == BJ_PARQ)
        lo_str = BJ_OPEN_DATE if is_bj_file else start_slice
        ts_lo = pa.scalar(pd.Timestamp(lo_str), type=pa.timestamp("ns"))
        pf = pq.ParquetFile(p)
        b_cnt = 0
        for batch in pf.iter_batches(batch_size=50_000, columns=cols_2a):
            b_cnt += 1
            sub_b = batch.filter(pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_end)))
            del batch
            if sub_b.num_rows == 0:
                if b_cnt % 10 == 0:
                    pa.default_memory_pool().release_unused()
                continue
            dt_i = sub_b["date"].to_numpy(zero_copy_only=False).astype("datetime64[D]").view(np.int64)
            t_sub = sub_b["ticker"].to_numpy(zero_copy_only=False).astype(str)
            ti_s = np.searchsorted(dates_i64, dt_i)
            tj_s = np.searchsorted(tickers, t_sub)
            ok = (ti_s < T) & (dates_i64[np.minimum(ti_s, T - 1)] == dt_i) & (tj_s < N) & (tickers[np.minimum(tj_s, N - 1)] == t_sub)
            if not ok.any():
                del sub_b
                continue
            rows = np.flatnonzero(ok)
            ti_k, tj_k = ti_s[ok], tj_s[ok]
            fresh = ~seen[ti_k, tj_k]
            if not fresh.any():
                del sub_b
                continue
            rows, ti_k, tj_k = rows[fresh], ti_k[fresh], tj_k[fresh]
            seen[ti_k, tj_k] = True
            open_raw[ti_k, tj_k] = sub_b["open"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            high_raw[ti_k, tj_k] = sub_b["high"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            low_raw[ti_k, tj_k] = sub_b["low"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            cl_v = sub_b["close"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            close_raw[ti_k, tj_k] = cl_v
            qf_v = sub_b["qfq_factor"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            ac_v = sub_b["adj_close"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            bad_q = ~np.isfinite(qf_v) | (qf_v <= 0)
            qf_v = np.where(bad_q, 1.0, qf_v)
            ac_v = np.where(bad_q, cl_v, ac_v)
            qfq[ti_k, tj_k] = qf_v
            ac[ti_k, tj_k] = ac_v
            vol[ti_k, tj_k] = np.nan_to_num(sub_b["volume"].to_numpy(zero_copy_only=False)[rows].astype(np.float32), nan=0.0)
            del sub_b
            if b_cnt % 6 == 0:
                pa.default_memory_pool().release_unused()
        del pf
        pa.default_memory_pool().release_unused()
    del seen
    gc.collect()
    pa.default_memory_pool().release_unused()

    ht = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    if include_bj:
        bj_cols = (board_id == 4)
        bj_bad = (dates < BJ_OPEN_DATE) | (dates > BJ_MAX_DATE)
        ht[np.ix_(bj_bad, bj_cols)] = False

    days_listed = np.zeros((T, N), dtype=np.int16)
    traded_i = (ht | (np.isfinite(close_raw) & (close_raw > 0))).astype(np.int32)
    for j, tk in enumerate(tickers):
        days_listed[:, j] = np.minimum(32000, prior_counts.get(str(tk), 0) + np.cumsum(traded_i[:, j])).astype(np.int16)
    del traded_i

    ac_ff = np.where(ht & np.isfinite(ac) & (ac > 0), ac, np.nan).astype(np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        ac_ff[:, c0:c1] = pd.DataFrame(ac_ff[:, c0:c1]).ffill().to_numpy(np.float32)

    # STRICTLY load ONLY isST and float_mv_yi from VAL_PARQ using PyArrow + searchsorted
    is_st_i8 = np.full((T, N), -1, dtype=np.int8)
    float_mv = np.full((T, N), np.nan, dtype=np.float32)
    pf_val = pq.ParquetFile(VAL_PARQ)
    vc_cnt = 0
    for batch in pf_val.iter_batches(batch_size=100_000, columns=["date", "ticker", "isST", "float_mv_yi"]):
        vc_cnt += 1
        sub_b = batch.filter(pc.and_(pc.greater_equal(batch["date"], start_slice), pc.less_equal(batch["date"], end_cutoff)))
        del batch
        if sub_b.num_rows == 0:
            continue
        vd_s = sub_b["date"].to_numpy(zero_copy_only=False).astype("<U10")
        vt_s = sub_b["ticker"].to_numpy(zero_copy_only=False).astype(str)
        v_ti = np.searchsorted(dates, vd_s)
        v_tj = np.searchsorted(tickers, vt_s)
        ok_v = (v_ti < T) & (dates[np.minimum(v_ti, T - 1)] == vd_s) & (v_tj < N) & (tickers[np.minimum(v_tj, N - 1)] == vt_s)
        if ok_v.any():
            vii, vjj = v_ti[ok_v], v_tj[ok_v]
            st_arr = sub_b["isST"].to_numpy(zero_copy_only=False)[ok_v]
            fm_arr = sub_b["float_mv_yi"].to_numpy(zero_copy_only=False)[ok_v]
            is_st_i8[vii, vjj] = np.where(np.isfinite(st_arr), (st_arr > 0.5).astype(np.int8), -1)
            float_mv[vii, vjj] = fm_arr.astype(np.float32)
        del sub_b
        if vc_cnt % 8 == 0:
            pa.default_memory_pool().release_unused()
    del pf_val
    pa.default_memory_pool().release_unused()

    is_st = np.zeros((T, N), dtype=bool)
    for j in range(N):
        cur_s = False
        for t in range(T):
            v = is_st_i8[t, j]
            if v >= 0:
                cur_s = (v == 1)
            is_st[t, j] = cur_s
    del is_st_i8

    if end_cutoff > "2026-11-26" and ST_UNIV_JSON.exists():
        st_j = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
        st_codes = {str(x)[-6:].zfill(6) for x in (st_j.get("codes", st_j) if isinstance(st_j, dict) else st_j)}
        st_m = np.array([c in st_codes for c in codes], dtype=bool)
        post_v = dates > "2026-11-26"
        if post_v.any():
            is_st[post_v, :] |= st_m[None, :]

    is_30_mat = (board_id[None, :] == 4)
    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    is_zt = np.zeros((T, N), dtype=bool)
    touched_zt = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    is_locked_dt = np.zeros((T, N), dtype=bool)
    is_one_word_zt = np.zeros((T, N), dtype=bool)
    buyable_open = np.zeros((T, N), dtype=bool)
    sellable_open = np.zeros((T, N), dtype=bool)
    sellable_close_strict = np.zeros((T, N), dtype=bool)
    sellable_close_nonldt = np.zeros((T, N), dtype=bool)

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        kc = c1 - c0
        pac_c = np.vstack([np.full((1, kc), np.nan, dtype=np.float32), ac_ff[:-1, c0:c1]])
        qf_c = qfq[:, c0:c1]
        rpc = pac_c * qf_c
        i30 = is_30_mat[:, c0:c1]
        i20 = is_20_mat[:, c0:c1]
        st_l = np.where(i30, np.float32(0.30), np.where((~i20) & (dates[:, None] < "2026-07-06"), np.float32(0.05), np.where(i20, np.float32(0.20), np.float32(0.10))))
        eff_l = np.where(is_st[:, c0:c1], st_l, np.where(i30, np.float32(0.30), np.where(i20, np.float32(0.20), np.float32(0.10)))).astype(np.float32)
        zt_c = round2_arr(rpc * (np.float32(1.0) + eff_l))
        dt_c = round2_arr(rpc * (np.float32(1.0) - eff_l))
        ht_c = ht[:, c0:c1]
        op_c, hi_c, lo_c, cl_c = open_raw[:, c0:c1], high_raw[:, c0:c1], low_raw[:, c0:c1], close_raw[:, c0:c1]

        zt_f = ht_c & np.isfinite(zt_c) & (cl_c >= zt_c - np.float32(0.005))
        is_zt[:, c0:c1] = zt_f
        touched_zt[:, c0:c1] = ht_c & np.isfinite(zt_c) & (hi_c >= zt_c - np.float32(0.005))
        dt_f = ht_c & np.isfinite(dt_c) & (cl_c <= dt_c + np.float32(0.005))
        is_dt[:, c0:c1] = dt_f
        ldt_f = dt_f & (hi_c <= dt_c + np.float32(0.005))
        is_locked_dt[:, c0:c1] = ldt_f
        ow_zt = zt_f & ht_c & (np.abs(hi_c - lo_c) <= np.float32(0.005))
        is_one_word_zt[:, c0:c1] = ow_zt
        zto = ht_c & np.isfinite(zt_c) & (op_c >= zt_c - np.float32(0.005))

        ao_c = np.where(ht_c & (qf_c > 0), op_c / qf_c, np.nan).astype(np.float32)
        ah_c = np.where(ht_c & (qf_c > 0) & np.isfinite(hi_c) & (hi_c > 0), hi_c / qf_c, ac_ff[:, c0:c1]).astype(np.float32)
        al_c = np.where(ht_c & (qf_c > 0) & np.isfinite(lo_c) & (lo_c > 0), lo_c / qf_c, ac_ff[:, c0:c1]).astype(np.float32)

        buyable_open[:, c0:c1] = ht_c & (~is_st[:, c0:c1]) & (~ow_zt) & (~zto) & np.isfinite(ao_c) & (ao_c > 0)
        sellable_open[:, c0:c1] = ht_c & np.isfinite(ao_c) & (ao_c > 0) & np.isfinite(dt_c) & (op_c > dt_c + np.float32(0.005))
        sellable_close_strict[:, c0:c1] = ht_c & (~dt_f) & np.isfinite(ac_ff[:, c0:c1]) & (ac_ff[:, c0:c1] > 0)
        sellable_close_nonldt[:, c0:c1] = ht_c & (~ldt_f) & np.isfinite(ac_ff[:, c0:c1]) & (ac_ff[:, c0:c1] > 0)

        with np.errstate(divide="ignore", invalid="ignore"):
            r1_c = np.where(ht_c & (pac_c > 0), ac[:, c0:c1] / pac_c - np.float32(1.0), np.nan).astype(np.float32)

        open_raw[:, c0:c1] = ao_c
        high_raw[:, c0:c1] = ah_c
        low_raw[:, c0:c1] = al_c
        ac[:, c0:c1] = r1_c

    ao = open_raw
    ah_u = high_raw
    al_u = low_raw
    ret1 = ac
    del open_raw, high_raw, low_raw, ac, qfq
    gc.collect()

    # Pass 2b: stream amount, oshare, turn AFTER open/high/low/qfq are freed (no oshare matrix allocated!)
    amt = np.zeros((T, N), dtype=np.float32)
    turn_pct = np.full((T, N), np.nan, dtype=np.float32)
    seen_b = np.zeros((T, N), dtype=bool)
    for p in src_list:
        is_bj_file = (p == BJ_PARQ)
        lo_str = BJ_OPEN_DATE if is_bj_file else start_slice
        ts_lo = pa.scalar(pd.Timestamp(lo_str), type=pa.timestamp("ns"))
        pf = pq.ParquetFile(p)
        b_cnt = 0
        for batch in pf.iter_batches(batch_size=60_000, columns=["date", "ticker", "amount", "oshare", "turn"]):
            b_cnt += 1
            sub_b = batch.filter(pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_end)))
            del batch
            if sub_b.num_rows == 0:
                continue
            dt_i = sub_b["date"].to_numpy(zero_copy_only=False).astype("datetime64[D]").view(np.int64)
            t_sub = sub_b["ticker"].to_numpy(zero_copy_only=False).astype(str)
            ti_s = np.searchsorted(dates_i64, dt_i)
            tj_s = np.searchsorted(tickers, t_sub)
            ok = (ti_s < T) & (dates_i64[np.minimum(ti_s, T - 1)] == dt_i) & (tj_s < N) & (tickers[np.minimum(tj_s, N - 1)] == t_sub)
            if not ok.any():
                del sub_b
                continue
            rows = np.flatnonzero(ok)
            ti_k, tj_k = ti_s[ok], tj_s[ok]
            fresh = ~seen_b[ti_k, tj_k]
            if not fresh.any():
                del sub_b
                continue
            rows, ti_k, tj_k = rows[fresh], ti_k[fresh], tj_k[fresh]
            seen_b[ti_k, tj_k] = True
            amt[ti_k, tj_k] = np.nan_to_num(sub_b["amount"].to_numpy(zero_copy_only=False)[rows].astype(np.float32), nan=0.0)
            osh_v = sub_b["oshare"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            trn_v = sub_b["turn"].to_numpy(zero_copy_only=False)[rows].astype(np.float32)
            cur_fm = float_mv[ti_k, tj_k]
            need_fm = (~np.isfinite(cur_fm)) | (cur_fm <= 0)
            if need_fm.any():
                est_f = close_raw[ti_k[need_fm], tj_k[need_fm]] * osh_v[need_fm] / np.float32(1e8)
                float_mv[ti_k[need_fm], tj_k[need_fm]] = est_f
            with np.errstate(divide="ignore", invalid="ignore"):
                est_t = np.where(ht[ti_k, tj_k] & (osh_v > 0), vol[ti_k, tj_k] / osh_v * np.float32(100.0), np.nan)
            turn_pct[ti_k, tj_k] = np.where(np.isfinite(trn_v) & (trn_v > 0), np.where(trn_v < np.float32(1.0), trn_v * np.float32(100.0), trn_v), est_t).astype(np.float32)
            del sub_b
            if b_cnt % 8 == 0:
                pa.default_memory_pool().release_unused()
        del pf
        pa.default_memory_pool().release_unused()
    del seen_b
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        fm_c = np.where(float_mv[:, c0:c1] > 0, float_mv[:, c0:c1], np.nan)
        float_mv[:, c0:c1] = pd.DataFrame(fm_c).ffill().to_numpy(np.float32)
    gc.collect()

    zt_streak = np.zeros((T, N), dtype=np.int16)
    turn_zt_streak = np.zeros((T, N), dtype=np.int16)
    prev_s = np.zeros(N, dtype=np.int16)
    prev_tz = np.zeros(N, dtype=np.int16)
    for t in range(T):
        cont = is_zt[t] & ht[t] & (days_listed[t] >= 2)
        tz = is_zt[t] & (~is_one_word_zt[t])
        cur_s = np.where(~ht[t], prev_s, np.where(cont, prev_s + 1, 0)).astype(np.int16)
        cur_tz = np.where(~ht[t], prev_tz, np.where(cont, prev_tz + tz.astype(np.int16), 0)).astype(np.int16)
        zt_streak[t], turn_zt_streak[t] = cur_s, cur_tz
        prev_s, prev_tz = cur_s, cur_tz

    # Severe abnormal volatility headroom (10d +100% only; 30d computed on candidate slice to save RAM)
    al10_min = roll_min(al_u, 10, 1)
    hr10_pit = (np.float32(1.00) - (ac_ff / np.maximum(al10_min, 1e-6) - np.float32(1.0))).astype(np.float32)
    del al10_min

    # Market & BJ ecology
    non_st_tr = ht & (~is_st) & (days_listed >= 6) & np.isfinite(ret1)
    a_non_st = non_st_tr & (board_id[None, :] != 4)
    n_act_a = np.maximum(1, np.sum(a_non_st, axis=1))
    mkt_ew_ret = np.sum(np.where(a_non_st, ret1, 0.0), axis=1) / n_act_a
    mkt_ew_lvl = np.cumprod(1.0 + np.nan_to_num(mkt_ew_ret, nan=0.0))
    mkt_ew_r5 = pd.Series(mkt_ew_lvl).pct_change(5).fillna(0.0).to_numpy(np.float32)
    mkt_ew_r10 = pd.Series(mkt_ew_lvl).pct_change(10).fillna(0.0).to_numpy(np.float32)
    mkt_ew_vs_ma20 = (pd.Series(mkt_ew_lvl) / pd.Series(mkt_ew_lvl).rolling(20, min_periods=5).mean() - 1.0).fillna(0.0).to_numpy(np.float32)
    mkt_zt_tot = np.sum(is_zt & a_non_st, axis=1).astype(np.int32)
    mkt_dt_tot = np.sum(is_dt & a_non_st, axis=1).astype(np.int32)
    is_zb = ht & (~is_st) & touched_zt & (~is_zt)
    zt_20_cnt = np.sum(is_zt & a_non_st & is_20_mat, axis=1).astype(np.int16)
    zb_20_cnt = np.sum(is_zb & a_non_st & is_20_mat, axis=1).astype(np.int16)
    zb_all_cnt = np.sum(is_zb & a_non_st, axis=1).astype(np.int16)
    mkt_zb_rate = (zb_all_cnt / np.maximum(1.0, mkt_zt_tot + zb_all_cnt)).astype(np.float32)
    zb20_rate = (zb_20_cnt / np.maximum(1.0, zt_20_cnt + zb_20_cnt)).astype(np.float32)
    mkt_zb_3d = pd.Series(mkt_zb_rate).rolling(3, min_periods=1).mean().to_numpy(np.float32)
    mkt_amt_tot = np.nansum(np.where(ht & (board_id[None, :] != 4), amt, 0.0), axis=1) / 1e8
    mkt_amt_ma20 = pd.Series(mkt_amt_tot).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    mkt_amt_5v20 = (pd.Series(mkt_amt_tot).rolling(5, min_periods=2).mean() / np.maximum(mkt_amt_ma20, 1.0)).fillna(1.0).to_numpy(np.float32)
    mkt_amt_vs_20d = (mkt_amt_tot / np.maximum(mkt_amt_ma20, 1.0)).astype(np.float32)
    mkt_max_streak = np.max(np.where(a_non_st, zt_streak, 0), axis=1).astype(np.int16)
    mkt_b2plus_cnt = np.sum((zt_streak >= 2) & a_non_st, axis=1).astype(np.int16)
    mkt_yizi_cnt = np.sum(is_one_word_zt & a_non_st, axis=1).astype(np.int16)

    yest_zt20_wr = np.full(T, 0.5, dtype=np.float32)
    yest_zt20_open_prem = np.zeros(T, dtype=np.float32)
    hb2_promo = np.full(T, 0.25, dtype=np.float32)
    duanban_damian = np.full(T, 0.20, dtype=np.float32)
    hb4_repack_d = np.zeros(T, dtype=np.float32)
    hb4_brk_d = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        m20 = a_non_st[t - 1] & is_20_mat[t - 1] & is_zt[t - 1] & (~is_one_word_zt[t - 1]) & ht[t]
        if m20.any():
            cl20 = ret1[t, m20]
            op20 = np.where(ac_ff[t - 1, m20] > 0, ao[t, m20] / np.maximum(ac_ff[t - 1, m20], 1e-6) - 1.0, np.nan)
            if np.isfinite(cl20).any():
                yest_zt20_wr[t] = float(np.nanmean(cl20 > 0))
            if np.isfinite(op20).any():
                yest_zt20_open_prem[t] = float(np.nanmean(op20))
        mb2 = a_non_st[t - 1] & (zt_streak[t - 1] >= 2) & (~is_20_mat[t - 1]) & ht[t]
        if mb2.any():
            hb2_promo[t] = float(np.mean(is_zt[t, mb2]))
            brk = mb2 & (~is_zt[t])
            if brk.any():
                duanban_damian[t] = float(np.mean(ret1[t, brk] <= -0.05))
        mb4 = a_non_st[t - 1] & (zt_streak[t - 1] >= 4) & (~is_20_mat[t - 1]) & ht[t] & (~is_zt[t])
        if mb4.any():
            hb4_brk_d[t] = float(mb4.sum())
            if t + 1 < T:
                hb4_repack_d[t + 1] = float(np.sum(mb4 & (ret1[min(t + 1, T - 1)] >= 0.05)))

    hb4_repack_10d = (pd.Series(hb4_repack_d).rolling(10, min_periods=1).sum() / np.maximum(pd.Series(hb4_brk_d).rolling(10, min_periods=1).sum(), 1.0)).fillna(0.3).to_numpy(np.float32)
    hb2_promo_3d = pd.Series(hb2_promo).rolling(3, min_periods=1).mean().to_numpy(np.float32)
    damian_3d = pd.Series(duanban_damian).rolling(3, min_periods=1).mean().to_numpy(np.float32)
    rd049_y_eco = (hb2_promo_3d - damian_3d - mkt_zb_3d).astype(np.float32)

    bj_tr = ht & (~is_st) & (board_id[None, :] == 4) & (days_listed >= 10) & np.isfinite(ret1)
    bj_cnt = np.sum(bj_tr, axis=1)
    bj_ew_r1 = np.where(bj_cnt > 0, np.sum(np.where(bj_tr, ret1, 0.0), axis=1) / np.maximum(bj_cnt, 1), 0.0)
    bj_ew_idx = np.cumprod(1.0 + np.nan_to_num(bj_ew_r1, nan=0.0))
    bj_ew_r5 = pd.Series(bj_ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float32)
    bj_ew_r20 = pd.Series(bj_ew_idx).pct_change(20).fillna(0.0).to_numpy(np.float32)

    # SW2 PIT matrices + V3.3 C_sec_lead + sw2_3layer_heat
    sw_pkg = _load_sw_pit_matrices(dates, codes, end_cutoff)
    sw1, sw2, sw1_names, sw2_names, unk1, unk2 = (
        sw_pkg["sw1"], sw_pkg["sw2"], sw_pkg["sw1_names"], sw_pkg["sw2_names"], sw_pkg["unk1"], sw_pkg["unk2"]
    )
    K2 = len(sw2_names)
    amt20_yi = roll_mean(np.where(ht & (amt > 0), amt / np.float32(1e8), np.nan), 20, 10)

    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    sw2_zt = np.zeros((T, K2), dtype=np.int16)
    sw2_amt_sh = np.zeros((T, K2), dtype=np.float32)
    sw2_n_liq = np.zeros((T, K2), dtype=np.int16)
    sw2_t5_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    for ti_d in range(T):
        ok = a_non_st[ti_d] & (days_listed[ti_d] >= 60) & (sw2[ti_d] >= 0) & (sw2[ti_d] != unk2) & (sw2[ti_d] < K2)
        if not ok.any():
            continue
        gs = sw2[ti_d, ok]
        r1_ok = np.where(np.isfinite(ret1[ti_d, ok]), ret1[ti_d, ok], 0.0)
        amt_ok = np.maximum(amt[ti_d, ok] / 1e8, 0.0)
        tot_a = float(np.sum(amt_ok))
        c_g = np.bincount(gs, minlength=K2)
        sw2_r1[ti_d] = np.where(c_g > 0, np.bincount(gs, weights=r1_ok, minlength=K2) / np.maximum(c_g, 1), 0.0).astype(np.float32)
        sw2_zt[ti_d] = np.bincount(gs, weights=is_zt[ti_d, ok].astype(np.float32), minlength=K2).astype(np.int16)
        if tot_a > 1.0:
            sw2_amt_sh[ti_d] = (np.bincount(gs, weights=amt_ok, minlength=K2) / tot_a).astype(np.float32)
        ok_l = ok & (amt20_yi[ti_d] >= 2.0)
        if ok_l.any():
            sw2_n_liq[ti_d] = np.bincount(sw2[ti_d, ok_l], minlength=K2).astype(np.int16)
            # Top-5 liquid stocks 20d return inside SW2 (S3 soft gradient)
        idx_ok = np.flatnonzero(ok)
        for ki in np.unique(gs):
            if sw2_n_liq[ti_d, ki] < 5:
                continue
            mem = idx_ok[gs == ki]
            a20m = np.nan_to_num(amt20_yi[ti_d, mem], nan=0.0)
            top5 = mem[np.argsort(-a20m, kind="mergesort")[:5]]
            if ti_d >= 20:
                p20t = ac_ff[ti_d - 20, top5]
                ok20 = np.isfinite(p20t) & (p20t > 0) & np.isfinite(ac_ff[ti_d, top5])
                if ok20.any():
                    sw2_t5_r20[ti_d, ki] = float(np.mean(ac_ff[ti_d, top5][ok20] / p20t[ok20] - 1.0))

    sw2_idx = np.ones((T, K2), dtype=np.float64) * 100.0
    for ti_d in range(1, T):
        sw2_idx[ti_d] = sw2_idx[ti_d - 1] * (1.0 + np.clip(sw2_r1[ti_d].astype(np.float64), -0.25, 0.25))
    sw2_df = pd.DataFrame(sw2_idx)
    sw2_r3 = (sw2_df / sw2_df.shift(3) - 1.0).fillna(0.0).to_numpy(np.float32)
    sw2_r5 = (sw2_df / sw2_df.shift(5) - 1.0).fillna(0.0).to_numpy(np.float32)
    sw2_r20 = (sw2_df / sw2_df.shift(20) - 1.0).fillna(0.0).to_numpy(np.float32)
    sw2_dd120 = (sw2_idx / np.maximum(sw2_df.rolling(120, min_periods=20).max().to_numpy(np.float64), 1e-6) - 1.0).astype(np.float32)
    sw2_zt5 = pd.DataFrame(sw2_zt).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    sw2_sh5 = pd.DataFrame(sw2_amt_sh).rolling(5, min_periods=1).mean().to_numpy(np.float32)
    del sw2_idx, sw2_df

    sw2_rank_r5 = np.full((T, K2), 999, dtype=np.int16)
    sw2_rank_r20 = np.full((T, K2), 999, dtype=np.int16)
    sw2_t5_rk20 = np.full((T, K2), 999, dtype=np.int16)
    for ti_d in range(T):
        ks = np.flatnonzero((sw2_n_liq[ti_d] >= 3) & (np.arange(K2) != unk2))
        if len(ks):
            sw2_rank_r5[ti_d, ks[np.argsort(-sw2_r5[ti_d, ks], kind="mergesort")]] = np.arange(1, len(ks) + 1, dtype=np.int16)
            sw2_rank_r20[ti_d, ks[np.argsort(-sw2_r20[ti_d, ks], kind="mergesort")]] = np.arange(1, len(ks) + 1, dtype=np.int16)
        kt = np.flatnonzero((sw2_n_liq[ti_d] >= 5) & np.isfinite(sw2_t5_r20[ti_d]) & (np.arange(K2) != unk2))
        if len(kt):
            sw2_t5_rk20[ti_d, kt[np.argsort(-sw2_t5_r20[ti_d, kt], kind="mergesort")]] = np.arange(1, len(kt) + 1, dtype=np.int16)

    heat = _load_sw2_3layer_heat_matrix(dates, sw2_names, end_cutoff)
    macro = _load_macro_nonfin_panel(dates, end_cutoff)
    us_pkg = _load_us_chain_matrices(dates, end_cutoff)

    # C_sec_lead Stage-1 SW2 sector score & rank (pure zero-fin version of V3.3 Policy Stage 1!)
    c_sec_score = np.full((T, K2), -20, dtype=np.int16)
    c_sec_rank = np.full((T, K2), 99, dtype=np.int16)
    for ti_d in range(T):
        c3r5 = float(macro["csi300_r5"][ti_d])
        c3r20 = float(macro["csi300_r20"][ti_d])
        c3dd = float(macro["csi300_dd120"][ti_d])
        mac_dep = (c3r20 <= -0.025) or (c3r5 <= -0.020) or (c3dd <= -0.080)
        rows_s = []
        for ki in range(K2):
            if ki == unk2 or sw2_n_liq[ti_d, ki] < 3:
                continue
            s_dd = float(sw2_dd120[ti_d, ki])
            s_r5 = float(sw2_r5[ti_d, ki])
            s_in = float(heat["k_inst3_t1"][ti_d, ki])
            clr_p = 14 if (np.isfinite(s_dd) and s_dd <= -0.22) else (7 if (np.isfinite(s_dd) and s_dd <= -0.15) else (-10 if (not mac_dep and np.isfinite(s_dd) and s_dd > -0.15) else 0))
            slp_p = 10 if (np.isfinite(s_r5) and s_r5 <= -0.05) else (8 if mac_dep else -4)
            ins_p = 8 if (np.isfinite(s_in) and s_in >= 0.30) else (2 if (np.isfinite(s_in) and s_in >= 0.0) else -6)
            sc_v = clr_p + slp_p + ins_p
            c_sec_score[ti_d, ki] = sc_v
            rows_s.append(((sc_v, -s_dd if np.isfinite(s_dd) else 0.0, 1 if np.isfinite(s_in) else 0, s_in if np.isfinite(s_in) else 0.0), ki))
        rows_s.sort(key=lambda x: x[0], reverse=True)
        for srk, (_, ki) in enumerate(rows_s, 1):
            c_sec_rank[ti_d, ki] = srk

    # Reg/Tox notices strictly <= end_cutoff
    tox_tmp: dict[str, list[str]] = defaultdict(list)
    reg_tmp: dict[str, list[str]] = defaultdict(list)
    cn_sev_by_code: dict[str, set[str]] = defaultdict(set)
    bj_st_dates: list[tuple[str, str]] = []
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for c6, pub_cst, title in con_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?", (end_cutoff,)):
        c6z = str(c6 or "").zfill(6)
        pub_s = str(pub_cst or "")[:19]
        ti_s = str(title or "")
        if not pub_s:
            continue
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC_TUP) and not any(w in ti_s for w in REG_EXC_TUP):
            reg_tmp[c6z].append(pub_s)
        if "严重异常波动" in ti_s and ("可转债" not in ti_s and "可转换公司债券" not in ti_s):
            cn_sev_by_code[c6z].add(pub_s[:10])
    if include_bj:
        for c6, td_av in con_cn.execute("SELECT sec_code, trade_date_avail FROM notices WHERE substr(sec_code,1,2)='92' AND sec_name LIKE '%ST%' AND trade_date_avail <= ?", (end_cutoff,)):
            jj = c2j.get(str(c6).zfill(6))
            if jj is not None and td_av:
                bj_st_dates.append((str(c6).zfill(6), str(td_av)[:10]))
    con_cn.close()

    for c6, td_av in bj_st_dates:
        jj = c2j.get(c6)
        if jj is not None:
            ti_s = int(np.searchsorted(dates, td_av, side="left"))
            if ti_s < T:
                is_st[ti_s:, jj] = True

    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        c6z = str(r.sec_code).zfill(6)
        pub_s = str(r.pub_datetime_cst or "")[:19]
        ti_s = str(r.title or "")
        if not pub_s or pub_s[:10] > end_cutoff:
            continue
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC_TUP) and not any(w in ti_s for w in REG_EXC_TUP):
            reg_tmp[c6z].append(pub_s)
    del rtx

    tox_dt_by_code = {k: np.array(sorted(set(v)), dtype=str) for k, v in tox_tmp.items()}
    reg_dt_by_code = {k: np.array(sorted(set(v)), dtype=str) for k, v in reg_tmp.items()}

    # S5a strict deadcat filter matrix computed in column chunks (low Peak RSS!)
    s5a_mat = np.zeros((T, N), dtype=bool)
    non_bj_j = (board_id != 4)
    s2_d20_rk = _cs_rank_pct(sw2_r20, np.broadcast_to((np.arange(K2) != unk2)[None, :], (T, K2)) & (sw2_n_liq >= 3))

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        kc = c1 - c0
        nb_c = non_bj_j[c0:c1]
        ac_c = ac_ff[:, c0:c1]
        ah_c = ah_u[:, c0:c1]
        ao_c = ao[:, c0:c1]
        ht_c = ht[:, c0:c1]
        amt_c = amt[:, c0:c1]
        hi60_c = pd.DataFrame(ah_c).rolling(60, min_periods=20).max().to_numpy(np.float32)
        dd60_c = ac_c / np.maximum(hi60_c, 1e-6) - 1.0
        ma20_c = pd.DataFrame(ac_c).rolling(20, min_periods=10).mean().to_numpy(np.float32)
        ma60_c = pd.DataFrame(ac_c).rolling(60, min_periods=20).mean().to_numpy(np.float32)
        ma20_sl5_c = np.full((T, kc), np.nan, dtype=np.float32)
        ma20_sl5_c[5:] = ma20_c[5:] - ma20_c[:-5]
        zt5_c = pd.DataFrame(is_zt[:, c0:c1].astype(np.float32)).rolling(5, min_periods=1).sum().to_numpy(np.float32)
        amt_m3 = pd.DataFrame(np.where(ht_c & (amt_c > 0), amt_c, np.nan)).rolling(3, min_periods=2).mean().to_numpy(np.float32)
        reig_c = np.zeros((T, kc), dtype=np.float32)
        reig_c[1:] = np.where(ht_c[1:] & (amt_m3[:-1] > 0), amt_c[1:] / np.maximum(amt_m3[:-1], 1.0), 0.0)
        for t in range(75, T):
            m_pre = (
                ht_c[t] & (~is_st[t, c0:c1]) & nb_c & (days_listed[t, c0:c1] >= 120) & (close_raw[t, c0:c1] >= 1.2)
                & (amt20_yi[t, c0:c1] >= 2.5) & (np.nan_to_num(zt5_c[t], nan=0.0) <= 2.0)
                & (dd60_c[t] <= -0.03) & (dd60_c[t] >= -0.16)
                & (ma20_c[t] > ma60_c[t]) & (ma20_sl5_c[t] > 0) & (ac_c[t] >= ma20_c[t])
                & (ac_c[t] > ah_c[t - 1]) & (ac_c[t] > ao_c[t]) & (ret1[t, c0:c1] >= 0.03) & (reig_c[t] >= 1.40)
            )
            for jc in np.flatnonzero(m_pre):
                j = c0 + int(jc)
                s2j = int(sw2[t, j])
                if s2j == unk2 or not (np.isfinite(s2_d20_rk[t, s2j]) and s2_d20_rk[t, s2j] >= 0.65):
                    continue
                if t >= 95:
                    r20_sub = np.where(ac_ff[t - 95 : t - 27, j] > 0, ac_ff[t - 75 : t - 7, j] / np.maximum(ac_ff[t - 95 : t - 27, j], 1e-6) - 1.0, np.nan)
                    if np.sum(np.isfinite(r20_sub)) >= 10 and float(np.nanmax(r20_sub)) >= 0.20:
                        s5a_mat[t, j] = True
    del amt20_yi
    gc.collect()

    us_s4_sw1_cid = np.array([map_sw_to_us_chain_s4(nm, "") for nm in sw1_names], dtype=np.int8)
    us_s4_sw2_cid = np.array([map_sw_to_us_chain_s4("", nm) for nm in sw2_names], dtype=np.int8)
    us_b_idx = {b: i for i, b in enumerate(us_pkg["us_basket_names"])}
    us_b_sw1 = np.array([us_b_idx.get(SW1_US_BASKET.get(nm, ""), -1) for nm in sw1_names], dtype=np.int16)

    hub = {
        "cutoff": end_cutoff, "dates": dates, "T": T, "N": N,
        "d2i": d2i, "t2j": t2j, "c2j": c2j, "tickers": tickers, "codes": codes, "board_id": board_id,
        "is_20_mat": is_20_mat, "is_30_mat": is_30_mat, "ht": ht, "days_listed": days_listed,
        "close_raw": close_raw, "ao": ao, "ah_u": ah_u, "al_u": al_u, "ac_ff": ac_ff,
        "vol": vol, "amt": amt,
        "float_mv": float_mv, "turn_pct": turn_pct, "is_st": is_st,
        "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word_zt": is_one_word_zt,
        "buyable_open": buyable_open, "sellable_open": sellable_open,
        "sellable_close_strict": sellable_close_strict, "sellable_close_nonldt": sellable_close_nonldt,
        "zt_streak": zt_streak, "turn_zt_streak": turn_zt_streak,
        "ret1": ret1, "hr10_pit": hr10_pit, "s5a_strict": s5a_mat,
        "mkt_ew_ret": mkt_ew_ret, "mkt_ew_r5": mkt_ew_r5, "mkt_ew_r10": mkt_ew_r10, "mkt_ew_vs_ma20": mkt_ew_vs_ma20,
        "mkt_zt_tot": mkt_zt_tot, "mkt_dt_tot": mkt_dt_tot, "zt_20_cnt": zt_20_cnt,
        "mkt_zb_rate": mkt_zb_rate, "zb20_rate": zb20_rate, "mkt_zb_3d": mkt_zb_3d,
        "mkt_amt_5v20": mkt_amt_5v20, "mkt_amt_vs_20d": mkt_amt_vs_20d,
        "mkt_max_streak": mkt_max_streak, "mkt_b2plus_cnt": mkt_b2plus_cnt, "mkt_yizi_cnt": mkt_yizi_cnt,
        "yest_zt20_wr": yest_zt20_wr, "yest_zt20_open_prem": yest_zt20_open_prem,
        "hb2_promo": hb2_promo, "duanban_damian": duanban_damian, "hb4_repack_10d": hb4_repack_10d,
        "rd049_y_eco": rd049_y_eco, "bj_ew_r5": bj_ew_r5, "bj_ew_r20": bj_ew_r20,
        **sw_pkg,
        "sw2_r1": sw2_r1, "sw2_r3": sw2_r3, "sw2_r5": sw2_r5, "sw2_r20": sw2_r20,
        "sw2_dd120": sw2_dd120, "sw2_zt": sw2_zt, "sw2_zt5": sw2_zt5, "sw2_sh5": sw2_sh5,
        "sw2_n_liq": sw2_n_liq, "sw2_rank_r5": sw2_rank_r5, "sw2_rank_r20": sw2_rank_r20, "sw2_t5_rk20": sw2_t5_rk20,
        "c_sec_score": c_sec_score, "c_sec_rank": c_sec_rank,
        "heat": heat, "macro": macro, "us_pkg": us_pkg,
        "us_s4_sw1_cid": us_s4_sw1_cid, "us_s4_sw2_cid": us_s4_sw2_cid, "us_b_sw1": us_b_sw1,
        "tox_dt_by_code": tox_dt_by_code, "reg_dt_by_code": reg_dt_by_code, "cn_sev_by_code": cn_sev_by_code,
        "within_group_rank_pct": _within_group_rank_pct, "cs_rank_pct": _cs_rank_pct,
    }
    print(f"[_zflib_core] Built shared PIT hub ({T}x{N}, cutoff={end_cutoff}) in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return hub
