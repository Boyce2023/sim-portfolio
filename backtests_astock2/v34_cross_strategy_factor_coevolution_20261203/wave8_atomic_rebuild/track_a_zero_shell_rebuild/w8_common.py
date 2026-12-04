#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w8_common.py — Shared constants, low-RSS guards, D15 metrics & strict policy alignment for Wave 8A."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr

try:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
W8_DIR = Path(__file__).resolve().parent
CACHE_DIR = W8_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
MAINLINE_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
IR_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
IH_PQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
REGIME_PQ = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
BROKER_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
IND_REP_PQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"
BIZ_PQ = DATA_DIR / "a_concept_business_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
MASTER_EVENTS_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"
US_DB = DATA_DIR / "us_price_db"
CSI300_PQ = SIM_DIR / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
IDX_CACHE_JSON = SIM_DIR / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
RES_CACHE = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
P1_TRADES_REF = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_c_unified_reassembly/trades_best_clean.csv"
W7A_GOLDEN_CSV = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_a_smash_and_prune/golden_atomic_factors.csv"

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
ANCHORS_6 = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]
ANCHORS_12 = [f"2025-{m:02d}-01" for m in range(1, 13)]

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})

# Strictly segregated Policy Sector Domains (NO modern-service/consumption -> semi cross-contamination!)
POLICY_DOMAINS = (
    "SEMI", "AI_OPTICAL", "ROBOT_IND", "AERO_LOWALT", "BROKER_FINTECH",
    "NEV_BATTERY", "PHARMA_BIO", "SOE_INFRA_RES", "CONS_SERVICE_RE", "MA_RESTRUCT", "BROAD_TECH",
)

POL_SW2_MAP: dict[str, tuple[str, ...]] = {
    "SEMI": ("半导体", "电子化学品Ⅱ", "元件", "其他电子Ⅱ"),
    "AI_OPTICAL": ("通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "游戏Ⅱ", "数字媒体"),
    "ROBOT_IND": ("自动化设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "轨交设备Ⅱ"),
    "AERO_LOWALT": ("航空装备Ⅱ", "航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ", "地面兵装Ⅱ"),
    "BROKER_FINTECH": ("证券Ⅱ", "多元金融", "保险Ⅱ"),
    "NEV_BATTERY": ("电池", "光伏设备", "风电设备", "电网设备", "电力", "乘用车", "汽车零部件", "商用车"),
    "PHARMA_BIO": ("化学制药", "生物制品", "医疗器械", "医疗服务", "中药Ⅱ", "医药商业"),
    "SOE_INFRA_RES": ("银行", "煤炭开采", "油气开采Ⅱ", "油服工程", "炼化及贸易", "建筑装饰", "基础建设", "铁路公路", "航运港口", "工业金属", "小金属", "贵金属", "化学原料", "钢铁"),
    "CONS_SERVICE_RE": ("房地产开发", "房地产服务", "建筑材料", "装修建材", "家电", "白色家电", "黑色家电", "食品加工", "白酒Ⅱ", "饮料乳品", "一般零售", "旅游及景区", "酒店餐饮", "专业服务", "家居用品", "美容护理", "教育"),
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)
    return float(res) if np.ndim(x) == 0 else res


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)


def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* columns present: {bad}"


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    """Exact V3.4 P1 fee split: 30 bps -> 12.5 bps buy, 17.5 bps sell."""
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def slice_d15_metrics(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return {"mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0,
                "n": 0, "wr_pct": 0.0, "pnl_ratio": 0.0, "util_pct": 0.0, "csi300_excess_pct": 0.0}
    dr = res["daily_ret"][idx]
    hf = res["held_frac"][idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)

    tr = res["trades"]
    if not tr.empty:
        mt = (tr["entry_date"].astype(str) >= lo) & (tr["entry_date"].astype(str) <= hi)
        if exclude_924:
            ed = tr["entry_date"].astype(str)
            mt &= ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))
        sub = tr.loc[mt]
    else:
        sub = tr
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        pos_r = rets[rets > 0]
        neg_r = rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        sr = np.sort(1.0 + rets)
        ex3 = float(np.prod(sr[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(sr[:-5])) if n > 5 else 1.0
    else:
        wr, pnl_r, ex3, ex5 = 0.0, 0.0, 1.0, 1.0

    c3 = res["c300"]
    i0 = max(0, int(idx[0]) - 1)
    cm = float(c3[idx[-1]] / max(c3[i0], 1e-9)) if len(c3) else 1.0
    exc = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 4), "ex3_mult": round(ex3, 4), "ex5_mult": round(ex5, 4),
        "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2), "n": n,
        "wr_pct": round(wr, 2), "pnl_ratio": round(pnl_r, 2),
        "util_pct": round(float(np.mean(hf) * 100.0), 2), "csi300_excess_pct": round(exc, 2),
    }


def compute_6bin_mono(scores: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    sc = np.asarray(scores, dtype=np.float64)
    rt = np.asarray(rets, dtype=np.float64)
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    bins = [("<50", -1e9, 50.0), ("50-60", 50.0, 60.0), ("60-70", 60.0, 70.0),
            ("70-80", 70.0, 80.0), ("80-90", 80.0, 90.0), (">=90", 90.0, 1e9)]
    b_res, means, xs = {}, [], []
    for i, (nm, lo, hi) in enumerate(bins):
        m = (sc >= lo) & (sc < hi)
        if m.sum() >= 3:
            mn = round(float(np.mean(rt[m]) * 100.0), 3)
            wr = round(float(np.mean(rt[m] > 0) * 100.0), 2)
            b_res[nm] = {"n": int(m.sum()), "mean_pct": mn, "wr_pct": wr}
            means.append(mn); xs.append(i)
        else:
            b_res[nm] = {"n": int(m.sum()), "mean_pct": None, "wr_pct": None}
    sp = float(spearmanr(xs, means).statistic) if len(means) >= 3 else 0.0
    row_sp = float(spearmanr(sc, rt).statistic) if len(sc) >= 10 else 0.0
    return {"spearman": round(sp, 4) if np.isfinite(sp) else 0.0,
            "row_spearman": round(row_sp, 4) if np.isfinite(row_sp) else 0.0, "bins": b_res}


def load_parquet_sharded(base_path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if base_path.exists():
        return pd.read_parquet(base_path, columns=columns)
    parts = sorted(base_path.parent.glob(f"{base_path.stem}_part*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Missing {base_path} and shards")
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)


def save_parquet_sharded(df: pd.DataFrame, base_path: Path, max_mb: float = 26.0) -> list[Path]:
    base_path.unlink(missing_ok=True)
    for old_p in base_path.parent.glob(f"{base_path.stem}_part*.parquet"):
        old_p.unlink(missing_ok=True)
    mem_mb = df.memory_usage(deep=False).sum() / (1024.0 * 1024.0)
    n_parts = max(1, int(math.ceil(mem_mb / (max_mb * 1.6))))
    if n_parts == 1:
        df.to_parquet(base_path, index=False, compression="zstd")
        pa.default_memory_pool().release_unused()
        if base_path.stat().st_size / (1024 * 1024) <= 40.0:
            return [base_path]
        base_path.unlink(missing_ok=True)
        n_parts = 2
    out_paths = []
    chunk = max(1, math.ceil(len(df) / n_parts))
    for i in range(n_parts):
        sub = df.iloc[i * chunk : (i + 1) * chunk]
        if sub.empty:
            continue
        p = base_path.parent / f"{base_path.stem}_part{i:03d}.parquet"
        sub.to_parquet(p, index=False, compression="zstd")
        del sub
        pa.default_memory_pool().release_unused()
        assert p.stat().st_size / (1024 * 1024) < 45.0, f"Shard {p.name} >= 45MB!"
        out_paths.append(p)
    return out_paths


def save_cols_parquet_sharded(
    cols: dict[str, Any], base_path: Path, n_rows: int, chunk_rows: int = 80_000,
) -> list[Path]:
    """Stream column-dict slices directly to zstd parquet shards (<30 MB each, zero full DataFrame copy)."""
    import gc
    base_path.unlink(missing_ok=True)
    for old_p in base_path.parent.glob(f"{base_path.stem}_part*.parquet"):
        old_p.unlink(missing_ok=True)
    keys = list(cols.keys())
    out_paths: list[Path] = []
    n_chunks = max(1, math.ceil(n_rows / chunk_rows))
    for i in range(n_chunks):
        lo, hi = i * chunk_rows, min(n_rows, (i + 1) * chunk_rows)
        if lo >= hi:
            continue
        sub = pd.DataFrame({k: cols[k][lo:hi] for k in keys})
        p = base_path.parent / f"{base_path.stem}_part{i:03d}.parquet"
        sub.to_parquet(p, index=False, compression="zstd")
        del sub
        pa.default_memory_pool().release_unused()
        gc.collect()
        assert p.stat().st_size / (1024 * 1024) < 45.0, f"Shard {p.name} >= 45MB!"
        out_paths.append(p)
    return out_paths
