#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_common_v2.py
Shared low-RSS (<1.9 GB) utilities for InstBeta V2.0 (4-domain full fusion scorecards).
Enforces:
- Single-thread BLAS/Arrow + float32 + mmap_mode="r"
- ZERO yfinance, ZERO akshare
- Unified (2891 x 5828) grid metadata + strict PIT market panel & benchmarks
"""
from __future__ import annotations
import os, sys, gc, json, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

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

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM}/data"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"

W2A_MMAP = f"{INST_ROOT}/astock_track/wave2_pv_stability/_mmap"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W2B_WL_JSON = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/wave2b_steel_whitelist.json"

W3_DIR = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"
W3_CACHE = f"{W3_DIR}/_cache"
C1_FAC_DIR = f"{W3_CACHE}/1c_factors"
W3_ALT_DIR = f"{W3_CACHE}/alt_factors"

MOD1C_PARQ = f"{INST_ROOT}/astock2_track/inst_fund_us_factors_2015_2026_pit.parquet"
ALT_500_PARQ = f"{INST_ROOT}/astock2_track/inst_alt_factors_500_pit.parquet"
ALT_LONG_PARQ = f"{INST_ROOT}/astock2_track/inst_alt_factors_long_2015_2026_pit.parquet"
W2C_DIR = f"{INST_ROOT}/astock2_track/wave2c_alt_steel"
REG2_PARQ = f"{INST_ROOT}/astock2_track/beta_regimes_2015_2026_pit.parquet"
SW_PARQ = f"{INST_ROOT}/data_patches/sw_2021_pit_clean.parquet"
DMP_PARQ = f"{ROOT}/output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
MON_DIR = f"{INST_ROOT}/monday_ib1_20261130"

V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P1_VALVE_PARQ = f"{V2_ROOT}/p1_beta_valve/beta_valve_v2_pit.parquet"
P2_EXIT_JSON = f"{V2_ROOT}/p2_exit_and_entry_floor/v2_exit_champion_spec.json"
OUT_DIR = f"{V2_ROOT}/p3_scorecards_v2"
CACHE_DIR = f"{OUT_DIR}/_cache"
V2_ALT_DIR = f"{CACHE_DIR}/alt_v2"
V2_W2B_DIR = f"{CACHE_DIR}/w2b_v2"
V2_SCORE_DIR = f"{CACHE_DIR}/scores_v2"

for _d in (OUT_DIR, CACHE_DIR, V2_ALT_DIR, V2_W2B_DIR, V2_SCORE_DIR):
    os.makedirs(_d, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1950.0) -> None:
    mb = rss_mb()
    print(f"[MEM-V2] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb:.1f} MB at {tag}")


def get_grid_meta() -> dict:
    """Return exact aligned (2891 x 5828) grid metadata matching Wave 3A & Wave 2B."""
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
    reg2 = pd.read_parquet(REG2_PARQ).rename(columns={"date": "date_str"})
    reg_df = reg_df.merge(
        reg2[[
            "date_str", "beta_intensity_0_100", "days_since_surge_start", "surge_start_flag",
            "mkt_amt_ratio20", "bj30_amt_yi", "bj30_ew_ret_5d",
        ]].drop_duplicates("date_str"),
        on="date_str", how="left", suffixes=("", "_r2"),
    )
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


def load_market_panel(meta: dict) -> pd.DataFrame:
    """Strictly PIT daily market panel aligned to dates_ev (2891 rows) with dual-anchor trend metrics."""
    dates_ev = meta["dates_ev"]
    dmp = pd.read_parquet(
        DMP_PARQ,
        columns=[
            "date", "csi300_close", "csi1000_close", "chinext_close",
            "zt_cnt", "dt_cnt", "etf_tot_amt_yi",
        ],
    ).drop_duplicates("date")
    reg2 = pd.read_parquet(
        REG2_PARQ,
        columns=["date", "pct_above_ma60", "pct_above_ma200", "mkt_amt_ratio20"],
    ).drop_duplicates("date")
    mp = (
        pd.DataFrame({"date_str": dates_ev})
        .merge(dmp.rename(columns={"date": "date_str"}), on="date_str", how="left")
        .merge(reg2.rename(columns={"date": "date_str"}), on="date_str", how="left", suffixes=("", "_r2p"))
    )
    reg = meta["reg_df"].copy()
    for col in mp.columns:
        if col != "date_str":
            reg[col] = mp[col].to_numpy()
    if os.path.exists(P1_VALVE_PARQ):
        p1 = pd.read_parquet(P1_VALVE_PARQ).drop_duplicates("date")
        p1_m = pd.DataFrame({"date_str": dates_ev}).merge(p1.rename(columns={"date": "date_str"}), on="date_str", how="left")
        for col in [c for c in p1_m.columns if c.startswith(("valve_", "policy_rev_", "brake_lock", "bear_freeze", "mkt_pct_", "csi", "chinext", "bj_"))]:
            if col not in reg.columns:
                reg[col] = p1_m[col].to_numpy()

    # Compute causal CSI300 & CSI1000 moving averages & 20d/60d momentum (zero lookahead!)
    c3 = reg["csi300_close"].ffill()
    c10 = reg["csi1000_close"].ffill()
    cyn = reg["chinext_close"].ffill()
    reg["csi300_ma20"] = c3.rolling(20, min_periods=5).mean()
    reg["csi300_ma60"] = c3.rolling(60, min_periods=10).mean()
    reg["csi300_r5"] = c3.pct_change(5)
    reg["csi300_r20"] = c3.pct_change(20)
    reg["csi1000_ma20"] = c10.rolling(20, min_periods=5).mean()
    reg["csi1000_ma60"] = c10.rolling(60, min_periods=10).mean()
    reg["csi1000_r5"] = c10.pct_change(5)
    reg["csi1000_r20"] = c10.pct_change(20)
    reg["chinext_ma20"] = cyn.rolling(20, min_periods=5).mean()

    # Load BJ30 share of total market turnover if cached
    bj_share_p = f"{CACHE_DIR}/bj30_mkt_share.npy"
    if os.path.exists(bj_share_p):
        reg["bj30_mkt_amt_share"] = np.load(bj_share_p)
    else:
        reg["bj30_mkt_amt_share"] = 0.0
    return reg


def check_external_p1_p2() -> tuple[bool, bool]:
    return os.path.exists(P1_VALVE_PARQ), os.path.exists(P2_EXIT_JSON)
