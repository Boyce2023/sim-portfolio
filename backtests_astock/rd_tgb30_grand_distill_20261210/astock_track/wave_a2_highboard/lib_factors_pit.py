#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""lib_factors_pit.py — Compute & cache all 7 KOL plugin factors (F004,F005,F006,F007,F009,F011,F015) strictly PIT through 2026-12-09."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LAB_DIR = SIM / "factor_lab"
OUT_DIR = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock_track/wave_a2_highboard"
CACHE_PQ = OUT_DIR / "_cache_kol7_factors.parquet"

for _p in (LAB_DIR, LAB_DIR / "plugins"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _kit_core as kc  # noqa: E402
import f004_abn_pierce_type as f004  # noqa: E402
import f005_theme_nuclear_dt as f005  # noqa: E402
import f006_late_seal_1430 as f006  # noqa: E402
import f007_index_resonance_matrix as f007  # noqa: E402
import f009_break_20d_height_cap as f009  # noqa: E402
import f011_theme_rank_and_isolation as f011  # noqa: E402
import f015_diverge_weak_to_strong_open as f015  # noqa: E402


def build_or_load_kol7_factors(force: bool = False) -> pd.DataFrame:
    """Compute exact F004/F005/F006/F007/F009/F011/F015 factors on SH10+SZ10+20cm, save 10cm table."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PQ.exists() and not force:
        return pd.read_parquet(CACHE_PQ)

    extra_cols = [
        "board_type", "first_seal_hhmm", "reopen_cnt",
        "intraday_ret", "amt_20d_mean", "qfq_factor",
    ]
    print("[lib_factors_pit] Loading SFC_PQ...", flush=True)
    sfc = kc.load_sfc(extra_cols=extra_cols, mkts=("SH10", "SZ10", "20cm"))
    print(f"[lib_factors_pit] SFC loaded: {len(sfc)} rows ({sfc['date'].min()}..{sfc['date'].max()})", flush=True)

    # Base key table for 10cm stocks (SH10, SZ10)
    m10 = sfc["mkt"].isin(["SH10", "SZ10"]).to_numpy(bool)
    res = sfc.loc[m10, ["date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
                        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct",
                        "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d"]].copy()

    # Add causal T-1 streak/zt/max20d helpers for structural checks
    g = sfc.groupby("code6", sort=False)
    t1_zt_all = g["is_zt"].shift(1).astype("boolean").fillna(False).to_numpy(bool)
    max20_s = pd.Series(
        g["streak"].rolling(20, min_periods=1).max().to_numpy(float),
        index=sfc.index,
    )
    t1_max20_all = max20_s.groupby(sfc["code6"], sort=False).shift(1).fillna(0.0).to_numpy(float)
    res["t1_is_zt"] = t1_zt_all[m10]
    res["t1_max_streak_20d"] = t1_max20_all[m10]

    for mod in (f004, f005, f006, f007, f009, f011, f015):
        fid = mod.FACTOR_META["fid"]
        fcols = mod.FACTOR_META["factor_cols"]
        print(f"[lib_factors_pit] Computing {fid}...", flush=True)
        out_df = mod.compute_sfc_factor(sfc)
        for c in fcols:
            res[c] = out_df.loc[m10, c].to_numpy()

    # Extra derived columns from exact F004 & F009 arrays
    res["t1_abn10_soft2"] = ((res["t1_abn10_over"] > 0.0) & (res["t1_abn10_over"] <= 0.02)).astype(float)
    res["t1_abn10_near5"] = ((res["t1_abn10_over"] == 0.0) & (res["t1_abn10_space"] > 0.0) & (res["t1_abn10_space"] <= 0.05)).astype(float)
    res["f007_anti_idx_cont"] = ((res["t1_idx_ret"] <= -0.005) & (res["t0_idx_open_ret"] <= -0.003)).astype(float)
    res["f009_max20_ge_cap"] = (res["t1_max_streak_20d"] >= res["prev_20d_mkt_max_streak"]).astype(float)
    res["f009_max20_ge_cap_m1"] = (res["t1_max_streak_20d"] >= (res["prev_20d_mkt_max_streak"] - 1.0)).astype(float)
    res["f011_theme_flaw"] = ((res["isolated_no_followup"] >= 1.0) | (res["suppressed_follower"] >= 1.0)).astype(float)
    res["f015_div_low_open"] = (res["div_open_bucket"] == -1.0).astype(float)

    res = res.reset_index(drop=True)
    res.to_parquet(CACHE_PQ, index=False)
    print(f"[lib_factors_pit] Saved {CACHE_PQ} ({len(res)} rows)", flush=True)
    return res


if __name__ == "__main__":
    build_or_load_kol7_factors(force=True)
