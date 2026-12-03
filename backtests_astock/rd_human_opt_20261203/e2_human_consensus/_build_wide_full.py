#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_build_wide_full.py — Clean, Strictly End-Cutoff Parameterized Builders for:
  1. Classic Liq10 Pool (`build_liq10_full`, Track A: `modern_candidates_600f` + 56 PIT Name/Consensus genes)
  2. Wide Quant-Era Pullback Pool (`build_wide_full`, Track B: w=2..22, dd -4%..-45%, ZERO MA floor, vpk<0.70,
     enriched with V3.3/RD035/RD049/Margin/Funds/LHB/IR90/Val/EarnNeg/Xueqiu/56 Name&Consensus + F8 exits)
Supports `end_cutoff="2024-12-31"` with `use_cache=False` for hard physical truncation verification (`max_abs_diff == 0.0`).
Zero yfinance (D12). Read-only SQLite.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(WORK_DIR))

from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, simulate_exits_batch
from _scorecard_500vec import compute_sc_500vec
from _feat_name_consensus import add_name_and_consensus_factors
from _r6_wide_deep_washout_ab import build_wide_pool
from _r6b_wide_factor_scan_24_25h1 import enrich_wide_pool
from _r7_deep_scorecard_cal_24_25h1 import attach_extra_traps_and_val
from _scorecard_human import compute_sc_human, compute_sc_deep_quant, sim_tp_fixed_stop


def build_liq10_full(
    end_cutoff: str = "2026-12-01",
    use_cache: bool = True,
    hub: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Classic Liq10 modern pool + 56 PIT Name/Consensus features + sc_500vec/sc_human + exits."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = end_cutoff.replace("-", "")
    cache_p = CACHE_DIR / f"liq10_full_{tag}.parquet"

    if hub is None:
        hub = load_price_hub(end_cutoff=end_cutoff)
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    if use_cache and cache_p.exists():
        df = pd.read_parquet(cache_p)
        print(f"[Liq10Full Cache Hit] {len(df)} rows ({df['date'].min()}..{df['date'].max()})")
        return df, hub

    t0 = time.time()
    src = pd.read_parquet(OLD500 / "_cache/modern_candidates_600f.parquet")
    src = src[src["date"] <= end_cutoff].copy().reset_index(drop=True)
    src["ti_hub"] = src["date"].map(d["d2i"]).astype(np.int32)
    src["j_hub"] = src["code"].map(d["c2j"]).astype(np.int32)
    src["buy_ti_hub"] = src["ti_hub"]
    src["days_listed_hub"] = d["days_listed"][src["ti_hub"].to_numpy(), src["j_hub"].to_numpy()]
    src["sc_500vec"], comp500 = compute_sc_500vec(src)
    src["sc_w2"] = comp500["sc_w2"]
    src["sc_vec18"] = comp500["sc_vec18"]

    liq10 = src[
        (src["is_20"] == 0)
        & (src["amt_t_yi"] >= 1.5)
        & (src["days_listed_hub"] >= 180)
        & (src["true_veto_eod"] == 0)
    ].copy().reset_index(drop=True)
    del src

    nc_df, _, pit_nm = add_name_and_consensus_factors(liq10, hub, end_cutoff=end_cutoff)
    for c in nc_df.columns:
        liq10[c] = nc_df[c].to_numpy()
    liq10["pit_name"] = pit_nm.to_numpy()
    liq10["sc_human"], _ = compute_sc_human(liq10)

    liq10 = simulate_exits_batch(sh, liq10, [
        ("SPL40", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("TP15D7", "X_TP_STALL_15_7", None),
        ("TP16D7", "X_TP_STALL_16_7", {"tp": 0.16, "stall_day": 7, "max_hold": 10}),
    ], is_eod=True)
    if use_cache:
        liq10.to_parquet(cache_p, index=False)
    print(f"[Liq10Full Built] {len(liq10)} rows in {time.time() - t0:.2f}s (cutoff={end_cutoff})")
    return liq10, hub


def build_wide_full(
    end_cutoff: str = "2026-12-01",
    use_cache: bool = True,
    hub: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Wide Quant-Era Pullback Pool + ALL features + 56 Name/Consensus + sc_deep_quant + F8/ZTU exits."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = end_cutoff.replace("-", "")
    final_p = CACHE_DIR / f"wide_pool_enriched_{tag}.parquet"
    tmp_wp = CACHE_DIR / f"wide_pool_{tag}.parquet"

    if hub is None:
        hub = load_price_hub(end_cutoff=end_cutoff)
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    if use_cache and final_p.exists():
        df = pd.read_parquet(final_p)
        if "pit_name" in df.columns and "nc_is_pure_outsider_causal" in df.columns and "ZTU15_28_F8_ret" in df.columns:
            print(f"[WideFull Cache Hit] {len(df)} rows ({df['date'].min()}..{df['date'].max()})")
            return df, hub

    t0 = time.time()
    if not use_cache:
        for p in (tmp_wp, final_p):
            if p.exists():
                p.unlink()

    df_w = build_wide_pool(end_cutoff=end_cutoff, use_cache=use_cache)
    df = enrich_wide_pool(df_w, hub, end_cutoff=end_cutoff)
    del df_w
    df = attach_extra_traps_and_val(df, hub, end_cutoff=end_cutoff)

    # Strictly PIT Name & Cross-Strategy Consensus (56 features, empty fallback name so zero future leakage!)
    ti_a = df["ti_hub"].to_numpy(np.int32)
    pk_a = df["pk_ti"].to_numpy(np.int32)
    j_a = df["j_hub"].to_numpy(np.int32)
    df_in = pd.DataFrame({
        "date": df["date"].astype(str),
        "pk_date": np.array(d["dates"], dtype=str)[pk_a],
        "code": df["code"].astype(str),
        "name": "",
        "sw2": np.array(d["sw2_names"], dtype=str)[d["sw2"][ti_a, j_a]],
        "ti_hub": ti_a,
        "pk_ti": pk_a,
        "j_hub": j_a,
        "cs_lock10_merged": np.clip(100.0 * (1.0 - df["turn_pct_t"].to_numpy(float) / np.maximum(df["cs_real_turn"].to_numpy(float), 1e-6)), 0.0, 95.0),
        "cs_real_free_mcap": df["float_mv_yi"].to_numpy(float) * np.clip(df["turn_pct_t"].to_numpy(float) / np.maximum(df["cs_real_turn"].to_numpy(float), 1e-6), 0.05, 1.0),
        "close_raw_t": d["close_raw"][ti_a, j_a],
        "d1_pk_amt_yi": d["amt"][pk_a, j_a] / 1e8,
        "amt_t_yi": df["amt_t_yi"].to_numpy(float),
    })
    nc_df, _, pit_nm = add_name_and_consensus_factors(df_in, hub, end_cutoff=end_cutoff)
    df["pit_name"] = pit_nm.to_numpy()
    for c in nc_df.columns:
        df[c] = nc_df[c].to_numpy()

    df["sc_deep_quant"], _ = compute_sc_deep_quant(df)
    df = sim_tp_fixed_stop(sh, df, "TP15_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=10)
    df = sim_tp_fixed_stop(sh, df, "ZTU15_28_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=12, zt_unlock_tp=0.28)

    if use_cache:
        df.to_parquet(final_p, index=False)
    else:
        for p in (tmp_wp, final_p):
            if p.exists():
                p.unlink()
    print(f"[WideFull Built] {len(df)} rows in {time.time() - t0:.2f}s (cutoff={end_cutoff})")
    return df, hub
