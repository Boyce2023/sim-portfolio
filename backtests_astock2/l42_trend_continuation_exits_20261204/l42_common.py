#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l42_common.py — Read-only adapter to L4.1 (B1) + causal SW2/SUB_THEME/Mainline tables for L4.2."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L42_DIR = Path(__file__).resolve().parent
L42_CACHE = L42_DIR / "_cache"
L42_CACHE.mkdir(parents=True, exist_ok=True)

L41_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l41_spiral_resonance_sorting_exits_20261203")
W10_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203")
W8_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")

for _p in (str(L41_DIR), str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l41_common import (  # noqa: E402
    ANCHORS_12, A_DAILY_PQ, A_DELIST_PQ, CUTOFF_924_HI, CUTOFF_924_LO,
    FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, MAINLINE_PQ,
    RES_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, calc_fee_rates, col_f32,
    compute_cscv_pbo, compute_quantile_mono, load_l41_fwd, load_l41_mkt_ew,
    load_l41_pool, load_px_hub, pwl, rss_mb, slice_d15_metrics,
)
from step2_freeze_l41_iv import EX_C6, FROZEN_SPECS, prepare_l41_extras, score_l41_scheme  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

B1_SPEC = FROZEN_SPECS["B1"]
MR_CAUSAL_COLS = [
    "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
    "theme_r1", "theme_rel_5d", "amt_surge_20d",
    "F_up_dn_spread_ratio_2d", "F_zt_1d", "F_zt_breadth_2d",
    "F_beacon_20cm_08_cnt_2d", "F_spiral_break_alert",
    "score_track2_money", "score_track4_reflex",
]
assert FORBIDDEN_FWD_COLS.isdisjoint(set(MR_CAUSAL_COLS)), "FORBIDDEN fwd_* in MR_CAUSAL_COLS"


def build_exit_ctx(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal (<= cutoff) SW2, SUB_THEME, and sector-MA context."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz_t = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz_t["codes"].astype("<U6"), px["codes"].astype("<U6")), "codes mismatch"
    cal = px["dates"]
    T = int(px["T"])
    stock_sw2 = npz_t["stock_sw2"][:T].astype(np.int16)
    sub_mask = npz_t["sub_mask"][:T].astype(np.uint64)
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    sub_ids = np.array([str(x) for x in npz_t["sub_ids"]], dtype=object)
    npz_t.close()

    K2, K_sub = len(sw2_list), len(sub_ids)
    d2i = px["d2i"]
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    sub_to_k = {str(s): i for i, s in enumerate(sub_ids)}
    unk_k = sw2_to_k.get("未知", -1)

    mr = pd.read_parquet(MAINLINE_PQ, columns=MR_CAUSAL_COLS, filters=[("trade_date", "<=", cutoff)])
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(mr.columns))

    sw2_t4 = np.zeros((T, K2), dtype=np.float32)
    sw2_t2 = np.zeros((T, K2), dtype=np.float32)
    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    sw2_r5 = np.zeros((T, K2), dtype=np.float32)
    sw2_sp2 = np.zeros((T, K2), dtype=np.float32)
    sw2_bcn = np.zeros((T, K2), dtype=np.float32)
    sw2_zt = np.zeros((T, K2), dtype=np.float32)
    sw2_amt = np.ones((T, K2), dtype=np.float32)
    sw2_brk = np.zeros((T, K2), dtype=np.float32)

    m_sw = mr["theme_layer"] == "SW2"
    df_sw = mr[m_sw]
    ti_m = df_sw["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_m = df_sw["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_m = (ti_m >= 0) & (ki_m >= 0)
    for col, dst, dv in [
        ("score_track4_reflex", sw2_t4, 0.0), ("score_track2_money", sw2_t2, 0.0),
        ("theme_r1", sw2_r1, 0.0), ("theme_rel_5d", sw2_r5, 0.0),
        ("F_up_dn_spread_ratio_2d", sw2_sp2, 0.0), ("F_beacon_20cm_08_cnt_2d", sw2_bcn, 0.0),
        ("F_zt_1d", sw2_zt, 0.0), ("amt_surge_20d", sw2_amt, 1.0), ("F_spiral_break_alert", sw2_brk, 0.0),
    ]:
        dst[ti_m[ok_m], ki_m[ok_m]] = np.nan_to_num(df_sw[col].to_numpy(np.float32), nan=dv)[ok_m]

    sw2_idx = np.cumprod(1.0 + sw2_r1.astype(np.float64), axis=0)
    sw2_ma5 = pd.DataFrame(sw2_idx).rolling(5, min_periods=1).mean().to_numpy(np.float64)
    sw2_ma10 = pd.DataFrame(sw2_idx).rolling(10, min_periods=1).mean().to_numpy(np.float64)

    sub_t4 = np.zeros((T, K_sub), dtype=np.float32)
    sub_t2 = np.zeros((T, K_sub), dtype=np.float32)
    sub_r5 = np.zeros((T, K_sub), dtype=np.float32)
    sub_sp2 = np.zeros((T, K_sub), dtype=np.float32)
    sub_bcn = np.zeros((T, K_sub), dtype=np.float32)
    sub_zt = np.zeros((T, K_sub), dtype=np.float32)
    sub_amt = np.ones((T, K_sub), dtype=np.float32)
    sub_brk = np.zeros((T, K_sub), dtype=np.float32)

    df_sb = mr[mr["theme_layer"] == "SUB_THEME"]
    ti_s = df_sb["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_s = df_sb["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (ki_s >= 0)
    for col, dst, dv in [
        ("score_track4_reflex", sub_t4, 0.0), ("score_track2_money", sub_t2, 0.0),
        ("theme_rel_5d", sub_r5, 0.0), ("F_up_dn_spread_ratio_2d", sub_sp2, 0.0),
        ("F_beacon_20cm_08_cnt_2d", sub_bcn, 0.0), ("F_zt_1d", sub_zt, 0.0),
        ("amt_surge_20d", sub_amt, 1.0), ("F_spiral_break_alert", sub_brk, 0.0),
    ]:
        dst[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(df_sb[col].to_numpy(np.float32), nan=dv)[ok_s]

    valid_k2 = np.arange(K2) != unk_k
    sub_bit_masks = np.array([np.uint64(1) << np.uint64(s) for s in range(K_sub)], dtype=np.uint64)
    return {
        "T": T, "K2": K2, "K_sub": K_sub, "unk_k": unk_k, "valid_k2": valid_k2,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask, "sub_bit_masks": sub_bit_masks,
        "sw2_list": sw2_list, "sub_ids": sub_ids,
        "sw2_t4": sw2_t4, "sw2_t2": sw2_t2, "sw2_r1": sw2_r1, "sw2_r5": sw2_r5,
        "sw2_sp2": sw2_sp2, "sw2_bcn": sw2_bcn, "sw2_zt": sw2_zt, "sw2_amt": sw2_amt, "sw2_brk": sw2_brk,
        "sw2_above_ma5": (sw2_idx >= sw2_ma5), "sw2_above_ma10": (sw2_idx >= sw2_ma10),
        "sub_t4": sub_t4, "sub_t2": sub_t2, "sub_r5": sub_r5, "sub_sp2": sub_sp2,
        "sub_bcn": sub_bcn, "sub_zt": sub_zt, "sub_amt": sub_amt, "sub_brk": sub_brk,
    }
