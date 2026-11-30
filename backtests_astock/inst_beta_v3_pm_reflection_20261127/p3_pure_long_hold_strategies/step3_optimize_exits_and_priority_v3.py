#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_optimize_exits_and_priority_v3.py
InstBeta V3.0 Complete Independent Hold-Period Optimization, V22.0-Style Conflict-Day Pairing,
Priority-Relay Portfolio Backtesting (1-slot & 3-slot + 85/15 BJ30cm), and Past-1Y Full Trade Audit.

Strict Rules:
- Zero yfinance / Zero akshare.
- Zero `VALVE_OFF_CASH` 1-day forced liquidation; zero 10-day <15% swaps.
- Entry floor & exit selection strictly from `Guard_15_20 + IS_21_24` (ZERO OOS peeking!).
- 30bps RT (12.5/17.5bps) primary + 50bps RT (22.5/27.5bps) stress; S6 BJ30cm 80bps / 120bps.
- Peak RSS < 2.0 GB.

Outputs in p3_pure_long_hold_strategies/:
- v3_exit_tournament_ablation.csv
- v3_conflict_pairing_matrix.csv
- v3_pure_strategies_summary.csv
- v3_pure_past1y_trades.csv
- v3_pure_scorecards_spec.json
"""
from __future__ import annotations
import os, sys, gc, json, time, itertools
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

V3_DIR = os.path.dirname(os.path.abspath(__file__))
INST_ROOT = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127"
A2_V2_DIR = f"{INST_ROOT}/v2_upgrade/astock2_v2_track"
P1_VALVE_PARQ = f"{INST_ROOT}/v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet"
W3_CACHE = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards/_cache"
MON_DIR = f"{INST_ROOT}/monday_ib1_20261130"

for _p in (V3_DIR, A2_V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common_v3 import (
    W2B_MMAP, V3_CACHE, V3_SCORE_DIR, get_grid_meta, check_mem, rss_mb,
)
from scorecards_v3 import STRAT_IDS_V3
from exit_engine_v3 import (
    MarketArraysV3, eval_long_hold_exit, simulate_pure_strategy_v3,
    simulate_priority_relay_v3, calc_era_metrics_v3,
)
from ib6_v2_engine import compute_bj30_scores, compute_bj30_switches, simulate_bj30_portfolio
from step3_backtest_ib6_v2 import build_cand_dict, build_exec_map, eval_all_windows


ERAS_ALL = [
    ("Guard_15_20", "2015-01-05", "2020-12-31"),
    ("IS_21_24", "2021-01-04", "2024-12-31"),
    ("OOS_25_26", "2025-01-02", "2026-11-26"),
    ("5Y_21_26", "2021-01-04", "2026-11-26"),
    ("12Y_15_26", "2015-01-05", "2026-11-26"),
    ("YTD_2026", "2026-01-05", "2026-11-26"),
    ("Past1Y", "2025-11-27", "2026-11-26"),
]


def load_top30_dict(T_e: int) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {}
    for sid in STRAT_IDS_V3:
        z = np.load(f"{V3_SCORE_DIR}/{sid}_top30.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        out[sid] = [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_e)]
    return out


def build_stock_name_and_sw_lookup(meta: dict) -> tuple[dict[str, str], dict[int, tuple[str, str]]]:
    names = {}
    sm_path = f"{W3_CACHE}/stock_names_map.json"
    if os.path.exists(sm_path):
        raw = json.load(open(sm_path, encoding="utf-8"))
        for k, v in raw.items():
            names[str(k).zfill(6)] = str(v)
    tf_path = f"{MON_DIR}/today_20261127_features.parquet"
    if os.path.exists(tf_path):
        tf = pd.read_parquet(tf_path, columns=["c6", "name"])
        for r in tf.itertuples(index=False):
            names[str(r.c6).zfill(6)] = str(r.name)

    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    sw_l2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[meta["i0_2b"]:]
    sw_l3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[meta["i0_2b"]:]
    sw_by_j = {}
    for j in range(meta["N"]):
        g2 = int(sw_l2[-1, j])
        g3 = int(sw_l3[-1, j])
        s2 = vocab["sw2"][g2] if 0 <= g2 < len(vocab["sw2"]) else "未知"
        s3 = vocab["sw3"][g3] if 0 <= g3 < len(vocab["sw3"]) else "未知"
        sw_by_j[j] = (s2, s3)
    return names, sw_by_j


def get_exit_candidates() -> dict[str, list[tuple[str, float, dict]]]:
    """
    Holding-period & exit variants per pure strategy (clean, sparse structural variants, no micro-tuning).
    Tuple: (variant_label, min_score_entry, exit_cfg_dict)
    """
    return {
        "S1_GrowthMainline": [
            ("S1_Fixed30d_f70", 70.0, {"mode": "FIXED_HOLD", "hold_days": 30, "init_stop": 0.09}),
            ("S1_Fixed45d_f70", 70.0, {"mode": "FIXED_HOLD", "hold_days": 45, "init_stop": 0.10}),
            ("S1_MA20_2d_Trail16_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.10,
                "be_arm": 0.18, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.16,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 10,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": True, "sw2_min_hold": 10,
                "bear_guard": "growth_5d", "max_hold": 90,
            }),
            ("S1_MA30_3d_Trail17_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 15,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 12,
                "bear_guard": "growth_5d", "max_hold": 90,
            }),
            ("S1_MA30_3d_Trail18_NoSw2_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.18,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 15,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": False, "sw2_min_hold": 15,
                "bear_guard": "growth_5d", "max_hold": 90,
            }),
            ("S1_MA30_3d_Trail17_f72", 72.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 15,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 12,
                "bear_guard": "growth_5d", "max_hold": 90,
            }),
            ("S1_MA30_3d_Trail17_f68", 68.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 15,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 12,
                "bear_guard": "growth_5d", "max_hold": 90,
            }),
        ],
        "S2_CycleEnergyAero": [
            ("S2_Fixed25d_f70", 70.0, {"mode": "FIXED_HOLD", "hold_days": 25, "init_stop": 0.09}),
            ("S2_Fixed40d_f70", 70.0, {"mode": "FIXED_HOLD", "hold_days": 40, "init_stop": 0.10}),
            ("S2_MA20_2d_Trail16_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.10,
                "be_arm": 0.18, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.16,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 10,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": True, "sw2_min_hold": 8,
                "bear_guard": "cycle_5d", "max_hold": 75,
            }),
            ("S2_MA30_3d_Trail18_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.18,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 12,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 10,
                "bear_guard": "cycle_5d", "max_hold": 75,
            }),
            ("S2_MA30_3d_Trail18_f72", 72.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.18,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 12,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 10,
                "bear_guard": "cycle_5d", "max_hold": 75,
            }),
            ("S2_MA30_3d_Trail18_NoSw2_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
                "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.18,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 12,
                "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": False, "sw2_min_hold": 12,
                "bear_guard": "cycle_5d", "max_hold": 75,
            }),
        ],
        "S3_PolicyEvent": [
            ("S3_W5_Fixed20d_f70", 70.0, {"mode": "FIXED_HOLD", "hold_days": 20, "init_stop": 0.09, "gate_col": "gate_s3"}),
            ("S3_W5_Fixed30d_f70", 70.0, {"mode": "FIXED_HOLD", "hold_days": 30, "init_stop": 0.10, "gate_col": "gate_s3"}),
            ("S3_W5_Min20_MA20_f70", 70.0, {
                "mode": "POLICY_20D_TREND", "init_stop": 0.09, "min_hold": 20, "max_hold": 40,
                "trail_arm": 0.25, "trail_pct": 0.16, "use_anchor_brk": False, "gate_col": "gate_s3",
            }),
            ("S3_W5_Min25_MA20_f70", 70.0, {
                "mode": "POLICY_20D_TREND", "init_stop": 0.09, "min_hold": 25, "max_hold": 45,
                "trail_arm": 0.25, "trail_pct": 0.17, "use_anchor_brk": False, "gate_col": "gate_s3",
            }),
            ("S3_W5_Min20_MA20_AncBrk_f70", 70.0, {
                "mode": "POLICY_20D_TREND", "init_stop": 0.09, "min_hold": 20, "max_hold": 40,
                "trail_arm": 0.25, "trail_pct": 0.16, "use_anchor_brk": True, "gate_col": "gate_s3",
            }),
        ],
        "S4_FreshFaceRotation": [
            ("S4_Fixed15d_f72", 72.0, {"mode": "FIXED_HOLD", "hold_days": 15, "init_stop": 0.085}),
            ("S4_Fixed25d_f72", 72.0, {"mode": "FIXED_HOLD", "hold_days": 25, "init_stop": 0.09}),
            ("S4_MA20_2d_Trail15_f68", 68.0, {
                "mode": "LONG_HOLD", "init_stop_days": 8, "init_stop": 0.085, "hard_stop_after": 0.095,
                "be_arm": 0.15, "be_floor": -0.02, "trail_arm": 0.22, "trail_pct": 0.15,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 8,
                "use_climax": True, "climax_arm": 0.28, "use_sw2_tide": True, "sw2_min_hold": 8,
                "bear_guard": "growth_5d", "max_hold": 40,
            }),
            ("S4_MA20_2d_Trail16_f70", 70.0, {
                "mode": "LONG_HOLD", "init_stop_days": 8, "init_stop": 0.085, "hard_stop_after": 0.095,
                "be_arm": 0.16, "be_floor": -0.02, "trail_arm": 0.24, "trail_pct": 0.16,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 10,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": True, "sw2_min_hold": 8,
                "bear_guard": "growth_5d", "max_hold": 45,
            }),
            ("S4_MA20_2d_Trail16_f72", 72.0, {
                "mode": "LONG_HOLD", "init_stop_days": 8, "init_stop": 0.085, "hard_stop_after": 0.095,
                "be_arm": 0.16, "be_floor": -0.02, "trail_arm": 0.24, "trail_pct": 0.16,
                "ma_type": "MA20", "ma_confirm": 2, "ma_min_hold": 10,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": True, "sw2_min_hold": 8,
                "bear_guard": "growth_5d", "max_hold": 45,
            }),
            ("S4_MA30_3d_Trail17_f72", 72.0, {
                "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.10,
                "be_arm": 0.18, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
                "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 12,
                "use_climax": True, "climax_arm": 0.30, "use_sw2_tide": False, "sw2_min_hold": 10,
                "bear_guard": "growth_5d", "max_hold": 45,
            }),
        ],
    }


def simulate_single_trade_from_open(
    mkt: MarketArraysV3,
    t_sig: int,
    j: int,
    entry_score: float,
    exit_cfg: dict,
    gap_lo: float = -0.03,
    gap_hi: float = 0.045,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
) -> dict | None:
    """Simulate a single standalone trade signaled at `t_sig` close, entered at `t_sig+1` open."""
    t_entry = t_sig + 1
    if t_entry >= mkt.T_e or not mkt.buyable_T1[t_sig, j]:
        return None
    op = float(mkt.adj_open[t_entry, j])
    prev_c = float(mkt.adj_c_ff[t_sig, j])
    if not (np.isfinite(op) and op > 0 and np.isfinite(prev_c) and prev_c > 0):
        return None
    gap = op / prev_c - 1.0
    if gap < gap_lo or gap > gap_hi:
        return None

    entry_px = op * (1.0 + buy_cost)
    c_t0 = float(mkt.adj_c_ff[t_entry, j])
    pos = {
        "j": j,
        "entry_t": t_entry,
        "entry_px": entry_px,
        "peak_c": c_t0 if np.isfinite(c_t0) and c_t0 > 0 else op,
        "below_ma": 0,
        "below_ma20": 0,
        "sw2_below20": 0,
    }
    pending = False
    reason = ""
    for t in range(t_entry, mkt.T_e):
        c_t = float(mkt.adj_c_ff[t, j])
        if np.isfinite(c_t) and c_t > pos["peak_c"]:
            pos["peak_c"] = c_t
        if pending:
            can_sell = bool(mkt.sellable_open[t, j])
            is_del = (t >= mkt.last_trade_idx[j])
            if can_sell or is_del:
                raw_sell = (
                    float(mkt.adj_open[t, j])
                    if can_sell and np.isfinite(mkt.adj_open[t, j]) and mkt.adj_open[t, j] > 0
                    else float(mkt.adj_c_ff[min(t, max(0, mkt.last_trade_idx[j])), j])
                )
                net_sell = raw_sell * (1.0 - sell_cost)
                return {
                    "ret": float(net_sell / entry_px - 1.0),
                    "hold_days": t - t_entry,
                    "reason": reason,
                    "entry_score": entry_score,
                }
        if t == mkt.T_e - 1:
            break
        if not pending:
            trig, rsn = eval_long_hold_exit(pos, t, mkt, exit_cfg)
            if trig:
                pending = True
                reason = rsn

    c_end = float(mkt.adj_c_ff[mkt.T_e - 1, j])
    return {
        "ret": float((c_end * (1.0 - sell_cost)) / entry_px - 1.0),
        "hold_days": (mkt.T_e - 1) - t_entry + 1,
        "reason": "EOD_OPEN",
        "entry_score": entry_score,
    }


def first_buyable_cand_on_day(
    mkt: MarketArraysV3,
    t_sig: int,
    cands: tuple[np.ndarray, np.ndarray],
    min_score: float,
    gap_lo: float = -0.03,
    gap_hi: float = 0.045,
) -> tuple[int, float] | None:
    t_entry = t_sig + 1
    if t_entry >= mkt.T_e:
        return None
    cols, scs = cands
    for cj, csc in zip(cols, scs):
        csc_f = float(csc)
        if csc_f < min_score:
            break
        cj = int(cj)
        if not mkt.buyable_T1[t_sig, cj]:
            continue
        op = float(mkt.adj_open[t_entry, cj])
        prev_c = float(mkt.adj_c_ff[t_sig, cj])
        if not (np.isfinite(op) and op > 0 and np.isfinite(prev_c) and prev_c > 0):
            continue
        gap = op / prev_c - 1.0
        if gap_lo <= gap <= gap_hi:
            return cj, csc_f
    return None


def _comb_85_15(sim_main: dict, dates_main: np.ndarray, d_bj: pd.DataFrame) -> dict:
    nm = np.zeros_like(sim_main["nav"])
    nm[1:] = sim_main["nav"][1:] / sim_main["nav"][:-1] - 1.0
    bj_r, bj_on = {}, {}
    if not d_bj.empty:
        nc = d_bj["nav_close"].to_numpy(float)
        dts = d_bj["date"].to_numpy(str)
        npos = d_bj["n_pos"].to_numpy(int)
        sws = d_bj["sw"].to_numpy(int)
        br = np.zeros_like(nc)
        br[1:] = nc[1:] / np.maximum(nc[:-1], 1e-12) - 1.0
        for d, rv, npv, swv in zip(dts, br, npos, sws):
            bj_r[str(d)] = float(rv)
            bj_on[str(d)] = int(npv > 0 or swv > 0)
    cr = np.zeros_like(nm)
    act = np.array(sim_main["active_days"], copy=True)
    for t, ds in enumerate(dates_main):
        if bj_on.get(str(ds), 0) > 0:
            cr[t] = 0.85 * nm[t] + 0.15 * bj_r.get(str(ds), 0.0)
            act[t] = max(int(act[t]), 1)
        else:
            cr[t] = nm[t]
    return {"nav": np.cumprod(1.0 + cr), "active_days": act, "trades": sim_main["trades"]}


def run_rd029_policy_ablation(mkt: MarketArraysV3, top30: dict) -> pd.DataFrame:
    """Compare old pure-PV switch vs RD029 S1_EOD_ge60 vs V3>=60/65/70/75 vs master_events_v2 across 5d/20d."""
    s3_ex_20 = {
        "mode": "POLICY_20D_TREND", "init_stop": 0.09, "min_hold": 20, "max_hold": 40,
        "trail_arm": 0.25, "trail_pct": 0.16, "use_anchor_brk": False,
    }
    s3_ex_fix20 = {"mode": "FIXED_HOLD", "hold_days": 20, "init_stop": 0.09}
    s1_ex_ref = {
        "mode": "LONG_HOLD", "init_stop_days": 10, "init_stop": 0.09, "hard_stop_after": 0.11,
        "be_arm": 0.20, "be_floor": -0.02, "trail_arm": 0.25, "trail_pct": 0.17,
        "ma_type": "MA30", "ma_confirm": 3, "ma_min_hold": 15,
        "use_climax": True, "climax_arm": 0.35, "use_sw2_tide": True, "sw2_min_hold": 12,
        "bear_guard": "growth_5d", "max_hold": 90,
    }
    specs = [
        ("S3_Old_PurePV_3d", "S3_PolicyEvent", "gate_s3_old_pv", s3_ex_20, 70.0, 3),
        ("S3_S1EOD60_1d", "S3_PolicyEvent", "s3_epic_trig", s3_ex_20, 70.0, 3),
        ("S3_S1EOD60_5d_Trend", "S3_PolicyEvent", "s1e60_win5d", s3_ex_20, 70.0, 3),
        ("S3_S1EOD60_5d_Fix20", "S3_PolicyEvent", "s1e60_win5d", s3_ex_fix20, 70.0, 3),
        ("S3_S1EOD60_20d_Trend", "S3_PolicyEvent", "s1e60_win20d", s3_ex_20, 70.0, 3),
        ("S3_S1EOD60_Raw20d_Trend", "S3_PolicyEvent", "s1e60_raw_win20d", s3_ex_20, 70.0, 3),
        ("S3_V3ge60_Raw5d", "S3_PolicyEvent", "v3_ge60_raw5d", s3_ex_20, 70.0, 3),
        ("S3_V3ge65_5d", "S3_PolicyEvent", "v3_ge65_5d", s3_ex_20, 70.0, 3),
        ("S3_V3ge65_20d", "S3_PolicyEvent", "v3_ge65_20d", s3_ex_20, 70.0, 3),
        ("S3_V3ge70_5d", "S3_PolicyEvent", "v3_ge70_5d", s3_ex_20, 70.0, 3),
        ("S3_V3ge70_20d", "S3_PolicyEvent", "v3_ge70_20d", s3_ex_20, 70.0, 3),
        ("S3_V3ge75_5d", "S3_PolicyEvent", "v3_ge75_5d", s3_ex_20, 70.0, 3),
        ("S3_V3ge75_20d", "S3_PolicyEvent", "v3_ge75_20d", s3_ex_20, 70.0, 3),
        ("S3_ME_HardRescue_5d", "S3_PolicyEvent", "me_hard_5d", s3_ex_20, 70.0, 3),
        ("S3_ME_TopRescue_5d", "S3_PolicyEvent", "me_top_5d", s3_ex_20, 70.0, 3),
        ("S3_ME_TopRescue_20d", "S3_PolicyEvent", "me_top_20d", s3_ex_20, 70.0, 3),
        ("S1_x_S1EOD60_5d", "S1_GrowthMainline", "s1e60_win5d", s1_ex_ref, 70.0, 3),
        ("S1_x_S1EOD60_20d", "S1_GrowthMainline", "s1e60_win20d", s1_ex_ref, 70.0, 3),
        ("S1_Macro_F1IdxReal", "S1_GrowthMainline", "gate_s1", s1_ex_ref, 72.0, 3),
        ("S1_Macro_OldPV_ch2fl", "S1_GrowthMainline", "gate_s1_old_pv", s1_ex_ref, 72.0, 3),
        ("S1_Macro_F1IdxReal_Plus_20dFL", "S1_GrowthMainline", "gate_s1+s1e60_win20d", s1_ex_ref, 72.0, 3),
    ]
    rows = []
    for lbl, sid, gcol, ex_cfg, fl, sl in specs:
        if "+" in gcol:
            c1, c2 = gcol.split("+")
            g_arr = (mkt.gates_df[c1].to_numpy(int) == 1) | (mkt.gates_df[c2].to_numpy(int) == 1)
        else:
            g_arr = (mkt.gates_df[gcol].to_numpy(int) == 1)
        sim = simulate_pure_strategy_v3(
            mkt, top30[sid], g_arr, ex_cfg, n_slots=sl, min_score_entry=fl,
            gap_lo=-0.03, gap_hi=(0.04 if sid == "S3_PolicyEvent" else 0.045),
            buy_cost=0.00125, sell_cost=0.00175, strat_name=lbl,
        )
        g_m = calc_era_metrics_v3(sim, mkt, "2015-01-05", "2020-12-31", sl)
        is_m = calc_era_metrics_v3(sim, mkt, "2021-01-04", "2024-12-31", sl)
        oos_m = calc_era_metrics_v3(sim, mkt, "2025-01-02", "2026-11-26", sl)
        y5_m = calc_era_metrics_v3(sim, mkt, "2021-01-04", "2026-11-26", sl)
        y12_m = calc_era_metrics_v3(sim, mkt, "2015-01-05", "2026-11-26", sl)
        p1y_m = calc_era_metrics_v3(sim, mkt, "2025-11-27", "2026-11-26", sl)
        rows.append({
            "case": lbl, "scorecard": sid, "gate_col": gcol, "open_days_12y": int(g_arr.sum()),
            "Guard_ret": g_m["tot_ret_pct"], "Guard_MDD": g_m["mdd_pct"], "Guard_Sh": g_m["sharpe"],
            "IS_ret": is_m["tot_ret_pct"], "IS_MDD": is_m["mdd_pct"], "IS_Sh": is_m["sharpe"], "IS_ex2": is_m["ex_top2_pct"],
            "OOS_ret": oos_m["tot_ret_pct"], "OOS_MDD": oos_m["mdd_pct"], "OOS_ex2": oos_m["ex_top2_pct"],
            "5Y_ret": y5_m["tot_ret_pct"], "5Y_MDD": y5_m["mdd_pct"], "5Y_Sh": y5_m["sharpe"], "5Y_ex2": y5_m["ex_top2_pct"],
            "12Y_ret": y12_m["tot_ret_pct"], "12Y_n": y12_m["n_trades"], "12Y_win": y12_m["win_pct"], "12Y_pay": y12_m["payoff"], "12Y_hold": y12_m["avg_hold_d"],
            "Past1Y_ret": p1y_m["tot_ret_pct"], "Past1Y_n": p1y_m["n_trades"], "Past1Y_hold": p1y_m["avg_hold_d"],
        })
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(f"{V3_DIR}/v3_rd029_policy_ablation.csv", index=False, encoding="utf-8-sig")
    print("\n=== RD029 S1_EOD_ge60 / V3>=60..75 / MASTER_EVENTS POLICY ABLATION (3-slot, 30bps) ===", flush=True)
    print(df_ab[["case", "open_days_12y", "Guard_ret", "IS_ret", "OOS_ret", "5Y_ret", "5Y_MDD", "12Y_ret", "12Y_n", "12Y_win", "12Y_pay", "Past1Y_ret"]].to_string(index=False))
    return df_ab


def main():
    t0 = time.time()
    meta = get_grid_meta()
    T_e, dates = meta["T_e"], meta["dates_ev"]
    mkt = MarketArraysV3(meta)
    top30 = load_top30_dict(T_e)
    stock_names, sw_by_j = build_stock_name_and_sw_lookup(meta)

    gates_map = {
        "S1_GrowthMainline": (mkt.gates_df["gate_s1"].to_numpy(int) == 1),
        "S2_CycleEnergyAero": (mkt.gates_df["gate_s2"].to_numpy(int) == 1),
        "S3_PolicyEvent": (mkt.gates_df["gate_s3"].to_numpy(int) == 1),
        "S4_FreshFaceRotation": (mkt.gates_df["gate_s4"].to_numpy(int) == 1),
    }

    run_rd029_policy_ablation(mkt, top30)

    # =========================================================================
    # STAGE 1: Independent Strategy Holding-Period & Exit Variable Tournament
    # Selection strictly on Guard_15_20 + IS_21_24 (ZERO OOS peeking!)
    # =========================================================================
    print("\n=== STAGE 1: INDEPENDENT HOLDING-PERIOD / EXIT TOURNAMENT (Guard+IS Select) ===", flush=True)
    cand_variants = get_exit_candidates()
    tourn_rows = []
    winners = {}

    for sid in STRAT_IDS_V3:
        best_obj = -1e9
        best_item = None
        for v_lbl, fl, ex_cfg in cand_variants[sid]:
            g_col = ex_cfg.get("gate_col")
            g_use = (mkt.gates_df[g_col].to_numpy(int) == 1) if g_col else gates_map[sid]
            for sl in (3, 1):
                sim = simulate_pure_strategy_v3(
                    mkt, top30[sid], g_use, ex_cfg,
                    n_slots=sl, min_score_entry=fl, gap_lo=-0.03,
                    gap_hi=(0.04 if sid == "S3_PolicyEvent" else 0.045),
                    buy_cost=0.00125, sell_cost=0.00175, strat_name=sid,
                )
                g_m = calc_era_metrics_v3(sim, mkt, "2015-01-05", "2020-12-31", sl)
                is_m = calc_era_metrics_v3(sim, mkt, "2021-01-04", "2024-12-31", sl)
                oos_m = calc_era_metrics_v3(sim, mkt, "2025-01-02", "2026-11-26", sl)
                y5_m = calc_era_metrics_v3(sim, mkt, "2021-01-04", "2026-11-26", sl)
                y12_m = calc_era_metrics_v3(sim, mkt, "2015-01-05", "2026-11-26", sl)
                p1y_m = calc_era_metrics_v3(sim, mkt, "2025-11-27", "2026-11-26", sl)

                # Strict pre-OOS selection objective on 3-slot primary (Guard + IS min-floor + stability, ZERO OOS peeking!)
                if sl == 3:
                    avg_hold_is = is_m.get("avg_hold_d", 0.0)
                    hold_ok = 1.0 if avg_hold_is >= 14.0 else 0.3
                    both_pos = 1.0 if (g_m["tot_ret_pct"] > 0 and is_m["tot_ret_pct"] > 0) else 0.0
                    min_sh = min(g_m["sharpe"], is_m["sharpe"])
                    min_cal = min(g_m["calmar"], is_m["calmar"])
                    obj = (
                        both_pos * 2.0
                        + 1.0 * min_sh
                        + 0.30 * (g_m["sharpe"] + is_m["sharpe"])
                        + 0.40 * min_cal
                        + 0.002 * min(g_m["ex_top2_pct"], is_m["ex_top2_pct"])
                    ) * hold_ok
                    if obj > best_obj:
                        best_obj = obj
                        best_item = (v_lbl, fl, ex_cfg, sim, g_use)

                tourn_rows.append({
                    "strategy": sid, "variant": v_lbl, "slots": sl, "min_score": fl,
                    "Guard_ret": g_m["tot_ret_pct"], "Guard_Sh": g_m["sharpe"], "Guard_MDD": g_m["mdd_pct"],
                    "IS_ret": is_m["tot_ret_pct"], "IS_Sh": is_m["sharpe"], "IS_MDD": is_m["mdd_pct"], "IS_ex2": is_m["ex_top2_pct"],
                    "OOS_ret": oos_m["tot_ret_pct"], "OOS_Sh": oos_m["sharpe"], "OOS_MDD": oos_m["mdd_pct"], "OOS_ex2": oos_m["ex_top2_pct"],
                    "5Y_ret": y5_m["tot_ret_pct"], "5Y_MDD": y5_m["mdd_pct"], "5Y_Sh": y5_m["sharpe"],
                    "12Y_ret": y12_m["tot_ret_pct"], "12Y_hold": y12_m["avg_hold_d"], "12Y_win": y12_m["win_pct"], "12Y_pay": y12_m["payoff"],
                    "Past1Y_ret": p1y_m["tot_ret_pct"], "Past1Y_n": p1y_m["n_trades"], "Past1Y_hold": p1y_m["avg_hold_d"],
                })
        winners[sid] = best_item[:4]
        gates_map[sid] = best_item[4]
        w_lbl, w_fl, _, _ = winners[sid]
        print(f"  [WINNER {sid:22s}] {w_lbl} (fl={w_fl}) | Guard+IS obj={best_obj:.3f}", flush=True)

    df_tourn = pd.DataFrame(tourn_rows)
    df_tourn.to_csv(f"{V3_DIR}/v3_exit_tournament_ablation.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # STAGE 2: V22.0-Style Conflict-Day Pairing & Priority Order Determination
    # =========================================================================
    print("\n=== STAGE 2: V22.0 CONFLICT-DAY PAIRING & PRIORITY RANKING ===", flush=True)
    # Precompute standalone top-1 trade outcome for each strategy on every signal day t
    day_sig_outcomes: dict[str, dict[int, dict]] = {sid: {} for sid in STRAT_IDS_V3}
    for sid in STRAT_IDS_V3:
        _, fl, ex_cfg, _ = winners[sid]
        gate = gates_map[sid]
        cands_list = top30[sid]
        for t in range(T_e - 1):
            if not gate[t]:
                continue
            hit = first_buyable_cand_on_day(mkt, t, cands_list[t], fl, gap_lo=-0.03, gap_hi=0.045)
            if hit is None:
                continue
            cj, csc = hit
            tr = simulate_single_trade_from_open(mkt, t, cj, csc, ex_cfg)
            if tr is not None:
                tr["c6"] = str(meta["codes_2b"][cj])
                day_sig_outcomes[sid][t] = tr

    pair_rows = []
    # Also compute per-strategy signal-level stats (Guard+IS vs Full 12Y)
    prio_stats = {}
    for sid in STRAT_IDS_V3:
        dmap = day_sig_outcomes[sid]
        rets_all = np.array([v["ret"] for v in dmap.values()])
        rets_pre = np.array([v["ret"] for t, v in dmap.items() if dates[t] <= "2024-12-31"])
        holds_all = np.array([v["hold_days"] for v in dmap.values()])
        w_pre = rets_pre[rets_pre > 0]
        l_pre = rets_pre[rets_pre <= 0]
        pay_pre = float(w_pre.mean() / abs(l_pre.mean())) if len(w_pre) > 0 and len(l_pre) > 0 else 0.0
        prio_stats[sid] = {
            "n_sig_days": len(rets_all),
            "pre24_avg_ret_pct": round(float(rets_pre.mean() * 100.0), 2) if len(rets_pre) else 0.0,
            "pre24_win_pct": round(float((rets_pre > 0).mean() * 100.0), 1) if len(rets_pre) else 0.0,
            "pre24_payoff": round(pay_pre, 2),
            "all_avg_ret_pct": round(float(rets_all.mean() * 100.0), 2) if len(rets_all) else 0.0,
            "all_win_pct": round(float((rets_all > 0).mean() * 100.0), 1) if len(rets_all) else 0.0,
            "avg_hold_d": round(float(holds_all.mean()), 1) if len(holds_all) else 0.0,
        }

    for sa, sb in itertools.combinations(STRAT_IDS_V3, 2):
        common_all = sorted(set(day_sig_outcomes[sa].keys()) & set(day_sig_outcomes[sb].keys()))
        for era_lbl, lo_d, hi_d in [("PreOOS_15_24", "2015-01-05", "2024-12-31"), ("OOS_25_26", "2025-01-02", "2026-11-26"), ("Full_12Y", "2015-01-05", "2026-11-26")]:
            sub_ts = [t for t in common_all if lo_d <= dates[t] <= hi_d]
            if len(sub_ts) == 0:
                pair_rows.append({
                    "strat_A": sa, "strat_B": sb, "era": era_lbl, "n_conflict_days": 0,
                    "A_win_pct": np.nan, "B_win_pct": np.nan, "A_avg_ret_pct": np.nan, "B_avg_ret_pct": np.nan,
                    "A_minus_B_ret_pct": np.nan, "A_payoff": np.nan, "B_payoff": np.nan, "A_beats_B_pct": np.nan,
                    "A_avg_hold_d": np.nan, "B_avg_hold_d": np.nan,
                })
                continue
            ra = np.array([day_sig_outcomes[sa][t]["ret"] for t in sub_ts])
            rb = np.array([day_sig_outcomes[sb][t]["ret"] for t in sub_ts])
            ha = np.array([day_sig_outcomes[sa][t]["hold_days"] for t in sub_ts])
            hb = np.array([day_sig_outcomes[sb][t]["hold_days"] for t in sub_ts])
            pa = float(ra[ra > 0].mean() / abs(ra[ra <= 0].mean())) if (ra > 0).any() and (ra <= 0).any() else np.nan
            pb = float(rb[rb > 0].mean() / abs(rb[rb <= 0].mean())) if (rb > 0).any() and (rb <= 0).any() else np.nan
            row = {
                "strat_A": sa, "strat_B": sb, "era": era_lbl, "n_conflict_days": len(sub_ts),
                "A_win_pct": round(float((ra > 0).mean() * 100.0), 1),
                "B_win_pct": round(float((rb > 0).mean() * 100.0), 1),
                "A_avg_ret_pct": round(float(ra.mean() * 100.0), 2),
                "B_avg_ret_pct": round(float(rb.mean() * 100.0), 2),
                "A_minus_B_ret_pct": round(float((ra.mean() - rb.mean()) * 100.0), 2),
                "A_payoff": round(pa, 2) if np.isfinite(pa) else np.nan,
                "B_payoff": round(pb, 2) if np.isfinite(pb) else np.nan,
                "A_beats_B_pct": round(float((ra > rb).mean() * 100.0), 1),
                "A_avg_hold_d": round(float(ha.mean()), 1),
                "B_avg_hold_d": round(float(hb.mean()), 1),
            }
            pair_rows.append(row)
            if era_lbl in ("PreOOS_15_24", "Full_12Y"):
                print(f"  [{era_lbl:11s}] {sa:20s} vs {sb:20s} (n={len(sub_ts):4d}) | A={row['A_avg_ret_pct']:+5.2f}%({row['A_win_pct']:4.1f}%) vs B={row['B_avg_ret_pct']:+5.2f}%({row['B_win_pct']:4.1f}%) | A-B={row['A_minus_B_ret_pct']:+5.2f}% | A_beats_B={row['A_beats_B_pct']:4.1f}%", flush=True)

    df_pair = pd.DataFrame(pair_rows)
    df_pair.to_csv(f"{V3_DIR}/v3_conflict_pairing_matrix.csv", index=False, encoding="utf-8-sig")

    # Determine empirical priority order via Pre-OOS pairwise head-to-head + standalone Pre-OOS expectancy
    # Score each strategy by sum of PreOOS conflict-day mean return margins + PreOOS standalone expectancy
    pair_pre = df_pair[df_pair["era"] == "PreOOS_15_24"]
    net_dom = {sid: 0.0 for sid in STRAT_IDS_V3}
    for r in pair_pre.itertuples(index=False):
        if pd.notna(r.A_minus_B_ret_pct) and r.n_conflict_days >= 5:
            net_dom[r.strat_A] += float(r.A_minus_B_ret_pct)
            net_dom[r.strat_B] -= float(r.A_minus_B_ret_pct)

    strat_specs_map = {
        sid: {
            "cands": top30[sid],
            "gate": gates_map[sid],
            "min_score": winners[sid][1],
            "gap_lo": -0.03,
            "gap_hi": 0.045 if sid != "S3_PolicyEvent" else 0.04,
            "exit_cfg": winners[sid][2],
            "variant_label": winners[sid][0],
        }
        for sid in STRAT_IDS_V3
    }

    # Test ALL 4! = 24 priority orderings on Pre-OOS (Guard+IS) 1-slot & 3-slot cleanly!
    uniq_orders = [list(o) for o in itertools.permutations(STRAT_IDS_V3)]

    print("\n--- Testing All 24 Priority Relay Permutations on Pre-OOS (Guard + IS) ---", flush=True)
    best_ord = None
    best_ord_score = -1e9
    perm_audit = []
    for o in uniq_orders:
        sim3 = simulate_priority_relay_v3(mkt, o, strat_specs_map, n_slots=3)
        sim1 = simulate_priority_relay_v3(mkt, o, strat_specs_map, n_slots=1)
        g3 = calc_era_metrics_v3(sim3, mkt, "2015-01-05", "2020-12-31", 3)
        is3 = calc_era_metrics_v3(sim3, mkt, "2021-01-04", "2024-12-31", 3)
        g1 = calc_era_metrics_v3(sim1, mkt, "2015-01-05", "2020-12-31", 1)
        is1 = calc_era_metrics_v3(sim1, mkt, "2021-01-04", "2024-12-31", 1)
        oos3 = calc_era_metrics_v3(sim3, mkt, "2025-01-02", "2026-11-26", 3)
        sc = (
            min(g3["sharpe"], is3["sharpe"])
            + 0.35 * (g3["sharpe"] + is3["sharpe"])
            + 0.40 * min(g3["calmar"], is3["calmar"])
            + 0.25 * min(g1["sharpe"], is1["sharpe"])
            + 0.001 * min(g3["ex_top2_pct"], is3["ex_top2_pct"])
        )
        perm_audit.append({
            "order": " > ".join(o),
            "pre_obj": round(sc, 3),
            "Guard3_ret": g3["tot_ret_pct"], "IS3_ret": is3["tot_ret_pct"], "OOS3_ret": oos3["tot_ret_pct"],
            "Guard1_ret": g1["tot_ret_pct"], "IS1_ret": is1["tot_ret_pct"],
        })
        if sc > best_ord_score:
            best_ord_score = sc
            best_ord = o
    perm_audit = sorted(perm_audit, key=lambda x: x["pre_obj"], reverse=True)
    for row_p in perm_audit[:10]:
        short_o = " > ".join([x.split("_")[0] for x in row_p["order"].split(" > ")])
        print(f"  Order={short_o:18s} | PreObj={row_p['pre_obj']:5.3f} | Guard3={row_p['Guard3_ret']:+6.1f}% IS3={row_p['IS3_ret']:+6.1f}% | OOS3={row_p['OOS3_ret']:+6.1f}%", flush=True)

    print(f"\n  [WINNING PRIORITY ORDER] {' > '.join(best_ord)}", flush=True)

    # =========================================================================
    # STAGE 3: Full Summary Table (All Independent S1..S4 + S6_BJ30cm + Relay)
    # =========================================================================
    print("\n=== STAGE 3: FULL EVALUATION & S6_BJ30CM SATELLITE BRIDGE ===", flush=True)
    summary_rows = []
    past1y_dfs = []

    def _record_sim(group: str, strat_lbl: str, sl: int, fl: float, ex_lbl: str, cbps: int, sim_o: dict, collect_1y: bool = False):
        for ek, es, ee in ERAS_ALL:
            m = calc_era_metrics_v3(sim_o, mkt, es, ee, sl)
            if m:
                summary_rows.append({
                    "group": group, "strategy": strat_lbl, "slots": sl,
                    "entry_floor": fl, "exit_rule": ex_lbl, "cost_rt_bps": cbps, "era": ek, **m,
                })
        if collect_1y and cbps == 30:
            tr = sim_o["trades"]
            if tr is not None and not tr.empty:
                tr_y = tr[tr["entry_t"].map(lambda x: dates[int(x)] >= "2025-11-27")].copy()
                if not tr_y.empty:
                    tr_y["slots"] = sl
                    tr_y["buy_date"] = tr_y["entry_t"].map(lambda x: str(dates[int(x)]))
                    tr_y["sell_date"] = tr_y["exit_t"].map(lambda x: str(dates[int(x)]))
                    tr_y["c6"] = tr_y["j"].map(lambda j: str(meta["codes_2b"][int(j)]))
                    tr_y["name"] = tr_y["c6"].map(lambda c: stock_names.get(c, ""))
                    tr_y["sw2"] = tr_y["j"].map(lambda j: sw_by_j[int(j)][0])
                    tr_y["sw3"] = tr_y["j"].map(lambda j: sw_by_j[int(j)][1])
                    tr_y["ret_pct"] = (tr_y["ret"] * 100.0).round(2)
                    tr_y["peak_ret_pct"] = (tr_y["peak_ret"] * 100.0).round(2)
                    tr_y["entry_score"] = tr_y["entry_score"].round(2)
                    tr_y["entry_gap_pct"] = (tr_y["entry_gap"] * 100.0).round(2)
                    past1y_dfs.append(tr_y[[
                        "strategy", "slots", "sub_strategy", "c6", "name", "sw2", "sw3",
                        "buy_date", "sell_date", "hold_days", "ret_pct", "peak_ret_pct",
                        "reason", "entry_score", "entry_gap_pct",
                    ]])

    # A) 4 Pure Core Strategies (1-slot & 3-slot, 30bps & 50bps)
    for sid in STRAT_IDS_V3:
        w_lbl, w_fl, w_cfg, _ = winners[sid]
        for sl in (3, 1):
            for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
                sim = simulate_pure_strategy_v3(
                    mkt, top30[sid], gates_map[sid], w_cfg,
                    n_slots=sl, min_score_entry=w_fl,
                    gap_lo=-0.03, gap_hi=(0.04 if sid == "S3_PolicyEvent" else 0.045),
                    buy_cost=bc, sell_cost=sc, strat_name=sid,
                )
                _record_sim("Pure_Independent", sid, sl, w_fl, w_lbl, cbps, sim, collect_1y=True)

    # Also evaluate S3_PolicyEvent_W20 (20d opening window of RD029 S1_EOD_ge60)
    g_s3_w20 = (mkt.gates_df["gate_s3_w20"].to_numpy(int) == 1)
    cfg_s3_20 = {"mode": "FIXED_HOLD", "hold_days": 20, "init_stop": 0.09}
    for sl in (3, 1):
        for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
            sim_w20 = simulate_pure_strategy_v3(
                mkt, top30["S3_PolicyEvent"], g_s3_w20, cfg_s3_20,
                n_slots=sl, min_score_entry=70.0, gap_lo=-0.03, gap_hi=0.04,
                buy_cost=bc, sell_cost=sc, strat_name="S3_PolicyEvent_W20",
            )
            _record_sim("Pure_Independent", "S3_PolicyEvent_W20", sl, 70.0, "S3_W20_Fixed20d_f70", cbps, sim_w20, collect_1y=False)

    # B) Priority-Relay Combined (1-slot & 3-slot, 30bps & 50bps) + Core2_S1 + Sat1_Relay
    relay_sims_30 = {}
    for sl in (3, 1):
        for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
            sim_r = simulate_priority_relay_v3(
                mkt, best_ord, strat_specs_map, n_slots=sl,
                buy_cost=bc, sell_cost=sc, relay_name="V3_PriorityRelay",
            )
            if cbps == 30:
                relay_sims_30[sl] = sim_r
            _record_sim("V3_PriorityRelay", f"V3_PriorityRelay_{sl}slot", sl, 0.0, " > ".join([x.split("_")[0] for x in best_ord]), cbps, sim_r, collect_1y=True)

    sat_ord = [s for s in ["S3_PolicyEvent", "S4_FreshFaceRotation", "S2_CycleEnergyAero"] if s in strat_specs_map]
    core_sat_sims_30 = {}
    for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
        _, s1_fl, s1_cfg, _ = winners["S1_GrowthMainline"]
        sim_c2 = simulate_pure_strategy_v3(
            mkt, top30["S1_GrowthMainline"], gates_map["S1_GrowthMainline"], s1_cfg,
            n_slots=2, min_score_entry=s1_fl, gap_lo=-0.03, gap_hi=0.045,
            buy_cost=bc, sell_cost=sc, strat_name="Core2_S1",
        )
        sim_st1 = simulate_priority_relay_v3(
            mkt, sat_ord, strat_specs_map, n_slots=1,
            buy_cost=bc, sell_cost=sc, relay_name="Sat1_Relay",
        )
        r_c2 = np.zeros_like(sim_c2["nav"])
        r_c2[1:] = sim_c2["nav"][1:] / np.maximum(sim_c2["nav"][:-1], 1e-12) - 1.0
        r_st1 = np.zeros_like(sim_st1["nav"])
        r_st1[1:] = sim_st1["nav"][1:] / np.maximum(sim_st1["nav"][:-1], 1e-12) - 1.0
        r_cs = (2.0 / 3.0) * r_c2 + (1.0 / 3.0) * r_st1
        tr_cs = pd.concat([sim_c2["trades"], sim_st1["trades"]], ignore_index=True)
        if not tr_cs.empty:
            tr_cs["strategy"] = "V3_Core2S1_Plus_Sat1"
        sim_cs = {
            "nav": np.cumprod(1.0 + r_cs),
            "active_days": sim_c2["active_days"] + sim_st1["active_days"],
            "trades": tr_cs,
        }
        if cbps == 30:
            core_sat_sims_30[3] = sim_cs
        _record_sim("V3_CoreSatellite", "V3_Core2S1_Plus_Sat1", 3, 0.0, "2xS1 + 1x(S3>S4>S2)", cbps, sim_cs, collect_1y=True)

    # C) S6_BJ30cm Satellite (astock2 ib6_v2_engine) + 85/15 Blend
    feat_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_features_full.parquet")
    ex_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_exec_full.parquet")
    a2_vp = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet")
    p1_s = pd.read_parquet(P1_VALVE_PARQ, columns=["date", "valve_e", "valve_e_30cm"])
    valve_bj = a2_vp.merge(p1_s, on="date", how="left")
    sc_bj = compute_bj30_scores(feat_bj, min_amt20=0.5)
    sw_bj = compute_bj30_switches(valve_bj)
    dates_bj = sw_bj["date"].tolist()
    esc_map = dict(zip(sw_bj["date"], sw_bj["bj_escape_lock"].astype(int)))
    exec_bj = build_exec_map(ex_bj)
    cands_bj = build_cand_dict(sc_bj, "ib6_v2_score")
    swm = dict(zip(sw_bj["date"], sw_bj["sw_a2_ma10_esc"].astype(int)))

    bj_nav_80 = None
    for cbps, c1w in [(80, 0.0040), (120, 0.0060)]:
        d_bj, tr_bj = simulate_bj30_portfolio(dates_bj, swm, esc_map, cands_bj, exec_bj, 2, "Trail_15pct", c1w, 0.0, True, True)
        res_w = eval_all_windows(d_bj, tr_bj)
        if cbps == 80:
            bj_nav_80 = d_bj
            # Collect S6 Past1Y trades
            if not tr_bj.empty:
                tr_bj_1y = tr_bj[tr_bj["entry_dt"] >= "2025-11-27"].copy()
                if not tr_bj_1y.empty:
                    tr_bj_1y["strategy"] = "S6_BJ30cm"
                    tr_bj_1y["slots"] = 2
                    tr_bj_1y["sub_strategy"] = "S6_BJ30cm"
                    tr_bj_1y["c6"] = tr_bj_1y["c6"].astype(str).str.zfill(6)
                    tr_bj_1y["name"] = tr_bj_1y["c6"].map(lambda c: stock_names.get(c, ""))
                    tr_bj_1y["sw2"] = "北交所30cm"
                    tr_bj_1y["sw3"] = "北交所30cm"
                    tr_bj_1y["buy_date"] = tr_bj_1y["entry_dt"]
                    tr_bj_1y["sell_date"] = tr_bj_1y["exit_dt"]
                    tr_bj_1y["ret_pct"] = (tr_bj_1y["net_ret"] * 100.0).round(2)
                    tr_bj_1y["peak_ret_pct"] = np.nan
                    tr_bj_1y["reason"] = tr_bj_1y["exit_reason"]
                    tr_bj_1y["entry_score"] = tr_bj_1y["score_at_entry"].round(2)
                    tr_bj_1y["entry_gap_pct"] = np.nan
                    past1y_dfs.append(tr_bj_1y[[
                        "strategy", "slots", "sub_strategy", "c6", "name", "sw2", "sw3",
                        "buy_date", "sell_date", "hold_days", "ret_pct", "peak_ret_pct",
                        "reason", "entry_score", "entry_gap_pct",
                    ]])
        # Compute Past1Y BJ metrics directly
        d_1y = d_bj[d_bj["date"] >= "2025-11-27"]
        p1y_tot = float(d_1y["nav_close"].iloc[-1] / max(d_bj[d_bj["date"] < "2025-11-27"]["nav_close"].iloc[-1], 1e-12) - 1.0) * 100.0 if not d_1y.empty else 0.0
        for wn_src, wn_dst in [("IS_21_24", "IS_21_24"), ("OOS_25_26", "OOS_25_26"), ("Full_5Y", "5Y_21_26"), ("YTD_2026", "YTD_2026")]:
            rw = res_w[wn_src]
            summary_rows.append({
                "group": "S6_BJ30cm_Satellite", "strategy": "S6_BJ30cm", "slots": 2,
                "entry_floor": 0.0, "exit_rule": "Trail_15pct+EscRadar", "cost_rt_bps": cbps,
                "era": wn_dst, "tot_ret_pct": rw["tot_pct"], "ex_csi300_pct": np.nan, "ex_chinext_pct": np.nan,
                "cagr_pct": rw["cagr_pct"], "mdd_pct": rw["mdd_pct"], "sharpe": rw["sharpe"],
                "calmar": rw["calmar"], "exposure_pct": rw["exp_pct"], "n_trades": rw["n_trades"],
                "ann_turn_x": np.nan, "win_pct": rw["win_pct"], "payoff": rw["pl_ratio"],
                "avg_hold_d": float(tr_bj["hold_days"].mean()) if not tr_bj.empty else np.nan,
                "ex_top1_pct": np.nan, "ex_top2_pct": np.nan, "ex_top3_pct": np.nan,
            })
        tr_1y_sub = tr_bj[tr_bj["entry_dt"] >= "2025-11-27"] if not tr_bj.empty else pd.DataFrame()
        summary_rows.append({
            "group": "S6_BJ30cm_Satellite", "strategy": "S6_BJ30cm", "slots": 2,
            "entry_floor": 0.0, "exit_rule": "Trail_15pct+EscRadar", "cost_rt_bps": cbps,
            "era": "Past1Y", "tot_ret_pct": round(p1y_tot, 2), "ex_csi300_pct": np.nan, "ex_chinext_pct": np.nan,
            "cagr_pct": round(p1y_tot, 2), "mdd_pct": np.nan, "sharpe": np.nan, "calmar": np.nan,
            "exposure_pct": np.nan, "n_trades": int(len(tr_1y_sub)),
            "ann_turn_x": np.nan,
            "win_pct": round(float((tr_1y_sub["net_ret"] > 0).mean() * 100.0), 1) if not tr_1y_sub.empty else 0.0,
            "payoff": np.nan,
            "avg_hold_d": round(float(tr_1y_sub["hold_days"].mean()), 1) if not tr_1y_sub.empty else 0.0,
            "ex_top1_pct": np.nan, "ex_top2_pct": np.nan, "ex_top3_pct": np.nan,
        })

    # D) 85% Main + 15% S6_BJ30cm (3-slot & 1-slot Relay + Core2_Sat1, 30bps main + 80bps BJ)
    for sl in (3, 1):
        comb = _comb_85_15(relay_sims_30[sl], dates, bj_nav_80)
        _record_sim("V3_Combined_85_15", f"V3_Relay85_Plus_S6BJ15_{sl}sl", sl, 0.0, "Relay+IB6V2_Trail15", 30, comb, collect_1y=False)
    comb_cs = _comb_85_15(core_sat_sims_30[3], dates, bj_nav_80)
    _record_sim("V3_Combined_85_15", "V3_CoreSat85_Plus_S6BJ15_3sl", 3, 0.0, "Core2Sat1+IB6V2_Trail15", 30, comb_cs, collect_1y=False)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(f"{V3_DIR}/v3_pure_strategies_summary.csv", index=False, encoding="utf-8-sig")

    df_1y = pd.concat(past1y_dfs, ignore_index=True) if past1y_dfs else pd.DataFrame()
    if not df_1y.empty:
        df_1y = df_1y.sort_values(["strategy", "slots", "buy_date", "c6"]).reset_index(drop=True)
    df_1y.to_csv(f"{V3_DIR}/v3_pure_past1y_trades.csv", index=False, encoding="utf-8-sig")

    trunc_proof = json.load(open(f"{V3_CACHE}/trunc_20241231_v3_proof.json", encoding="utf-8"))
    spec_out = {
        "version": "InstBeta_V3.0_PureLongHold_PriorityRelay",
        "architecture_fixes": [
            "彻底废除 5 策略混分 Regime_Router 大杂烩（杜绝 S5 保险/快递污染科技仓位）",
            "彻底废除 1 天总阀闪灭强制清仓 VALVE_OFF_CASH（V2.1 过去1年 30/36 笔被 1 天闪灭洗飞）",
            "彻底废除 10 天不到 15% 就换股 E5_SWAP（把胜宏/工业富联/麦格米特提前换飞）",
            "S5 低波慢牛按 Buwen 指令剔除主力与优先级顺位，全部火力聚焦 S1..S4 + S6_BJ30cm",
            "每策略独立持有期与宽轨止盈/MA破位状态机，按 V22.0 式冲突日胜率配对排出优先顺位接力开仓",
        ],
        "priority_order": best_ord,
        "priority_permutation_pre_oos_audit": perm_audit,
        "standalone_pre_oos_signal_stats": prio_stats,
        "winning_independent_configs": {
            sid: {
                "variant": winners[sid][0],
                "min_score_entry": winners[sid][1],
                "exit_cfg": winners[sid][2],
            }
            for sid in STRAT_IDS_V3
        },
        "s6_satellite": "astock2 ib6_v2_engine (sw_a2_ma10_esc + Trail_15pct + bj_escape_lock, 2 slots)",
        "truncation_2024_12_31_proof": trunc_proof,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{V3_DIR}/v3_pure_scorecards_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec_out, f, ensure_ascii=False, indent=2)

    check_mem("step3_complete")
    print("\n=== SUMMARY SNAPSHOT (30bps RT, 3-slot & 1-slot) ===", flush=True)
    sub_p = df_sum[(df_sum["cost_rt_bps"].isin([30, 80])) & (df_sum["era"].isin(["Guard_15_20", "IS_21_24", "OOS_25_26", "5Y_21_26", "12Y_15_26", "Past1Y"]))]
    print(sub_p[["strategy", "slots", "era", "tot_ret_pct", "ex_csi300_pct", "ex_chinext_pct", "mdd_pct", "sharpe", "calmar", "n_trades", "win_pct", "payoff", "avg_hold_d", "ex_top2_pct"]].to_string(index=False))
    print(f"\n[STEP3-V3 COMPLETE] Saved all deliverables to {V3_DIR} in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
