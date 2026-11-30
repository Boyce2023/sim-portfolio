#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_backtest_v2_valves.py
Controlled-variable backtest comparing V1.0 Original Valve vs 8 PIT V2 Beta Valves
(V2_Valve_A..H) using the EXACT SAME V1.0 daily scorecards (`_cache/scores/`).
Tests:
  - Mode_EntryOnly: same V1.0 exit rules, only replaces entry valve `active_regime_t`
  - Mode_ValveCash: forces next-open cash exit when valve closes (0% cash in bear/fake-bounce)
  - Mode_DynamicTier (for V2_Valve_C & V2_Valve_H): 100% Full (Tier 2) / 50% Half + IB5 defensive swap (Tier 1) / 0% Cash (Tier 0)
  - Board-specific filtering (for V2_Valve_E & V2_Valve_H): 10cm/20cm/30cm independent gates
First verifies 100% parity against V1.0 `simulate_portfolio`.
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
INST_ROOT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127"
W3_DIR = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"
OUT_DIR = f"{INST_ROOT}/v2_upgrade/p1_beta_valve"
sys.path.insert(0, W3_DIR)

from wave3_common import CACHE_DIR, get_grid_meta, check_mem, rss_mb
from backtest_engine import MarketArrays, simulate_portfolio, compute_era_metrics
from step2_build_and_backtest_scorecards import (
    ensure_all_daily_scores, build_router_candidates, build_regimes
)

ERAS = [
    ("5Y_21_26", "2021-01-04", "2026-11-26"),
    ("IS_21_24", "2021-01-04", "2024-12-31"),
    ("OOS_25_26", "2025-01-02", "2026-11-26"),
    ("YTD_2026", "2026-01-05", "2026-11-26"),
    ("Guard_15_20", "2015-01-05", "2020-12-31"),
]


def simulate_portfolio_v2(
    mkt: MarketArrays,
    top_candidates_by_day: list[tuple[np.ndarray, np.ndarray]],
    score_lookup_mat: np.ndarray | None,
    active_regime_t: np.ndarray,  # bool (T_e,) close-of-day t -> governs t+1 open
    n_slots: int = 1,
    exit_mode: str = "MA20_1d",
    gap_lo: float = -0.25,
    gap_hi: float = 0.25,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    min_score_entry: float = 10.0,
    valve_cash_exit: bool = False,
    valve_off_confirm_days: int = 1,
    tier_t: np.ndarray | None = None,  # 0/1/2 close-of-day t (2=100%, 1=50%, 0=0%)
    tier1_cands: list[tuple[np.ndarray, np.ndarray]] | None = None,
    tier1_smat: np.ndarray | None = None,
    board_gates: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,  # (g10, g20, g30) bool (T_e,)
    stock_board_id: np.ndarray | None = None,  # (T_e, N) int8: 0=10cm, 1=20cm, 2=30cm
) -> dict:
    """
    Exact daily-MTM A-share T+1 simulator supporting V2 Beta Valve mechanics.
    When valve_cash_exit=False, tier_t=None, board_gates=None: bit-for-bit identical to V1 simulate_portfolio.
    """
    b_cost = float(buy_cost)
    s_cost = float(sell_cost)
    T_e = mkt.T_e
    nav_daily = np.ones(T_e, dtype=np.float64)
    active_days = np.zeros(T_e, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    beta_off_streak = 0
    valve_off_streak = 0

    adj_o = mkt.adj_open
    adj_c_ff = mkt.adj_c_ff
    adj_h = mkt.adj_high
    adj_l = mkt.adj_low
    has_tr = mkt.has_trade
    buy_T1 = mkt.buyable_T1
    sell_op = mkt.sellable_open
    last_idx = mkt.last_trade_idx
    bt = mkt.board_type
    ma_map = {"MA10": mkt.ma10, "MA20": mkt.ma20, "MA30": mkt.ma30}

    for t in range(T_e):
        if t > 0:
            # Determine t-1 close state (known before 09:30 open on day t)
            tier_prev = int(tier_t[t - 1]) if tier_t is not None else (2 if active_regime_t[t - 1] else 0)
            target_cap = 1.0 if tier_prev >= 2 else (0.50 if tier_prev == 1 else 0.0)
            if tier_t is None and active_regime_t[t - 1]:
                target_cap = 1.0

            # 1a) Execute pending full exits & dynamic scale-downs at day t 09:30 open
            still_held = []
            for pos in positions:
                j = pos["j"]
                if pos["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_delist_end = (t >= last_idx[j])
                    if can_sell or is_delist_end:
                        raw_sell_px = float(adj_o[t, j]) if can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0 else float(adj_c_ff[min(t, max(0, last_idx[j])), j])
                        net_sell_px = raw_sell_px * (1.0 - s_cost)
                        proceeds = pos["shares"] * net_sell_px
                        cash += proceeds
                        ret = net_sell_px / pos["entry_px"] - 1.0
                        trades.append({
                            "j": j,
                            "entry_t": pos["entry_t"],
                            "exit_t": t,
                            "hold_days": t - pos["entry_t"],
                            "ret": float(ret),
                            "reason": pos["exit_reason"],
                        })
                        cd = 1 if pos["exit_reason"].startswith(("Fixed_", "SWAP_", "VALVE_")) else 3
                        cooldown_until[j] = t + cd
                    else:
                        still_held.append(pos)
                else:
                    still_held.append(pos)
            positions = still_held

            # Optional scale-down from 100% -> 50% when Tier drops 2 -> 1
            if tier_t is not None and target_cap == 0.50 and positions:
                eq_op_now = cash
                for p in positions:
                    pj = p["j"]
                    px_r = float(adj_o[t, pj]) if (has_tr[t, pj] and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c_ff[t - 1, pj])
                    eq_op_now += p["shares"] * px_r
                held_val = eq_op_now - cash
                if held_val > 0.60 * eq_op_now:
                    trim_frac = (held_val - 0.50 * eq_op_now) / max(held_val, 1e-12)
                    for p in positions:
                        pj = p["j"]
                        if bool(sell_op[t, pj]) and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0:
                            sh_sell = p["shares"] * trim_frac
                            p["shares"] -= sh_sell
                            cash += sh_sell * float(adj_o[t, pj]) * (1.0 - s_cost)

            # 1b) Open new positions at day t 09:30 open from t-1 close signal
            slots_free = n_slots - len(positions)
            if slots_free > 0 and active_regime_t[t - 1] and target_cap > 0.0:
                use_t1_pool = (tier_t is not None and tier_prev == 1 and tier1_cands is not None)
                cand_cols, cand_scores = tier1_cands[t - 1] if use_t1_pool else top_candidates_by_day[t - 1]
                if len(cand_cols) > 0:
                    held_js = {p["j"] for p in positions}
                    eq_open = cash
                    held_val_open = 0.0
                    for p in positions:
                        pj = p["j"]
                        px_ref = float(adj_o[t, pj]) if (has_tr[t, pj] and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c_ff[t - 1, pj])
                        v_p = p["shares"] * px_ref
                        eq_open += v_p
                        held_val_open += v_p

                    avail_budget = min(cash, max(0.0, eq_open * target_cap - held_val_open))
                    if avail_budget > 1e-6:
                        chosen = []
                        for cj, csc in zip(cand_cols, cand_scores):
                            if csc < min_score_entry:
                                break
                            cj = int(cj)
                            if cj in held_js or cooldown_until.get(cj, -1) > t:
                                continue
                            if board_gates is not None and stock_board_id is not None:
                                bid = int(stock_board_id[t - 1, cj])
                                if not board_gates[bid][t - 1]:
                                    continue
                            if not buy_T1[t - 1, cj]:
                                continue
                            op_px = float(adj_o[t, cj])
                            prev_c = float(adj_c_ff[t - 1, cj])
                            if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                                continue
                            gap = op_px / prev_c - 1.0
                            eff_lo = max(gap_lo, -0.03) if (bt[cj] != 2 and gap_lo < -0.03 and gap_hi <= 0.08) else gap_lo
                            if gap < eff_lo or gap > gap_hi:
                                continue
                            chosen.append((cj, op_px))
                            held_js.add(cj)
                            if len(chosen) >= slots_free:
                                break

                        if chosen:
                            slot_target = (eq_open * target_cap) / float(n_slots)
                            for idx_c, (cj, op_px) in enumerate(chosen):
                                rem = len(chosen) - idx_c
                                alloc = min(avail_budget / float(rem), slot_target if n_slots > 1 else avail_budget)
                                if alloc <= 1e-6:
                                    continue
                                entry_px = op_px * (1.0 + b_cost)
                                shares = alloc / entry_px
                                cash -= alloc
                                avail_budget -= alloc
                                atr_e = float(mkt.atr20[t - 1, cj]) if np.isfinite(mkt.atr20[t - 1, cj]) else 0.03
                                positions.append({
                                    "j": cj,
                                    "shares": shares,
                                    "entry_t": t,
                                    "entry_px": entry_px,
                                    "peak_c": float(adj_c_ff[t, cj]) if np.isfinite(adj_c_ff[t, cj]) else op_px,
                                    "below_ma_streak": 0,
                                    "pending_exit": False,
                                    "exit_reason": "",
                                    "entry_atr": max(0.015, atr_e),
                                })

        # 2) Close of day t: MTM & Exit evaluation for t+1 open
        eq_close = cash
        for p in positions:
            j = p["j"]
            c_t = float(adj_c_ff[t, j])
            if not np.isfinite(c_t) or c_t <= 0:
                c_t = p["entry_px"]
            eq_close += p["shares"] * c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t

        nav_daily[t] = eq_close
        active_days[t] = len(positions)

        if t == T_e - 1:
            break

        beta_off_streak = 0 if mkt.is_beta_on[t] else (beta_off_streak + 1)
        valve_off_streak = 0 if active_regime_t[t] else (valve_off_streak + 1)

        # Hysteresis Swap candidate check
        best_new_j, best_new_sc = -1, -1e9
        tier_now = int(tier_t[t]) if tier_t is not None else (2 if active_regime_t[t] else 0)
        smat_use_now = tier1_smat if (tier_t is not None and tier_now == 1 and tier1_smat is not None) else score_lookup_mat
        if exit_mode.startswith("Hyst_Swap_") and active_regime_t[t]:
            c_pool = tier1_cands[t] if (tier_t is not None and tier_now == 1 and tier1_cands is not None) else top_candidates_by_day[t]
            cand_cols, cand_scores = c_pool
            held_set = {p["j"] for p in positions}
            for cj, csc in zip(cand_cols, cand_scores):
                cj = int(cj)
                if board_gates is not None and stock_board_id is not None:
                    bid = int(stock_board_id[t, cj])
                    if not board_gates[bid][t]:
                        continue
                if cj not in held_set and buy_T1[t, cj]:
                    best_new_j, best_new_sc = cj, float(csc)
                    break

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1
            c_t = float(adj_c_ff[t, j])
            trig = False
            reason = ""

            if t >= last_idx[j]:
                trig, reason = True, "DELIST_END"
            elif valve_cash_exit and (valve_off_streak >= valve_off_confirm_days):
                trig, reason = True, "VALVE_OFF_CASH"
            elif valve_cash_exit and board_gates is not None and stock_board_id is not None and (not board_gates[int(stock_board_id[t, j])][t]):
                trig, reason = True, "VALVE_BOARD_OFF"
            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if hold_d >= H:
                    trig, reason = True, exit_mode
            elif exit_mode in ("MA10_1d", "MA20_1d", "MA30_1d"):
                mk = exit_mode.split("_")[0]
                mv = float(ma_map[mk][t, j])
                if np.isfinite(mv) and c_t < mv:
                    trig, reason = True, exit_mode
            elif exit_mode == "MA20_2d":
                mv = float(mkt.ma20[t, j])
                if np.isfinite(mv) and c_t < mv:
                    p["below_ma_streak"] += 1
                else:
                    p["below_ma_streak"] = 0
                if p["below_ma_streak"] >= 2:
                    trig, reason = True, "MA20_2d"
            elif exit_mode in ("Trail_8pct", "Trail_10pct", "Trail_12pct", "Trail_15pct"):
                thr = float(exit_mode.split("_")[1].replace("pct", "")) / 100.0
                if c_t <= p["peak_c"] * (1.0 - thr):
                    trig, reason = True, exit_mode
            elif exit_mode == "ATR_3x":
                if c_t <= p["peak_c"] * (1.0 - 3.0 * p["entry_atr"]):
                    trig, reason = True, "ATR_3x"
            elif exit_mode == "Climax_MA20":
                a20 = float(mkt.amt20[t, j])
                amt_t = float(mkt.amount[t, j])
                r_t = float(mkt.ret_1d[t, j]) if np.isfinite(mkt.ret_1d[t, j]) else 0.0
                hi_t, lo_t, op_t = float(adj_h[t, j]), float(adj_l[t, j]), float(adj_o[t, j])
                rng_t = max(hi_t - lo_t, 1e-4)
                up_shad = (hi_t - max(op_t, c_t)) / rng_t
                if np.isfinite(a20) and a20 > 0 and amt_t >= 2.2 * a20 and (r_t < 0 or up_shad >= 0.45):
                    trig, reason = True, "CLIMAX"
                else:
                    mv = float(mkt.ma20[t, j])
                    if np.isfinite(mv) and c_t < mv:
                        trig, reason = True, "MA20_FALLBACK"
            elif exit_mode.startswith("Hyst_Swap_"):
                gap_req = float(exit_mode.split("_")[2])
                mv20 = float(mkt.ma20[t, j])
                mv10 = float(mkt.ma10[t, j])
                if c_t <= p["peak_c"] * 0.88:
                    trig, reason = True, "TRAIL_12"
                elif np.isfinite(mv20) and c_t < mv20 and hold_d >= 3:
                    p["below_ma_streak"] += 1
                    if p["below_ma_streak"] >= 2:
                        trig, reason = True, "MA20_STOP"
                else:
                    p["below_ma_streak"] = 0

                if (not trig) and hold_d >= 7 and best_new_j >= 0 and np.isfinite(mv10) and c_t < mv10 and smat_use_now is not None:
                    raw_s = float(smat_use_now[t, j])
                    if raw_s > 0:
                        if best_new_sc - raw_s >= gap_req:
                            trig, reason = True, f"SWAP_{int(gap_req)}"
                    elif best_new_sc >= 65.0:
                        trig, reason = True, f"SWAP_{int(gap_req)}"
            elif exit_mode == "Regime_Defense":
                mv20 = float(mkt.ma20[t, j])
                mv10 = float(mkt.ma10[t, j])
                # In V2 mode when active_regime_t is V2 valve, tighten when valve closes OR beta off
                off_cond = (not active_regime_t[t]) if valve_cash_exit else (beta_off_streak >= 3)
                if off_cond:
                    if (np.isfinite(mv10) and c_t < mv10) or (c_t <= p["peak_c"] * 0.90):
                        trig, reason = True, "BETA_OFF_MA10"
                else:
                    if c_t <= p["peak_c"] * 0.86:
                        trig, reason = True, "TRAIL_14"
                    elif np.isfinite(mv20) and c_t < mv20 and hold_d >= 3:
                        p["below_ma_streak"] += 1
                        if p["below_ma_streak"] >= 2:
                            trig, reason = True, "MA20_2d"
                    else:
                        p["below_ma_streak"] = 0

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    for p in positions:
        j = p["j"]
        c_end = float(adj_c_ff[T_e - 1, j])
        net_px = c_end * (1.0 - s_cost)
        trades.append({
            "j": j,
            "entry_t": p["entry_t"],
            "exit_t": T_e - 1,
            "hold_days": (T_e - 1) - p["entry_t"] + 1,
            "ret": float(net_px / p["entry_px"] - 1.0),
            "reason": "EOD_OPEN",
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}


def build_stock_board_id(meta: dict) -> np.ndarray:
    """Return (T_e, N) int8 board ID: 0=10cm, 1=20cm, 2=30cm BSE."""
    T_e, N = meta["T_e"], meta["N"]
    dates = meta["dates_ev"]
    tickers = meta["tickers_2b"]
    bt = np.load(f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap/raw/board_type.npy")
    bid = np.zeros((T_e, N), dtype=np.int8)
    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    bid[:, is_kcb] = 1
    i20 = int(np.searchsorted(dates, "2020-08-24"))
    if i20 < T_e:
        bid[i20:, is_cyb] = 1
    bid[:, bt == 2] = 2
    return bid


def main():
    t0 = time.time()
    meta = get_grid_meta()
    top_by_sid, mat_paths = ensure_all_daily_scores(meta)
    r_cands, r_mat_path = build_router_candidates(top_by_sid, mat_paths, meta)
    top_all = dict(top_by_sid)
    top_all["Regime_Router"] = r_cands
    mat_path_all = dict(mat_paths)
    mat_path_all["Regime_Router"] = r_mat_path

    act_v1 = build_regimes(meta)
    mkt = MarketArrays(meta)
    valves = pd.read_parquet(f"{OUT_DIR}/beta_valve_v2_pit.parquet")
    assert np.array_equal(valves["date"].to_numpy(str), meta["dates_ev"]), "Valve date mismatch!"

    stock_bid = build_stock_board_id(meta)

    # 1. Parity assertion against V1.0 simulate_portfolio
    rm_arr = np.load(mat_path_all["Regime_Router"], mmap_mode="r")
    s_v1_ref = simulate_portfolio(mkt, top_all["Regime_Router"], rm_arr, act_v1["Regime_Router"], n_slots=1, exit_mode="Hyst_Swap_15", gap_lo=-0.03, gap_hi=0.06, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
    s_v2_ref = simulate_portfolio_v2(mkt, top_all["Regime_Router"], rm_arr, act_v1["Regime_Router"], n_slots=1, exit_mode="Hyst_Swap_15", gap_lo=-0.03, gap_hi=0.06, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
    max_nav_diff = float(np.max(np.abs(s_v1_ref["nav"] - s_v2_ref["nav"])))
    assert max_nav_diff < 1e-9, f"Simulator parity mismatch: {max_nav_diff}"
    print(f"[Parity Check PASS] V1 vs V2 base simulator max NAV diff = {max_nav_diff:.2e}", flush=True)
    del rm_arr

    # Pre-load score lookup matrices needed for Hyst_Swap_15 and Dynamic Tier 1 (IB5)
    smat_router = np.load(mat_path_all["Regime_Router"], mmap_mode="r")
    smat_ib3 = np.load(mat_path_all["IB3_SubBetaRotation"], mmap_mode="r")
    smat_ib5 = np.load(mat_path_all["IB5_SlowBullQuality"], mmap_mode="r")
    cands_ib5 = top_all["IB5_SlowBullQuality"]

    # Valve definitions
    v_bools = {
        "V1_Orig_Valve": (valves["is_beta_on"].to_numpy(int) == 1),
        "V2_Valve_A": (valves["valve_a"].to_numpy(int) == 1),
        "V2_Valve_B": (valves["valve_b"].to_numpy(int) == 1),
        "V2_Valve_C": (valves["valve_c"].to_numpy(int) == 1),
        "V2_Valve_D": (valves["valve_d"].to_numpy(int) == 1),
        "V2_Valve_E": (valves["valve_e"].to_numpy(int) == 1),
        "V2_Valve_F": (valves["valve_f"].to_numpy(int) == 1),
        "V2_Valve_G": (valves["valve_g"].to_numpy(int) == 1),
        "V2_Valve_H": (valves["valve_h"].to_numpy(int) == 1),
    }
    fast_lane = (valves["policy_rev_fast_lane"].to_numpy(int) == 1)
    g10 = (valves["valve_e_10cm"].to_numpy(int) == 1)
    g20 = (valves["valve_e_20cm"].to_numpy(int) == 1)
    g30 = (valves["valve_e_30cm"].to_numpy(int) == 1)
    c_tier = valves["valve_c_tier"].to_numpy(np.int8)
    h_tier = valves["valve_h_tier"].to_numpy(np.int8)

    # Core strategy configs matching V1.0 empirical benchmark
    STRATS = [
        ("Regime_Router", 1, "Hyst_Swap_15", (-0.03, 0.06), 0.00125, 0.00175, 30),
        ("IB3_SubBetaRotation", 1, "Regime_Defense", (-0.03, 0.06), 0.00125, 0.00175, 30),
        ("IB3_SubBetaRotation", 1, "Hyst_Swap_15", (-0.03, 0.06), 0.00125, 0.00175, 30),
        ("IB2_MainTrend", 1, "MA20_1d", (-0.03, 0.06), 0.00125, 0.00175, 30),
        ("IB1_PolicySurge", 1, "Fixed_20d", (-0.03, 0.05), 0.00125, 0.00175, 30),
        ("IB5_SlowBullQuality", 1, "Regime_Defense", (-0.03, 0.05), 0.00125, 0.00175, 30),
        ("IB6_30cmPolicyRocket", 1, "MA10_1d", (-0.03, 0.08), 0.00125, 0.00175, 30),
        ("IB6_30cmPolicyRocket", 1, "MA10_1d", (-0.03, 0.08), 0.00600, 0.00650, 125),
        ("Regime_Router", 3, "Hyst_Swap_15", (-0.03, 0.06), 0.00125, 0.00175, 30),
        ("IB3_SubBetaRotation", 3, "Hyst_Swap_15", (-0.03, 0.06), 0.00125, 0.00175, 30),
    ]

    def _get_entry_gate(vname: str, sid: str) -> np.ndarray:
        if vname == "V1_Orig_Valve":
            return act_v1[sid]
        vb = v_bools[vname]
        if sid == "IB1_PolicySurge":
            return (act_v1["IB1_PolicySurge"] | fast_lane) & vb
        if sid == "IB5_SlowBullQuality":
            return vb
        if sid == "IB6_30cmPolicyRocket":
            if vname in ("V2_Valve_E", "V2_Valve_H"):
                return act_v1["IB6_30cmPolicyRocket"] & g30
            return act_v1["IB6_30cmPolicyRocket"] & vb
        return vb

    rows = []
    # Also store yearly detail for key Router & IB3 runs
    yearly_records = []

    def _record(vname: str, mode: str, sid: str, n_sl: int, em: str, cbps: int, sim: dict):
        for elab, es, ee in ERAS:
            me = compute_era_metrics(sim, mkt, es, ee, n_slots=n_sl)
            if me:
                rows.append({
                    "valve": vname,
                    "exec_mode": mode,
                    "strategy": sid,
                    "slots": n_sl,
                    "exit_mode": em,
                    "cost_rt_bps": cbps,
                    "era": elab,
                    **me,
                })
        if n_sl == 1 and sid in ("Regime_Router", "IB3_SubBetaRotation") and em in ("Hyst_Swap_15", "Regime_Defense"):
            dates = mkt.dates
            nav = sim["nav"]
            act = sim["active_days"] > 0
            c300 = mkt.bm["csi300_close"]
            for yr in sorted(set(str(d)[:4] for d in dates)):
                idx = np.flatnonzero(np.array([str(d).startswith(yr) for d in dates]))
                i0, i1 = int(idx[0]), int(idx[-1])
                base = nav[i0 - 1] if i0 > 0 else 1.0
                ret = float(nav[i1] / max(base, 1e-12) - 1.0)
                sub = np.concatenate(([1.0], nav[i0 : i1 + 1] / max(base, 1e-12)))
                pk = np.maximum.accumulate(sub)
                mdd = float(np.min(sub / np.maximum(pk, 1e-12) - 1.0))
                b_base = c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]
                b_ret = float(c300[i1] / max(b_base, 1e-9) - 1.0)
                yearly_records.append({
                    "valve": vname, "exec_mode": mode, "strategy": sid, "exit_mode": em, "year": yr,
                    "ret_pct": round(ret * 100, 2), "mdd_pct": round(mdd * 100, 2),
                    "ex_csi300_pct": round((ret - b_ret) * 100, 2),
                    "exposure_pct": round(float(act[i0 : i1 + 1].mean() * 100), 1),
                })

    for vname in ["V1_Orig_Valve", "V2_Valve_A", "V2_Valve_B", "V2_Valve_C", "V2_Valve_D", "V2_Valve_E", "V2_Valve_F", "V2_Valve_G", "V2_Valve_H"]:
        for sid, n_sl, em, (glo, ghi), bc, sc, cbps in STRATS:
            smat = smat_router if sid == "Regime_Router" else (smat_ib3 if sid == "IB3_SubBetaRotation" else (smat_ib5 if sid == "IB5_SlowBullQuality" else None))
            smat_use = smat if em.startswith("Hyst_Swap_") else None
            gate = _get_entry_gate(vname, sid)

            bg_tuple = (g10, g20, g30) if vname in ("V2_Valve_E", "V2_Valve_H") else None

            # Mode 1: Pure EntryOnly control (exact V1.0 exit rules)
            sim_e = simulate_portfolio_v2(
                mkt, top_all[sid], smat_use, gate, n_slots=n_sl, exit_mode=em,
                gap_lo=glo, gap_hi=ghi, buy_cost=bc, sell_cost=sc, min_score_entry=10.0,
                valve_cash_exit=False, board_gates=bg_tuple, stock_board_id=stock_bid,
            )
            _record(vname, "Mode_EntryOnly", sid, n_sl, em, cbps, sim_e)

            # Mode 2: ValveCash (auto shutoff to cash when valve closes; 1d confirm)
            sim_c = simulate_portfolio_v2(
                mkt, top_all[sid], smat_use, gate, n_slots=n_sl, exit_mode=em,
                gap_lo=glo, gap_hi=ghi, buy_cost=bc, sell_cost=sc, min_score_entry=10.0,
                valve_cash_exit=True, valve_off_confirm_days=1,
                board_gates=bg_tuple, stock_board_id=stock_bid,
            )
            _record(vname, "Mode_ValveCash", sid, n_sl, em, cbps, sim_c)

            # Mode 2b: 2-day off confirm for top dynamic / hysteresis comparison
            if vname in ("V2_Valve_B", "V2_Valve_D", "V2_Valve_F", "V2_Valve_H") and n_sl == 1 and sid in ("Regime_Router", "IB3_SubBetaRotation"):
                sim_c2 = simulate_portfolio_v2(
                    mkt, top_all[sid], smat_use, gate, n_slots=n_sl, exit_mode=em,
                    gap_lo=glo, gap_hi=ghi, buy_cost=bc, sell_cost=sc, min_score_entry=10.0,
                    valve_cash_exit=True, valve_off_confirm_days=2,
                    board_gates=bg_tuple, stock_board_id=stock_bid,
                )
                _record(vname, "Mode_ValveCash_2d", sid, n_sl, em, cbps, sim_c2)

            # Mode 3: Dynamic 3-Tier (100% / 50%+IB5 / 0%) for V2_Valve_C and V2_Valve_H
            if vname in ("V2_Valve_C", "V2_Valve_H") and sid in ("Regime_Router", "IB3_SubBetaRotation", "IB2_MainTrend", "IB1_PolicySurge"):
                t_arr = c_tier if vname == "V2_Valve_C" else h_tier
                # For Regime_Router, Tier 1 switches candidate pool to low-drawdown IB5 + 50% size!
                t1_cands = cands_ib5 if sid == "Regime_Router" else None
                t1_smat = smat_ib5 if sid == "Regime_Router" else None
                sim_t = simulate_portfolio_v2(
                    mkt, top_all[sid], smat_use, gate, n_slots=n_sl, exit_mode=em,
                    gap_lo=glo, gap_hi=ghi, buy_cost=bc, sell_cost=sc, min_score_entry=10.0,
                    valve_cash_exit=True, valve_off_confirm_days=1,
                    tier_t=t_arr, tier1_cands=t1_cands, tier1_smat=t1_smat,
                    board_gates=bg_tuple, stock_board_id=stock_bid,
                )
                _record(vname, "Mode_DynamicTier", sid, n_sl, em, cbps, sim_t)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(f"{OUT_DIR}/v2_beta_valve_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yearly_records).to_csv(f"{OUT_DIR}/_v2_valve_yearly_detail.csv", index=False, encoding="utf-8-sig")

    check_mem("backtest_v2_valves")
    print(f"[Backtest DONE] rows={len(df_out)}, elapsed={time.time()-t0:.1f}s, peak RSS={rss_mb():.1f} MB", flush=True)

    # Compact scoreboard printout for Regime_Router (1slot, Hyst_Swap_15) & IB3 (1slot, Regime_Defense)
    for sid, em, mode_focus in [
        ("Regime_Router", "Hyst_Swap_15", "Mode_ValveCash"),
        ("Regime_Router", "Hyst_Swap_15", "Mode_EntryOnly"),
        ("Regime_Router", "Hyst_Swap_15", "Mode_DynamicTier"),
        ("IB3_SubBetaRotation", "Regime_Defense", "Mode_ValveCash"),
        ("IB3_SubBetaRotation", "Regime_Defense", "Mode_EntryOnly"),
    ]:
        sub = df_out[(df_out["strategy"] == sid) & (df_out["slots"] == 1) & (df_out["exit_mode"] == em) & (df_out["exec_mode"] == mode_focus)]
        if sub.empty:
            continue
        piv = sub.pivot(index="valve", columns="era", values=["tot_ret_pct", "mdd_pct", "calmar", "exposure_pct"])
        cols_order = []
        for e in ["5Y_21_26", "IS_21_24", "OOS_25_26", "YTD_2026", "Guard_15_20"]:
            for m in ["tot_ret_pct", "mdd_pct"]:
                if (m, e) in piv.columns:
                    cols_order.append((m, e))
        if ("calmar", "5Y_21_26") in piv.columns:
            cols_order.append(("calmar", "5Y_21_26"))
        if ("exposure_pct", "5Y_21_26") in piv.columns:
            cols_order.append(("exposure_pct", "5Y_21_26"))
        print(f"\n=== {sid} ({em}) [{mode_focus}] ===")
        print(piv[cols_order].round(2).to_string())


if __name__ == "__main__":
    main()
