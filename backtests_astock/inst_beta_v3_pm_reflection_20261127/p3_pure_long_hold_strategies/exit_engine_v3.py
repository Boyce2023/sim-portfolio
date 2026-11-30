#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
exit_engine_v3.py
Pure Long-Hold Exit & V22.0-style Priority-Relay Backtest Engine for InstBeta V3.0.
Key Guarantees:
1) ZERO `VALVE_OFF_CASH` 1-day market whipsaw forced liquidation!
2) ZERO `E5_SWAP_*` 10-day <15% short-sighted stock swapping!
3) Macro / Beta gates ONLY gate opening NEW positions; open positions are managed strictly by
   their own strategy's independent exit state machine (holding period variable 15d..60d+ / wide-rail trail / MA break).
4) Strict A-share T+1 execution:
   - `buyable_open`: excludes 09:30 limit-up open (op >= zt_px - 0.01), mainboard ST 5%.
   - `sellable_open`: defers 09:30 limit-down open (op <= dt_px + 0.01) or suspension (`DtDefer`).
   - Costs: 30bps RT (12.5bps buy / 17.5bps sell incl. stamp duty) + 50bps RT stress (22.5 / 27.5bps).
5) Supports BOTH:
   - Single-strategy independent backtesting (sweeping holding-period / wide-rail variants), AND
   - V22.0-style Priority-Relay multi-strategy simulator (`simulate_priority_relay_v3`), where each open slot
     tracks which strategy opened it and runs ONLY that strategy's independent exit rules until exit!
Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from _common_v3 import W2B_MMAP, W3_CACHE, P2_CACHE, V3_CACHE, check_mem

V1_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards"
P2_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p2_exit_and_entry_floor"
for _p in (V1_DIR, P2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exit_engine_v2 import MarketArraysV2


class MarketArraysV3(MarketArraysV2):
    """Extends MarketArraysV2 with causal V3 benchmarks (ChiNext) & SW2 MA60 / slow-bear flags."""

    def __init__(self, meta: dict):
        super().__init__(meta)
        i0 = meta["i0_2b"]
        self.sw2_ma60 = np.load(f"{V3_CACHE}/sw2_ma60.npy", mmap_mode="r")
        self.ret_250d = np.load(f"{V3_CACHE}/ret_250d.npy", mmap_mode="r")
        self.gates_df = pd.read_parquet(f"{V3_CACHE}/gates_v3_pit.parquet")
        assert np.array_equal(self.gates_df["date"].to_numpy(str), self.dates), "gates_v3 date mismatch!"
        self.growth_bear_5d = (self.gates_df["growth_bear_5d"].to_numpy(int) == 1)
        self.cycle_bear_5d = (self.gates_df["cycle_bear_5d"].to_numpy(int) == 1)
        self.s3_anchor_brk = (self.gates_df["s3_anchor_brk"].to_numpy(int) == 1)


def eval_long_hold_exit(
    pos: dict,
    t: int,
    mkt: MarketArraysV3,
    exit_cfg: dict,
) -> tuple[bool, str]:
    """
    Pure independent long-hold exit state machine for a single open position.
    No 1-day macro valve kill, no 10-day swap!
    """
    j = pos["j"]
    hold_d = t - pos["entry_t"] + 1
    c_t = float(mkt.adj_c_ff[t, j])
    ret_c = c_t / pos["entry_px"] - 1.0
    peak_c = pos["peak_c"]
    peak_ret = peak_c / pos["entry_px"] - 1.0

    if t >= mkt.last_trade_idx[j]:
        return True, "DELIST_END"

    mode = exit_cfg["mode"]

    # 1) Policy Event fixed-min-hold + trend mode
    if mode == "POLICY_20D_TREND":
        hard_stop = float(exit_cfg.get("init_stop", 0.09))
        min_h = int(exit_cfg.get("min_hold", 20))
        max_h = int(exit_cfg.get("max_hold", 40))
        trail_arm = float(exit_cfg.get("trail_arm", 0.25))
        trail_pct = float(exit_cfg.get("trail_pct", 0.16))
        if ret_c <= -hard_stop and peak_ret < 0.12:
            return True, "INIT_HARD_STOP"
        if bool(exit_cfg.get("use_anchor_brk", False)) and hold_d >= 5 and mkt.s3_anchor_brk[t] and ret_c < 0.02:
            return True, "S3_ANCHOR_BRK"
        if peak_ret >= trail_arm and c_t <= peak_c * (1.0 - trail_pct):
            return True, "WIDE_TRAIL"
        if hold_d >= max_h:
            return True, f"MAX_HOLD_{max_h}D"
        mv20 = float(mkt.ma20[t, j])
        pos["below_ma20"] = (pos.get("below_ma20", 0) + 1) if (np.isfinite(mv20) and c_t < mv20) else 0
        if hold_d >= min_h and pos["below_ma20"] >= 2:
            return True, f"POST{min_h}_MA20_2D"
        return False, ""

    if mode == "FIXED_HOLD":
        H = int(exit_cfg["hold_days"])
        hard_stop = float(exit_cfg.get("init_stop", 0.10))
        if ret_c <= -hard_stop:
            return True, "INIT_HARD_STOP"
        if hold_d >= H:
            return True, f"FIXED_{H}D"
        return False, ""

    # 2) Long-Hold Wide-Rail Trend State Machine (for S1, S2, S4)
    init_stop_days = int(exit_cfg.get("init_stop_days", 10))
    init_stop = float(exit_cfg.get("init_stop", 0.09))
    hard_stop_after = float(exit_cfg.get("hard_stop_after", 0.10))
    be_arm = float(exit_cfg.get("be_arm", 0.18))
    be_floor = float(exit_cfg.get("be_floor", -0.02))
    trail_arm = float(exit_cfg.get("trail_arm", 0.25))
    trail_pct = float(exit_cfg.get("trail_pct", 0.17))
    ma_type = exit_cfg.get("ma_type", "MA20")     # MA20 or MA30
    ma_confirm = int(exit_cfg.get("ma_confirm", 3))
    ma_min_hold = int(exit_cfg.get("ma_min_hold", 10))
    use_climax = bool(exit_cfg.get("use_climax", True))
    climax_arm = float(exit_cfg.get("climax_arm", 0.30))
    use_sw2_tide = bool(exit_cfg.get("use_sw2_tide", True))
    sw2_min_hold = int(exit_cfg.get("sw2_min_hold", 8))
    bear_guard = exit_cfg.get("bear_guard", None)  # "growth_5d" / "cycle_5d" / None
    max_hold = int(exit_cfg.get("max_hold", 999))

    ma_arr = mkt.ma30 if ma_type == "MA30" else mkt.ma20
    mv = float(ma_arr[t, j])
    mv20 = float(mkt.ma20[t, j])
    pos["below_ma"] = (pos.get("below_ma", 0) + 1) if (np.isfinite(mv) and c_t < mv) else 0
    pos["below_ma20"] = (pos.get("below_ma20", 0) + 1) if (np.isfinite(mv20) and c_t < mv20) else 0

    # Track SW2 below MA20 streak
    g2 = int(mkt.sw_l2[t, j])
    if 0 <= g2 < mkt.sw2_idx.shape[1] and g2 != mkt.unk2:
        s_idx = float(mkt.sw2_idx[t, g2])
        s_m20 = float(mkt.sw2_ma20[t, g2])
        sw2_wk = np.isfinite(s_idx) and np.isfinite(s_m20) and (s_idx < s_m20)
    else:
        sw2_wk = False
    pos["sw2_below20"] = (pos.get("sw2_below20", 0) + 1) if sw2_wk else 0

    # A) Initial wrong-entry stop & mild breakeven guard before wide trail arms
    if peak_ret < be_arm:
        if hold_d <= init_stop_days:
            if ret_c <= -init_stop:
                return True, "INIT_STOP"
        else:
            if ret_c <= -hard_stop_after:
                return True, "HARD_STOP"
    elif peak_ret < trail_arm:
        if ret_c <= be_floor:
            return True, "BE_PROTECT"
    else:
        # Wide-rail trailing stop once up >= trail_arm (e.g. +25%)
        if c_t <= peak_c * (1.0 - trail_pct):
            return True, "WIDE_TRAIL"

    # B) Climax blow-off top distribution (strictly only on big winners >= +30% with massive turnover & upper shadow)
    if use_climax and hold_d >= 5 and peak_ret >= climax_arm and ret_c >= 0.18:
        tr_rat = float(mkt.turn_ratio_pre20[t, j])
        clv_v = float(mkt.clv[t, j])
        r1_v = float(mkt.ret_1d[t, j]) if np.isfinite(mkt.ret_1d[t, j]) else 0.0
        if np.isfinite(tr_rat) and tr_rat >= 2.8 and np.isfinite(clv_v) and clv_v < 0.32 and r1_v < 0.0:
            return True, "CLIMAX_TOP"

    # C) Trend MA20/MA30 multi-day confirmed break (after ma_min_hold)
    if hold_d >= ma_min_hold and pos["below_ma"] >= ma_confirm:
        return True, f"{ma_type}_{ma_confirm}D_BRK"

    # D) SW2 mainline structural tide-out (industry < MA20 for >=3 days AND stock < MA20 for >=2 days)
    if use_sw2_tide and hold_d >= sw2_min_hold and pos["sw2_below20"] >= 3 and pos["below_ma20"] >= 2:
        return True, "SW2_TIDE_OUT"

    # E) Slow 5-day bear crash protection (ONLY when index < MA20 for 5 consecutive days AND stock < MA20 for 2 days)
    if bear_guard == "growth_5d" and hold_d >= 5 and mkt.growth_bear_5d[t] and pos["below_ma20"] >= 2:
        return True, "BEAR5D_STOCK_BRK"
    if bear_guard == "cycle_5d" and hold_d >= 5 and mkt.cycle_bear_5d[t] and pos["below_ma20"] >= 2:
        return True, "CYC5D_STOCK_BRK"

    # F) Max holding horizon cap (if finite)
    if hold_d >= max_hold:
        return True, f"MAX_HOLD_{max_hold}D"

    return False, ""


def simulate_pure_strategy_v3(
    mkt: MarketArraysV3,
    cands_by_day: list[tuple[np.ndarray, np.ndarray]],
    entry_gate_t: np.ndarray,
    exit_cfg: dict,
    n_slots: int = 1,
    min_score_entry: float = 70.0,
    gap_lo: float = -0.03,
    gap_hi: float = 0.045,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    strat_name: str = "S1",
) -> dict:
    """Single pure strategy T+1 open-to-open portfolio simulator."""
    T_e = mkt.T_e
    nav_daily = np.ones(T_e, dtype=np.float64)
    active_days = np.zeros(T_e, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    turnover_notional = 0.0

    adj_o = mkt.adj_open
    adj_c_ff = mkt.adj_c_ff
    has_tr = mkt.has_trade
    buy_T1 = mkt.buyable_T1
    sell_op = mkt.sellable_open
    last_idx = mkt.last_trade_idx

    for t in range(T_e):
        if t > 0:
            still = []
            for pos in positions:
                j = pos["j"]
                if pos["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_delist = (t >= last_idx[j])
                    if can_sell or is_delist:
                        raw_sell = (
                            float(adj_o[t, j])
                            if can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0
                            else float(adj_c_ff[min(t, max(0, last_idx[j])), j])
                        )
                        net_sell = raw_sell * (1.0 - sell_cost)
                        proceeds = pos["shares"] * net_sell
                        cash += proceeds
                        turnover_notional += proceeds / max(nav_daily[t - 1], 1e-12)
                        ret = net_sell / pos["entry_px"] - 1.0
                        peak_ret = pos["peak_c"] / pos["entry_px"] - 1.0
                        trades.append({
                            "strategy": strat_name,
                            "sub_strategy": strat_name,
                            "j": j,
                            "entry_t": pos["entry_t"],
                            "exit_t": t,
                            "hold_days": t - pos["entry_t"],
                            "ret": float(ret),
                            "peak_ret": float(peak_ret),
                            "reason": pos["exit_reason"],
                            "entry_score": pos["entry_score"],
                            "entry_gap": pos["entry_gap"],
                        })
                        cooldown_until[j] = t + 3
                    else:
                        still.append(pos)
                else:
                    still.append(pos)
            positions = still

            slots_free = n_slots - len(positions)
            if slots_free > 0 and entry_gate_t[t - 1]:
                cand_cols, cand_scores = cands_by_day[t - 1]
                if len(cand_cols) > 0:
                    held_js = {p["j"] for p in positions}
                    eq_open = cash
                    for p in positions:
                        pj = p["j"]
                        px_r = float(adj_o[t, pj]) if (has_tr[t, pj] and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c_ff[t - 1, pj])
                        eq_open += p["shares"] * px_r

                    chosen = []
                    for cj, csc in zip(cand_cols, cand_scores):
                        csc_f = float(csc)
                        if csc_f < min_score_entry:
                            break
                        cj = int(cj)
                        if cj in held_js or cooldown_until.get(cj, -1) > t:
                            continue
                        if not buy_T1[t - 1, cj]:
                            continue
                        op_px = float(adj_o[t, cj])
                        prev_c = float(adj_c_ff[t - 1, cj])
                        if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                            continue
                        gap = op_px / prev_c - 1.0
                        if gap < gap_lo or gap > gap_hi:
                            continue
                        chosen.append((cj, op_px, csc_f, gap))
                        held_js.add(cj)
                        if len(chosen) >= slots_free:
                            break

                    if chosen:
                        slot_target = eq_open / float(n_slots)
                        for idx_c, (cj, op_px, csc_f, gap_f) in enumerate(chosen):
                            rem = len(chosen) - idx_c
                            alloc = min(cash / float(rem), slot_target if n_slots > 1 else cash)
                            if alloc <= 1e-6:
                                continue
                            entry_px = op_px * (1.0 + buy_cost)
                            shares = alloc / entry_px
                            cash -= alloc
                            turnover_notional += alloc / max(eq_open, 1e-12)
                            positions.append({
                                "j": cj,
                                "shares": shares,
                                "entry_t": t,
                                "entry_px": entry_px,
                                "peak_c": float(adj_c_ff[t, cj]) if np.isfinite(adj_c_ff[t, cj]) else op_px,
                                "below_ma": 0,
                                "below_ma20": 0,
                                "sw2_below20": 0,
                                "pending_exit": False,
                                "exit_reason": "",
                                "entry_score": csc_f,
                                "entry_gap": float(gap_f),
                            })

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

        for p in positions:
            if p["pending_exit"]:
                continue
            trig, rsn = eval_long_hold_exit(p, t, mkt, exit_cfg)
            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = rsn

    for p in positions:
        j = p["j"]
        c_end = float(adj_c_ff[T_e - 1, j])
        net_px = c_end * (1.0 - sell_cost)
        trades.append({
            "strategy": strat_name,
            "sub_strategy": strat_name,
            "j": j,
            "entry_t": p["entry_t"],
            "exit_t": T_e - 1,
            "hold_days": (T_e - 1) - p["entry_t"] + 1,
            "ret": float(net_px / p["entry_px"] - 1.0),
            "peak_ret": float(p["peak_c"] / p["entry_px"] - 1.0),
            "reason": "EOD_OPEN",
            "entry_score": p["entry_score"],
            "entry_gap": p["entry_gap"],
        })

    return {
        "nav": nav_daily,
        "active_days": active_days,
        "trades": pd.DataFrame(trades),
        "turnover_notional": turnover_notional,
    }


def simulate_priority_relay_v3(
    mkt: MarketArraysV3,
    priority_order: list[str],
    strat_specs: dict[str, dict],
    n_slots: int = 1,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    relay_name: str = "V3_PriorityRelay",
) -> dict:
    """
    V22.0-style Priority-Relay Multi-Strategy Simulator:
    - Each strategy in `priority_order` has its own `cands`, `gate`, `min_score`, `gap_lo`, `gap_hi`, `exit_cfg`.
    - When `slots_free > 0`, scans strategies strictly in `priority_order`.
    - Once a slot is filled by `sid`, that position is managed 100% independently by `strat_specs[sid]['exit_cfg']`
      until it hits its own exit rule! Zero cross-contamination, zero 1-day valve kills!
    """
    T_e = mkt.T_e
    nav_daily = np.ones(T_e, dtype=np.float64)
    active_days = np.zeros(T_e, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    turnover_notional = 0.0

    adj_o = mkt.adj_open
    adj_c_ff = mkt.adj_c_ff
    has_tr = mkt.has_trade
    buy_T1 = mkt.buyable_T1
    sell_op = mkt.sellable_open
    last_idx = mkt.last_trade_idx

    for t in range(T_e):
        if t > 0:
            still = []
            for pos in positions:
                j = pos["j"]
                if pos["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_delist = (t >= last_idx[j])
                    if can_sell or is_delist:
                        raw_sell = (
                            float(adj_o[t, j])
                            if can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0
                            else float(adj_c_ff[min(t, max(0, last_idx[j])), j])
                        )
                        net_sell = raw_sell * (1.0 - sell_cost)
                        proceeds = pos["shares"] * net_sell
                        cash += proceeds
                        turnover_notional += proceeds / max(nav_daily[t - 1], 1e-12)
                        ret = net_sell / pos["entry_px"] - 1.0
                        peak_ret = pos["peak_c"] / pos["entry_px"] - 1.0
                        trades.append({
                            "strategy": relay_name,
                            "sub_strategy": pos["strat"],
                            "j": j,
                            "entry_t": pos["entry_t"],
                            "exit_t": t,
                            "hold_days": t - pos["entry_t"],
                            "ret": float(ret),
                            "peak_ret": float(peak_ret),
                            "reason": pos["exit_reason"],
                            "entry_score": pos["entry_score"],
                            "entry_gap": pos["entry_gap"],
                        })
                        cooldown_until[j] = t + 3
                    else:
                        still.append(pos)
                else:
                    still.append(pos)
            positions = still

            slots_free = n_slots - len(positions)
            if slots_free > 0:
                held_js = {p["j"] for p in positions}
                eq_open = cash
                for p in positions:
                    pj = p["j"]
                    px_r = float(adj_o[t, pj]) if (has_tr[t, pj] and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c_ff[t - 1, pj])
                    eq_open += p["shares"] * px_r

                chosen = []  # list of (sid, cj, op_px, csc_f, gap_f)
                for sid in priority_order:
                    if len(chosen) >= slots_free:
                        break
                    sp = strat_specs[sid]
                    if not sp["gate"][t - 1]:
                        continue
                    cand_cols, cand_scores = sp["cands"][t - 1]
                    if len(cand_cols) == 0:
                        continue
                    fl = float(sp["min_score"])
                    glo, ghi = float(sp["gap_lo"]), float(sp["gap_hi"])
                    for cj, csc in zip(cand_cols, cand_scores):
                        csc_f = float(csc)
                        if csc_f < fl:
                            break
                        cj = int(cj)
                        if cj in held_js or cooldown_until.get(cj, -1) > t:
                            continue
                        if not buy_T1[t - 1, cj]:
                            continue
                        op_px = float(adj_o[t, cj])
                        prev_c = float(adj_c_ff[t - 1, cj])
                        if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                            continue
                        gap = op_px / prev_c - 1.0
                        if gap < glo or gap > ghi:
                            continue
                        chosen.append((sid, cj, op_px, csc_f, gap))
                        held_js.add(cj)
                        if len(chosen) >= slots_free:
                            break

                if chosen:
                    slot_target = eq_open / float(n_slots)
                    for idx_c, (sid, cj, op_px, csc_f, gap_f) in enumerate(chosen):
                        rem = len(chosen) - idx_c
                        alloc = min(cash / float(rem), slot_target if n_slots > 1 else cash)
                        if alloc <= 1e-6:
                            continue
                        entry_px = op_px * (1.0 + buy_cost)
                        shares = alloc / entry_px
                        cash -= alloc
                        turnover_notional += alloc / max(eq_open, 1e-12)
                        positions.append({
                            "strat": sid,
                            "j": cj,
                            "shares": shares,
                            "entry_t": t,
                            "entry_px": entry_px,
                            "peak_c": float(adj_c_ff[t, cj]) if np.isfinite(adj_c_ff[t, cj]) else op_px,
                            "below_ma": 0,
                            "below_ma20": 0,
                            "sw2_below20": 0,
                            "pending_exit": False,
                            "exit_reason": "",
                            "entry_score": csc_f,
                            "entry_gap": float(gap_f),
                        })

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

        for p in positions:
            if p["pending_exit"]:
                continue
            sp = strat_specs[p["strat"]]
            trig, rsn = eval_long_hold_exit(p, t, mkt, sp["exit_cfg"])
            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = rsn

    for p in positions:
        j = p["j"]
        c_end = float(adj_c_ff[T_e - 1, j])
        net_px = c_end * (1.0 - sell_cost)
        trades.append({
            "strategy": relay_name,
            "sub_strategy": p["strat"],
            "j": j,
            "entry_t": p["entry_t"],
            "exit_t": T_e - 1,
            "hold_days": (T_e - 1) - p["entry_t"] + 1,
            "ret": float(net_px / p["entry_px"] - 1.0),
            "peak_ret": float(p["peak_c"] / p["entry_px"] - 1.0),
            "reason": "EOD_OPEN",
            "entry_score": p["entry_score"],
            "entry_gap": p["entry_gap"],
        })

    return {
        "nav": nav_daily,
        "active_days": active_days,
        "trades": pd.DataFrame(trades),
        "turnover_notional": turnover_notional,
    }


def calc_era_metrics_v3(sim_res: dict, mkt: MarketArraysV3, start: str, end: str, n_slots: int) -> dict:
    dates = mkt.dates
    mask = (dates >= start) & (dates <= end)
    idx = np.flatnonzero(mask)
    if len(idx) < 5:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0:i1 + 1] / max(base_nav, 1e-12)
    tot = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0) if yrs > 0 else np.nan

    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1:i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    mdd = float(np.min(np.concatenate(([1.0], sub_nav)) / pk - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    exp = float((sim_res["active_days"][i0:i1 + 1] > 0).mean() * 100.0)

    tr = sim_res["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if (tr is not None and not tr.empty) else pd.DataFrame()
    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        win_p = float((r_arr > 0).mean() * 100.0)
        pay = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        rs = np.sort(r_arr)
        ex1 = float(np.prod(1.0 + rs[:-1] / float(n_slots)) - 1.0) if len(rs) > 1 else 0.0
        ex2 = float(np.prod(1.0 + rs[:-2] / float(n_slots)) - 1.0) if len(rs) > 2 else ex1
        ex3 = float(np.prod(1.0 + rs[:-3] / float(n_slots)) - 1.0) if len(rs) > 3 else ex2
        avg_hold = float(tr_e["hold_days"].mean())
        ann_trades = float(len(tr_e) / max(yrs, 0.1))
        est_turn = float(len(tr_e) / float(n_slots) / max(yrs, 0.1))  # round-trip portfolio turns/year
    else:
        win_p, pay, ex1, ex2, ex3, avg_hold, ann_trades, est_turn = 0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    c300 = mkt.bm["csi300_close"]
    b_base = c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]
    b300_tot = float(c300[i1] / max(b_base, 1e-9) - 1.0)

    chx = mkt.bm["chinext_close"]
    chx_base = chx[i0 - 1] if i0 > 0 else mkt.bm["chinext_open"][i0]
    bchx_tot = float(chx[i1] / max(chx_base, 1e-9) - 1.0)

    return {
        "tot_ret_pct": round(tot * 100.0, 2),
        "ex_csi300_pct": round((tot - b300_tot) * 100.0, 2),
        "ex_chinext_pct": round((tot - bchx_tot) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "exposure_pct": round(exp, 1),
        "n_trades": int(len(tr_e)),
        "ann_turn_x": round(est_turn, 1),
        "win_pct": round(win_p, 1),
        "payoff": round(pay, 2) if np.isfinite(pay) else None,
        "avg_hold_d": round(avg_hold, 1),
        "ex_top1_pct": round(ex1 * 100.0, 2),
        "ex_top2_pct": round(ex2 * 100.0, 2),
        "ex_top3_pct": round(ex3 * 100.0, 2),
    }
