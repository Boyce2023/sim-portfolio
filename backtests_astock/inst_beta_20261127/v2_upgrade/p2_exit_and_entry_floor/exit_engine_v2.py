#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
exit_engine_v2.py
Reusable InstBeta V2.0 portfolio backtest & exit engine (designed for direct import by V2-P3).

Key Guarantees:
1) Zero yfinance / Zero akshare.
2) Zero lookahead: signals evaluated at day t close execute strictly at t+1 09:30 open.
   - Limit-up open (op >= zt_px - 0.01) excluded via buyable_open.
   - Limit-down open (op <= dt_px + 0.01) or suspension deferred via sellable_open (DtDefer).
   - Mainboard ST 5% limit across all 2015-2026; T+1 A-share holding rule enforced.
3) Supports asymmetric costs (base 30bps RT: 12.5/17.5bps; stress 50bps RT: 22.5/27.5bps;
   BJ 30cm stress 125bps RT: 60/65bps).
4) Supports V1.0 baselines + 7 institutional asymmetric exit families (E1..E7) + empty-cash
   score floor (`min_score_entry`) + opening gap sweet-zone (`gap_lo`, `gap_hi`) + pluggable
   parameter dict (`exit_params`).
5) Memory-safe float32 mmap design (RSS < 2.0 GB).
"""
from __future__ import annotations
import os, sys, json
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

V1_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards"
if V1_DIR not in sys.path:
    sys.path.insert(0, V1_DIR)

from wave3_common import W2B_MMAP, CACHE_DIR as V1_CACHE, get_grid_meta
from backtest_engine import MarketArrays, compute_era_metrics

P2_DIR = os.path.dirname(os.path.abspath(__file__))
V2_CACHE = f"{P2_DIR}/_cache"
P1_VALVE_PARQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet"

ERAS_STD = [
    ("5Y_21_26", "2021-01-04", "2026-11-26"),
    ("IS_21_24", "2021-01-04", "2024-12-31"),
    ("OOS_25_26", "2025-01-02", "2026-11-26"),
    ("YTD_2026", "2026-01-05", "2026-11-26"),
    ("Guard_15_20", "2015-01-05", "2020-12-31"),
]


class MarketArraysV2(MarketArrays):
    """Extends V1 MarketArrays with causal SW3/SW2 indices, turn_ratio_pre20, CLV, and CSI300 5d return."""

    def __init__(self, meta: dict | None = None):
        if meta is None:
            meta = get_grid_meta()
        super().__init__(meta)
        i0 = meta["i0_2b"]
        self.ret_5d = np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:]
        self.sw_l3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0:]
        self.sw_l2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:]
        with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
            vocab = json.load(f)
        self.unk3 = int(vocab["unk3"])
        self.unk2 = int(vocab["unk2"])

        self.sw3_idx = np.load(f"{V2_CACHE}/sw3_idx.npy", mmap_mode="r")
        self.sw3_ma10 = np.load(f"{V2_CACHE}/sw3_ma10.npy", mmap_mode="r")
        self.sw3_ma20 = np.load(f"{V2_CACHE}/sw3_ma20.npy", mmap_mode="r")
        self.sw3_cnt = np.load(f"{V2_CACHE}/sw3_cnt.npy", mmap_mode="r")

        self.sw2_idx = np.load(f"{V2_CACHE}/sw2_idx.npy", mmap_mode="r")
        self.sw2_ma10 = np.load(f"{V2_CACHE}/sw2_ma10.npy", mmap_mode="r")
        self.sw2_ma20 = np.load(f"{V2_CACHE}/sw2_ma20.npy", mmap_mode="r")
        self.sw2_cnt = np.load(f"{V2_CACHE}/sw2_cnt.npy", mmap_mode="r")

        self.turn_ratio_pre20 = np.load(f"{V2_CACHE}/turn_ratio_pre20.npy", mmap_mode="r")
        self.clv = np.load(f"{V2_CACHE}/clv.npy", mmap_mode="r")
        self.csi300_ret5 = np.load(f"{V2_CACHE}/csi300_ret5.npy")
        self.ma25 = np.load(f"{V2_CACHE}/ma_25.npy", mmap_mode="r") if os.path.exists(f"{V2_CACHE}/ma_25.npy") else self.ma20


DEFAULT_EXIT_PARAMS = {
    # E1_FastCut_WideTrail
    "e1_fast_cut_days": 7,
    "e1_fast_cut_pct": 0.08,
    "e1_fast_cut_confirm": 1,     # consecutive closes <= -fast_cut_pct within first 7d (1 or 2)
    "e1_hard_stop_pct": 0.09,     # pre-profit hard stop after day 7
    "e1_be_trig_pct": 0.12,
    "e1_be_floor_pct": 0.005,
    "e1_wide_trig_pct": 0.20,
    "e1_wide_trail_pct": 0.15,
    "e1_wide_ma": "MA30",         # MA20 / MA30 / None
    "e1_wide_ma_confirm": 2,
    # E2_Ratchet_Tiered
    "e2_tier0_stop_pct": 0.08,
    "e2_tier1_trig": 0.15,
    "e2_tier1_trail_pct": 0.12,
    "e2_tier2_trig": 0.35,
    "e2_tier2_trail_pct": 0.16,
    "e2_tier2_ma": "MA30",
    "e2_tier2_ma_confirm": 2,
    # E3_SW3_SectorBreak
    "e3_sec_ma": "MA20",          # "MA10", "MA20", or "MA10_and_MA20"
    "e3_stock_ma": "MA10",        # "MA10" or "MA20"
    "e3_stock_confirm": 1,
    "e3_min_hold": 3,
    "e3_hard_stop_pct": 0.09,
    "e3_be_trig_pct": 0.12,
    "e3_be_floor_pct": 0.005,
    "e3_wide_trail_pct": 0.18,    # wide tail floor while sector is still healthy
    # Base engine for E4/E5/E6/E7 overlays: "E1" or "E2" (default "E2" ratchet avoids +12%->+0.5% premature choke)
    "overlay_base": "E1",
    # E4_Climax_Dist_Exit (overlay on base)
    "e4_profit_min": 0.25,        # unrealized profit >= 25% (peak_ret >= 0.25 & ret_c >= 0.15)
    "e4_turn_mult": 2.5,
    "e4_clv_max": 0.35,
    "e4_min_hold": 3,
    # E5_Smart_SubBeta_Swap (overlay on base)
    "e5_min_hold": 10,
    "e5_score_gap": 20.0,
    "e5_fallback_new_sc": 72.0,   # if held stock dropped out of gate (raw_s<=0) & is weakening
    "e5_max_ret_for_swap": 0.15,  # only swap lagging/modest positions (<15%), never dump main-wave monster!
    "e5_weak_mode": "either",     # "either" (ret5<csi300 or c<MA10) or "both"
    # E6_TimeStop_DeadMoney (overlay on base)
    "e6_dead_days": 15,
    "e6_dead_lo": -0.02,
    "e6_dead_hi": 0.03,
    "e6_max_peak_ret": 0.06,
    "e6_require_cand": False,
    # E7_Hybrid_Champion (configured cleanly via params)
    "e7_use_climax": True,
    "e7_use_sw3": False,
    "e7_use_dead_money": False,
    "e7_use_smart_swap": True,
}

# Verified Champion defaults applied automatically when exit_mode == "E7_Hybrid_Champion"
E7_CHAMPION_DEFAULTS = {
    "overlay_base": "E1",
    "e1_fast_cut_days": 7,
    "e1_fast_cut_pct": 0.07,
    "e1_fast_cut_confirm": 1,
    "e1_hard_stop_pct": 0.09,
    "e1_be_trig_pct": 0.12,
    "e1_be_floor_pct": -0.02,
    "e1_wide_trig_pct": 0.20,
    "e1_wide_trail_pct": 0.15,
    "e1_wide_ma": "MA30",
    "e1_wide_ma_confirm": 2,
    "e4_profit_min": 0.25,
    "e4_turn_mult": 2.5,
    "e4_clv_max": 0.35,
    "e4_min_hold": 3,
    "e5_min_hold": 10,
    "e5_score_gap": 20.0,
    "e5_fallback_new_sc": 72.0,
    "e5_max_ret_for_swap": 0.15,
    "e5_weak_mode": "either",
    "e7_use_climax": True,
    "e7_use_sw3": False,
    "e7_use_dead_money": False,
    "e7_use_smart_swap": True,
}

# Strategy-level V2 entry floor, gap sweet-zone, and recommended exit specs (for V2-P3 plug-and-play)
STRATEGY_V2_SPECS = {
    "Regime_Router": {
        "min_score_entry": 72.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot_alt_dead15": {"exit_mode": "E7_Hybrid_Champion", "exit_params": {**E7_CHAMPION_DEFAULTS, "e7_use_climax": False, "e7_use_dead_money": True, "e6_require_cand": True}},
    },
    "IB1_PolicySurge": {
        "min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "Fixed_20d", "exit_params": {}},
        "3slot": {"exit_mode": "E5_Smart_SubBeta_Swap", "exit_params": {"overlay_base": "E2", "e5_max_ret_for_swap": 0.15}},
    },
    "IB2_MainTrend": {
        "min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "E3_SW3_SectorBreak", "exit_params": {"e3_sec_ma": "MA20", "e3_be_trig_pct": 0.99, "e3_wide_trail_pct": 0.16}},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": {"overlay_base": "E2", "e7_use_climax": False, "e7_use_sw3": True, "e3_sec_ma": "MA20", "e7_use_dead_money": False, "e7_use_smart_swap": True}},
    },
    "IB3_SubBetaRotation": {
        "min_score_entry": 72.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": {"overlay_base": "E2", "e7_use_climax": False, "e7_use_sw3": True, "e3_sec_ma": "MA20", "e7_use_dead_money": False, "e7_use_smart_swap": True}},
    },
    "IB4_USMappingScissor": {
        "min_score_entry": 65.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E2_Ratchet_Tiered", "exit_params": {}},
    },
    "IB5_SlowBullQuality": {
        "min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "E6_TimeStop_DeadMoney", "exit_params": {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True}},
        "3slot": {"exit_mode": "E6_TimeStop_DeadMoney", "exit_params": {"overlay_base": "E2", "e6_dead_days": 10, "e6_require_cand": False}},
    },
    "IB6_30cmPolicyRocket": {
        "min_score_entry": 78.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "1slot": {"exit_mode": "E5_Smart_SubBeta_Swap", "exit_params": {"overlay_base": "E1", "e5_max_ret_for_swap": 0.15}},
        "3slot": {"exit_mode": "E4_Climax_Dist_Exit", "exit_params": {"overlay_base": "E1", "e1_fast_cut_pct": 0.07, "e1_be_floor_pct": -0.02}},
    },
}


# Strategy-level specs when paired with V2-P1 Beta Valves (V2_Valve_E / V2_Valve_H)
STRATEGY_V2_WITH_P1_VALVE_SPECS = {
    "Regime_Router": {
        "min_score_entry": 65.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": True, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot_sw3": {"exit_mode": "E7_Hybrid_Champion", "exit_params": {"overlay_base": "E2", "e7_use_climax": False, "e7_use_sw3": True, "e3_sec_ma": "MA20", "e7_use_dead_money": False, "e7_use_smart_swap": True}},
    },
    "IB1_PolicySurge": {
        "min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": True, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "Fixed_20d", "exit_params": {}},
        "3slot": {"exit_mode": "Fixed_20d", "exit_params": {}},
    },
    "IB2_MainTrend": {
        "min_score_entry": 72.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": True, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
    },
    "IB3_SubBetaRotation": {
        "min_score_entry": 70.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": True, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
    },
    "IB4_USMappingScissor": {
        "min_score_entry": 65.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": True, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
    },
    "IB5_SlowBullQuality": {
        "min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": False, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "E6_TimeStop_DeadMoney", "exit_params": {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True}},
        "3slot": {"exit_mode": "E6_TimeStop_DeadMoney", "exit_params": {"overlay_base": "E2", "e6_dead_days": 10, "e6_require_cand": False}},
    },
    "IB6_30cmPolicyRocket": {
        "min_score_entry": 78.0, "gap_lo": -0.03, "gap_hi": 0.04,
        "valve_cash_exit": True, "valve_off_confirm_days": 1,
        "1slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
        "3slot": {"exit_mode": "E7_Hybrid_Champion", "exit_params": dict(E7_CHAMPION_DEFAULTS)},
    },
}


def get_strategy_champion_cfg(strategy_id: str, n_slots: int = 1, valve_mode: str = "V2_Valve_H") -> dict:
    """Return V2 entry floor, gap bounds, exit_mode, and exit_params for V2-P3 integration."""
    specs = STRATEGY_V2_SPECS if valve_mode == "V1_Orig_Valve" else STRATEGY_V2_WITH_P1_VALVE_SPECS
    spec = specs.get(strategy_id, specs["Regime_Router"])
    slot_key = "1slot" if n_slots == 1 else "3slot"
    scfg = spec[slot_key]
    return {
        "strategy": strategy_id,
        "n_slots": n_slots,
        "valve_mode": valve_mode,
        "min_score_entry": spec["min_score_entry"],
        "gap_lo": spec["gap_lo"],
        "gap_hi": spec["gap_hi"],
        "valve_cash_exit": spec.get("valve_cash_exit", False),
        "valve_off_confirm_days": spec.get("valve_off_confirm_days", 1),
        "exit_mode": scfg["exit_mode"],
        "exit_params": dict(scfg["exit_params"]),
    }


def _lookup_day_score(
    t: int,
    j: int,
    score_lookup_mat: np.ndarray | None,
    cand_tuple: tuple[np.ndarray, np.ndarray] | None,
) -> float:
    if score_lookup_mat is not None:
        return float(score_lookup_mat[t, j])
    if cand_tuple is not None:
        cols, scs = cand_tuple
        pos = np.flatnonzero(cols == j)
        if len(pos) > 0:
            return float(scs[pos[0]])
    return -1e4


def _eval_sw3_sector_weak(mkt: MarketArraysV2, t: int, j: int, sec_ma_mode: str) -> bool:
    """Strictly causal check whether held stock's SW3 (or SW2 fallback) sub-industry index broke MA10/MA20."""
    g3 = int(mkt.sw_l3[t, j])
    use_sw3 = (g3 != mkt.unk3) and (0 <= g3 < mkt.sw3_idx.shape[1]) and (int(mkt.sw3_cnt[t, g3]) >= 3)
    if use_sw3:
        idx_v = float(mkt.sw3_idx[t, g3])
        m10 = float(mkt.sw3_ma10[t, g3])
        m20 = float(mkt.sw3_ma20[t, g3])
        if not np.isfinite(m20):
            use_sw3 = False
    if not use_sw3:
        g2 = int(mkt.sw_l2[t, j])
        if g2 == mkt.unk2 or g2 < 0 or g2 >= mkt.sw2_idx.shape[1]:
            return False
        idx_v = float(mkt.sw2_idx[t, g2])
        m10 = float(mkt.sw2_ma10[t, g2])
        m20 = float(mkt.sw2_ma20[t, g2])

    if not (np.isfinite(idx_v) and np.isfinite(m10) and np.isfinite(m20)):
        return False
    if sec_ma_mode == "MA10":
        return idx_v < m10
    if sec_ma_mode == "MA20":
        return idx_v < m20
    if sec_ma_mode == "MA10_and_MA20":
        return (idx_v < m10) and (idx_v < m20)
    return (idx_v < m10) or (idx_v < m20)


def _eval_e1_core(
    c_t: float,
    ret_c: float,
    peak_c: float,
    peak_ret: float,
    hold_d: int,
    p: dict,
    ma_val: float,
    cfg: dict,
) -> tuple[bool, str]:
    """Core Fast-Cut + Breakeven + Wide-Trail state machine shared by E1/E4/E5/E6/E7."""
    fc_days = int(cfg["e1_fast_cut_days"])
    fc_pct = float(cfg["e1_fast_cut_pct"])
    fc_conf = int(cfg["e1_fast_cut_confirm"])
    hard_pct = float(cfg["e1_hard_stop_pct"])
    be_trig = float(cfg["e1_be_trig_pct"])
    be_floor = float(cfg["e1_be_floor_pct"])
    w_trig = float(cfg["e1_wide_trig_pct"])
    w_trail = float(cfg["e1_wide_trail_pct"])
    w_ma_conf = int(cfg["e1_wide_ma_confirm"])
    use_ma = cfg["e1_wide_ma"] not in (None, "", "None")

    if np.isfinite(ma_val) and c_t < ma_val:
        p["below_ma_streak"] += 1
    else:
        p["below_ma_streak"] = 0

    if ret_c <= -fc_pct:
        p["fc_streak"] = p.get("fc_streak", 0) + 1
    else:
        p["fc_streak"] = 0

    if peak_ret < be_trig:
        if hold_d <= fc_days:
            if p["fc_streak"] >= fc_conf:
                return True, "E1_FAST_CUT"
        else:
            if ret_c <= -hard_pct:
                return True, "E1_HARD_STOP"
    elif peak_ret < w_trig:
        if ret_c <= be_floor:
            return True, "E1_BE_PROTECT"
    else:
        if c_t <= peak_c * (1.0 - w_trail):
            return True, "E1_WIDE_TRAIL"
        if use_ma and hold_d >= 3 and p["below_ma_streak"] >= w_ma_conf:
            return True, "E1_WIDE_MA"

    return False, ""


def _eval_e2_core(
    c_t: float,
    ret_c: float,
    peak_c: float,
    peak_ret: float,
    hold_d: int,
    p: dict,
    ma_val: float,
    cfg: dict,
) -> tuple[bool, str]:
    """Core 3-Tier Ratchet Trailing Stop state machine."""
    mk_ok = cfg["e2_tier2_ma"] not in (None, "", "None")
    p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(ma_val) and c_t < ma_val) else 0
    if peak_ret < float(cfg["e2_tier1_trig"]):
        if ret_c <= -float(cfg["e2_tier0_stop_pct"]):
            return True, "E2_STOP_INIT"
    elif peak_ret < float(cfg["e2_tier2_trig"]):
        if c_t <= peak_c * (1.0 - float(cfg["e2_tier1_trail_pct"])):
            return True, "E2_RATCHET_T1"
    else:
        if c_t <= peak_c * (1.0 - float(cfg["e2_tier2_trail_pct"])):
            return True, "E2_RATCHET_T2"
        if mk_ok and hold_d >= 3 and p["below_ma_streak"] >= int(cfg["e2_tier2_ma_confirm"]):
            return True, "E2_RATCHET_MA"
    return False, ""


def _eval_overlay_base(
    mkt: MarketArraysV2,
    t: int,
    j: int,
    c_t: float,
    ret_c: float,
    peak_c: float,
    peak_ret: float,
    hold_d: int,
    p: dict,
    ma_map: dict,
    cfg: dict,
) -> tuple[bool, str]:
    if cfg.get("overlay_base", "E1") == "E2":
        mk = cfg["e2_tier2_ma"]
        mv = float(ma_map[mk][t, j]) if mk in ma_map else np.nan
        return _eval_e2_core(c_t, ret_c, peak_c, peak_ret, hold_d, p, mv, cfg)
    mk = cfg["e1_wide_ma"]
    mv = float(ma_map[mk][t, j]) if mk in ma_map else np.nan
    return _eval_e1_core(c_t, ret_c, peak_c, peak_ret, hold_d, p, mv, cfg)


def load_p1_valves(meta: dict, act_v1: dict | None = None) -> dict:
    """
    Load V2-P1 PIT Beta valves (V2_Valve_E, V2_Valve_H, board_gates, stock_board_id) aligned to meta['dates_ev'].
    Note: non-`_t1` columns are day t close states (governing t+1 open in simulate_portfolio_v2);
    `_t1` columns are already shifted by 1 for live T-day 09:30 open usage.
    """
    valves = pd.read_parquet(P1_VALVE_PARQ)
    if not np.array_equal(valves["date"].to_numpy(str), meta["dates_ev"]):
        raise ValueError("P1 valve date grid mismatch vs meta['dates_ev']")

    T_e, N = meta["T_e"], meta["N"]
    dates = meta["dates_ev"]
    tickers = meta["tickers_2b"]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    bid = np.zeros((T_e, N), dtype=np.int8)
    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    bid[:, is_kcb] = 1
    i20 = int(np.searchsorted(dates, "2020-08-24"))
    if i20 < T_e:
        bid[i20:, is_cyb] = 1
    bid[:, bt == 2] = 2

    g10 = (valves["valve_e_10cm"].to_numpy(int) == 1)
    g20 = (valves["valve_e_20cm"].to_numpy(int) == 1)
    g30 = (valves["valve_e_30cm"].to_numpy(int) == 1)
    ve = (valves["valve_e"].to_numpy(int) == 1)
    vh = (valves["valve_h"].to_numpy(int) == 1)
    vh_tier = valves["valve_h_tier"].to_numpy(np.int8)
    fast_lane = (valves["policy_rev_fast_lane"].to_numpy(int) == 1)

    def _gate_map(vbool: np.ndarray) -> dict[str, np.ndarray]:
        out = {
            "Regime_Router": vbool.copy(),
            "IB2_MainTrend": vbool.copy(),
            "IB3_SubBetaRotation": vbool.copy(),
            "IB4_USMappingScissor": vbool.copy(),
            "IB5_SlowBullQuality": vbool.copy(),
        }
        if act_v1 is not None:
            out["IB1_PolicySurge"] = (act_v1["IB1_PolicySurge"] | fast_lane) & vbool
            out["IB6_30cmPolicyRocket"] = act_v1["IB6_30cmPolicyRocket"] & g30
        else:
            out["IB1_PolicySurge"] = fast_lane & vbool
            out["IB6_30cmPolicyRocket"] = g30.copy()
        return out

    return {
        "df": valves,
        "board_gates": (g10, g20, g30),
        "stock_board_id": bid,
        "valve_e": ve,
        "valve_h": vh,
        "valve_h_tier": vh_tier,
        "fast_lane": fast_lane,
        "gates_e": _gate_map(ve),
        "gates_h": _gate_map(vh),
    }


def simulate_portfolio_v2(
    mkt: MarketArraysV2,
    top_candidates_by_day: list[tuple[np.ndarray, np.ndarray]],
    score_lookup_mat: np.ndarray | None,
    active_regime_t: np.ndarray,
    n_slots: int = 1,
    exit_mode: str = "E1_FastCut_WideTrail",
    gap_lo: float = -0.03,
    gap_hi: float = 0.04,
    min_score_entry: float = 0.0,
    one_way_cost: float = 0.0015,
    buy_cost: float | None = None,
    sell_cost: float | None = None,
    exit_params: dict | None = None,
    allow_sub_neg3_gap: bool = False,
    valve_cash_exit: bool = False,
    valve_off_confirm_days: int = 1,
    tier_t: np.ndarray | None = None,
    tier1_cands: list[tuple[np.ndarray, np.ndarray]] | None = None,
    tier1_smat: np.ndarray | None = None,
    board_gates: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    stock_board_id: np.ndarray | None = None,
) -> dict:
    """
    Exact daily-MTM A-share T+1 portfolio backtest supporting V1 baselines + V2 exit families (E1..E7)
    AND V2-P1 Beta Valve mechanics (board_gates, valve_cash_exit, DynamicTier).
    """
    cfg = dict(DEFAULT_EXIT_PARAMS)
    if exit_mode == "E7_Hybrid_Champion":
        cfg.update(E7_CHAMPION_DEFAULTS)
    if exit_params:
        cfg.update(exit_params)

    b_cost = one_way_cost if buy_cost is None else float(buy_cost)
    s_cost = one_way_cost if sell_cost is None else float(sell_cost)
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

    ma_map = {"MA10": mkt.ma10, "MA20": mkt.ma20, "MA25": mkt.ma25, "MA30": mkt.ma30}

    need_best_new = (
        exit_mode.startswith("Hyst_Swap_")
        or exit_mode == "E5_Smart_SubBeta_Swap"
        or (exit_mode == "E6_TimeStop_DeadMoney" and bool(cfg["e6_require_cand"]))
        or (exit_mode == "E7_Hybrid_Champion" and (bool(cfg["e7_use_smart_swap"]) or (bool(cfg["e7_use_dead_money"]) and bool(cfg["e6_require_cand"]))))
    )

    for t in range(T_e):
        # 1) Morning 09:30 open: execute pending sells, optional tier scale-down, then open new buys from t-1 close signals
        if t > 0:
            tier_prev = int(tier_t[t - 1]) if tier_t is not None else (2 if active_regime_t[t - 1] else 0)
            target_cap = 1.0 if tier_prev >= 2 else (0.50 if tier_prev == 1 else 0.0)
            if tier_t is None and active_regime_t[t - 1]:
                target_cap = 1.0

            still_held = []
            for pos in positions:
                j = pos["j"]
                if pos["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_delist_end = (t >= last_idx[j])
                    if can_sell or is_delist_end:
                        raw_sell_px = (
                            float(adj_o[t, j])
                            if can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0
                            else float(adj_c_ff[min(t, max(0, last_idx[j])), j])
                        )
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
                            "entry_score": pos["entry_score"],
                            "entry_gap": pos["entry_gap"],
                        })
                        cd = 1 if pos["exit_reason"].startswith(("Fixed_", "SWAP_", "E5_SWAP", "E6_DEAD", "E7_SWAP", "E7_DEAD", "VALVE_")) else 3
                        cooldown_until[j] = t + cd
                    else:
                        still_held.append(pos)
                else:
                    still_held.append(pos)
            positions = still_held

            # Dynamic tier scale-down from 100% -> 50% when Tier drops 2 -> 1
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
                        px_ref = (
                            float(adj_o[t, pj])
                            if (has_tr[t, pj] and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0)
                            else float(adj_c_ff[t - 1, pj])
                        )
                        v_p = p["shares"] * px_ref
                        eq_open += v_p
                        held_val_open += v_p

                    avail_budget = min(cash, max(0.0, eq_open * target_cap - held_val_open))
                    if avail_budget > 1e-6:
                        chosen = []
                        for cj, csc in zip(cand_cols, cand_scores):
                            csc_f = float(csc)
                            if csc_f < min_score_entry:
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
                            eff_lo = gap_lo if allow_sub_neg3_gap else (
                                max(gap_lo, -0.03) if (bt[cj] != 2 and gap_lo < -0.03 and gap_hi <= 0.08) else gap_lo
                            )
                            if gap < eff_lo or gap > gap_hi:
                                continue
                            chosen.append((cj, op_px, csc_f, gap))
                            held_js.add(cj)
                            if len(chosen) >= slots_free:
                                break

                        if chosen:
                            slot_target = (eq_open * target_cap) / float(n_slots)
                            for idx_c, (cj, op_px, csc_f, gap_f) in enumerate(chosen):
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
                                    "below_stk_streak": 0,
                                    "fc_streak": 0,
                                    "pending_exit": False,
                                    "exit_reason": "",
                                    "entry_atr": max(0.015, atr_e),
                                    "entry_score": csc_f,
                                    "entry_gap": float(gap_f),
                                })

        # 2) Close of day t: MTM NAV & Exit evaluation for t+1 open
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

        tier_now = int(tier_t[t]) if tier_t is not None else (2 if active_regime_t[t] else 0)
        cands_now_pool = tier1_cands[t] if (tier_t is not None and tier_now == 1 and tier1_cands is not None) else top_candidates_by_day[t]
        smat_use_now = tier1_smat if (tier_t is not None and tier_now == 1 and tier1_smat is not None) else score_lookup_mat

        best_new_j, best_new_sc = -1, -1e9
        if need_best_new and active_regime_t[t]:
            cand_cols, cand_scores = cands_now_pool
            held_set = {p["j"] for p in positions}
            for cj, csc in zip(cand_cols, cand_scores):
                csc_f = float(csc)
                if csc_f < min_score_entry:
                    break
                cj = int(cj)
                if board_gates is not None and stock_board_id is not None:
                    bid = int(stock_board_id[t, cj])
                    if not board_gates[bid][t]:
                        continue
                if cj not in held_set and buy_T1[t, cj] and cooldown_until.get(cj, -1) <= (t + 1):
                    best_new_j, best_new_sc = cj, csc_f
                    break

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1
            c_t = float(adj_c_ff[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = peak_c / p["entry_px"] - 1.0

            trig = False
            reason = ""

            if t >= last_idx[j]:
                trig, reason = True, "DELIST_END"
            elif valve_cash_exit and (valve_off_streak >= valve_off_confirm_days):
                trig, reason = True, "VALVE_OFF_CASH"
            elif valve_cash_exit and board_gates is not None and stock_board_id is not None and (not board_gates[int(stock_board_id[t, j])][t]):
                trig, reason = True, "VALVE_BOARD_OFF"

            # ----- V1.0 Baselines -----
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
                p["below_ma_streak"] = (p["below_ma_streak"] + 1) if (np.isfinite(mv) and c_t < mv) else 0
                if p["below_ma_streak"] >= 2:
                    trig, reason = True, "MA20_2d"
            elif exit_mode in ("Trail_8pct", "Trail_10pct", "Trail_12pct", "Trail_15pct"):
                thr = float(exit_mode.split("_")[1].replace("pct", "")) / 100.0
                if c_t <= peak_c * (1.0 - thr):
                    trig, reason = True, exit_mode
            elif exit_mode == "ATR_3x":
                if c_t <= peak_c * (1.0 - 3.0 * p["entry_atr"]):
                    trig, reason = True, "ATR_3x"
            elif exit_mode == "Climax_MA20":
                a20 = float(mkt.amt20[t, j])
                amt_t = float(mkt.amount[t, j])
                r_t = float(mkt.ret_1d[t, j]) if np.isfinite(mkt.ret_1d[t, j]) else 0.0
                hi_t, lo_t, op_t = float(adj_h[t, j]), float(adj_l[t, j]), float(adj_o[t, j])
                up_shad = (hi_t - max(op_t, c_t)) / max(hi_t - lo_t, 1e-4)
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
                if c_t <= peak_c * 0.88:
                    trig, reason = True, "TRAIL_12"
                elif np.isfinite(mv20) and c_t < mv20 and hold_d >= 3:
                    p["below_ma_streak"] += 1
                    if p["below_ma_streak"] >= 2:
                        trig, reason = True, "MA20_STOP"
                else:
                    p["below_ma_streak"] = 0
                if (not trig) and hold_d >= 7 and best_new_j >= 0 and np.isfinite(mv10) and c_t < mv10:
                    raw_s = _lookup_day_score(t, j, smat_use_now, cands_now_pool)
                    if raw_s > 0:
                        if best_new_sc - raw_s >= gap_req:
                            trig, reason = True, f"SWAP_{int(gap_req)}"
                    elif best_new_sc >= 65.0:
                        trig, reason = True, f"SWAP_{int(gap_req)}"
            elif exit_mode == "Regime_Defense":
                mv20 = float(mkt.ma20[t, j])
                mv10 = float(mkt.ma10[t, j])
                off_cond = (not active_regime_t[t]) if valve_cash_exit else (beta_off_streak >= 3)
                if off_cond:
                    if (np.isfinite(mv10) and c_t < mv10) or (c_t <= peak_c * 0.90):
                        trig, reason = True, "BETA_OFF_MA10"
                else:
                    if c_t <= peak_c * 0.86:
                        trig, reason = True, "TRAIL_14"
                    elif np.isfinite(mv20) and c_t < mv20 and hold_d >= 3:
                        p["below_ma_streak"] += 1
                        if p["below_ma_streak"] >= 2:
                            trig, reason = True, "MA20_2d"
                    else:
                        p["below_ma_streak"] = 0

            # ----- V2.0 Exit Family 1: Fast-Cut + Breakeven + Wide-Trail -----
            elif exit_mode == "E1_FastCut_WideTrail":
                mk = cfg["e1_wide_ma"]
                mv = float(ma_map[mk][t, j]) if mk in ma_map else np.nan
                trig, reason = _eval_e1_core(c_t, ret_c, peak_c, peak_ret, hold_d, p, mv, cfg)

            # ----- V2.0 Exit Family 2: Three-Tier Ratchet Trailing Stop -----
            elif exit_mode == "E2_Ratchet_Tiered":
                mk = cfg["e2_tier2_ma"]
                mv = float(ma_map[mk][t, j]) if mk in ma_map else np.nan
                trig, reason = _eval_e2_core(c_t, ret_c, peak_c, peak_ret, hold_d, p, mv, cfg)

            # ----- V2.0 Exit Family 3: SW3 Sub-Industry Break + Individual Weakness -----
            elif exit_mode == "E3_SW3_SectorBreak":
                stk_mk = cfg["e3_stock_ma"]
                stk_mv = float(ma_map[stk_mk][t, j])
                stk_weak_now = np.isfinite(stk_mv) and (c_t < stk_mv)
                p["below_stk_streak"] = (p["below_stk_streak"] + 1) if stk_weak_now else 0
                sec_weak = _eval_sw3_sector_weak(mkt, t, j, cfg["e3_sec_ma"])

                if peak_ret < float(cfg["e3_be_trig_pct"]):
                    if ret_c <= -float(cfg["e3_hard_stop_pct"]):
                        trig, reason = True, "E3_HARD_STOP"
                elif peak_ret < 0.20:
                    if ret_c <= float(cfg["e3_be_floor_pct"]):
                        trig, reason = True, "E3_BE_PROTECT"
                else:
                    if c_t <= peak_c * (1.0 - float(cfg["e3_wide_trail_pct"])):
                        trig, reason = True, "E3_WIDE_FLOOR"

                if (not trig) and hold_d >= int(cfg["e3_min_hold"]) and sec_weak and p["below_stk_streak"] >= int(cfg["e3_stock_confirm"]):
                    trig, reason = True, "E3_SW3_BREAK"

            # ----- V2.0 Exit Family 4: Climax Distribution Exit (on base) -----
            elif exit_mode == "E4_Climax_Dist_Exit":
                tr_rat = float(mkt.turn_ratio_pre20[t, j])
                clv_v = float(mkt.clv[t, j])
                if (
                    hold_d >= int(cfg["e4_min_hold"])
                    and peak_ret >= float(cfg["e4_profit_min"])
                    and ret_c >= max(0.15, float(cfg["e4_profit_min"]) - 0.10)
                    and np.isfinite(tr_rat) and tr_rat >= float(cfg["e4_turn_mult"])
                    and np.isfinite(clv_v) and clv_v < float(cfg["e4_clv_max"])
                ):
                    trig, reason = True, "E4_CLIMAX_DIST"
                else:
                    trig, reason = _eval_overlay_base(mkt, t, j, c_t, ret_c, peak_c, peak_ret, hold_d, p, ma_map, cfg)

            # ----- V2.0 Exit Family 5: Smart Low-Wear Sub-Beta Swap (on base) -----
            elif exit_mode == "E5_Smart_SubBeta_Swap":
                trig, reason = _eval_overlay_base(mkt, t, j, c_t, ret_c, peak_c, peak_ret, hold_d, p, ma_map, cfg)
                if (not trig) and hold_d >= int(cfg["e5_min_hold"]) and best_new_j >= 0 and ret_c < float(cfg["e5_max_ret_for_swap"]):
                    mv10 = float(mkt.ma10[t, j])
                    r5_j = float(mkt.ret_5d[t, j]) if np.isfinite(mkt.ret_5d[t, j]) else 0.0
                    r5_bm = float(mkt.csi300_ret5[t])
                    below_ma10 = np.isfinite(mv10) and (c_t < mv10)
                    lag_bm = r5_j < r5_bm
                    not_accel = not (r5_j >= 0.05 and (not below_ma10))
                    is_weak = (below_ma10 and lag_bm) if cfg["e5_weak_mode"] == "both" else (below_ma10 or lag_bm)
                    if not_accel and is_weak:
                        raw_s = _lookup_day_score(t, j, smat_use_now, cands_now_pool)
                        if raw_s > 0:
                            if best_new_sc - raw_s >= float(cfg["e5_score_gap"]):
                                trig, reason = True, "E5_SWAP_EDGE"
                        elif below_ma10 and lag_bm and best_new_sc >= float(cfg["e5_fallback_new_sc"]):
                            trig, reason = True, "E5_SWAP_DROP"

            # ----- V2.0 Exit Family 6: Dead-Money Time Stop (on base) -----
            elif exit_mode == "E6_TimeStop_DeadMoney":
                trig, reason = _eval_overlay_base(mkt, t, j, c_t, ret_c, peak_c, peak_ret, hold_d, p, ma_map, cfg)
                if (
                    (not trig)
                    and hold_d >= int(cfg["e6_dead_days"])
                    and peak_ret < float(cfg["e6_max_peak_ret"])
                    and float(cfg["e6_dead_lo"]) <= ret_c <= float(cfg["e6_dead_hi"])
                ):
                    if (not bool(cfg["e6_require_cand"])) or (best_new_j >= 0):
                        trig, reason = True, "E6_DEAD_MONEY"

            # ----- V2.0 Exit Family 7: Empirical Hybrid Champion -----
            elif exit_mode == "E7_Hybrid_Champion":
                # 1) Optional climax distribution top capture
                if bool(cfg["e7_use_climax"]):
                    tr_rat = float(mkt.turn_ratio_pre20[t, j])
                    clv_v = float(mkt.clv[t, j])
                    if (
                        hold_d >= int(cfg["e4_min_hold"])
                        and peak_ret >= float(cfg["e4_profit_min"])
                        and ret_c >= max(0.15, float(cfg["e4_profit_min"]) - 0.10)
                        and np.isfinite(tr_rat) and tr_rat >= float(cfg["e4_turn_mult"])
                        and np.isfinite(clv_v) and clv_v < float(cfg["e4_clv_max"])
                    ):
                        trig, reason = True, "E7_CLIMAX"

                # 2) Core Base (E2 Ratchet or E1 FastCut+WideTrail)
                if not trig:
                    trig, reason = _eval_overlay_base(mkt, t, j, c_t, ret_c, peak_c, peak_ret, hold_d, p, ma_map, cfg)

                # 3) Optional SW3 sector break
                if (not trig) and bool(cfg["e7_use_sw3"]) and hold_d >= int(cfg["e3_min_hold"]):
                    stk_mv = float(ma_map[cfg["e3_stock_ma"]][t, j])
                    stk_weak_now = np.isfinite(stk_mv) and (c_t < stk_mv)
                    p["below_stk_streak"] = (p["below_stk_streak"] + 1) if stk_weak_now else 0
                    if p["below_stk_streak"] >= int(cfg["e3_stock_confirm"]) and _eval_sw3_sector_weak(mkt, t, j, cfg["e3_sec_ma"]):
                        trig, reason = True, "E7_SW3_BREAK"

                # 4) Optional Dead-Money release
                if (
                    (not trig)
                    and bool(cfg["e7_use_dead_money"])
                    and hold_d >= int(cfg["e6_dead_days"])
                    and peak_ret < float(cfg["e6_max_peak_ret"])
                    and float(cfg["e6_dead_lo"]) <= ret_c <= float(cfg["e6_dead_hi"])
                ):
                    if (not bool(cfg["e6_require_cand"])) or (best_new_j >= 0):
                        trig, reason = True, "E7_DEAD_MONEY"

                # 5) Optional Smart SubBeta Swap
                if (
                    (not trig)
                    and bool(cfg["e7_use_smart_swap"])
                    and hold_d >= int(cfg["e5_min_hold"])
                    and best_new_j >= 0
                    and ret_c < float(cfg["e5_max_ret_for_swap"])
                ):
                    mv10 = float(mkt.ma10[t, j])
                    r5_j = float(mkt.ret_5d[t, j]) if np.isfinite(mkt.ret_5d[t, j]) else 0.0
                    r5_bm = float(mkt.csi300_ret5[t])
                    below_ma10 = np.isfinite(mv10) and (c_t < mv10)
                    lag_bm = r5_j < r5_bm
                    not_accel = not (r5_j >= 0.05 and (not below_ma10))
                    is_weak = (below_ma10 and lag_bm) if cfg["e5_weak_mode"] == "both" else (below_ma10 or lag_bm)
                    if not_accel and is_weak:
                        raw_s = _lookup_day_score(t, j, smat_use_now, cands_now_pool)
                        if raw_s > 0 and best_new_sc - raw_s >= float(cfg["e5_score_gap"]):
                            trig, reason = True, "E7_SWAP_EDGE"
                        elif raw_s <= 0 and below_ma10 and lag_bm and best_new_sc >= float(cfg["e5_fallback_new_sc"]):
                            trig, reason = True, "E7_SWAP_DROP"

            else:
                raise ValueError(f"Unknown exit_mode: {exit_mode}")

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
            "entry_score": p["entry_score"],
            "entry_gap": p["entry_gap"],
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}


def evaluate_all_eras(sim_res: dict, mkt: MarketArraysV2, n_slots: int = 1, eras: list | None = None) -> dict[str, dict]:
    """Compute standardized IS / OOS / 5Y / YTD_2026 / Guard_15_20 metrics dictionary."""
    use_eras = ERAS_STD if eras is None else eras
    out = {}
    for elab, es, ee in use_eras:
        me = compute_era_metrics(sim_res, mkt, es, ee, n_slots=n_slots)
        if me:
            out[elab] = me
    return out
