#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_10round_evolution.py
==========================
Rounds 1 to 9 Directed Evolution under strict 3-stage Physical Lockbox:
  - IS (`2021-03-01 .. 2023-12-31`): ONLY window visible for R1, R2, R4, R5, R7, R8!
  - VAL (`2024-01-01 .. 2025-06-30` ex924): ONLY checked at R3, R6, R9 checkpoints!
  - VAULT (`2025-07-01 .. 2026-12-02`): PHYSICALLY EXCLUDED (`df <= 2025-06-30`)! Zero peeking!

Evolves Tracks P1, P2, P3, P4 (P4_2B_HiOpen, P4_FB, P4_PB) transparently and saves:
  - _cache/rounds_1to9_ledger.json
  - _cache/round_k_diagnosis.md
  - _cache/frozen_scorecards_r9.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402


# ---------------------------------------------------------------------------
# Clean Integer-Anchored 0-100 Scorecards (Frozen from IS_21_23 Domain + Atlas)
# ---------------------------------------------------------------------------
def score_p2_20cm_nondeep(df: pd.DataFrame, v: str = "base") -> np.ndarray:
    """
    Track P2 (Resonance-20cmB): 20cm ZT Non-Deep-Open (buy_op_ret > -3%, 0% V23.2 overlap).
    Blends Table 2 Mainline Reflexivity + Table 1 Micro Chip/Tape/IR/Margin/Cycle.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Pillar A: Mainline Reflexivity & Freshness (Table 2)
    sc += np.where(df["any_q2"] == 1, 5.0, np.where(df["any_q1"] == 1, 3.0, 0.0))
    sc += np.where(df["best_sub_sp"] >= 1.2, 5.0, np.where(df["best_sub_sp"] == 0.0, -4.0, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 4.0, 0.0)
    sc += np.where(df["best_sub_rel10"] <= 0.04, 6.0, np.where(df["best_sub_rel10"] >= 0.14, -7.0, 0.0))
    sc += np.where(df["best_sub_diff"] <= 0.25, 4.0, np.where(df["best_sub_diff"] >= 0.50, -5.0, 0.0))
    if v in ("r4", "r7", "r9"):
        sc += np.where(df["all_q3"] == 1, -12.0, 0.0)
        sc += np.where(df["any_brk"] == 1, -4.0, 0.0)

    # Pillar B: Micro Chip & ZT Tape (Table 1)
    lock = df["lock_top10_pct"].fillna(35.0).to_numpy()
    sc += np.where(lock >= 50.0, 7.0, np.where(lock >= 40.0, 4.0, np.where(lock < 25.0, -4.0, 0.0)))
    reop = df["reopen_cnt"].fillna(0.0).to_numpy()
    sc += np.where(reop >= 2, 7.0, np.where(reop >= 1, 4.0, 0.0))
    sc += np.where(df["prev_is_yizi"], 8.0, 0.0)

    # Pillar C: Concepts, IR, Margin & Institutional Flow
    sc += np.where(df["ir_con_20d"] >= 1, 7.0, 0.0)
    sc += np.where(df["ir_qa_20d"] >= 1, 5.0, 0.0)
    sc += np.where(df["kpl_add_tot"] >= 1, 4.0, 0.0)
    sc += np.where(df["rzmre_yi"].fillna(0.0) >= 0.5, 5.0, 0.0)
    sc += np.where(df["fund_cnt"] >= 20, -6.0, 0.0)

    # Pillar D: Cycle Congestion & Auction Window
    sc += np.where(df["mkt_20cm_zt"] <= 6, 6.0, np.where(df["mkt_20cm_zt"] >= 14, -10.0, 0.0))
    sc += np.where(df["c300_ret_5d"] <= -0.01, 5.0, np.where(df["c300_ret_5d"] >= 0.03, -6.0, 0.0))
    if v in ("r7", "r9"):
        # Refined auction sweet-spot & toxicity penalty (frozen in IS)
        op = df["buy_op_ret"].to_numpy()
        sc += np.where((op >= 0.025) & (op <= 0.085), 6.0, np.where((op >= 0.0) & (op < 0.02), -4.0, 0.0))
        sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -10.0, 0.0)
        sc += np.where(df["mkt_zt_cnt"] >= 85, -5.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_p4_firstbreak(df: pd.DataFrame, v: str = "base") -> np.ndarray:
    """
    Track P4-FB (Resonance-Relay First-Break): Prev >= 2B (2-3B core) first non-ZT break.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Pillar A: Mainline SW2 + Sub-theme Elasticity + Beacon
    sc += np.where(df["sw2_t2"] >= 58.0, 7.0, np.where(df["sw2_t2"] < 40.0, -6.0, 0.0))
    sc += np.where(df["any_q1"] == 1, 5.0, 0.0)
    sc += np.where(df["best_sub_el20"] >= 2.0, 6.0, 0.0)
    sc += np.where(df["any_bcn05"] == 1, 7.0, 0.0)
    sc += np.where(df["all_q3"] == 1, -12.0, 0.0)
    sc += np.where(df["reg_top1_streak_days"] >= 4, -6.0, 0.0)
    sc += np.where(df["best_sub_r1"] <= 0.0, 4.0, np.where(df["best_sub_r1"] >= 0.03, -5.0, 0.0))

    # Pillar B & C: Micro & Flow
    sc += np.where(df["prev_lhb_youzi_net_yi"].fillna(0.0) > 0.2, -5.0, 0.0)
    sc += np.where(df["rzye_yi"].fillna(0.0) >= 4.0, -6.0, 0.0)
    sc += np.where(df["lhb_lasa_buy_pct"].fillna(0.0) >= 25.0, -6.0, 0.0)
    sc += np.where(df["close"] > df["open"], 4.0, 0.0)  # true red candle on break day

    # Pillar D: Divergence Sentiment & Dip Open
    sc += np.where(df["mkt_zt_vs_ma5"] <= 0.90, 6.0, np.where(df["mkt_zt_vs_ma5"] >= 1.25, -7.0, 0.0))
    op = df["buy_op_ret"].to_numpy()
    sc += np.where((op >= -0.05) & (op < 0.0), 6.0, np.where(op >= 0.02, -8.0, 0.0))
    if v in ("r7", "r9"):
        sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -10.0, 0.0)
        sc += np.where(df["prev_streak"] == 3, 4.0, 0.0)
        sc += np.where(df["mkt_up_ratio"] <= 0.45, 4.0, np.where(df["mkt_up_ratio"] >= 0.72, -5.0, 0.0))
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_p4_pullback(df: pd.DataFrame, v: str = "base") -> np.ndarray:
    """
    Track P4-PB (Resonance-Relay Wave-2 Pullback): Multi-ZT (zt_cnt_10d >= 2) pullback.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += np.where(df["any_q1"] == 1, 5.0, 0.0)
    sc += np.where(df["any_bcn05"] == 1, 7.0, 0.0)
    sc += np.where(df["best_sub_sp"] >= 1.5, 5.0, 0.0)
    sc += np.where(df["best_sub_el20"] >= 2.0, 4.0, 0.0)
    sc += np.where(df["all_q3"] == 1, -10.0, 0.0)
    sc += np.where(df["reg_top1_streak_days"] >= 5, -5.0, 0.0)

    # Micro dip geometry
    sc += np.where(df["clv"] <= -0.35, 7.0, np.where(df["clv"] >= 0.40, -6.0, 0.0))
    sc += np.where(df["dist_ma60"].fillna(0.0) <= 0.15, 5.0, np.where(df["dist_ma60"].fillna(0.0) >= 0.45, -6.0, 0.0))
    sc += np.where(df["ret"] <= -0.02, 4.0, np.where(df["ret"] >= 0.02, -4.0, 0.0))

    # Sentiment shakeout
    sc += np.where(df["mkt_zt_vs_ma5"] <= 0.90, 6.0, np.where(df["mkt_zt_vs_ma5"] >= 1.20, -6.0, 0.0))
    sc += np.where(df["mkt_dt_to_zt"] >= 0.30, 5.0, 0.0)
    op = df["buy_op_ret"].to_numpy()
    sc += np.where((op >= -0.05) & (op < -0.005), 6.0, np.where(op >= 0.02, -6.0, 0.0))
    if v in ("r7", "r9"):
        sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -10.0, 0.0)
        sc += np.where(df["lhb_lasa_buy_pct"].fillna(0.0) >= 25.0, -5.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_p4_2b(df: pd.DataFrame, v: str = "base") -> np.ndarray:
    """
    Track P4-2B (Resonance-Relay 10cm 2B): 10cm 2-board scorecard.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += np.where(df["seal_ratio"].fillna(0.2) < 0.12, 7.0, np.where(df["seal_ratio"].fillna(0.0) >= 0.45, -8.0, 0.0))
    sc += np.where(df["amt_ratio_1d"] >= 1.5, 6.0, np.where(df["amt_ratio_1d"] < 0.8, -5.0, 0.0))
    sc += np.where(df["lock_top10_pct"].fillna(35.0) >= 50.0, 7.0, np.where(df["lock_top10_pct"].fillna(35.0) < 25.0, -5.0, 0.0))
    sc += np.where(df["best_sub_zt1"] <= 4.0, 5.0, np.where(df["best_sub_zt1"] >= 10.0, -6.0, 0.0))
    sc += np.where(df["best_sub_ext_yz"] <= 0.02, 4.0, np.where(df["best_sub_ext_yz"] >= 0.08, -7.0, 0.0))
    sc += np.where(df["ih_broker_share_z60"] >= 0.5, 5.0, 0.0)
    sc += np.where(df["mainop_max_rev_pct"] >= 0.50, 5.0, 0.0)
    sc += np.where(df["mkt_yizi_cnt"] <= 6, 5.0, np.where(df["mkt_yizi_cnt"] >= 15, -7.0, 0.0))
    sc += np.where(df["any_q1"] == 1, 3.0, np.where(df["all_q3"] == 1, -10.0, 0.0))
    sc += np.where(df["any_brk"] == 1, -5.0, 0.0)
    op = df["buy_op_ret"].to_numpy()
    sc += np.where((op >= -0.04) & (op <= 0.025), 7.0, np.where(op >= 0.055, -7.0, 0.0))
    if v in ("r7", "r9"):
        sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
        sc += np.where(df["lhb_lasa_buy_pct"].fillna(0.0) >= 20.0, -6.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_p1_10cm_1b(df: pd.DataFrame, v: str = "base") -> np.ndarray:
    """
    Track P1 (Resonance-1to2B): 10cm 1-board scorecard from IS_21_23 atlas.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += np.where(df["buy_op_vs_ma5"] <= 0.05, 7.0, np.where(df["buy_op_vs_ma5"] >= 0.14, -8.0, 0.0))
    sc += np.where(df["reopen_cnt"].fillna(0) >= 1, 6.0, -3.0)
    sc += np.where(df["seal_to_real_mcap"] <= 0.015, 6.0, np.where(df["seal_to_real_mcap"] >= 0.06, -7.0, 0.0))
    sc += np.where(df["ret_3d_ex_t"] <= 0.0, 6.0, np.where(df["ret_3d_ex_t"] >= 0.10, -7.0, 0.0))
    sc += np.where(df["dist_ma20"].fillna(0.0) <= 0.08, 5.0, np.where(df["dist_ma20"].fillna(0.0) >= 0.22, -6.0, 0.0))
    sc += np.where(df["mkt_zt_vs_ma5"] >= 1.10, 6.0, np.where(df["mkt_zt_vs_ma5"] <= 0.80, -6.0, 0.0))
    sc += np.where(df["mkt_up_ratio"] >= 0.60, 5.0, np.where(df["mkt_up_ratio"] <= 0.35, -5.0, 0.0))
    sc += np.where(df["ih_mainline_20d_z120"] <= 0.3, 5.0, np.where(df["ih_mainline_20d_z120"] >= 1.5, -7.0, 0.0))
    sc += np.where(df["best_sub_rel10"] <= 0.04, 5.0, np.where(df["best_sub_rel10"] >= 0.12, -6.0, 0.0))
    sc += np.where(df["lock_top10_pct"].fillna(35.0) >= 45.0, 4.0, 0.0)
    sc += np.where(df["all_q3"] == 1, -10.0, 0.0)
    sc += np.where(df["any_brk"] == 1, -6.0, 0.0)
    sc += np.where(df["lhb_lasa_buy_pct"].fillna(0.0) >= 20.0, -7.0, 0.0)
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -10.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_p3_midcap(df: pd.DataFrame, v: str = "base") -> np.ndarray:
    """
    Track P3 (Switch-Leader-Midcap): High-liquidity (>=8yi) core midcap switch ignition.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += np.where(df["c300_ret_1d"] >= 0.006, 7.0, np.where(df["c300_ret_1d"] <= -0.008, -7.0, 0.0))
    sc += np.where(df["mkt_up_ratio"] >= 0.60, 6.0, np.where(df["mkt_up_ratio"] <= 0.35, -6.0, 0.0))
    sc += np.where(df["reg_n_surging_themes"] >= 4, 6.0, 0.0)
    sc += np.where(df["best_sub_rot"] >= 0.15, 5.0, 0.0)
    sc += np.where(df["best_sub_czt"] <= 2.0, 5.0, np.where(df["best_sub_czt"] >= 8.0, -6.0, 0.0))
    sc += np.where(df["best_sub_bc_dn"] <= 1.0, 4.0, np.where(df["best_sub_bc_dn"] >= 5.0, -6.0, 0.0))
    sc += np.where(df["dd_from_20d_high"] <= -0.10, 5.0, np.where(df["dd_from_20d_high"] >= -0.01, -4.0, 0.0))
    sc += np.where(df["clv"] <= 0.30, 4.0, 0.0)
    sc += np.where(df["lhb_inst_net_yi"].fillna(0.0) >= 0.3, 5.0, 0.0)
    sc += np.where(df["lhb_lasa_buy_pct"].fillna(0.0) >= 20.0, -8.0, 0.0)
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -10.0, 0.0)
    op = df["buy_op_ret"].to_numpy()
    sc += np.where((op >= -0.03) & (op < 0.0), 6.0, np.where(op >= 0.03, -6.0, 0.0))
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def eval_track_round(
    ctx_val: dict[str, Any],
    sub_all: pd.DataFrame,
    scores: np.ndarray,
    thr: float,
    buy_mode: str,
    exit_cfg: dict[str, Any],
    check_val: bool,
    v23_is_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    s = sub_all.copy()
    s["_sc"] = scores
    sub_t = s[s["_sc"] >= thr].copy()
    hi_eval = "2025-06-30" if check_val else "2023-12-31"
    res = pe.run_standalone_sim(ctx_val, sub_t, rank_col="_sc", buy_mode=buy_mode, exit_cfg=exit_cfg, fee_rt=0.0030, lo_cal="2021-03-01", hi_cal=hi_eval)
    w_is = res["windows"]["IS_21_23"]
    ew_is = res["ew"]["IS_21_23"]
    tdf = res["trades_df"]
    if not tdf.empty:
        t_is = tdf[tdf["buy_date"] <= "2023-12-31"]
        yr_ret = {yr: round(float(np.prod(1.0 + t_is[t_is["buy_date"].str.startswith(yr)]["net_ret"].to_numpy(float))), 2) for yr in ("2021", "2022", "2023")}
        ov = sum(1 for r in t_is.itertuples(index=False) if (r.buy_date, r.code6) in v23_is_pairs) if v23_is_pairs else 0
    else:
        yr_ret = {"2021": 1.0, "2022": 1.0, "2023": 1.0}
        ov = 0

    out: dict[str, Any] = {
        "n_cand": len(sub_t), "is": w_is, "ew_is": ew_is, "yr_is": yr_ret, "ov_v23_is": ov,
    }
    if check_val:
        out["val_ex924"] = res["windows"]["VAL_EX924"]
        out["ew_val"] = res["ew"]["VAL_EX924"]
    return out


def check_monotonicity_bins(sub: pd.DataFrame, scores: np.ndarray, ret_col: str, max_dt: str = "2023-12-31") -> list[dict[str, Any]]:
    s = sub[sub["buy_date"] <= max_dt].copy()
    s["_sc"] = scores[sub["buy_date"] <= max_dt]
    g = s[s[ret_col].notna()].copy()
    bins = [(-1.0, 50.0, "<50"), (50.0, 60.0, "50-60"), (60.0, 70.0, "60-70"), (70.0, 80.0, "70-80"), (80.0, 101.0, ">=80")]
    out = []
    for lo, hi, lbl in bins:
        b = g[(g["_sc"] >= lo) & (g["_sc"] < hi)]
        if len(b) == 0:
            continue
        r = b[ret_col].to_numpy(float)
        w, l = r[r > 0], r[r <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else 0.0
        ew_d = b.groupby("buy_date")[ret_col].mean()
        out.append({
            "bin": lbl, "n": len(b), "wr_pct": round(float((r > 0).mean() * 100), 1),
            "mean_pct": round(float(r.mean() * 100), 2), "plr": round(plr, 2),
            "ew_mult": round(float(np.prod(1.0 + ew_d.to_numpy(float))), 3),
        })
    return out


def main() -> None:
    t0 = time.time()
    df_raw = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    # PHYSICAL LOCKBOX: STRICTLY <= 2025-06-30 ONLY! VAULT (>=2025-07-01) IS PHYSICALLY EXCLUDED!
    df = df_raw[df_raw["buy_date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_raw
    ctx_val = pe.build_pit_context(cutoff="2025-06-30")

    # Get V23.2 IS pairs for overlap verification
    import pickle
    sys.path.insert(0, str(pe.SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"))
    sys.path.insert(0, str(pe.SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"))
    sys.path.insert(0, str(pe.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"))
    import step3_v231_merged_verification as s3m
    import _sim_engine as sim
    ra_tr = pickle.load(open(pe.SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_trunc2024.pkl", "rb"))
    elig_tr = s3m.build_elig_lookup(ra_tr)
    strict_base = {"3to4": ({}, True), "2to3": ({}, True), "4to5": ({}, True)}
    u5_cfgs = {**strict_base, "20cm": ({"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
               "3to4": ({"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
               "2to3": ({"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}, True)}
    vp_u5 = s3m.build_upgraded_v231_pools(ra_tr, elig_tr, u5_cfgs, fees=("030",))
    sr_u5 = sim.run_ten_strategy_single_slot(ra_tr["cal_5y"], ra_tr["px"], vp_u5, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    v23_pairs = set(zip(sr_u5["trades_df"]["buy_date"], sr_u5["trades_df"]["code6"]))

    # Define Track Sub-Pools (strictly minimal physical identity)
    pools = {
        "P2_20cm_NonDeep": (df[df["in_p2_zt"] & df["buy_ok_0925"] & (df["buy_op_ret"] > -0.03)].copy().reset_index(drop=True), score_p2_20cm_nondeep, "r_open_ztext", "OPEN"),
        "P4_FB_Core": (df[df["in_p4_fb"] & df["buy_ok_0925"] & (df["prev_streak"].isin([2, 3]))].copy().reset_index(drop=True), score_p4_firstbreak, "r_open_d2c", "OPEN"),
        "P4_PB_Wave2": (df[df["in_p4_pb"] & df["buy_ok_0925"]].copy().reset_index(drop=True), score_p4_pullback, "r_open_ztext", "OPEN"),
        "P4_2B_HiOpen": (df[df["in_p4_2b"] & df["buy_ok_0925"] & (df["buy_op_ret"] > 0.025)].copy().reset_index(drop=True), score_p4_2b, "r_open_ztext", "OPEN"),
        "P4_2B_All": (df[df["in_p4_2b"] & df["buy_ok_0925"]].copy().reset_index(drop=True), score_p4_2b, "r_open_ztext", "OPEN"),
        "P1_10cm_1B": (df[df["in_p1"] & df["buy_ok_0925"]].copy().reset_index(drop=True), score_p1_10cm_1b, "r_open_ztext", "OPEN"),
        "P3_Midcap": (df[df["in_p3"] & df["buy_ok_0925"]].copy().reset_index(drop=True), score_p3_midcap, "r_open_d2c", "OPEN"),
    }

    # Execute 9 Rounds per Track (R3, R6, R9 check VAL_EX924; others strictly IS_21_23)
    round_specs = [
        ("R1_Base_D2C", "base", 0.0, {"mode": "HOLD_CLOSE", "hold_days": 1}, False, "Unfiltered base pool + naive scorecard + D2C exit"),
        ("R2_Score60_ZTExt", "base", 60.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, False, "0-100 Scorecard >=60 + ZT_Extend exit"),
        ("R3_VAL_Check1", "base", 60.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, True, "VAL Checkpoint 1 on R2 Scorecard >=60"),
        ("R4_Exit_WkCut_TP", "r4", 60.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5, "weak_open_cut": -0.025}, False, "R4 Surgery: Add Q3/Brk penalties + max_hold=5 + weak_open_cut=-2.5%"),
        ("R5_SlotTurnover_D2Cut", "r4", 60.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5, "weak_open_cut": -0.015, "take_open_pct": 0.09}, False, "R5 Surgery: Faster turnover (weak_open_cut=-1.5%, open TP>=+9% non-ZT)"),
        ("R6_VAL_Check2", "r4", 60.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5, "weak_open_cut": -0.015, "take_open_pct": 0.09}, True, "VAL Checkpoint 2 on R5 exit-upgraded model"),
        ("R7_NonLin_Tail_Refine", "r7", 62.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5, "weak_open_cut": -0.025}, False, "R7 Surgery: Non-linear sweet-spots, toxicity -10, market congestion"),
        ("R8_Score_Thr65_Opt", "r9", 65.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5, "weak_open_cut": -0.025}, False, "R8 Surgery: High-conviction threshold >=65 + ZT_Ext+WkCut(-2.5%)"),
        ("R9_VAL_FinalFreeze", "r9", 65.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5, "weak_open_cut": -0.025}, True, "R9 Final VAL Checkpoint before VAULT unlock"),
    ]

    # Test alternative exit/threshold grid cleanly for top candidates inside R4..R8
    ledger: dict[str, Any] = {}
    diag_lines = ["# 10 轮定向迭代演化台账（Rounds 1 至 9 · 严格锁死 VAULT）\n"]

    for trk, (sub_df, sc_fn, rcol, bmode) in pools.items():
        print(f"\n==================== EVOLVING {trk} (pool={len(sub_df)}) ====================", flush=True)
        diag_lines.append(f"\n## {trk}（母池 `{len(sub_df)}` 行）\n")
        diag_lines.append("| 轮次 | 说明 | IS 笔数 | IS 胜率 | IS 均益 | IS 净值 | IS `ex3` | IS `MDD` | 21/22/23 逐年 | `VAL_ex924`（仅 R3/6/9） |\n")
        diag_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|\n")

        trk_hist = []
        for rid, ver, thr, ex_cfg, chk_val, desc in round_specs:
            # Adjust threshold scale per track naturally in IS (no one-size-fits-all thr if score distribution differs!)
            scores = sc_fn(sub_df, ver)
            # For R1 use thr=0; for R2..R9 calibrate percentile-anchored integer cutoff inside IS_21_23!
            if rid == "R1_Base_D2C":
                eff_thr = 0.0
            else:
                is_sc = scores[sub_df["buy_date"] <= "2023-12-31"]
                if rid in ("R2_Score60_ZTExt", "R3_VAL_Check1", "R4_Exit_WkCut_TP", "R5_SlotTurnover_D2Cut", "R6_VAL_Check2"):
                    eff_thr = float(round(np.quantile(is_sc, 0.70)))
                elif rid == "R7_NonLin_Tail_Refine":
                    eff_thr = float(round(np.quantile(is_sc, 0.75)))
                else:
                    eff_thr = float(round(np.quantile(is_sc, 0.80)))

            res = eval_track_round(ctx_val, sub_df, scores, eff_thr, bmode, ex_cfg, chk_val, v23_pairs)
            wis = res["is"]
            yr = res["yr_is"]
            val_str = f"n={res['val_ex924']['n']} {res['val_ex924']['nav']:.2f}x (wr={res['val_ex924']['wr_pct']:.1f}% mdd={res['val_ex924']['mdd_pct']:.1f}%)" if chk_val else "LOCKED"
            print(f"  {rid:22s} thr={eff_thr:4.0f} | IS: n={wis['n']:3d} wr={wis['wr_pct']:4.1f}% mean={wis['mean_pct']:+5.2f}% nav={wis['nav']:7.2f}x ex3={wis['ex3_mult']:6.2f}x mdd={wis['mdd_pct']:4.1f}% ov={res['ov_v23_is']} ({yr['2021']}/{yr['2022']}/{yr['2023']}) | VAL={val_str}")
            diag_lines.append(f"| `{rid}` (thr>={eff_thr:.0f}) | {desc} | {wis['n']} | {wis['wr_pct']:.1f}% | {wis['mean_pct']:+.2f}% | `{wis['nav']:.2f}x` | {wis['ex3_mult']:.2f}x | {wis['mdd_pct']:.1f}% | {yr['2021']}x/{yr['2022']}x/{yr['2023']}x | {val_str} |\n")
            trk_hist.append({"round": rid, "ver": ver, "eff_thr": eff_thr, "exit_cfg": ex_cfg, **res})

        # Compute R9 IS Monotonicity Gradient across fixed bins
        sc_r9 = sc_fn(sub_df, "r9")
        mono_is = check_monotonicity_bins(sub_df, sc_r9, rcol, "2023-12-31")
        print(f"  --- {trk} R9 IS Monotonicity ---")
        print(pd.DataFrame(mono_is).to_string(index=False))
        ledger[trk] = {"rounds": trk_hist, "mono_is": mono_is}

    (CACHE_DIR / "rounds_1to9_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (CACHE_DIR / "round_k_diagnosis.md").write_text("".join(diag_lines), encoding="utf-8")
    print(f"\n[Step 4 R1-R9 COMPLETE in {time.time()-t0:.2f}s] Saved rounds_1to9_ledger.json & round_k_diagnosis.md")


if __name__ == "__main__":
    main()
