#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2a_is_discovery.py
STRICTLY IN-SAMPLE (<= 2024-12-31) Intraday Sell Rule Discovery across V23.1 Full's 7 active strategies:
  3to4, 20cm, high, 1to2, 2to3, 4to5, fangong.
ZERO OOS (2025-2026) data is ever evaluated or inspected in this script!
Outputs: _cache/step2a_is_results.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
sys.path.insert(0, str(OUT_DIR))

import intraday_sell_engine as ise  # noqa: E402

IS_END = "2024-12-31"


def _slice_is_cache(c: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    cal_is = [d for d in c["cal_5y"] if d <= IS_END]
    n_is = len(cal_is)
    return cal_is, c["c300_ret"][:n_is]


def eval_is_strategy(
    strat: str,
    spec_id: str,
    rule_cfg: dict[str, Any] | None,
    c: dict[str, Any],
    cal_is: list[str],
    c300_is: np.ndarray,
    strict_base_t1: bool = True,
    fee_rt: float = 0.0030,
) -> dict[str, Any]:
    """Evaluate a rule config strictly on IS (buy_date <= 2024-12-31)."""
    cal_set_is = set(cal_is)
    if strat == "fangong":
        waves_is = [w for w in c["fg_waves"]["tape17"] if w["buy_date"] <= IS_END]
        recs = [ise.sim_fangong_wave_causal(w, c, rule_cfg, fee_rt=fee_rt, max_dt=IS_END) for w in waves_is]
        raw_df = pd.DataFrame([r for r in recs if r])
        slot_df = raw_df.copy()
        m = ise.eval_standalone_metrics(slot_df, raw_df, cal_is, c300_is)["IS_21_24"]
        # Also evaluate IS excluding 9.24 wave (2024-09-24) so 9.24 doesn't dominate
        ex924 = raw_df[raw_df["t0_date"] != "2024-09-24"]
        ex_nav = float(np.prod(1.0 + ex924["net_ret"].to_numpy(float))) if not ex924.empty else 1.0
        ex_mean = float(ex924["net_ret"].mean() * 100.0) if not ex924.empty else 0.0
        # Leg-level stats
        all_legs = [lg for r in recs if r for lg in r.get("leg_details", [])]
        leg_rets = np.array([lg["net_ret"] for lg in all_legs], dtype=float)
        # Check Union22 IS
        u22_is = [w for w in c["fg_waves"]["union22"] if w["buy_date"] <= IS_END]
        u22_recs = [ise.sim_fangong_wave_causal(w, c, rule_cfg, fee_rt=fee_rt, max_dt=IS_END) for w in u22_is]
        u22_df = pd.DataFrame([r for r in u22_recs if r])
        u22_nav = float(np.prod(1.0 + u22_df["net_ret"].to_numpy(float))) if not u22_df.empty else 1.0
        u22_mean = float(u22_df["net_ret"].mean() * 100.0) if not u22_df.empty else 0.0
        return {
            "strat": strat, "spec_id": spec_id, "n": m["n"], "raw_n": len(all_legs),
            "wr": round(float((leg_rets > 0).mean() * 100.0), 2) if len(leg_rets) else 0.0,
            "mean": m["mean_pct"], "leg_mean": round(float(leg_rets.mean() * 100.0), 2) if len(leg_rets) else 0.0,
            "plr": m["plr"], "nav": m["nav"], "mdd": m["mdd_pct"], "sharpe": m["sharpe"], "calmar": m["calmar"],
            "ex924_nav": round(ex_nav, 4), "ex924_mean": round(ex_mean, 2),
            "u22_nav": round(u22_nav, 4), "u22_mean": round(u22_mean, 2),
            "min_ret": round(float(np.min(leg_rets) * 100.0), 2) if len(leg_rets) else 0.0,
            "n_changed": 0,
        }

    elig_is = c["elig_pools"][strat]
    elig_is = elig_is[elig_is["buy_date"] <= IS_END].copy()
    recs = [
        ise.sim_trade_causal(r, strat, c, rule_cfg, fee_rt=fee_rt, cal_set=cal_set_is, strict_base_t1=strict_base_t1)
        for r in elig_is.to_dict("records")
    ]
    raw_df = pd.DataFrame(recs)
    # Truncate any trade exiting > IS_END cleanly via mtm pairs
    raw_df = raw_df[raw_df["exit_date"] <= IS_END].copy().reset_index(drop=True)
    slot_df = ise.select_standalone_single_slot(raw_df, strat)
    m = ise.eval_standalone_metrics(slot_df, raw_df, cal_is, c300_is)["IS_21_24"]
    return {
        "strat": strat, "spec_id": spec_id, "n": m["n"], "raw_n": m["raw_n"],
        "wr": m["wr_pct"], "mean": m["mean_pct"], "ew_mean": m["ew_mean_pct"],
        "plr": m["plr"], "nav": m["nav"], "ew_nav": m["ew_nav"], "ex3_nav": m["ex3_nav"],
        "min_ret": m["min_ret_pct"], "mdd": m["mdd_pct"], "sharpe": m["sharpe"], "calmar": m["calmar"],
        "n_changed": 0,
    }


def build_hypothesis_specs() -> dict[str, list[tuple[str, dict[str, Any] | None]]]:
    """Define cleanly parameterized, domain-grounded IS rule hypotheses for all 7 strategies."""
    specs: dict[str, list[tuple[str, dict[str, Any] | None]]] = {}

    # ==================== 1. 3TO4 (Baseline already has 7F + 13:45 guard) ====================
    s34: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Exact", None),
        ("01_Base_RecLegacy", {}),
    ]
    # Multi-time guard windows + floor tightening + VWAP requirement + Risk7>=2 escalation + Imm strip
    for t_s in (1115, 1315, 1330, 1345, 1415):
        s34.append((f"G_t{t_s}_r7f_05_07", {"guard": {"t_start": t_s, "arm": 0.085, "floor_0": 0.050, "floor_risk": 0.070}}))
        s34.append((f"G_t{t_s}_vwap_065_075", {"guard": {"t_start": t_s, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.075, "vwap_req": True}}))
    s34.append(("G_1345_tight_060_075", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.060, "floor_risk": 0.075}, "override_base_guard": True}))
    s34.append(("G_1345_tight_065_080", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}))
    s34.append(("G_1345_arm070_fl050_070", {"guard": {"t_start": 1345, "arm": 0.070, "floor_0": 0.050, "floor_risk": 0.070}, "override_base_guard": True}))
    s34.append(("G_1315_vwap_tight_070", {"guard": {"t_start": 1315, "arm": 0.085, "floor_0": 0.050, "floor_risk": 0.070, "vwap_tight_add": 0.070}, "override_base_guard": True}))
    s34.append(("G_1345_vwap_tight_075", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.050, "floor_risk": 0.075, "vwap_tight_add": 0.075}, "override_base_guard": True}))
    # Tail board-break rush
    for tt in (1425, 1435, 1445):
        s34.append((f"Tail_{tt}_all", {"reopen": {"t_tail": tt, "tail_vwap_req": False}}))
        s34.append((f"Tail_{tt}_vwap", {"reopen": {"t_tail": tt, "tail_vwap_req": True}}))
    # Reopen >= 2 breaks + < VWAP
    s34.append(("Reopen_k2_vwap", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}))
    s34.append(("Reopen_k2_1315", {"reopen": {"k_reopen": 2, "t_start": 1315, "vwap_req": True}}))
    # VWAP breakdown after surge or afternoon
    s34.append(("VwapBrk_1330_k3_le4", {"vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": 0.04}}))
    s34.append(("VwapBrk_1100_k4_neg", {"vwap_brk": {"t_start": 1100, "k_bars": 4, "max_cur_pct": 0.00}}))
    # Morning surge pullback / high-open low-walk
    s34.append(("AMFade_ho4_drop5", {"am_fade": {"t_start": 1000, "t_end": 1130, "ho_min": 0.04, "drop_open": 0.05, "vwap_req": True}}))
    s34.append(("AMFade_pk6_drop4", {"am_fade": {"t_start": 1030, "t_end": 1130, "pk_min": 0.06, "drop_pk": 0.045, "vwap_req": True}}))
    # Intraday trailing pullback
    s34.append(("Trail_1315_arm7_dd35_vw", {"trail": {"t_start": 1315, "arm": 0.07, "dd": 0.035, "vwap_req": True}}))
    s34.append(("Trail_1030_arm7_dd45_vw", {"trail": {"t_start": 1030, "arm": 0.07, "dd": 0.045, "vwap_req": True}}))
    # Volume-price divergence
    s34.append(("VolDiv_1030_m25", {"vol_div": {"t_start": 1030, "arm": 0.06, "mult": 2.5, "vwap_req": True}}))
    # True yang immunity stripping
    s34.append(("ImmStrip_Always", {"strip_imm": {"always": True}}))
    s34.append(("ImmStrip_Risk1", {"strip_imm": {"risk_thr": 1}}))
    s34.append(("ImmStrip_Risk2", {"strip_imm": {"risk_thr": 2}}))
    s34.append(("ImmStrip_BelowVWAP", {"strip_imm": {"below_vwap": True}}))
    specs["3to4"] = s34

    # ==================== 2. 20CM (Has 4 static branches, NO intraday trailing/guard) ====================
    s20: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Exact", None),
        ("01_Base_Rec", {}),
    ]
    # Afternoon profit guard on B2/B3 near-TP surges (raw_scale=True!)
    for arm, fl in [(0.07, 0.035), (0.08, 0.04), (0.08, 0.05), (0.09, 0.05), (0.10, 0.055), (0.06, 0.025)]:
        for t_s in (1315, 1345, 1415):
            s20.append((f"G_{t_s}_a{int(arm*100)}_f{int(fl*1000)}_vw", {
                "guard": {"t_start": t_s, "arm": arm, "floor_0": fl, "vwap_req": True, "raw_scale": True}, "skip_b4": True
            }))
    # Intraday trailing stop from peak on B2/B3
    for arm, dd in [(0.06, 0.03), (0.08, 0.035), (0.08, 0.045), (0.10, 0.045)]:
        for t_s in (1000, 1100, 1315, 1345):
            s20.append((f"Trail_{t_s}_a{int(arm*100)}_d{int(dd*1000)}_vw", {
                "trail": {"t_start": t_s, "arm": arm, "dd": dd, "vwap_req": True, "raw_scale": True}, "skip_b4": True
            }))
            s20.append((f"Trail_{t_s}_a{int(arm*100)}_d{int(dd*1000)}_all", {
                "trail": {"t_start": t_s, "arm": arm, "dd": dd, "vwap_req": True, "raw_scale": True}
            }))
    # VWAP persistent breakdown (B3 / B4 weak bounce failure)
    for t_s in (1030, 1115, 1315, 1345, 1400):
        s20.append((f"VwapBrk_{t_s}_k3_neg", {"vwap_brk": {"t_start": t_s, "k_bars": 3, "max_cur_pct": 0.0, "raw_scale": True}}))
        s20.append((f"VwapBrk_{t_s}_k4_m2", {"vwap_brk": {"t_start": t_s, "k_bars": 4, "max_cur_pct": -0.02, "raw_scale": True}}))
        s20.append((f"VwapBrk_{t_s}_k3_b3b4_bo", {"vwap_brk": {"t_start": t_s, "k_bars": 3, "below_open": True, "raw_scale": True}, "skip_b2": True}))
    # Morning spike pullback in B3/B2
    for pk, dp in [(0.05, 0.035), (0.07, 0.04)]:
        s20.append((f"AMFade_pk{int(pk*100)}_d{int(dp*1000)}", {"am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": pk, "drop_pk": dp, "vwap_req": True, "raw_scale": True}, "skip_b4": True}))
    # Intraday hard stop-loss on B3/B4
    for sp in (-0.04, -0.05, -0.06, -0.08):
        for t_s in (1000, 1100, 1315):
            s20.append((f"Stop_{t_s}_m{int(abs(sp)*100)}_vw", {"stop_loss": {"t_start": t_s, "cur_pct_le": sp, "vwap_req": True}}))
    # B4 morning open risk cut
    s20.append(("B4_OpenCut_m3", {"open_cut": {"b4_only": True, "thr": -0.03}}))
    s20.append(("B4_OpenCut_0", {"open_cut": {"b4_only": True, "thr": 0.0}}))
    specs["20cm"] = s20

    # ==================== 3. HIGH (Has 93% double-dev + first yang immunity) ====================
    shi: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Exact", None),
        ("01_Base_Rec", {}),
    ]
    # Fix 93% double-dev 09:25 panic dump at negative/flat open
    for mo in (-0.05, 0.0, 0.02):
        shi.append((f"DblDev_MinOp_{int(mo*100)}", {"dbl_dev_min_open_pct": mo}))
        shi.append((f"DblDev_MinBoth_{int(mo*100)}", {"dbl_dev_min_open_pct": mo, "dbl_dev_min_intra_pct": mo}))
    # Add 13:45 profit guard (on both ZT-chain AND unsealed D2!)
    for arm, fl in [(0.085, 0.05), (0.085, 0.065), (0.075, 0.05), (0.085, 0.07)]:
        for t_s in (1315, 1345):
            shi.append((f"G_{t_s}_a{int(arm*1000)}_f{int(fl*1000)}_all", {"guard": {"t_start": t_s, "arm": arm, "floor_0": fl}}))
            shi.append((f"G_{t_s}_a{int(arm*1000)}_f{int(fl*1000)}_vw", {"guard": {"t_start": t_s, "arm": arm, "floor_0": fl, "vwap_req": True}}))
            shi.append((f"DblOp0_G_{t_s}_a{int(arm*1000)}_f{int(fl*1000)}", {"dbl_dev_min_open_pct": 0.0, "guard": {"t_start": t_s, "arm": arm, "floor_0": fl}}))
    # Tail unseal + trail + VWAP fade + Imm strip
    shi.append(("Tail_1430_vwap", {"reopen": {"t_tail": 1430, "tail_vwap_req": True}}))
    shi.append(("Tail_1435_all", {"reopen": {"t_tail": 1435, "tail_vwap_req": False}}))
    shi.append(("Trail_1315_a7_d35_vw", {"trail": {"t_start": 1315, "arm": 0.07, "dd": 0.035, "vwap_req": True}}))
    shi.append(("VwapBrk_1330_k3_m2", {"vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}))
    shi.append(("Unseal_Vwap1100_k3_neg", {"unseal_cfg": {"vwap_brk": {"t_start": 1100, "k_bars": 3, "max_cur_pct": 0.0}}}))
    shi.append(("ImmStrip_Always", {"strip_imm": {"always": True}}))
    shi.append(("ImmStrip_BelowVWAP", {"strip_imm": {"below_vwap": True}}))
    specs["high"] = shi

    # ==================== 4. 1TO2 (Has 10:30 VWAP + M1 exempt + 14:30 rush) ====================
    s12: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Exact", None),
        ("01_Base_Rec", {}),
    ]
    # Afternoon 13:45 / 13:15 profit guard (protects M1-exempt & morning-sealed boards that fail PM!)
    for t_s in (1315, 1345, 1415):
        for arm, fl in [(0.085, 0.05), (0.085, 0.065), (0.07, 0.045), (0.06, 0.03)]:
            s12.append((f"G_{t_s}_a{int(arm*1000)}_f{int(fl*1000)}", {"guard": {"t_start": t_s, "arm": arm, "floor_0": fl}}))
            s12.append((f"G_{t_s}_a{int(arm*1000)}_f{int(fl*1000)}_vw", {"guard": {"t_start": t_s, "arm": arm, "floor_0": fl, "vwap_req": True}}))
    # Afternoon VWAP break (catches M1-exempt collapses without touching 10:30 M1!)
    for t_s in (1300, 1330, 1345, 1400):
        s12.append((f"VwapBrk_{t_s}_k3_all", {"vwap_brk": {"t_start": t_s, "k_bars": 3}}))
        s12.append((f"VwapBrk_{t_s}_k3_le2", {"vwap_brk": {"t_start": t_s, "k_bars": 3, "max_cur_pct": 0.02}}))
        s12.append((f"VwapBrk_{t_s}_k4_neg", {"vwap_brk": {"t_start": t_s, "k_bars": 4, "max_cur_pct": 0.00}}))
    # Intraday trailing stop after 10:30
    for arm, dd in [(0.06, 0.035), (0.075, 0.04), (0.085, 0.045)]:
        s12.append((f"Trail_1035_a{int(arm*1000)}_d{int(dd*1000)}_vw", {"trail": {"t_start": 1035, "arm": arm, "dd": dd, "vwap_req": True}}))
        s12.append((f"Trail_1315_a{int(arm*1000)}_d{int(dd*1000)}_vw", {"trail": {"t_start": 1315, "arm": arm, "dd": dd, "vwap_req": True}}))
    # Reopen k>=2 + tail 14:15/14:35 + Imm strip
    s12.append(("Reopen_k2_vwap", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}))
    s12.append(("Tail_1415_vwap", {"reopen": {"t_tail": 1415, "tail_vwap_req": True}}))
    s12.append(("Stop_1000_m5_vw", {"stop_loss": {"t_start": 1000, "cur_pct_le": -0.05, "vwap_req": True}}))
    s12.append(("ImmStrip_Always", {"strip_imm": {"always": True}}))
    s12.append(("ImmStrip_BelowVWAP", {"strip_imm": {"below_vwap": True}}))
    specs["1to2"] = s12

    # ==================== 5. 2TO3 (Unsealed D3 blind EOD! + Sealed D3 13:45 +6.5%) ====================
    s23: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Exact", None),
        ("01_Base_Rec", {}),
    ]
    # A) Unsealed-only intraday exits (protecting 45/72 unsealed IS trades!)
    for t_s in (1030, 1115, 1300, 1330, 1400):
        s23.append((f"U_Vwap_{t_s}_k3_neg", {"unseal_cfg": {"vwap_brk": {"t_start": t_s, "k_bars": 3, "max_cur_pct": 0.00}}}))
        s23.append((f"U_Vwap_{t_s}_k3_m2", {"unseal_cfg": {"vwap_brk": {"t_start": t_s, "k_bars": 3, "max_cur_pct": -0.02}}}))
        s23.append((f"U_Vwap_{t_s}_k4_all", {"unseal_cfg": {"vwap_brk": {"t_start": t_s, "k_bars": 4}}}))
    for arm, fl in [(0.05, 0.02), (0.06, 0.03), (0.07, 0.04)]:
        s23.append((f"U_Guard_1315_a{int(arm*100)}_f{int(fl*100)}", {"unseal_cfg": {"guard": {"t_start": 1315, "arm": arm, "floor_0": fl, "vwap_req": True}}}))
        s23.append((f"U_Trail_1030_a{int(arm*100)}_d35", {"unseal_cfg": {"trail": {"t_start": 1030, "arm": arm, "dd": 0.035, "vwap_req": True}}}))
    for sp in (-0.04, -0.05, -0.06):
        s23.append((f"U_Stop_1000_m{int(abs(sp)*100)}_vw", {"unseal_cfg": {"stop_loss": {"t_start": 1000, "cur_pct_le": sp, "vwap_req": True}}}))
        s23.append((f"U_Stop_1030_m{int(abs(sp)*100)}_vw", {"unseal_cfg": {"stop_loss": {"t_start": 1030, "cur_pct_le": sp, "vwap_req": True}}}))
    # B) Sealed D3+ deepening (13:15/13:45 guard tuning, tail_1430, imm strip)
    s23.append(("Z_G1315_a85_f65", {"zt_only": True, "guard": {"t_start": 1315, "arm": 0.085, "floor_0": 0.065}, "override_base_guard": True}))
    s23.append(("Z_G1345_a85_f75", {"zt_only": True, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.075}, "override_base_guard": True}))
    s23.append(("Z_Tail_1430_vw", {"zt_only": True, "reopen": {"t_tail": 1430, "tail_vwap_req": True}}))
    s23.append(("Z_ImmStrip_Always", {"zt_only": True, "strip_imm": {"always": True}}))
    s23.append(("Z_ImmStrip_BelowVWAP", {"zt_only": True, "strip_imm": {"below_vwap": True}}))
    # C) Combined unsealed + sealed best natural pairs
    s23.append(("All_Vwap1330_k3_m2", {"vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}))
    s23.append(("All_Trail1315_a7_d35_vw", {"trail": {"t_start": 1315, "arm": 0.07, "dd": 0.035, "vwap_req": True}}))
    s23.append(("All_Stop1030_m5_G1315", {"unseal_cfg": {"stop_loss": {"t_start": 1030, "cur_pct_le": -0.05, "vwap_req": True}}, "guard": {"t_start": 1315, "arm": 0.085, "floor_0": 0.065}, "override_base_guard": True}))
    specs["2to3"] = s23

    # ==================== 6. 4TO5 (Explicitly compare vs Backfill-Only Baseline!) ====================
    s45: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Exact_v15gap", None),
        ("01_Base_100pct5m_Backfill", {}),
    ]
    s45.append(("G_1315_r7f_50_65", {"guard": {"t_start": 1315, "arm": 0.085, "floor_0": 0.050, "floor_risk": 0.065}, "override_base_guard": True}))
    s45.append(("G_1345_tight_65_80", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}))
    s45.append(("G_1345_all_70", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.070, "floor_risk": 0.070}, "override_base_guard": True}))
    s45.append(("Tail_1430_vw", {"reopen": {"t_tail": 1430, "tail_vwap_req": True}}))
    s45.append(("Tail_1435_all", {"reopen": {"t_tail": 1435, "tail_vwap_req": False}}))
    s45.append(("Reopen_k2_vw", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}))
    s45.append(("ImmStrip_Always", {"strip_imm": {"always": True}}))
    s45.append(("ImmStrip_Risk1", {"strip_imm": {"risk_thr": 1}}))
    s45.append(("ImmStrip_BelowVWAP", {"strip_imm": {"below_vwap": True}}))
    specs["4to5"] = s45

    # ==================== 7. FANGONG (Tape17 & Union22 IS + IS_EX924 checked!) ====================
    sfg: list[tuple[str, dict[str, Any] | None]] = [
        ("00_Base_Hold5d", None),
    ]
    # Multi-day cumulative peak trailing stops (must NOT kill 9.24 +50..84% monsters!)
    for arm, dd in [(0.12, 0.06), (0.15, 0.07), (0.15, 0.09), (0.20, 0.08), (0.20, 0.10), (0.25, 0.10), (0.30, 0.12)]:
        for dmin in (1, 2, 3):
            sfg.append((f"Trail_d{dmin}_a{int(arm*100)}_dd{int(dd*100)}_vw", {
                "trail": {"t_start": 1000, "day_min": dmin, "use_cum": True, "arm": arm, "dd": dd, "vwap_req": True}
            }))
            sfg.append((f"Trail_d{dmin}_pm1330_a{int(arm*100)}_dd{int(dd*100)}", {
                "trail": {"t_start": 1330, "day_min": dmin, "use_cum": True, "arm": arm, "dd": dd, "vwap_req": True}
            }))
    # Late-wave (day >= 4) VWAP breakdown lock
    for dmin in (3, 4):
        sfg.append((f"Vwap_d{dmin}_1330_k4_all", {"vwap_brk": {"t_start": 1330, "day_min": dmin, "k_bars": 4}}))
        sfg.append((f"Vwap_d{dmin}_1030_k4_le2", {"vwap_brk": {"t_start": 1030, "day_min": dmin, "k_bars": 4, "max_cum_ret": 0.02}}))
    # Weak loser early stop (day >= 2 or 3)
    for sthr in (-0.05, -0.07, -0.09):
        for dmin in (2, 3):
            sfg.append((f"Stop_d{dmin}_cum{int(abs(sthr)*100)}_vw", {"stop_loss": {"t_start": 1030, "day_min": dmin, "cum_ret_le": sthr, "vwap_req": True}}))
    # Combo: wide trail + weak loser stop
    for arm, dd in [(0.20, 0.09), (0.25, 0.10)]:
        sfg.append((f"Combo_Trail_d2_a{int(arm*100)}_dd{int(dd*100)}_Stop_d3_m7", {
            "trail": {"t_start": 1315, "day_min": 2, "use_cum": True, "arm": arm, "dd": dd, "vwap_req": True},
            "stop_loss": {"t_start": 1030, "day_min": 3, "cum_ret_le": -0.07, "vwap_req": True},
        }))
    specs["fangong"] = sfg

    return specs


def main() -> None:
    t0 = time.time()
    c = pickle.load(open(CACHE_DIR / "research_assets_full.pkl", "rb"))
    cal_is, c300_is = _slice_is_cache(c)
    specs_by_strat = build_hypothesis_specs()

    all_results: dict[str, list[dict[str, Any]]] = {}
    for st in ("3to4", "20cm", "high", "1to2", "2to3", "4to5", "fangong"):
        print(f"\n================ IS DISCOVERY (<= 2024-12-31): {st.upper()} ({len(specs_by_strat[st])} specs) ================", flush=True)
        rows = []
        base_is_raw = None
        for sid, rcfg in specs_by_strat[st]:
            is_strict = (sid != "01_Base_RecLegacy" and sid != "01_Base_Rec")
            res = eval_is_strategy(st, sid, rcfg, c, cal_is, c300_is, strict_base_t1=is_strict, fee_rt=0.0030)
            rows.append(res)
        df_r = pd.DataFrame(rows)
        # Sort keeping baselines at top then by IS Calmar / NAV / Sharpe
        base_df = df_r[df_r["spec_id"].str.startswith("0")]
        cand_df = df_r[~df_r["spec_id"].str.startswith("0")].sort_values(["nav", "sharpe", "mean"], ascending=[False, False, False])
        show_df = pd.concat([base_df, cand_df.head(15)], ignore_index=True)
        print(show_df.to_string(index=False), flush=True)
        all_results[st] = rows

    (CACHE_DIR / "step2a_is_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 2a IS Discovery DONE in {time.time() - t0:.1f}s] Saved step2a_is_results.json")


if __name__ == "__main__":
    main()
