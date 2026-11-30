#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w567a_run_grid.py
Executes W567A Stage 5 (>=40), Stage 6 (>=50), Stage 7 (>=30) full grids,
IS-only (2016-2024) Champion Selection + Blind OOS (2025-2026) verification,
±15% parameter plateau checks, 50bps cost stress, and Top-5 Champions yearly + trade ledgers.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from w567a_sim_engine import MktEnv, OUT_DIR, rss_mb, simulate_policy_bottom, summarize_run

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"


def flatten_row(
    stage: str,
    cfg_id: str,
    cfg: dict,
    st: dict,
    exit_family: str,
    cost_bps: int = 30,
) -> dict:
    g = st["Guard_16_20"]
    is21 = st["IS_21_24"]
    is16 = st["IS_16_24"]
    oos = st["OOS_25_26"]
    f10 = st["Full_10Y"]
    ann = st["Annual"]

    row = {
        "stage": stage,
        "config_id": cfg_id,
        "trigger": cfg["trigger"],
        "archetype": cfg["archetype"],
        "stage2_archetype": cfg.get("stage2_archetype") or "",
        "entry_mode": cfg["entry_mode"],
        "slot_mode": cfg["slot_mode"],
        "gap_band": f"[{cfg['gap_lo']*100:.1f}%,+{cfg['gap_hi']*100:.1f}%]",
        "exit_family": exit_family,
        "exit_mode": cfg["exit_mode"],
        "exit_params_json": json.dumps(cfg.get("exit_params", {}), ensure_ascii=False),
        "cost_bps": cost_bps,
        "is_causal_trigger": (cfg["trigger"] != "GT9"),
        "Guard_n": g["n_trades"], "Guard_ret_pct": g["ret_pct"], "Guard_wr_pct": g["wr_pct"], "Guard_pl": g["pl_ratio"], "Guard_mdd_pct": g["mdd_pct"],
        "IS2124_n": is21["n_trades"], "IS2124_ret_pct": is21["ret_pct"], "IS2124_excess_pct": is21["excess_pct"], "IS2124_wr_pct": is21["wr_pct"], "IS2124_pl": is21["pl_ratio"], "IS2124_mdd_pct": is21["mdd_pct"], "IS2124_sharpe": is21["sharpe"], "IS2124_ex_top2_pct": is21["ex_top2_pct"],
        "IS1624_n": is16["n_trades"], "IS1624_ret_pct": is16["ret_pct"], "IS1624_excess_pct": is16["excess_pct"], "IS1624_wr_pct": is16["wr_pct"], "IS1624_pl": is16["pl_ratio"], "IS1624_mdd_pct": is16["mdd_pct"], "IS1624_sharpe": is16["sharpe"], "IS1624_ex_top2_pct": is16["ex_top2_pct"],
        "OOS_n": oos["n_trades"], "OOS_ret_pct": oos["ret_pct"], "OOS_excess_pct": oos["excess_pct"], "OOS_wr_pct": oos["wr_pct"], "OOS_pl": oos["pl_ratio"], "OOS_mdd_pct": oos["mdd_pct"], "OOS_sharpe": oos["sharpe"], "OOS_ex_top2_pct": oos["ex_top2_pct"],
        "Full10Y_n": f10["n_trades"], "Full10Y_ret_pct": f10["ret_pct"], "Full10Y_excess_pct": f10["excess_pct"], "Full10Y_wr_pct": f10["wr_pct"], "Full10Y_pl": f10["pl_ratio"], "Full10Y_mdd_pct": f10["mdd_pct"], "Full10Y_sharpe": f10["sharpe"], "Full10Y_avg_hold": f10["avg_hold"], "Full10Y_ex_top2_pct": f10["ex_top2_pct"],
    }
    for yr in range(2016, 2027):
        ys = str(yr)
        row[f"yr_{ys}_pct"] = ann[ys]["ret_pct"]
        row[f"yr_{ys}_ex_pct"] = ann[ys]["excess_pct"]
        row[f"yr_{ys}_wr_pct"] = ann[ys]["wr_pct"]
    row["max_yr_2126_pct"] = max(ann[str(y)]["ret_pct"] for y in range(2021, 2027))
    row["max_yr_is_pct"] = max(ann[str(y)]["ret_pct"] for y in range(2016, 2025))
    return row


def run_cfg(env: MktEnv, cfg: dict, buy_c: float = 0.00125, sell_c: float = 0.00175) -> tuple[dict, dict]:
    sim = simulate_policy_bottom(
        env,
        trigger_name=cfg["trigger"],
        archetype=cfg["archetype"],
        entry_mode=cfg["entry_mode"],
        slot_mode=cfg["slot_mode"],
        gap_lo=cfg["gap_lo"],
        gap_hi=cfg["gap_hi"],
        exit_mode=cfg["exit_mode"],
        exit_params=cfg.get("exit_params"),
        stage2_archetype=cfg.get("stage2_archetype"),
        buy_cost=buy_c,
        sell_cost=sell_c,
        min_relay_up=cfg.get("min_relay_up", 0.65),
        relay_gap=cfg.get("relay_gap", 5),
        allow_swap_weak=cfg.get("allow_swap_weak", False),
    )
    st = summarize_run(env, sim)
    return sim, st


def main() -> None:
    t0 = time.time()
    cache_dir = OUT_DIR / "_cache"
    env = MktEnv(cache_dir)
    rows: list[dict] = []

    def add_run(stage: str, cfg_id: str, cfg: dict, exit_family: str, cost_bps: int = 30) -> tuple[dict, dict]:
        bc, sc = (0.00225, 0.00275) if cost_bps == 50 else (0.00125, 0.00175)
        sim, st = run_cfg(env, cfg, buy_c=bc, sell_c=sc)
        rows.append(flatten_row(stage, cfg_id, cfg, st, exit_family=exit_family, cost_bps=cost_bps))
        return sim, st

    # =========================================================================
    # STAGE 5: Entry Microstructure Grid (>= 40 controlled configs -> 82 configs)
    # =========================================================================
    # 5A. Golden Trigger x Archetype Matrix (8 triggers x 5 archetypes = 40)
    s5_triggers = ["F6_01", "F6_16", "F7_20", "F1_09", "GT10", "GT9", "V3Pol_Combo", "TR6_Union"]
    s5_archs = ["D_Tech20_AllYrs", "B_Tech20_PrevMom_AllYrs", "B_PrevMom_Wronged", "AB_Top50PM_x_PrevMom", "R_Regime_Adaptive"]
    for tr in s5_triggers:
        for ar in s5_archs:
            ex = "Fixed_10d" if ar.startswith("D_") or ar.startswith("AB_") else "Fixed_20d"
            cfg = {
                "trigger": tr, "archetype": ar, "entry_mode": "T1_Only", "slot_mode": "Slots_2",
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex, "exit_params": {},
            }
            add_run("S5_Entry", f"S5A_{tr}_{ar}_{ex}", cfg, "Fixed")

    # Also test strict 20cm D_20cm_Oversold, A2_Top50PM_20cm, B_Qual20_Mainline, Sel6_Semi20_Qual, E_Broker_Fintech on F6_16 & V3Pol_Combo (10)
    for tr in ("F6_16", "V3Pol_Combo"):
        for ar, ex in [
            ("D_20cm_Oversold", "Fixed_10d"),
            ("A2_Top50PM_20cm", "Fixed_10d"),
            ("B_Qual20_Mainline", "Fixed_20d"),
            ("Sel6_Semi20_Qual", "Fixed_20d"),
            ("E_Broker_Fintech", "Fixed_20d"),
        ]:
            cfg = {
                "trigger": tr, "archetype": ar, "entry_mode": "T1_Only", "slot_mode": "Slots_2",
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex, "exit_params": {},
            }
            add_run("S5_Entry", f"S5A_extra_{tr}_{ar}", cfg, "Fixed")

    # 5B. Opening Auction Sweet Gap Grid (7 bands x 2 core pairs = 14)
    gap_bands = [
        ("G_n3_p3", -0.030, 0.030),
        ("G_n25_p4", -0.025, 0.040),
        ("G_n2_p5", -0.020, 0.050),
        ("G_n3_p6", -0.030, 0.060),
        ("G_n3_p8", -0.030, 0.080),
        ("G_n5_p5", -0.050, 0.050),
        ("G_n9_p9", -0.090, 0.090),
    ]
    for glb, glo, ghi in gap_bands:
        for ar, ex in [("D_Tech20_AllYrs", "Fixed_10d"), ("B_Tech20_PrevMom_AllYrs", "Fixed_20d")]:
            cfg = {
                "trigger": "F6_16", "archetype": ar, "entry_mode": "T1_Only", "slot_mode": "Slots_2",
                "gap_lo": glo, "gap_hi": ghi, "exit_mode": ex, "exit_params": {},
            }
            add_run("S5_Entry", f"S5B_Gap_{glb}_{ar}", cfg, "Fixed")

    # 5C. Slot Concentration Grid (6 slot modes x 2 pairs = 12)
    slot_modes = ["Slots_1", "Slots_2", "Slots_3", "DynSlot_1_2", "DynSlot_1_3", "DynSlot_2_3"]
    for sm in slot_modes:
        for ar, ex in [("D_Tech20_AllYrs", "Fixed_10d"), ("B_Tech20_PrevMom_AllYrs", "Fixed_20d")]:
            cfg = {
                "trigger": "F6_16", "archetype": ar, "entry_mode": "T1_Only", "slot_mode": sm,
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex, "exit_params": {},
            }
            add_run("S5_Entry", f"S5C_Slot_{sm}_{ar}", cfg, "Fixed")

    # 5D. Entry Window & Cluster Relay Grid (8 entry modes x 3 pairs = 24)
    entry_modes_s5 = [
        ("T1_Only", {}),
        ("Win3_Backfill", {}),
        ("Win5_Backfill", {}),
        ("Win5_Backfill_Swap", {"allow_swap_weak": True}),
        ("ClusterRelay_T1", {"min_relay_up": 0.65, "relay_gap": 5}),
        ("ClusterRelay_Win3", {"min_relay_up": 0.65, "relay_gap": 5}),
        ("ClusterRelay_Win5", {"min_relay_up": 0.65, "relay_gap": 5}),
        ("ClusterRelay_AllRaw", {"min_relay_up": 0.0, "relay_gap": 5}),
    ]
    for em, e_kw in entry_modes_s5:
        for tr, ar, ex in [
            ("F6_16", "D_Tech20_AllYrs", "Fixed_10d"),
            ("F6_16", "B_Tech20_PrevMom_AllYrs", "Fixed_20d"),
            ("V3Pol_Combo", "B_Tech20_PrevMom_AllYrs", "Fixed_20d"),
        ]:
            cfg = {
                "trigger": tr, "archetype": ar, "entry_mode": em, "slot_mode": "Slots_2",
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex, "exit_params": {}, **e_kw,
            }
            add_run("S5_Entry", f"S5D_{em}_{tr}_{ar}", cfg, "Fixed")

    print(f"[Stage 5 DONE] {len(rows)} configs | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # STAGE 6: 8 Exit & Stop-Loss Families PK (>= 50 controlled configs -> 88 configs)
    # =========================================================================
    s6_exits: list[tuple[str, str, str, dict]] = [
        # Fam 1: Fixed Hold
        ("F1_Fixed", "Fixed_5d", "Fixed_5d", {}),
        ("F1_Fixed", "Fixed_10d", "Fixed_10d", {}),
        ("F1_Fixed", "Fixed_15d", "Fixed_15d", {}),
        ("F1_Fixed", "Fixed_20d", "Fixed_20d", {}),
        # Fam 2: Trend MA (1d vs 2d + Reclaim)
        ("F2_TrendMA", "MA5_1d", "MA5_1d", {"grace": 3}),
        ("F2_TrendMA", "MA5_2d", "MA5_2d", {"grace": 3}),
        ("F2_TrendMA", "MA10_1d", "MA10_1d", {"grace": 4}),
        ("F2_TrendMA", "MA10_2d", "MA10_2d", {"grace": 4}),
        ("F2_TrendMA", "MA20_1d", "MA20_1d", {"grace": 5}),
        ("F2_TrendMA", "MA20_2d", "MA20_2d", {"grace": 5}),
        ("F2_TrendMA", "MA30_1d", "MA30_1d", {"grace": 6}),
        ("F2_TrendMA", "MA30_2d", "MA30_2d", {"grace": 6}),
        ("F2_TrendMA", "MA20_Reclaim_2d", "MA20_Reclaim_2d", {"max_wait_reclaim": 10}),
        # Fam 3: Asymmetric Tiered Profit Lock
        ("F3_AsymRatchet", "Asym_BE12_W25_T12", "Asym_1", {"hard_sl": 0.10, "be_trig": 0.12, "be_floor": 0.005, "w_trig": 0.25, "w_trail": 0.12, "ma_back": "MA20", "ma_conf": 2}),
        ("F3_AsymRatchet", "Asym_BE15_W35_T15", "Asym_2", {"hard_sl": 0.10, "be_trig": 0.15, "be_floor": 0.005, "w_trig": 0.35, "w_trail": 0.15, "ma_back": "MA30", "ma_conf": 2}),
        ("F3_AsymRatchet", "Asym_Loose_W25_T15_NoBE", "Asym_3", {"hard_sl": 0.12, "be_trig": 0.25, "be_floor": 0.02, "w_trig": 0.25, "w_trail": 0.15, "ma_back": "MA20", "ma_conf": 2}),
        ("F3_AsymRatchet", "Asym_NoSL_BE18_W30_T15", "Asym_4", {"hard_sl": 0.50, "be_trig": 0.18, "be_floor": 0.01, "w_trig": 0.30, "w_trail": 0.15, "ma_back": "MA30", "ma_conf": 2}),
        ("F3_AsymRatchet", "Asym_Dead30_BE18_W30_T15", "Asym_6", {"hard_sl": 0.50, "be_trig": 0.18, "be_floor": 0.01, "w_trig": 0.30, "w_trail": 0.15, "ma_back": "MA30", "ma_conf": 2, "dead_days": 30, "dead_max_pk": 0.15}),
        ("F3_AsymRatchet", "Asym_3Tier_15_30_60", "Asym_5", {"hard_sl": 0.12, "be_trig": 0.15, "be_floor": 0.005, "w_trig": 0.30, "w_trail": 0.12, "t3_trig": 0.60, "t3_trail": 0.18, "ma_back": None}),
        # Fam 4: Climax Distribution Top
        ("F4_ClimaxDist", "Climax_25x_CLV33_MA20", "Climax_1", {"turn_mult": 2.5, "clv_max": 0.334, "min_pk": 0.15, "base": "MA20_2d"}),
        ("F4_ClimaxDist", "Climax_25x_CLV33_Asym", "Climax_2", {"turn_mult": 2.5, "clv_max": 0.334, "min_pk": 0.20, "base": "Asym", "w_trail": 0.15, "hard_sl": 0.10}),
        ("F4_ClimaxDist", "Climax_20x_CLV35_Asym", "Climax_3", {"turn_mult": 2.0, "clv_max": 0.350, "min_pk": 0.15, "base": "Asym", "w_trail": 0.15, "hard_sl": 0.10}),
        ("F4_ClimaxDist", "Climax_30x_CLV33_Asym", "Climax_4", {"turn_mult": 3.0, "clv_max": 0.334, "min_pk": 0.20, "base": "Asym", "w_trail": 0.15, "hard_sl": 0.10}),
        ("F4_ClimaxDist", "Climax_25x_Uncond_Asym", "Climax_5", {"turn_mult": 2.5, "clv_max": 0.334, "min_pk": 0.0, "base": "Asym", "w_trail": 0.15, "hard_sl": 0.10}),
        # Fam 5: Fast-Cut Stop-Loss
        ("F5_FastCut", "FastCut_3d_6pct_Hold15", "FastCut_1", {"fc_days": 3, "fc_sl": 0.06, "base_hold": 15}),
        ("F5_FastCut", "FastCut_3d_8pct_Hold15", "FastCut_2", {"fc_days": 3, "fc_sl": 0.08, "base_hold": 15}),
        ("F5_FastCut", "FastCut_5d_6pct_MA20", "FastCut_3", {"fc_days": 5, "fc_sl": 0.06, "base_hold": 0}),
        ("F5_FastCut", "FastCut_5d_8pct_MA20", "FastCut_4", {"fc_days": 5, "fc_sl": 0.08, "base_hold": 0}),
        ("F5_FastCut", "FastCut_5d_10pct_MA20", "FastCut_5", {"fc_days": 5, "fc_sl": 0.10, "base_hold": 0}),
        ("F5_FastCut", "FastCut_T3VolDry_MA20", "FastCut_6", {"fc_days": 4, "fc_sl": 0.09, "base_hold": 0, "t3_voldry": True}),
        # Fam 6: Market-Regime Adaptive (Bear short lock vs Bull wide trend!)
        ("F6_RegimeAdapt", "RegAd_Bear10d_BullW15_MA20", "RegimeAdapt_1", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.15, "bull_trail": 0.15, "bull_ma": "MA20", "bull_ma_conf": 2, "bull_sl": 0.12, "bull_be": 0.01}),
        ("F6_RegimeAdapt", "RegAd_Bear10d_BullW15_MA30_NoBE", "RegimeAdapt_2", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("F6_RegimeAdapt", "RegAd_Bear7d_BullW15_MA20", "RegimeAdapt_3", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.15, "bull_trail": 0.15, "bull_ma": "MA20", "bull_ma_conf": 2, "bull_sl": 0.12, "bull_be": 0.01}),
        ("F6_RegimeAdapt", "RegAd_BearMA10_BullW15_MA20", "RegimeAdapt_4", {"dynamic_regime": True, "bear_mode": "MA10_1d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA20", "bull_ma_conf": 2, "bull_sl": 0.12, "bull_be": 0.01}),
        ("F6_RegimeAdapt", "RegAd_BearBE10_BullW15_MA30", "RegimeAdapt_5", {"dynamic_regime": True, "bear_mode": "Trail_BE10", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.12, "bull_be": 0.01}),
        ("F6_RegimeAdapt", "RegAd_Bear10d_BullClimax_MA30", "RegimeAdapt_6", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05, "bull_climax": True}),
        ("F6_RegimeAdapt", "RegAd_StaticEntry_Bear10d_BullW15", "RegimeAdapt_7", {"dynamic_regime": False, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        # Fam 7: Two-Stage Rhythm Relay
        ("F7_TwoStage", "TwoStage_Chk5_Ret5_W15", "TwoStage_1", {"chk_day": 5, "promo_ret": 0.05, "s1_sl": 0.12, "s2_trail": 0.15}),
        ("F7_TwoStage", "TwoStage_Chk5_Ret8_W15", "TwoStage_2", {"chk_day": 5, "promo_ret": 0.08, "s1_sl": 0.12, "s2_trail": 0.15}),
        ("F7_TwoStage", "TwoStage_Chk7_Ret5_W15", "TwoStage_3", {"chk_day": 7, "promo_ret": 0.05, "s1_sl": 0.12, "s2_trail": 0.15}),
        # Fam 8: Sector Failure Break
        ("F8_SectorBreak", "SectorBreak_SW2_MA10", "SectorBreak_1", {"sec_ma": "MA10"}),
        ("F8_SectorBreak", "SectorBreak_SW2_MA20", "SectorBreak_2", {"sec_ma": "MA20"}),
    ]

    # Run all 41 exits across 2 primary bases (F6_16_T1 D_Tech20 & F6_16_ClusterRelay B_Tech20_PrevMom) = 82 configs
    # Plus Portfolio-level TwoStage (D -> B20 & AB -> B20) = 6 configs => 88 configs!
    s6_bases = [
        ("F6_16_T1_D20", "F6_16", "D_Tech20_AllYrs", "T1_Only", "Slots_2", None),
        ("F6_16_Relay_B20", "F6_16", "B_Tech20_PrevMom_AllYrs", "ClusterRelay_Win5", "Slots_2", None),
    ]
    for b_lbl, tr, ar, em, sm, s2 in s6_bases:
        for fam, ex_lbl, ex_m, ex_p in s6_exits:
            cfg = {
                "trigger": tr, "archetype": ar, "entry_mode": em, "slot_mode": sm,
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex_m, "exit_params": ex_p,
                "stage2_archetype": s2, "min_relay_up": 0.65, "relay_gap": 5,
            }
            add_run("S6_Exit", f"S6_{b_lbl}__{ex_lbl}", cfg, fam)

    # Portfolio-level Two-Stage Rhythm Relay (Stage 1 D/AB 5-10d -> Stage 2 B_Tech20 Wide Trend!)
    for s1_ar in ("D_Tech20_AllYrs", "AB_Top50PM_x_PrevMom"):
        for ex_lbl, ex_m, ex_p in [
            ("RegAd_Bear10d_BullW15", "RegimeAdapt_2", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
            ("TwoStage_Chk5_Ret5", "TwoStage_1", {"chk_day": 5, "promo_ret": 0.05, "s1_sl": 0.12, "s2_trail": 0.15}),
            ("Asym_NoSL_W30_T15", "Asym_4", {"hard_sl": 0.50, "be_trig": 0.18, "be_floor": 0.01, "w_trig": 0.30, "w_trail": 0.15, "ma_back": "MA30", "ma_conf": 2}),
        ]:
            cfg = {
                "trigger": "F6_16", "archetype": s1_ar, "stage2_archetype": "B_Tech20_PrevMom_AllYrs",
                "entry_mode": "TwoStage_Relay", "slot_mode": "Slots_2",
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex_m, "exit_params": ex_p,
            }
            add_run("S6_Exit", f"S6_PortTwoStage_{s1_ar}__{ex_lbl}", cfg, "F7_TwoStage")

    print(f"[Stage 6 DONE] total rows={len(rows)} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # STAGE 7: Holding Period Full Grid (3d..60d + Dynamic Unlimited >= 30 -> 52 configs)
    # =========================================================================
    s7_holds = [
        ("Hold_3d", "Fixed", "Fixed_3d", {}),
        ("Hold_5d", "Fixed", "Fixed_5d", {}),
        ("Hold_7d", "Fixed", "Fixed_7d", {}),
        ("Hold_10d", "Fixed", "Fixed_10d", {}),
        ("Hold_15d", "Fixed", "Fixed_15d", {}),
        ("Hold_20d", "Fixed", "Fixed_20d", {}),
        ("Hold_30d", "Fixed", "Fixed_30d", {}),
        ("Hold_45d", "Fixed", "Fixed_45d", {}),
        ("Hold_60d", "Fixed", "Fixed_60d", {}),
        ("Dyn_MA20_Reclaim", "F2_TrendMA", "MA20_Reclaim_2d", {"max_wait_reclaim": 10}),
        ("Dyn_Asym_W15", "F3_AsymRatchet", "Asym_NoSL", {"hard_sl": 0.50, "be_trig": 0.18, "be_floor": 0.01, "w_trig": 0.30, "w_trail": 0.15, "ma_back": "MA30", "ma_conf": 2}),
        ("Dyn_RegAd_Bear10_BullW15", "F6_RegimeAdapt", "RegimeAdapt_Unlim", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("Dyn_RegAd_Bear10_BullClimax", "F6_RegimeAdapt", "RegimeAdapt_Climax", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05, "bull_climax": True}),
    ]
    s7_bases = [
        ("F6_16_T1_D20", "F6_16", "D_Tech20_AllYrs", "T1_Only", "Slots_2"),
        ("F6_16_T1_B20", "F6_16", "B_Tech20_PrevMom_AllYrs", "T1_Only", "Slots_2"),
        ("F6_16_Relay_B20", "F6_16", "B_Tech20_PrevMom_AllYrs", "ClusterRelay_Win5", "Slots_2"),
        ("F6_01_T1_B_All", "F6_01", "B_PrevMom_Wronged", "T1_Only", "Slots_2"),
    ]
    for b_lbl, tr, ar, em, sm in s7_bases:
        for h_lbl, fam, ex_m, ex_p in s7_holds:
            cfg = {
                "trigger": tr, "archetype": ar, "entry_mode": em, "slot_mode": sm,
                "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex_m, "exit_params": ex_p,
                "min_relay_up": 0.65, "relay_gap": 5,
            }
            add_run("S7_Hold", f"S7_{b_lbl}__{h_lbl}", cfg, fam)

    print(f"[Stage 7 DONE] total rows={len(rows)} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # STAGE 8 SYNTHESIS: Combine Best Stage 5 Entries x Best Stage 6/7 Exits
    # (Evaluated and Selected STRICTLY on IS 2016-2024!)
    # =========================================================================
    synth_entries = [
        ("F6_16", "D_20cm_Oversold", None, "T1_Only", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "D_20cm_Oversold", None, "ClusterRelay_Win3", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "D_20cm_Oversold", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "D_20cm_Oversold", None, "T1_Only", "Slots_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "D_20cm_Oversold", None, "T1_Only", "DynSlot_1_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "D_20cm_Oversold", None, "ClusterRelay_Win3", "DynSlot_1_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "D_20cm_Oversold", None, "ClusterRelay_T1", "Slots_1", -0.025, 0.055, 5),
        ("F6_16", "Sel6_Semi20_Qual", None, "T1_Only", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "Sel6_Semi20_Qual", None, "ClusterRelay_Win5", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "Sel6_Semi20_Qual", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "Sel6_Semi20_Qual", None, "ClusterRelay_Win3", "Slots_1", -0.025, 0.055, 5),
        ("V3Pol_Combo", "Sel6_Semi20_Qual", None, "T1_Only", "Slots_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "Sel6_Semi20_Qual", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "B_Qual20_Mainline", None, "ClusterRelay_Win5", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "B_Qual20_Mainline", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "D_Tech20_AllYrs", None, "T1_Only", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "D_Tech20_AllYrs", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "D_Tech20_AllYrs", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "D_Tech20_AllYrs", None, "ClusterRelay_T1", "Slots_1", -0.025, 0.055, 5),
        ("F6_16", "B_Tech20_PrevMom_AllYrs", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "B_Tech20_PrevMom_AllYrs", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "B_Tech20_PrevMom_AllYrs", None, "ClusterRelay_T1", "DynSlot_1_2", -0.025, 0.055, 3),
        ("F6_16", "D_20cm_Oversold", "Sel6_Semi20_Qual", "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_16", "D_Tech20_AllYrs", "B_Tech20_PrevMom_AllYrs", "TwoStage_Relay", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "D_Tech20_AllYrs", "B_Tech20_PrevMom_AllYrs", "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("F6_01", "D_Tech20_AllYrs", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
        ("F6_01", "Sel6_Semi20_Qual", None, "ClusterRelay_Win5", "Slots_2", -0.025, 0.055, 5),
        ("F7_20", "D_20cm_Oversold", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
        ("F7_20", "AB_Top50PM_x_PrevMom", None, "T1_Only", "Slots_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "D_Tech20_AllYrs", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
        ("V3Pol_Combo", "B_Tech20_PrevMom_AllYrs", None, "ClusterRelay_Win5", "DynSlot_1_2", -0.025, 0.055, 5),
        ("TR6_Union", "D_20cm_Oversold", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
        ("F6_16", "AB_Top50PM_x_PrevMom", None, "ClusterRelay_Win3", "Slots_2", -0.025, 0.055, 5),
    ]
    synth_exits = [
        ("Fixed_10d", "Fixed", "Fixed_10d", {}),
        ("Fixed_20d", "Fixed", "Fixed_20d", {}),
        ("RegAd_B7_W15_M30", "F6_RegimeAdapt", "RegimeAdapt_S0", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("RegAd_B10_W15_M30", "F6_RegimeAdapt", "RegimeAdapt_S1", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("RegAd_B10_W15_M20_BE", "F6_RegimeAdapt", "RegimeAdapt_S2", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA20", "bull_ma_conf": 2, "bull_sl": 0.12, "bull_be": 0.01}),
        ("RegAd_B10_Climax_M30", "F6_RegimeAdapt", "RegimeAdapt_S3", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.50, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05, "bull_climax": True}),
    ]

    synth_cfgs: dict[str, tuple[dict, str]] = {}
    for tr, ar, s2, em, sm, glo, ghi, rg in synth_entries:
        for ex_lbl, fam, ex_m, ex_p in synth_exits:
            cid = f"SYN_{tr}_{ar}_{'to'+s2 if s2 else 'S1'}_{em}_{sm}_{ex_lbl}"
            cfg = {
                "trigger": tr, "archetype": ar, "stage2_archetype": s2, "entry_mode": em, "slot_mode": sm,
                "gap_lo": glo, "gap_hi": ghi, "exit_mode": ex_m, "exit_params": ex_p,
                "min_relay_up": 0.65, "relay_gap": rg,
            }
            synth_cfgs[cid] = (cfg, fam)
            add_run("S8_Synthesis", cid, cfg, fam)

    # Also build lookup of ALL Stage 5/6/7/8 configs so we can select Top 5 Champions strictly on IS!
    all_cfgs: dict[str, tuple[dict, str]] = dict(synth_cfgs)
    # Reconstruct non-synth configs if needed from rows — better yet, store cfg in a dict during add_run!
    # Wait: let's re-select strictly from rows where cost_bps == 30 and is_causal_trigger == True!
    df_all = pd.DataFrame(rows)

    # STRICT IS-ONLY CHAMPION SELECTION (2016-2024 ONLY! ZERO OOS PEEKING!)
    # Enforce policy-bottom discipline: IS1624_n >= 10 and avg_hold <= 30d
    d_base = df_all[(df_all["cost_bps"] == 30) & (df_all["is_causal_trigger"])].drop_duplicates(
        subset=["trigger", "archetype", "stage2_archetype", "entry_mode", "slot_mode", "gap_band", "exit_mode", "exit_params_json"]
    ).copy()
    is_cand = d_base[(d_base["IS1624_n"] >= 10) & (d_base["Full10Y_avg_hold"] <= 30.0)].copy()
    is_wr80 = is_cand[is_cand["IS1624_wr_pct"] >= 80.0].copy()
    is_wr80["_is_rank_sc"] = (
        is_wr80["IS1624_ret_pct"].fillna(0)
        + 0.8 * is_wr80["yr_2024_pct"].fillna(0)
        + 2.0 * is_wr80["IS1624_ex_top2_pct"].fillna(0)
        + 2.0 * is_wr80["IS1624_mdd_pct"].fillna(-50)
        + 2.5 * is_wr80["IS1624_wr_pct"].fillna(0)
    )
    is_wr80 = is_wr80.sort_values("_is_rank_sc", ascending=False)

    is_burst = is_cand[(is_cand["IS1624_wr_pct"] >= 55.0) & (is_cand["max_yr_is_pct"] >= 170.0)].copy()
    is_burst["_b_sc"] = is_burst["yr_2024_pct"].fillna(0) + is_burst["IS1624_ret_pct"].fillna(0) + 2.0 * is_burst["IS1624_wr_pct"].fillna(0)
    is_burst = is_burst.sort_values("_b_sc", ascending=False)

    # Pre-check ±15% IS Parameter Plateau BEFORE final selection (remove island spikes strictly on IS!)
    def _cfg_from_row(r) -> tuple[dict, str]:
        glo_s, ghi_s = r["gap_band"].strip("[]").replace("%", "").split(",")
        cfg = {
            "trigger": str(r["trigger"]),
            "archetype": str(r["archetype"]),
            "stage2_archetype": str(r["stage2_archetype"]) if r["stage2_archetype"] else None,
            "entry_mode": str(r["entry_mode"]),
            "slot_mode": str(r["slot_mode"]),
            "gap_lo": float(glo_s) / 100.0,
            "gap_hi": float(ghi_s) / 100.0,
            "exit_mode": str(r["exit_mode"]),
            "exit_params": json.loads(str(r["exit_params_json"])),
            "min_relay_up": 0.65,
            "relay_gap": 5,
        }
        return cfg, str(r["exit_family"])

    def _check_is_plateau(r) -> tuple[bool, list[tuple[str, dict, str]]]:
        cfg, fam = _cfg_from_row(r)
        base_is_ret = float(r["IS1624_ret_pct"])
        base_is_wr = float(r["IS1624_wr_pct"])
        mods = [
            ("plat_gap_lo15", {**cfg, "gap_lo": cfg["gap_lo"] * 1.15, "gap_hi": cfg["gap_hi"] * 0.85}),
            ("plat_gap_hi15", {**cfg, "gap_lo": cfg["gap_lo"] * 0.85, "gap_hi": cfg["gap_hi"] * 1.15}),
            ("plat_exit_tight15", _perturb_exit(cfg, 0.85)),
            ("plat_exit_wide15", _perturb_exit(cfg, 1.15)),
        ]
        plat_res = []
        ok = True
        for tag, c_mod in mods:
            _, st_m = run_cfg(env, c_mod, 0.00125, 0.00175)
            is_m = st_m["IS_16_24"]
            ret_m = float(is_m["ret_pct"])
            wr_m = float(is_m["wr_pct"] or 0.0)
            if ret_m < max(40.0, 0.55 * base_is_ret) or wr_m < (base_is_wr - 18.0):
                ok = False
            plat_res.append((tag, c_mod, st_m))
        return ok, plat_res

    champ_ids: list[str] = []
    champ_cfgs: list[tuple[str, dict, str]] = []
    seen_arch_trig = set()
    plateau_rejects = []

    for _, r in is_wr80.iterrows():
        cid = str(r["config_id"])
        sig = (r["trigger"], r["archetype"], r["exit_family"])
        if sig in seen_arch_trig:
            continue
        ok_p, _ = _check_is_plateau(r)
        if not ok_p:
            plateau_rejects.append((cid, float(r["IS1624_ret_pct"]), float(r["IS1624_wr_pct"])))
            continue
        seen_arch_trig.add(sig)
        cfg, fam = _cfg_from_row(r)
        champ_ids.append(cid)
        champ_cfgs.append((cid, cfg, fam))
        if len(champ_cfgs) >= 4:
            break

    for _, r in is_burst.iterrows():
        cid = str(r["config_id"])
        if cid in champ_ids:
            continue
        ok_p, _ = _check_is_plateau(r)
        if ok_p:
            cfg, fam = _cfg_from_row(r)
            champ_ids.append(cid)
            champ_cfgs.append((cid, cfg, fam))
            break

    print("\n=== IS PLATEAU REJECTED ISLAND SPIKES ===")
    for rej in plateau_rejects[:10]:
        print("  REJECTED:", rej)
    print("\n=== STRICT IS-ONLY (2016-2024) TOP WR >= 80% CANDIDATES (ZERO OOS USED) ===")
    print(is_wr80.head(15)[["config_id", "IS1624_n", "IS1624_wr_pct", "IS1624_ret_pct", "IS1624_mdd_pct", "IS1624_ex_top2_pct", "yr_2024_pct"]].to_string(index=False))
    print("\n=== STRICT IS-ONLY HIGH-BURST (>=170% IS YEAR, WR>=55%) CANDIDATES ===")
    print(is_burst.head(8)[["config_id", "IS1624_n", "IS1624_wr_pct", "IS1624_ret_pct", "IS1624_mdd_pct", "yr_2024_pct"]].to_string(index=False))

    # =========================================================================
    # 50 bps Stress & ±15% Parameter Plateau Verification on Top 5 IS Champions
    # =========================================================================
    for rk, (cid, cfg, fam) in enumerate(champ_cfgs, start=1):
        add_run("S8_Stress50bps", f"{cid}__50bps", cfg, fam, cost_bps=50)
        for tag, mod_fn in [
            ("plat_gap_lo15", lambda c: {**c, "gap_lo": c["gap_lo"] * 1.15, "gap_hi": c["gap_hi"] * 0.85}),
            ("plat_gap_hi15", lambda c: {**c, "gap_lo": c["gap_lo"] * 0.85, "gap_hi": c["gap_hi"] * 1.15}),
            ("plat_exit_tight15", lambda c: _perturb_exit(c, 0.85)),
            ("plat_exit_wide15", lambda c: _perturb_exit(c, 1.15)),
        ]:
            c_mod = mod_fn(cfg)
            add_run("S8_Plateau", f"{cid}__{tag}", c_mod, fam, cost_bps=30)

    # Save full grid CSV
    df_final = pd.DataFrame(rows)
    df_final.to_csv(OUT_DIR / "w567a_entry_exit_hold_grid.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # Top 5 Champions Yearly (2016-2026) + Trade-by-Trade Ledger CSV
    # =========================================================================
    champ_ledger_rows: list[dict] = []
    for rk, (cid, cfg, fam) in enumerate(champ_cfgs, start=1):
        sim30, st30 = run_cfg(env, cfg, 0.00125, 0.00175)
        _, st50 = run_cfg(env, cfg, 0.00225, 0.00275)
        for era_lbl, st_dict in [
            ("Guard_16_20", st30["Guard_16_20"]),
            ("IS_21_24", st30["IS_21_24"]),
            ("IS_16_24", st30["IS_16_24"]),
            ("OOS_25_26", st30["OOS_25_26"]),
            ("Full_10Y_30bps", st30["Full_10Y"]),
            ("Full_10Y_50bps", st50["Full_10Y"]),
            ("OOS_25_26_50bps", st50["OOS_25_26"]),
        ]:
            champ_ledger_rows.append({
                "champion_rank": rk, "config_id": cid, "row_type": "ERA", "period_or_signal_date": era_lbl,
                "entry_date": "", "exit_date": "", "ticker": "", "name": "", "hold_days": st_dict.get("avg_hold"),
                "entry_gap_pct": None, "exit_reason": "", "ret_pct": st_dict.get("ret_pct"),
                "csi300_ret_pct": st_dict.get("csi300_pct"), "excess_csi300_pct": st_dict.get("excess_pct"),
                "n_trades": st_dict.get("n_trades"), "win_rate_pct": st_dict.get("wr_pct"),
                "pl_ratio": st_dict.get("pl_ratio"), "mdd_pct": st_dict.get("mdd_pct"),
                "sharpe": st_dict.get("sharpe"), "ex_top2_pct": st_dict.get("ex_top2_pct"),
            })
        for yr in range(2016, 2027):
            ys = str(yr)
            ym = st30["Annual"][ys]
            champ_ledger_rows.append({
                "champion_rank": rk, "config_id": cid, "row_type": "YEARLY", "period_or_signal_date": ys,
                "entry_date": "", "exit_date": "", "ticker": "", "name": "", "hold_days": ym.get("avg_hold"),
                "entry_gap_pct": None, "exit_reason": "", "ret_pct": ym.get("ret_pct"),
                "csi300_ret_pct": ym.get("csi300_pct"), "excess_csi300_pct": ym.get("excess_pct"),
                "n_trades": ym.get("n_trades"), "win_rate_pct": ym.get("wr_pct"),
                "pl_ratio": ym.get("pl_ratio"), "mdd_pct": ym.get("mdd_pct"),
                "sharpe": ym.get("sharpe"), "ex_top2_pct": ym.get("ex_top2_pct"),
            })
        tr_df = sim30["trades"]
        for _, tr_r in tr_df.iterrows():
            rp = round(float(tr_r["ret"]) * 100.0, 2)
            bp = round(float(tr_r["csi300_ret"]) * 100.0, 2)
            champ_ledger_rows.append({
                "champion_rank": rk, "config_id": cid, "row_type": "TRADE", "period_or_signal_date": tr_r["signal_date"],
                "entry_date": tr_r["entry_date"], "exit_date": tr_r["exit_date"],
                "ticker": tr_r["ticker"], "name": tr_r["name"], "hold_days": int(tr_r["hold_days"]),
                "entry_gap_pct": tr_r["entry_gap_pct"], "exit_reason": tr_r["reason"],
                "ret_pct": rp, "csi300_ret_pct": bp, "excess_csi300_pct": round(rp - bp, 2),
                "n_trades": 1, "win_rate_pct": 100.0 if rp > 0 else 0.0,
                "pl_ratio": None, "mdd_pct": None, "sharpe": None, "ex_top2_pct": None,
            })

    pd.DataFrame(champ_ledger_rows).to_csv(OUT_DIR / "w567a_champions_yearly_ledger.csv", index=False, encoding="utf-8-sig")

    # Save Champions JSON metadata for truncation proof & reporting
    with open(OUT_DIR / "w567a_champions_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            [{"rank": rk, "config_id": cid, "exit_family": fam, "cfg": cfg} for rk, (cid, cfg, fam) in enumerate(champ_cfgs, start=1)],
            f, ensure_ascii=False, indent=2,
        )

    print(f"\n[W567A GRID COMPLETE] rows={len(df_final)} | champions={len(champ_cfgs)} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    # Print revealed OOS & full metrics for the Top 5 IS-selected Champions
    for rk, (cid, _, _) in enumerate(champ_cfgs, start=1):
        sub = df_final[(df_final["config_id"] == cid) & (df_final["cost_bps"] == 30)].iloc[0]
        sub50 = df_final[(df_final["config_id"] == f"{cid}__50bps")].iloc[0]
        print(
            f"Champ #{rk} {cid}: 10Y={sub['Full10Y_ret_pct']}% (WR={sub['Full10Y_wr_pct']}%, PL={sub['Full10Y_pl']}, MDD={sub['Full10Y_mdd_pct']}%, Sh={sub['Full10Y_sharpe']}, exTop2={sub['Full10Y_ex_top2_pct']}%) | "
            f"IS16-24={sub['IS1624_ret_pct']}% (WR={sub['IS1624_wr_pct']}%) | OOS25-26={sub['OOS_ret_pct']}% (WR={sub['OOS_wr_pct']}%, exC3={sub['OOS_excess_pct']}%) | "
            f"2024={sub['yr_2024_pct']}% 2025={sub['yr_2025_pct']}% 2026={sub['yr_2026_pct']}% | 50bps_10Y={sub50['Full10Y_ret_pct']}% (OOS={sub50['OOS_ret_pct']}%)"
        )


def _perturb_exit(cfg: dict, mult: float) -> dict:
    c = {**cfg, "exit_params": dict(cfg.get("exit_params", {}))}
    em = c["exit_mode"]
    ep = c["exit_params"]
    if em.startswith("Fixed_"):
        h = int(em.split("_")[1].replace("d", ""))
        new_h = max(2, int(round(h * mult)))
        c["exit_mode"] = f"Fixed_{new_h}d"
    elif "bull_trail" in ep:
        ep["bull_trail"] = round(float(ep["bull_trail"]) * mult, 4)
        if ep.get("bear_mode", "").startswith("Fixed_"):
            bh = int(ep["bear_mode"].split("_")[1].replace("d", ""))
            ep["bear_mode"] = f"Fixed_{max(3, int(round(bh * mult)))}d"
    elif "w_trail" in ep:
        ep["w_trail"] = round(float(ep["w_trail"]) * mult, 4)
    return c


if __name__ == "__main__":
    main()
