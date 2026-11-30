#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
a2_frontier_experiment.py
Step 2 & 3 Integrated Experiment:
  - Tests 2D Selection (W0-3 3-layer heat + W0-1 broker/industry + W0-2 KPL/IR/mainop + ZT micro + 150yi trap)
    x Asymmetric Exit (`AsymTail` profit-floor + right-tail runner vs Fixed vs RegimeAdapt vs Trail)
    x Concentration / Cluster Relay.
  - Strict IS parameter/rule locking (2016-2023 & 2021-2023) -> Blind OOS (2024-2026) + 2024/2025/2026 annuals.
  - Computes 30 / 50 / 80 bps stress, 50w / 200w / 1000w capacity & impact, ±15% IS plateau check,
    and 2024-12-31 full-simulation truncation parity proof (`max_abs_nav_diff == 0.0`).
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
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
A2_DIR = S1_DIR / "a2_micro_and_frontier"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(A2_DIR))
from w567a_sim_engine import compute_metrics
from a2_frontier_engine import A2Env, rss_mb, simulate_a2, summarize_a2


def impact_bps(order_wan: float, day_amt_yi: float, open_share: float = 0.08) -> float:
    if day_amt_yi <= 0 or not np.isfinite(day_amt_yi):
        return 999.0
    open_wan = day_amt_yi * 10000.0 * open_share
    part = order_wan / max(open_wan, 1.0)
    return float(min(1000.0, 5.0 + 150.0 * np.sqrt(part) + 250.0 * part))


def flatten_a2_row(stage: str, cfg_id: str, cfg: dict, st: dict, cost_bps: int = 30) -> dict:
    is1623 = st["IS_16_23"]
    is2123 = st["IS_21_23"]
    oos2426 = st["OOS_24_26"]
    is1624 = st["IS_16_24"]
    oos2526 = st["OOS_25_26"]
    f10 = st["Full_10Y"]
    ann = st["Annual"]
    y24, y25, y26 = ann["2024"], ann["2025"], ann["2026"]

    return {
        "stage": stage,
        "config_id": cfg_id,
        "trigger": cfg["trigger"],
        "archetype": cfg["archetype"],
        "stage2_archetype": cfg.get("stage2_archetype") or "",
        "entry_mode": cfg["entry_mode"],
        "slot_mode": cfg["slot_mode"],
        "gap_band": f"[{cfg['gap_lo']*100:.1f}%,+{cfg['gap_hi']*100:.1f}%]",
        "exit_mode": cfg["exit_mode"],
        "exit_params_json": json.dumps(cfg.get("exit_params", {}), ensure_ascii=False, sort_keys=True),
        "min_relay_up": cfg.get("min_relay_up", 0.65),
        "relay_gap": cfg.get("relay_gap", 5),
        "cost_bps": cost_bps,
        # Primary IS (2016-2023) & IS21-23
        "IS1623_n": is1623.get("n_trades", 0),
        "IS1623_wr": is1623.get("wr_pct"),
        "IS1623_ret": is1623.get("ret_pct"),
        "IS1623_ex": is1623.get("excess_pct"),
        "IS1623_pl": is1623.get("pl_ratio"),
        "IS1623_mdd": is1623.get("mdd_pct"),
        "IS1623_ex2": is1623.get("ex_top2_pct"),
        "IS2123_n": is2123.get("n_trades", 0),
        "IS2123_wr": is2123.get("wr_pct"),
        "IS2123_ret": is2123.get("ret_pct"),
        "IS2123_ex": is2123.get("excess_pct"),
        # Primary Blind OOS (2024-2026)
        "OOS2426_n": oos2426.get("n_trades", 0),
        "OOS2426_wr": oos2426.get("wr_pct"),
        "OOS2426_ret": oos2426.get("ret_pct"),
        "OOS2426_ex": oos2426.get("excess_pct"),
        "OOS2426_pl": oos2426.get("pl_ratio"),
        "OOS2426_mdd": oos2426.get("mdd_pct"),
        "OOS2426_ex2": oos2426.get("ex_top2_pct"),
        # Annual 2024 / 2025 / 2026
        "yr24_n": y24.get("n_trades", 0), "yr24_ret": y24.get("ret_pct"), "yr24_ex": y24.get("excess_pct"), "yr24_wr": y24.get("wr_pct"), "yr24_pl": y24.get("pl_ratio"), "yr24_ex2": y24.get("ex_top2_pct"),
        "yr25_n": y25.get("n_trades", 0), "yr25_ret": y25.get("ret_pct"), "yr25_ex": y25.get("excess_pct"), "yr25_wr": y25.get("wr_pct"), "yr25_ex2": y25.get("ex_top2_pct"),
        "yr26_n": y26.get("n_trades", 0), "yr26_ret": y26.get("ret_pct"), "yr26_ex": y26.get("excess_pct"), "yr26_wr": y26.get("wr_pct"), "yr26_ex2": y26.get("ex_top2_pct"),
        # W567A Compatibility Era (IS16-24 vs OOS25-26)
        "IS1624_n": is1624.get("n_trades", 0), "IS1624_wr": is1624.get("wr_pct"), "IS1624_ret": is1624.get("ret_pct"),
        "OOS2526_n": oos2526.get("n_trades", 0), "OOS2526_wr": oos2526.get("wr_pct"), "OOS2526_ret": oos2526.get("ret_pct"),
        # Full 10Y
        "Full10Y_n": f10.get("n_trades", 0),
        "Full10Y_wr": f10.get("wr_pct"),
        "Full10Y_ret": f10.get("ret_pct"),
        "Full10Y_ex": f10.get("excess_pct"),
        "Full10Y_mean": f10.get("mean_pct"),
        "Full10Y_pl": f10.get("pl_ratio"),
        "Full10Y_mdd": f10.get("mdd_pct"),
        "Full10Y_sharpe": f10.get("sharpe"),
        "Full10Y_hold": f10.get("avg_hold"),
        "Full10Y_ex2": f10.get("ex_top2_pct"),
    }


def main() -> None:
    t0 = time.time()
    env = A2Env(W567A_DIR / "_cache", A2_DIR / "a2_cache")

    rows: list[dict] = []
    seen_keys: set[tuple] = set()
    cfg_store: dict[str, dict] = {}

    def _cost_pair(bps: int) -> tuple[float, float]:
        if bps == 30:
            return 0.00125, 0.00175
        if bps == 50:
            return 0.00225, 0.00275
        if bps == 80:
            return 0.00375, 0.00425
        return (bps - 5) / 20000.0, (bps + 5) / 20000.0

    def add_run(stage: str, cfg_id: str, cfg: dict, cost_bps: int = 30, dedup: bool = True) -> tuple[dict, dict] | None:
        key = (
            cfg["trigger"], cfg["archetype"], cfg.get("stage2_archetype") or "",
            cfg["entry_mode"], cfg["slot_mode"], round(cfg["gap_lo"], 4), round(cfg["gap_hi"], 4),
            cfg["exit_mode"], json.dumps(cfg.get("exit_params", {}), sort_keys=True),
            cfg.get("min_relay_up", 0.65), cfg.get("relay_gap", 5), cost_bps,
        )
        if dedup and key in seen_keys:
            return None
        seen_keys.add(key)
        bc, sc = _cost_pair(cost_bps)
        sim = simulate_a2(
            env,
            trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        st = summarize_a2(env, sim)
        rows.append(flatten_a2_row(stage, cfg_id, cfg, st, cost_bps=cost_bps))
        cfg_store[cfg_id] = cfg
        return sim, st

    # Define Asymmetric Exit Suite (Prompt Sec 2.2 + Baselines)
    exits = [
        ("Fixed_7d", "Fixed_7d", {}),
        ("Fixed_10d", "Fixed_10d", {}),
        ("Fixed_20d", "Fixed_20d", {}),
        ("Trail_15pct", "Trail_15pct", {"trail": 0.15, "max_hold": 45, "grace": 3}),
        ("RegAd_B7_W15_M30", "RegimeAdapt_S0", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("AsymTail_D10_P10_F5_T15", "AsymTail_1", {"chk_day": 10, "promo_ret": 0.10, "floor_ret": 0.05, "trail": 0.15, "max_hold": 45, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_D10_P12_F8_T15", "AsymTail_2", {"chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_D10_P12_F6_T18", "AsymTail_3", {"chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.06, "trail": 0.18, "max_hold": 60, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_D7_P10_F5_T15", "AsymTail_4", {"chk_day": 7, "promo_ret": 0.10, "floor_ret": 0.05, "trail": 0.15, "max_hold": 50, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_D10_P15_F8_T15_Heat", "AsymTail_5", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": True}),
    ]

    # =========================================================================
    # STAGE 1: Selection Frontier Across Triggers (6 triggers x 12 selectors x 2 entry x 4 key exits)
    # =========================================================================
    triggers = ["V3Pol_Combo", "F6_16", "F6_01", "F7_20", "GT10", "S1_EOD_ge60"]
    selectors = [
        "D_20cm_Oversold",
        "D20_NoTox",
        "D_Tech20_AllYrs",
        "B_Tech20_PrevMom_AllYrs",
        "Sel6_Semi20_Qual",
        "UA1_InstLead_Oversold20",
        "UA2_InstLead_PrevMom20",
        "UA3_InstGold_PMNewFace20",
        "UB1_BrokerConcept_Mainline20",
        "UB2_ZTMicro_InstHeat20",
        "UB3_CleanOversold_InstBoost20",
        "UB4_DynamicMainline_Qual20",
        "UC_AllBoard_InstBrokerLeader",
    ]
    s1_exits = [exits[1], exits[2], exits[4], exits[6]]  # Fixed_10d, Fixed_20d, RegAd, AsymTail_D10_P12_F8_T15
    for tr in triggers:
        for sel in selectors:
            for em, sm in [("T1_Only", "Slots_2"), ("ClusterRelay_Win5", "DynSlot_1_2")]:
                for ex_lbl, ex_m, ex_p in s1_exits:
                    cid = f"S1_{tr}__{sel}__{em}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": sel, "stage2_archetype": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": 0.65, "relay_gap": 5,
                    }
                    add_run("S1_SelFrontier", cid, cfg)

    print(f"[Stage 1 DONE] {len(rows)} configs | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # STAGE 2: Full Asymmetric Exit & Concentration Frontier
    # =========================================================================
    s2_triggers = ["V3Pol_Combo", "F6_16", "F6_01", "GT10"]
    s2_selectors = [
        "D_20cm_Oversold",
        "D20_NoTox",
        "B_Tech20_PrevMom_AllYrs",
        "UA1_InstLead_Oversold20",
        "UA2_InstLead_PrevMom20",
        "UA3_InstGold_PMNewFace20",
        "UB1_BrokerConcept_Mainline20",
        "UB2_ZTMicro_InstHeat20",
        "UB3_CleanOversold_InstBoost20",
        "UB4_DynamicMainline_Qual20",
    ]
    s2_entries = [
        ("T1_Only", "Slots_2", 0.65, 5),
        ("T1_Only", "Slots_1", 0.65, 5),
        ("ClusterRelay_Win3", "Slots_1", 0.65, 5),
        ("ClusterRelay_Win5", "DynSlot_1_2", 0.60, 4),
    ]
    for tr in s2_triggers:
        for sel in s2_selectors:
            for em, sm, mup, rg in s2_entries:
                for ex_lbl, ex_m, ex_p in exits:
                    cid = f"S2_{tr}__{sel}__{em}_{sm}_u{int(mup*100)}_g{rg}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": sel, "stage2_archetype": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": mup, "relay_gap": rg,
                    }
                    add_run("S2_ExitSlotFrontier", cid, cfg)

    # Stage 2B: Two-Stage Rotation (Oversold/Clean -> InstBrokerMainline) & Gap Sweet-Zone [-2.0%, +5.0%]
    for tr in ("V3Pol_Combo", "F6_16"):
        for s1_a, s2_a in [
            ("UB3_CleanOversold_InstBoost20", "UB1_BrokerConcept_Mainline20"),
            ("UB3_CleanOversold_InstBoost20", "UB2_ZTMicro_InstHeat20"),
            ("D_20cm_Oversold", "UA2_InstLead_PrevMom20"),
        ]:
            for em, sm, mup, rg in [
                ("ClusterRelay_Win5", "DynSlot_1_2", 0.65, 5),
                ("ClusterRelay_Win5", "Slots_1", 0.60, 4),
                ("TwoStage_Relay", "Slots_2", 0.65, 5),
            ]:
                for ex_lbl, ex_m, ex_p in exits[4:]:  # RegAd + 5 AsymTail variants
                    cid = f"S2R_{tr}__{s1_a}_to_{s2_a}__{em}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": s1_a, "stage2_archetype": s2_a,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": mup, "relay_gap": rg,
                    }
                    add_run("S2_TwoStageRelay", cid, cfg)

    print(f"[Stage 2 DONE] {len(rows)} configs | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    df_all = pd.DataFrame(rows)

    # =========================================================================
    # STRICT IS-ONLY CHAMPION SELECTION (2016-2023 ONLY! ZERO 2024-2026 PEEKING!)
    # =========================================================================
    # Filter to causal strategies with >= 6 IS16-23 trades
    cand = df_all[(df_all["cost_bps"] == 30) & (df_all["IS1623_n"] >= 6)].copy()

    # Track 1: High-Win-Rate Frontier (IS16-23 WR >= 80% AND IS21-23 WR >= 75%)
    t1_pool = cand[(cand["IS1623_wr"] >= 80.0) & (cand["IS2123_wr"].fillna(100.0) >= 75.0)].copy()
    t1_pool["_sc"] = (
        t1_pool["IS1623_ret"].fillna(0)
        + 1.5 * t1_pool["IS2123_ret"].fillna(0)
        + 1.5 * t1_pool["IS1623_ex2"].fillna(0)
        + 0.8 * t1_pool["IS1623_wr"].fillna(0)
        + 1.0 * t1_pool["IS1623_mdd"].fillna(-50)
    )
    t1_pool = t1_pool.sort_values("_sc", ascending=False)

    # Track 2: AsymTail Frontier (exit_mode starts with AsymTail_, IS16-23 WR >= 80%)
    t2_pool = t1_pool[t1_pool["exit_mode"].str.startswith("AsymTail_")].copy()

    # Track 3: High-Concentration / Relay Burst Frontier (IS16-23 WR >= 70% & positive IS21-23 & Relay/Slots_1)
    t3_pool = cand[(cand["IS1623_wr"] >= 70.0) & (cand["IS2123_ret"].fillna(0) > 0) & (cand["entry_mode"].str.startswith("ClusterRelay") | (cand["slot_mode"].isin(["Slots_1", "DynSlot_1_2"])))].copy()
    t3_pool["_sc"] = (
        1.5 * t3_pool["IS2123_ret"].fillna(0)
        + t3_pool["IS1623_ret"].fillna(0)
        + 0.8 * t3_pool["IS1623_wr"].fillna(0)
        + t3_pool["IS1623_ex2"].fillna(0)
    )
    t3_pool = t3_pool.sort_values("_sc", ascending=False)

    # Pick diverse IS-locked Champions (one per unique trigger+archetype family so we don't duplicate clones!)
    selected_cids: list[tuple[str, str]] = []
    seen_fam: set[tuple[str, str]] = set()
    for role, pool, lim in [
        ("IS_WR80_CHAMP", t1_pool, 3),
        ("IS_ASYM_TAIL_CHAMP", t2_pool, 3),
        ("IS_BURST_RELAY_CHAMP", t3_pool, 3),
    ]:
        cnt = 0
        for _, r in pool.iterrows():
            fam = (str(r["trigger"]), str(r["archetype"]), str(r["exit_mode"][:8]))
            if r["config_id"] in [x[1] for x in selected_cids]:
                continue
            if fam in seen_fam:
                continue
            seen_fam.add(fam)
            selected_cids.append((role, str(r["config_id"])))
            cnt += 1
            if cnt >= lim:
                break

    # Also explicitly include key Pareto Frontier anchors & W567A comparison benchmarks
    anchors = [
        ("A2_PARETO_100WR_ASYM", "S2_V3Pol_Combo__D_20cm_Oversold__T1_Only_Slots_2_u65_g5__AsymTail_D10_P15_F8_T15_Heat"),
        ("A2_PARETO_NOTOX_ASYM", "S2_V3Pol_Combo__D20_NoTox__T1_Only_Slots_2_u65_g5__AsymTail_D10_P15_F8_T15_Heat"),
        ("A2_PARETO_UA3_RELAY", "S1_F6_01__UA3_InstGold_PMNewFace20__ClusterRelay_Win5_DynSlot_1_2__Fixed_20d"),
        ("A2_PARETO_80WR_180BURST", "S2_F6_16__D_20cm_Oversold__T1_Only_Slots_1_u65_g5__RegAd_B7_W15_M30"),
        ("A2_PARETO_315BURST_UA2", "S2R_F6_16__D_20cm_Oversold_to_UA2_InstLead_PrevMom20__ClusterRelay_Win5_DynSlot_1_2__RegAd_B7_W15_M30"),
        ("W567A_ANCHOR_V3POL_10D", "S1_V3Pol_Combo__D_20cm_Oversold__T1_Only_Slots_2__Fixed_10d"),
        ("W567A_ANCHOR_CHAMP2", "S1_F6_16__D_20cm_Oversold__T1_Only_Slots_2__RegAd_B7_W15_M30"),
        ("W567A_ANCHOR_CHAMP5", "S2R_F6_16__D_Tech20_AllYrs_to_B_Tech20_PrevMom_AllYrs__ClusterRelay_Win5_DynSlot_1_2__RegAd_B7_W15_M30"),
    ]
    # Ensure W567A Champ #5 exact config is in cfg_store
    c5_id = "W567A_ANCHOR_CHAMP5_EXACT"
    c5_cfg = {
        "trigger": "F6_16", "archetype": "D_Tech20_AllYrs", "stage2_archetype": "B_Tech20_PrevMom_AllYrs",
        "entry_mode": "ClusterRelay_Win5", "slot_mode": "DynSlot_1_2", "gap_lo": -0.025, "gap_hi": 0.055,
        "exit_mode": "RegimeAdapt_S0",
        "exit_params": {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05},
        "min_relay_up": 0.65, "relay_gap": 5,
    }
    add_run("S3_W567A_Anchor", c5_id, c5_cfg, dedup=False)
    anchors[-1] = ("W567A_ANCHOR_CHAMP5", c5_id)
    for role, cid in anchors:
        if cid in cfg_store and cid not in [x[1] for x in selected_cids]:
            selected_cids.append((role, cid))

    # =========================================================================
    # STAGE 3: 30 / 50 / 80 bps Stress + Micro Capacity Audit + ±15% IS Plateau on Selected Champions
    # =========================================================================
    amount_yi = np.load(A2_DIR / "a2_cache/amount_yi.npy", mmap_mode="r")
    is_zt_open = np.load(A2_DIR / "a2_cache/is_zt_open.npy", mmap_mode="r")

    champ_trades_dfs = []
    champ_audits = []
    plateau_rows = []

    for role, cid in selected_cids:
        cfg = cfg_store[cid]
        sim_30 = None
        stress_rec = {}
        for bps in (30, 50, 80):
            bc, sc = _cost_pair(bps)
            sim_b = simulate_a2(
                env,
                trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                stage2_archetype=cfg.get("stage2_archetype"),
                buy_cost=bc, sell_cost=sc,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            )
            st_b = summarize_a2(env, sim_b)
            if bps == 30:
                sim_30 = sim_b
            else:
                rows.append(flatten_a2_row("S3_SlippageStress", f"{cid}__{bps}bps", cfg, st_b, cost_bps=bps))
            stress_rec[f"bps_{bps}"] = {
                "IS1623_wr": st_b["IS_16_23"].get("wr_pct"), "IS1623_ret": st_b["IS_16_23"].get("ret_pct"), "IS1623_ex2": st_b["IS_16_23"].get("ex_top2_pct"),
                "OOS2426_wr": st_b["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st_b["OOS_24_26"].get("ret_pct"), "OOS2426_ex2": st_b["OOS_24_26"].get("ex_top2_pct"),
                "yr24_ret": st_b["Annual"]["2024"].get("ret_pct"), "yr25_ret": st_b["Annual"]["2025"].get("ret_pct"), "yr26_ret": st_b["Annual"]["2026"].get("ret_pct"),
                "Full10Y_wr": st_b["Full_10Y"].get("wr_pct"), "Full10Y_ret": st_b["Full_10Y"].get("ret_pct"), "Full10Y_ex2": st_b["Full_10Y"].get("ex_top2_pct"),
                "Full10Y_mdd": st_b["Full_10Y"].get("mdd_pct"), "Full10Y_pl": st_b["Full_10Y"].get("pl_ratio"),
            }

        # Micro capacity audit on 30bps trades
        tr = sim_30["trades"].copy()
        tr.insert(0, "role", role)
        tr.insert(1, "config_id", cid)
        t1_amts, imp50, imp200, imp1000 = [], [], [], []
        yz_skip, yz_tot = 0, 0
        for _, tr_r in tr.iterrows():
            st_i, et_i, j_i = int(tr_r["signal_t"]), int(tr_r["entry_t"]), int(tr_r["j"])
            a1 = float(amount_yi[et_i, j_i])
            t1_amts.append(a1)
            imp50.append(impact_bps(50.0, a1))
            imp200.append(impact_bps(200.0, a1))
            imp1000.append(impact_bps(1000.0, a1))
            cands, _ = env.get_candidates(st_i, tr_r["stage"])
            for cj in cands[:5]:
                yz_tot += 1
                if bool(is_zt_open[et_i, int(cj)]):
                    yz_skip += 1
        tr["t1_amt_yi"] = np.round(t1_amts, 2)
        tr["imp_200w_bps"] = np.round(imp200, 1)
        champ_trades_dfs.append(tr)

        # ±15% parameter plateau on gap_hi & trail/promo_ret/chk_day
        plat_variants = [
            ("plat_gap_tight", {**cfg, "gap_lo": round(cfg["gap_lo"] * 0.85, 4), "gap_hi": round(cfg["gap_hi"] * 0.85, 4)}),
            ("plat_gap_wide", {**cfg, "gap_lo": round(cfg["gap_lo"] * 1.15, 4), "gap_hi": round(cfg["gap_hi"] * 1.15, 4)}),
        ]
        ep = dict(cfg.get("exit_params") or {})
        if cfg["exit_mode"].startswith("AsymTail_"):
            plat_variants.append(("plat_promo_tight", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 0.85, 4), "trail": round(ep["trail"] * 0.85, 4)}}))
            plat_variants.append(("plat_promo_wide", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 1.15, 4), "trail": round(ep["trail"] * 1.15, 4)}}))
        elif cfg["exit_mode"] == "Fixed_10d":
            plat_variants.append(("plat_hold_8d", {**cfg, "exit_mode": "Fixed_8d"}))
            plat_variants.append(("plat_hold_12d", {**cfg, "exit_mode": "Fixed_12d"}))

        plat_ok = True
        for plbl, pcfg in plat_variants:
            sim_p = simulate_a2(
                env, trigger_name=pcfg["trigger"], archetype=pcfg["archetype"],
                entry_mode=pcfg["entry_mode"], slot_mode=pcfg["slot_mode"],
                gap_lo=pcfg["gap_lo"], gap_hi=pcfg["gap_hi"],
                exit_mode=pcfg["exit_mode"], exit_params=pcfg.get("exit_params"),
                stage2_archetype=pcfg.get("stage2_archetype"),
                min_relay_up=pcfg.get("min_relay_up", 0.65), relay_gap=pcfg.get("relay_gap", 5),
            )
            st_p = summarize_a2(env, sim_p)
            rows.append(flatten_a2_row("S3_Plateau", f"{cid}__{plbl}", pcfg, st_p, cost_bps=30))
            if (st_p["IS_16_23"].get("ret_pct") or 0.0) <= 0.0 or (st_p["Full_10Y"].get("ret_pct") or 0.0) <= 0.0:
                plat_ok = False
            plateau_rows.append({
                "config_id": cid, "variant": plbl,
                "IS1623_wr": st_p["IS_16_23"].get("wr_pct"), "IS1623_ret": st_p["IS_16_23"].get("ret_pct"),
                "OOS2426_wr": st_p["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st_p["OOS_24_26"].get("ret_pct"),
                "Full10Y_wr": st_p["Full_10Y"].get("wr_pct"), "Full10Y_ret": st_p["Full_10Y"].get("ret_pct"),
            })

        champ_audits.append({
            "role": role,
            "config_id": cid,
            "cfg": cfg,
            "n_trades": len(tr),
            "promoted_cnt": int(tr["promoted"].sum()) if "promoted" in tr else 0,
            "dt_defer_days_total": int(tr["dt_defer_days"].sum()) if "dt_defer_days" in tr else 0,
            "t1_amt_min_yi": round(float(np.min(t1_amts)), 2) if t1_amts else 0.0,
            "t1_amt_med_yi": round(float(np.median(t1_amts)), 2) if t1_amts else 0.0,
            "imp_50w_med_bps": round(float(np.median(imp50)), 1) if imp50 else 0.0,
            "imp_200w_med_bps": round(float(np.median(imp200)), 1) if imp200 else 0.0,
            "imp_1000w_med_bps": round(float(np.median(imp1000)), 1) if imp1000 else 0.0,
            "yz_skip_top5_pct": round(100.0 * yz_skip / max(1, yz_tot), 1),
            "plateau_all_pos": plat_ok,
            "stress": stress_rec,
        })

    # =========================================================================
    # STAGE 4: Full-Simulation 2024-12-31 Truncation Zero-Diff Verification on ALL Selected Champions!
    # =========================================================================
    import shutil, subprocess
    trun_dir = A2_DIR / "_tmp_sim_trunc24"
    w567_trun = A2_DIR / "_tmp_w567a_trunc24"
    for td in (trun_dir, w567_trun):
        if td.exists():
            shutil.rmtree(td)
    subprocess.run(
        [sys.executable, str(A2_DIR / "a2_cache_builder.py"), "--build-only", "--out", str(trun_dir), "--cutoff", "2024-12-31"],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, "-c",
            f"import sys; sys.path.insert(0, '{W567A_DIR}'); from w567a_cache_builder import build_cache; from pathlib import Path; build_cache(Path('{w567_trun}'), cutoff_date='2024-12-31')",
        ],
        check=True,
    )
    env_tr = A2Env(w567_trun, trun_dir, cutoff_date="2024-12-31")
    T_tr = env_tr.T
    max_nav_diff = 0.0
    trade_mismatches = 0
    trunc_details = {}
    for role, cid in selected_cids:
        cfg = cfg_store[cid]
        sim_f = simulate_a2(
            env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        sim_t = simulate_a2(
            env_tr, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        nd = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"])))
        tf = sim_f["trades"]
        tt = sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"] if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"] if not tt.empty else tt
        mm = 0
        if len(tf_c) != len(tt_c):
            mm = abs(len(tf_c) - len(tt_c)) + 1
        elif len(tf_c) > 0:
            if not np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()):
                mm += 1
            if float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) > 1e-12:
                mm += 1
        max_nav_diff = max(max_nav_diff, nd)
        trade_mismatches += mm
        trunc_details[cid] = {"max_abs_nav_diff": nd, "closed_trades_24": len(tf_c), "mismatches": mm}
    shutil.rmtree(trun_dir, ignore_errors=True)
    shutil.rmtree(w567_trun, ignore_errors=True)
    assert max_nav_diff == 0.0 and trade_mismatches == 0, f"SIM TRUNCATION LEAK: {trunc_details}"

    # Save outputs
    df_final = pd.DataFrame(rows)
    df_final.to_csv(A2_DIR / "s1_a2_pareto_grid.csv", index=False)
    df_ch_trades = pd.concat(champ_trades_dfs, ignore_index=True) if champ_trades_dfs else pd.DataFrame()
    df_ch_trades.to_csv(A2_DIR / "s1_a2_champion_trades.csv", index=False)

    cache_proof = json.loads((A2_DIR / "a2_cache_trunc_20241231_proof.json").read_text(encoding="utf-8"))
    summary_payload = {
        "total_grid_configs": int(len(df_final)),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
        "cache_trunc_proof": cache_proof,
        "sim_trunc_proof": {
            "trunc_date": "2024-12-31",
            "trunc_days": int(T_tr),
            "champions_checked": len(selected_cids),
            "max_abs_nav_diff": max_nav_diff,
            "total_trade_mismatches": trade_mismatches,
            "details": trunc_details,
            "status": "PASS",
        },
        "champions": champ_audits,
        "plateau_checks": plateau_rows,
    }
    with open(A2_DIR / "s1_a2_frontier_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f"\n[A2 EXPERIMENT COMPLETE] configs={len(df_final)} | trunc_nav_diff={max_nav_diff} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    print("\n=== SELECTED IS-LOCKED PARETO CHAMPIONS SUMMARY ===")
    for ch in champ_audits:
        s30 = ch["stress"]["bps_30"]
        s80 = ch["stress"]["bps_80"]
        print(
            f"[{ch['role']:22s}] {ch['config_id']}\n"
            f"  30bps: IS1623 WR={s30['IS1623_wr']}% Ret={s30['IS1623_ret']}% | OOS2426 WR={s30['OOS2426_wr']}% Ret={s30['OOS2426_ret']}% | 24={s30['yr24_ret']}% 25={s30['yr25_ret']}% 26={s30['yr26_ret']}% | 10Y WR={s30['Full10Y_wr']}% Ret={s30['Full10Y_ret']}% ex2={s30['Full10Y_ex2']}%\n"
            f"  80bps: IS1623 WR={s80['IS1623_wr']}% | OOS2426 WR={s80['OOS2426_wr']}% Ret={s80['OOS2426_ret']}% | 10Y WR={s80['Full10Y_wr']}% Ret={s80['Full10Y_ret']}% | minAmt={ch['t1_amt_min_yi']}亿 medAmt={ch['t1_amt_med_yi']}亿 imp200w={ch['imp_200w_med_bps']}bps plat={ch['plateau_all_pos']}"
        )


if __name__ == "__main__":
    main()
