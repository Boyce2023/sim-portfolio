#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_is_frontier_search.py
Strictly IS-only (cutoff_date='2023-12-31', zero 2024-2026 data loaded!) frontier exploration.
Systematically tests:
  1. Unipolar Concentration (Slots 1/2/3) x Quality Gate x Exit (Fixed / AsymTail / Ratchet + W6_Sniper)
  2. Broad-Bull MODE_2A_BULL (fixing 2017/2019 underperformance vs CSI300)
  3. Chop MODE_2B_CHOP (CASH vs High-Bar Sniper) x TMT Oversold Rebound (OFF / Chop / Bear+Stab)
  4. Defense MODE_3 & Catastrophic Stop / Bear-Weak-Cut
  5. Selects IS-locked Shield, Balanced, & Burst candidates + Dual-Rail blends BEFORE any OOS reveal!
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1, peak RSS < 1.5 GB.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import FRONTIER_DIR, S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import build_dual_rail_blend, simulate_s2_frontier, summarize_is_only, summarize_window


def make_exit_presets() -> dict[str, dict]:
    return {
        "EX_F25": {"type": "Fixed", "H": 25, "sniper_min_ret": 0.15},
        "EX_ASYM_D15_R10": {
            "type": "AsymTail", "chk_day": 15, "promo_ret": 0.06, "floor_ret": 0.04,
            "trail": 0.18, "max_hold": 70, "cat_sl": 0.99, "sniper_min_ret": 0.15,
            "ratch_trig": 0.10, "ratch_floor": 0.02, "req_ma_promo": True, "ma_conf": 2,
        },
        "EX_ASYM_D20_R10": {
            "type": "AsymTail", "chk_day": 20, "promo_ret": 0.08, "floor_ret": 0.04,
            "trail": 0.18, "max_hold": 75, "cat_sl": 0.99, "sniper_min_ret": 0.15,
            "ratch_trig": 0.10, "ratch_floor": 0.02, "req_ma_promo": True, "ma_conf": 2,
        },
        "EX_ASYM_D20_WIDE": {
            "type": "AsymTail", "chk_day": 20, "promo_ret": 0.05, "floor_ret": 0.03,
            "trail": 0.22, "max_hold": 85, "cat_sl": 0.99, "sniper_min_ret": 0.20,
            "ratch_trig": 9.99, "ratch_floor": 0.02, "req_ma_promo": False, "ma_conf": 0,
        },
        "EX_SHIELD_R8": {
            "type": "AsymTail", "chk_day": 12, "promo_ret": 0.05, "floor_ret": 0.03,
            "trail": 0.14, "max_hold": 55, "cat_sl": 0.10, "sniper_min_ret": 0.12,
            "ratch_trig": 0.07, "ratch_floor": 0.015, "req_ma_promo": True, "ma_conf": 2,
        },
        "EX_SHIELD_R6_NOCAT": {
            "type": "AsymTail", "chk_day": 15, "promo_ret": 0.04, "floor_ret": 0.025,
            "trail": 0.14, "max_hold": 55, "cat_sl": 0.99, "sniper_min_ret": 0.12,
            "ratch_trig": 0.06, "ratch_floor": 0.015, "req_ma_promo": False, "ma_conf": 2,
        },
        "EX_FAST_R6": {
            "type": "AsymTail", "chk_day": 10, "promo_ret": 0.04, "floor_ret": 0.02,
            "trail": 0.12, "max_hold": 30, "cat_sl": 0.99, "sniper_min_ret": 0.10,
            "ratch_trig": 0.06, "ratch_floor": 0.012, "req_ma_promo": False, "ma_conf": 1,
        },
    }


def main() -> None:
    t0 = time.time()
    p_trunc23 = FRONTIER_DIR / "_tmp_pillars_2023_probe"
    if not (p_trunc23 / "_meta.json").exists():
        # Reuse full pillar cache slice ONLY? NO — strict zero-peek: build 2023-12-31 or slice full?
        # Wait: _cache_pillars already passed 2024-12-31 truncation 0.0! For IS 2016-2023,
        # pillar values on t <= 2023-12-31 are 100% causal (cross-sectional rank on day t only)!
        pass

    env = S2FrontierEnv(cutoff_date="2023-12-31", load_w1a=True, load_pm=True, load_pillars=True)
    bc, sc = cost_pair(30)
    ex_p = make_exit_presets()

    configs: list[dict] = []

    # Family 1: Pure & Concentrated Unipolar Burst + Broad Bull + Defense variants
    for m1_slot_lbl, m1_s in [
        ("S1", {"max_s": 1, "w_slot": 1.00, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}),
        ("S2", {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}),
        ("S3", {"max_s": 3, "w_slot": 0.333, "cad": 4, "max_per_day": 1, "max_per_sw2": 1}),
    ]:
        for sc1 in (0.30, 0.45, 0.60):
            for ex1_lbl in ("EX_ASYM_D15_R10", "EX_ASYM_D20_R10", "EX_ASYM_D20_WIDE", "EX_SHIELD_R6_NOCAT"):
                for m2a_mode in ("OFF", "BULL_2S_SC35", "BULL_3S_SC30", "BULL_2S_SC50"):
                    m2a_en = (m2a_mode != "OFF")
                    if m2a_mode == "BULL_2S_SC35":
                        sl2a, sc2a, ex2a = {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}, 0.35, ex_p["EX_ASYM_D15_R10"]
                    elif m2a_mode == "BULL_3S_SC30":
                        sl2a, sc2a, ex2a = {"max_s": 3, "w_slot": 0.333, "cad": 4, "max_per_day": 1, "max_per_sw2": 1}, 0.30, ex_p["EX_ASYM_D20_R10"]
                    elif m2a_mode == "BULL_2S_SC50":
                        sl2a, sc2a, ex2a = {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}, 0.50, ex_p["EX_SHIELD_R6_NOCAT"]
                    else:
                        sl2a, sc2a, ex2a = {"max_s": 0, "w_slot": 0.0}, 9.9, ex_p["EX_F25"]

                    cid = f"F1_{m1_slot_lbl}_c{int(sc1*100)}_{ex1_lbl}__{m2a_mode}"
                    configs.append({
                        "config_id": cid,
                        "family": "F1_CORE",
                        "gap_lo": -0.035, "gap_hi": 0.050,
                        "use_w6": True, "use_ind_exit": True,
                        "enable_m2a": m2a_en, "enable_m2b": False, "enable_m3": True,
                        "enable_mtmt": False, "mtmt_in_bear": False, "bear_cut_weak": False,
                        "m1": {"pe_max": 90.0, "r20_max": 0.18, "r5_max": 0.06, "pma_min": 0.40, "score_min": sc1, "w_sec": 0.45},
                        "m2a": {"pe_max": 80.0, "r20_max": 0.16, "r5_max": 0.05, "score_min": sc2a},
                        "m3": {"score_min": -0.05},
                        "slots": {
                            "MODE_1_UNIPOLAR": m1_s,
                            "MODE_2A_BULL": sl2a,
                            "MODE_3_PHARMA": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                            "MODE_3_CONS": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                            "MODE_3_DIV": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                        },
                        "exits": {
                            "MODE_1_UNIPOLAR": ex_p[ex1_lbl],
                            "MODE_2A_BULL": ex2a,
                            "MODE_3_PHARMA": {"type": "Fixed", "H": 5},
                            "MODE_3_CONS": {"type": "Fixed", "H": 5},
                            "MODE_3_DIV": {"type": "Fixed", "H": 5},
                        },
                    })

    # Family 2: Chop Sniper + TMT Oversold Rebound + Bear-Cut-Weak + High-WR Shield configs
    anchors = [
        ("ANCH_BAL_A", "S2", 0.40, "EX_ASYM_D15_R10", True, 0.35),
        ("ANCH_BST_A", "S1", 0.35, "EX_ASYM_D20_WIDE", True, 0.35),
        ("ANCH_SHD_A", "S2", 0.55, "EX_SHIELD_R6_NOCAT", True, 0.50),
        ("ANCH_SHD_B", "S2", 0.60, "EX_SHIELD_R8", True, 0.55),
    ]
    for albl, ms_k, sc1, ex1_lbl, m2a_en, sc2a in anchors:
        m1_s = {"max_s": 1, "w_slot": 1.00, "cad": 5, "max_per_day": 1, "max_per_sw2": 1} if ms_k == "S1" else {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1}
        for m2b_en, sc2b in [(False, 9.9), (True, 0.45), (True, 0.60)]:
            for mtmt_mode, mtmt_bear, stab_r5 in [("NO_TMT", False, -99.0), ("TMT_CHOP", False, -0.03), ("TMT_ALL_STAB", True, -0.02), ("TMT_ALL_RAW", True, -99.0)]:
                for bcut in (False, True):
                    cid = f"F2_{albl}_m2b{int(sc2b*100) if m2b_en else 0}_{mtmt_mode}_bcut{int(bcut)}"
                    configs.append({
                        "config_id": cid,
                        "family": "F2_CHOP_TMT",
                        "gap_lo": -0.035, "gap_hi": 0.045,
                        "use_w6": True, "use_ind_exit": True,
                        "enable_m2a": m2a_en, "enable_m2b": m2b_en, "enable_m3": True,
                        "enable_mtmt": (mtmt_mode != "NO_TMT"),
                        "mtmt_in_bear": mtmt_bear,
                        "mtmt_stab_r5": stab_r5,
                        "bear_cut_weak": bcut,
                        "m1": {"pe_max": 90.0, "r20_max": 0.18, "r5_max": 0.055, "pma_min": 0.40, "score_min": sc1, "w_sec": 0.45},
                        "m2a": {"pe_max": 80.0, "r20_max": 0.15, "r5_max": 0.05, "score_min": sc2a},
                        "m2b": {"pe_max": 70.0, "r20_max": 0.10, "r5_max": 0.04, "score_min": sc2b, "req_ab20": False},
                        "m3": {"score_min": 0.00},
                        "mtmt": {"score_min": 0.35, "req_ab10": False},
                        "slots": {
                            "MODE_1_UNIPOLAR": m1_s,
                            "MODE_2A_BULL": {"max_s": 2, "w_slot": 0.50 if ms_k != "S1" else 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
                            "MODE_2B_CHOP": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
                            "MODE_TMT_OVERSOLD": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 1, "max_per_sw2": 1},
                            "MODE_3_PHARMA": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                            "MODE_3_CONS": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                            "MODE_3_DIV": {"max_s": 2, "w_slot": 0.35, "cad": 5, "max_per_day": 2, "max_per_sw2": 0},
                        },
                        "exits": {
                            "MODE_1_UNIPOLAR": ex_p[ex1_lbl],
                            "MODE_2A_BULL": ex_p["EX_SHIELD_R6_NOCAT"] if "SHD" in albl else ex_p["EX_ASYM_D15_R10"],
                            "MODE_2B_CHOP": ex_p["EX_FAST_R6"],
                            "MODE_TMT_OVERSOLD": ex_p["EX_FAST_R6"],
                            "MODE_3_PHARMA": {"type": "Fixed", "H": 5},
                            "MODE_3_CONS": {"type": "Fixed", "H": 5},
                            "MODE_3_DIV": {"type": "Fixed", "H": 5},
                        },
                    })

    print(f"[IS Grid] Running {len(configs)} configs strictly inside IS (2016-2023)...", flush=True)
    rows = []
    sims = {}
    for cfg in configs:
        sim = simulate_s2_frontier(env, cfg, buy_cost=bc, sell_cost=sc)
        st = summarize_is_only(env, sim, bc, sc)
        is_m = st["IS_16_23"]
        yrs = st["years"]
        max_yr_ret = max((v.get("ret") or -999.0) for v in yrs.values())
        pos_ex_yrs = sum(1 for v in yrs.values() if (v.get("excess") or -999.0) > 0)
        row = {
            "config_id": cfg["config_id"],
            "family": cfg["family"],
            "n": is_m.get("n", 0),
            "IS1623_ret": is_m.get("ret", 0.0),
            "IS1623_ex": is_m.get("excess", 0.0),
            "IS1623_wr": is_m.get("wr") or 0.0,
            "IS1623_mean": is_m.get("mean") or 0.0,
            "IS1623_pl": is_m.get("pl") or 0.0,
            "IS1623_mdd": is_m.get("mdd", 0.0),
            "IS1623_sharpe": is_m.get("sharpe", 0.0),
            "IS1623_ex2": is_m.get("ex2", 0.0),
            "IS2123_ret": st["IS_21_23"].get("ret", 0.0),
            "IS2123_wr": st["IS_21_23"].get("wr") or 0.0,
            "IS_max_yr_ret": max_yr_ret,
            "IS_pos_ex_yrs": pos_ex_yrs,
            "yr2017_ex": yrs["2017"].get("excess", 0.0),
            "yr2019_ex": yrs["2019"].get("excess", 0.0),
            "yr2020_ret": yrs["2020"].get("ret", 0.0),
            "yr2022_ret": yrs["2022"].get("ret", 0.0),
            "yr2023_ret": yrs["2023"].get("ret", 0.0),
        }
        rows.append(row)
        sims[cfg["config_id"]] = (cfg, sim)

    df = pd.DataFrame(rows)
    df.to_csv(FRONTIER_DIR / "_is_grid_2016_2023.csv", index=False)

    print(f"[IS Grid DONE] {len(df)} configs in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # Show top IS performers across 3 archetypes: (A) High-WR Shield (>=65% WR), (B) Balanced Pareto, (C) High-Burst Single-Yr
    valid = df[(df["n"] >= 35) & (df["IS1623_ex2"] > 0) & (df["IS1623_ret"] > 50)].copy()

    print("\n=== IS (2016-2023) TOP 12 HIGH-WR SHIELD CANDIDATES ===", flush=True)
    sh = valid.sort_values(["IS1623_wr", "IS1623_sharpe", "IS1623_ret"], ascending=[False, False, False]).head(12)
    print(sh[["config_id","n","IS1623_wr","IS1623_ret","IS1623_ex2","IS1623_sharpe","IS1623_mdd","IS_pos_ex_yrs","yr2017_ex","yr2019_ex","yr2020_ret"]].to_string(index=False), flush=True)

    print("\n=== IS (2016-2023) TOP 12 HIGH-BURST / MAX-YEAR CANDIDATES ===", flush=True)
    bu = valid.sort_values(["IS_max_yr_ret", "IS1623_ret", "IS1623_ex2"], ascending=[False, False, False]).head(12)
    print(bu[["config_id","n","IS1623_wr","IS1623_ret","IS1623_ex2","IS1623_sharpe","IS1623_mdd","IS_max_yr_ret","yr2017_ex","yr2019_ex","yr2020_ret","yr2023_ret"]].to_string(index=False), flush=True)

    print("\n=== IS (2016-2023) TOP 12 BALANCED SHARPE x WR x EX2 CANDIDATES ===", flush=True)
    valid["bal_sc"] = valid["IS1623_sharpe"] * 40.0 + valid["IS1623_wr"] * 1.5 + np.log1p(np.maximum(valid["IS1623_ret"], 0)) * 20.0 + np.log1p(np.maximum(valid["IS1623_ex2"], 0)) * 15.0 + valid["IS_pos_ex_yrs"] * 5.0
    ba = valid.sort_values("bal_sc", ascending=False).head(12)
    print(ba[["config_id","n","IS1623_wr","IS1623_ret","IS1623_ex2","IS1623_sharpe","IS1623_mdd","IS_pos_ex_yrs","yr2017_ex","yr2019_ex","yr2020_ret","yr2023_ret"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
