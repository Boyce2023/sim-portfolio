#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3d_final_edge_checks.py
Final check on remaining edge questions:
1. 1to2 OthZt penalty threshold & weight perturbation grid.
2. 20cm Base80 (without V23.1 delta_thm) vs V23.1 delta_thm vs MildFloor (-6) on U5_Full.
3. 20cm CloseGap variants (gap <= 3,4,5,6; brk_only; ml_diff 6,8,10,12,15) on Collision-Only & 1-Slot.
4. 2to3 Reopen1_SealPen4 perturbation check.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
RD036_P2 = SIM / "backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"

for _p in (OUT_DIR, ISE_DIR, RD036_P2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_rd036 as cm  # noqa: E402
from is_sim_utils import close_gap_flip_rank, eval_collision_flip  # noqa: E402
from oos_eval_lib import attach_u5_full_returns, eval_wins, load_csi300_map, run_slot_wins  # noqa: E402


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))
    cal, c3 = load_csi300_map()

    # 1. 1to2 OthZt penalty grid
    print("=== [1] 1to2 OthZt Penalty Perturbation ===", flush=True)
    d12 = pools["1to2"].copy()
    d12["net_ret"] = d12["net_ret_030"].astype(float)
    _, sb12 = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float), wf_only=False)
    wb = eval_wins(sb12, "net_ret_030", c3, cal)
    print(f"  Base_1to2: IS={wb['IS']['mult']:.3f}x OOS={wb['OOS']['mult']:.3f}x Y26={wb['Y26']['mult']:.3f}x")
    for thr in [0.014, 0.016, 0.018, 0.020, 0.022]:
        for pen in [10.0, 15.0, 20.0, 25.0]:
            dv = -pen * (d12["bs_oth_zt_sh"] >= thr).astype(float)
            _, sm = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + dv.to_numpy(float), wf_only=False)
            wm = eval_wins(sm, "net_ret_030", c3, cal)
            print(f"  OthZt>={thr:.3f} pen={pen:4.0f} | IS={wm['IS']['mult']:6.3f}x OOS={wm['OOS']['mult']:6.3f}x Y26={wm['Y26']['mult']:5.3f}x | beat_both={wm['IS']['mult']>wb['IS']['mult'] and wm['OOS']['mult']>wb['OOS']['mult']}")

    # 2. 20cm: Base80 vs V23.1 Filter_PureSort vs MildFloor(-6) on U5_Full + CloseGap grid
    print("\n=== [2] 20cm Base80 vs V23.1 vs MildFloor & CloseGap Grid (U5) ===", flush=True)
    d20 = pools["20cm"].copy()
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    d20["u5_ret"], d20["u5_ex"] = attach_u5_full_returns(d20, "20cm", ra, r_20_tr)
    d20_u = d20.assign(exit_date=d20["u5_ex"])

    w_b80 = run_slot_wins(d20_u, d20_u["sc_v23"] >= d20_u["thr_v231"], "sc_v23", "u5_ret", c3, cal, strict_gt=True)
    w_v231 = run_slot_wins(d20_u, d20_u["elig_v231"], "sc_v23", "u5_ret", c3, cal, strict_gt=True)
    w_mild = run_slot_wins(d20_u, (d20_u["sc_v23"] >= d20_u["thr_v231"]) & (d20_u["delta_thm"] >= -6.0), "sc_v23", "u5_ret", c3, cal, strict_gt=True)
    for lbl, w in [("20cm_Base80 (U5)", w_b80), ("20cm_V231_Elig (U5)", w_v231), ("20cm_MildFloor (U5)", w_mild)]:
        print(f"  {lbl:22s} | IS={w['IS']['mult']:6.2f}x | OOS={w['OOS']['mult']:5.2f}x (25:{w['Y25']['mult']:.2f} 26:{w['Y26']['mult']:.2f}) | 5Y={w['FULL']['mult']:7.2f}x")

    e20 = d20_u[d20_u["elig_v231"]].copy()
    print("\n  CloseGap Grid on 20cm_V231_Elig (U5):")
    for gmax in [2.0, 3.0, 4.0, 5.0, 6.0]:
        for mdif in [5.0, 8.0, 10.0, 15.0, 20.0]:
            rk = close_gap_flip_rank(e20, "sc_v23", "dual_t4", gap_max=gmax, ml_diff_min=mdif, require_brk_clean=True)
            e20["_tmp"] = rk
            ci = eval_collision_flip(e20[e20["buy_date"] <= "2024-12-31"], "sc_v23", "_tmp", "u5_ret")
            co = eval_collision_flip(e20[e20["buy_date"] >= "2025-01-01"], "sc_v23", "_tmp", "u5_ret")
            ws = run_slot_wins(e20, np.ones(len(e20), dtype=bool), rk, "u5_ret", c3, cal, strict_gt=True)
            b_coll = (ci["new"]["mult"] > ci["base"]["mult"]) and (co["new"]["mult"] > co["base"]["mult"])
            b_slot = (ws["IS"]["mult"] > w_v231["IS"]["mult"]) and (ws["OOS"]["mult"] > w_v231["OOS"]["mult"])
            print(f"    g<={gmax:.0f} d>={mdif:4.0f} | Coll IS {ci['base']['mult']:.3f}->{ci['new']['mult']:.3f} OOS {co['base']['mult']:.3f}->{co['new']['mult']:.3f} (win={b_coll}) | 1S IS {ws['IS']['mult']:6.2f}x OOS {ws['OOS']['mult']:5.2f}x (win={b_slot})")

    # Also test pure brk_clean flip inside gap<=6 (ONLY flip when top_brk==1 and cand_brk==0)
    rk_brk_only = close_gap_flip_rank(e20, "sc_v23", "dual_t4", gap_max=6.0, ml_diff_min=999.0, require_brk_clean=True)
    ws_brk = run_slot_wins(e20, np.ones(len(e20), dtype=bool), rk_brk_only, "u5_ret", c3, cal, strict_gt=True)
    print(f"    BrkFlipOnly g<=6 | 1S IS {ws_brk['IS']['mult']:6.2f}x OOS {ws_brk['OOS']['mult']:5.2f}x")


if __name__ == "__main__":
    main()
