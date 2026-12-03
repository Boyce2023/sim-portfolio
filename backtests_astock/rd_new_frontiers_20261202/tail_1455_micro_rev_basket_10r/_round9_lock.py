#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Round 9: Red-Team Stress Test (+-20% Neighborhood, LOO Ablation, Yearly & ex3/ex5, VAL Ckpt 3) & HARD LOCK."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux2 import build_aux_panel
from _hub_loader import WORK_DIR, build_core_panel
from _scorecard_14f import S_MR_14F_SPEC, compute_scorecard_and_regime
from _sim_engine import build_sell_masks, simulate_basket_mtm, summarize_daily_returns

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def run_round9() -> None:
    t0 = time.time()
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=True)
    sm = build_sell_masks(d)
    dates = d["dates"]
    i0 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_is_end = int(np.searchsorted(dates, "2023-12-31", side="right") - 1)
    i_val_end = int(np.searchsorted(dates, "2025-06-30", side="right") - 1)

    sr = compute_scorecard_and_regime(d, a, max_ti=i_val_end, min_amt=5e7)
    score, elig = sr["score"], sr["elig"]
    dip_ab = (sr["mkt_ew3"] < -0.012) | (sr["mkt_ew5"] < -0.020)

    # 1. +-20% Parameter Neighborhood (IS & VAL_EX924)
    nbr_rows = []
    # Base Primary: Buf_K10_R40_m3_M5, Dip: ew3 < -1.2% | ew5 < -2.0%
    nbr_grid = [
        ("BASE_K10_R40_m3_M5_ew3(-1.2)_ew5(-2.0)", -0.012, -0.020, 10, 40, 3, 5),
        ("ew3_-1.0%_ew5_-1.6% (-20% tighter)", -0.010, -0.016, 10, 40, 3, 5),
        ("ew3_-1.44%_ew5_-2.4% (+20% stricter)", -0.0144, -0.024, 10, 40, 3, 5),
        ("K=8 (-20%)", -0.012, -0.020, 8, 40, 3, 5),
        ("K=12 (+20%)", -0.012, -0.020, 12, 40, 3, 5),
        ("R=32 (-20%)", -0.012, -0.020, 10, 32, 3, 5),
        ("R=48 (+20%)", -0.012, -0.020, 10, 48, 3, 5),
        ("Hold_m2_M4 (-1d)", -0.012, -0.020, 10, 40, 2, 4),
        ("Hold_m4_M6 (+1d)", -0.012, -0.020, 10, 40, 4, 6),
    ]
    for lbl, e3t, e5t, kp, bfr, mnh, mxh in nbr_grid:
        ab = (sr["mkt_ew3"] < e3t) | (sr["mkt_ew5"] < e5t)
        rr = simulate_basket_mtm(d, sm, score, elig, i0, i_val_end, k_per_rebal=kp, hold_days=mxh, rt_bps=25.0, allow_buy=ab, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode="buffer", ride_zt=True)
        sv = summarize_daily_returns(rr["dates"], rr["dr"], d["csi300_c"][i0 : i_val_end + 1], ("IS_20_23", "VAL_EX924"), rr["daily_to"])
        nbr_rows.append({
            "param": lbl,
            "is_cagr25": sv["IS_20_23"]["cagr_pct"], "is_sh": sv["IS_20_23"]["sharpe"], "is_mdd": sv["IS_20_23"]["mdd_pct"],
            "val_cagr25": sv["VAL_EX924"]["cagr_pct"], "val_sh": sv["VAL_EX924"]["sharpe"], "val_mdd": sv["VAL_EX924"]["mdd_pct"],
        })
    df_nbr = pd.DataFrame(nbr_rows)
    print("\n=== ROUND 9.1: +-20% PARAMETER NEIGHBORHOOD (IS & VAL_EX924, 25 bps) ===")
    print(df_nbr.to_string(index=False))

    # 2. Leave-One-Out (LOO) Ablation across all 14 factors (on IS)
    loo_rows = []
    base_is = nbr_rows[0]
    for fname, wval, _ in S_MR_14F_SPEC:
        sr_l = compute_scorecard_and_regime(d, a, max_ti=i_is_end, min_amt=5e7, weights_override={fname: 0.0})
        ab_l = (sr_l["mkt_ew3"] < -0.012) | (sr_l["mkt_ew5"] < -0.020)
        rr_l = simulate_basket_mtm(d, sm, sr_l["score"], sr_l["elig"], i0, i_is_end, k_per_rebal=10, hold_days=5, rt_bps=25.0, allow_buy=ab_l, buffer_rank=40, min_hold_buf=3, max_hold_buf=5, mode="buffer", ride_zt=True)
        s_l = summarize_daily_returns(rr_l["dates"], rr_l["dr"], d["csi300_c"][i0 : i_is_end + 1], ("IS_20_23",), rr_l["daily_to"])["IS_20_23"]
        loo_rows.append({
            "dropped_factor": fname, "orig_pts": wval,
            "is_cagr25": s_l["cagr_pct"], "delta_cagr_pp": round(s_l["cagr_pct"] - base_is["is_cagr25"], 2),
            "is_sh": s_l["sharpe"], "delta_sh": round(s_l["sharpe"] - base_is["is_sh"], 3),
        })
    df_loo = pd.DataFrame(loo_rows)
    print("\n=== ROUND 9.2: LEAVE-ONE-OUT ABLATION (14 FACTORS, IS) ===")
    print(df_loo.to_string(index=False))

    # 3. Year-by-year & ex3/ex5 check on IS + VAL (Checkpoint 3) for Primary & Secondary
    yr_wins = ("IS_20_23", "VAL_EX924", "VAL_ALL", "Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_EX924", "Y2024_ALL", "Y2025H1")
    ckpt3 = {}
    for snm, md, hd, kp, bfr, mnh, mxh in [
        ("Primary_Buf_K10_R40_m3_M5", "buffer", 5, 10, 40, 3, 5),
        ("Secondary_Tr_H3_K10", "tranche", 3, 10, 0, 3, 3),
    ]:
        r25 = simulate_basket_mtm(d, sm, score, elig, i0, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=25.0, allow_buy=dip_ab, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True, record_trades=True)
        r50 = simulate_basket_mtm(d, sm, score, elig, i0, i_val_end, k_per_rebal=kp, hold_days=hd, rt_bps=50.0, allow_buy=dip_ab, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True)
        s25 = summarize_daily_returns(r25["dates"], r25["dr"], d["csi300_c"][i0 : i_val_end + 1], yr_wins, r25["daily_to"], r25["trades_df"])
        s50 = summarize_daily_returns(r50["dates"], r50["dr"], d["csi300_c"][i0 : i_val_end + 1], ("IS_20_23", "VAL_EX924"), r50["daily_to"])
        ckpt3[snm] = {"25bps": s25, "50bps_summary": s50}
        print(f"\n=== ROUND 9.3 [{snm}] YEAR-BY-YEAR & EX3 (25 bps) ===")
        rows_y = [{"window": w, **{k: s25[w][k] for k in ("days", "cagr_pct", "ex3_cagr_pct", "mdd_pct", "sharpe", "excess_cagr_pp")}} for w in yr_wins]
        print(pd.DataFrame(rows_y).to_string(index=False))

    locked_spec = {
        "scorecard": "S_MR_14F (0-100, 14 orthogonal factors, max|r|=0.617)",
        "universe": "Non-BJ, has_trade, ~is_st, days_listed>=60, ~is_zt, ~is_dt, amt>=5000w, tox_30d==0, reg_30d==0, pre_bear_30d==0",
        "activation_trigger": "(mkt_ew_ret_3d < -1.2%) OR (mkt_ew_ret_5d < -2.0%)",
        "crisis_guard": "G0_NoGuard (built-in +log_float_mv + 50M floor survived Jan-Feb 2024; pause guards forfeited V-bottom)",
        "primary_spec": {"name": "Primary_Buf_K10_R40_m3_M5", "mode": "buffer", "K": 10, "buffer_rank": 40, "min_hold": 3, "max_hold": 5, "ride_zt": True},
        "secondary_spec": {"name": "Secondary_Tr_H3_K10", "mode": "tranche", "K_per_tranche": 10, "hold_days": 3, "ride_zt": True},
        "frozen_before_vault": True,
    }

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 9]
    ledger["rounds"].append({
        "round": 9,
        "name": "Red-Team Stress Test (+-20% Neighborhood, LOO Ablation, VAL Ckpt 3) & HARD LOCK",
        "neighborhood_20pct": df_nbr.to_dict("records"),
        "loo_ablation_14f": df_loo.to_dict("records"),
        "val_checkpoint3": ckpt3,
        "locked_spec_frozen_before_vault": locked_spec,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R9 LOCKED in {time.time()-t0:.1f}s] Ready for Round 10 One-Shot VAULT Unboxing!")


if __name__ == "__main__":
    run_round9()
