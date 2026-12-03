#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round9_redteam_lock.py — Round 9: Full Red-Team Stress Suite (+-20% Neighborhoods,
Leave-One-Out 14-Factor Ablation, Exit & Liquidity Perturbations, ex3/ex5, Yearly IS+VAL)
+ VAL Checkpoint #3 -> 100% PARAMETER LOCK!
STRICTLY ZERO ACCESS TO VAULT (>= 2025-07-01)!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _exits_10r import (
    IS_SUBPERIODS,
    VAL_PERIODS,
    build_sell_helpers,
    eval_d15_modern,
    simulate_exits_batch,
)
from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _scorecard_14f import W2_14F_SPEC, compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def _apply_gate(df: pd.DataFrame, gate: str, mew_cut: float = -0.03, zb_cut: float = 0.36, zt_cut: int = 35, dl_cut: int = 180) -> pd.Series:
    m = (df["d8_mkt_ew_ret_5d"] > mew_cut) & (df["d8_mkt_zhaban_rate_t"] < zb_cut) & (df["days_listed"] >= dl_cut)
    if gate == "G18":
        m = m & (df["d8_mkt_zt_tot_t"] >= zt_cut)
    return m


def _eval_pair(sub: pd.DataFrame, rc: str, ec: str, rank_col: str, dates: np.ndarray, csi: np.ndarray, tie_col: str = "amt_t_yi") -> dict:
    pds = {
        "IS_20_23": IS_SUBPERIODS["IS_20_23"],
        "IS_21_23": IS_SUBPERIODS["IS_21_23"],
        "VAL_EX924": VAL_PERIODS["VAL_EX924"],
        "VAL_ALL": VAL_PERIODS["VAL_ALL"],
    }
    ev = eval_d15_modern(sub, rc, ec, rank_col, dates, csi, pds, costs_bps=(30, 50), tie_col=tie_col)
    i20 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
    i21 = ev["IS_21_23"]["costs"]["30bps"]["s1"]
    vx = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
    va = ev["VAL_ALL"]["costs"]["30bps"]["s1"]
    comb_s1 = round(i20["mult"] * vx["mult"], 4)
    comb_ex3 = round(i20["ex3_mult"] * vx["ex3_mult"], 4)
    return {
        "is20_n": i20["n"], "is20_wr": i20["wr_pct"], "is20_plr": i20["plr"], "is20_mdd": i20["mdd_pct"],
        "is20_s1": i20["mult"], "is20_ex3": i20["ex3_mult"], "is20_ex5": i20["ex5_mult"],
        "is21_s1": i21["mult"],
        "val_ew": ev["VAL_EX924"]["costs"]["30bps"]["ew_mult"],
        "val_n": vx["n"], "val_wr": vx["wr_pct"], "val_plr": vx["plr"], "val_mdd": vx["mdd_pct"],
        "val_s1": vx["mult"], "val_ex3": vx["ex3_mult"], "val50_s1": ev["VAL_EX924"]["costs"]["50bps"]["s1"]["mult"],
        "val_all_s1": va["mult"],
        "comb_is_val_s1": comb_s1, "comb_is_val_ex3": comb_ex3,
    }


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]
    df["days_listed"] = d["days_listed"][df["ti"].to_numpy(int), df["j"].to_numpy(int)]

    # Strictly IS + VAL ONLY (<= 2025-06-30). ZERO VAULT ACCESS!
    base = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2025-06-30") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0)].copy()
    sc14, comp14 = compute_w2_14f_pro(base)
    base["sc_w2_14f_pro"] = sc14
    for col in comp14.columns:
        base[col] = comp14[col]

    # 1. Finalist Comparison on IS + VAL Checkpoint #3
    print("=== ROUND 9A: FINALISTS COMPARISON IN IS + VAL_EX924 (Checkpoint #3) ===")
    finalists = [
        ("F1_G16_thr85_TP15D7_AMT", "G16", 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi"),
        ("F2_G16_thr85_TP16D7_AMT", "G16", 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "amt_t_yi"),
        ("F3_G18_thr83_TP15D7_PK", "G18", 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "d1_pk_amt_yi"),
        ("F4_G18_thr85_TP16D7_AMT", "G18", 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "amt_t_yi"),
        ("F5_G16_thr84_TP15D7_AMT", "G16", 84, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi"),
    ]
    fin_rows = []
    for nm, gnm, thr, rc, ec, tcol in finalists:
        sub = base[_apply_gate(base, gnm) & (base["amt_t_yi"] >= 1.5) & (base["sc_w2_14f_pro"] >= thr)]
        fin_rows.append({"finalist": nm, **_eval_pair(sub, rc, ec, "sc_w2_14f_pro", dates, csi, tcol)})
    print(pd.DataFrame(fin_rows).to_string(index=False))

    # Yearly breakdown IS + VAL across F1, F2, F3
    yr_pds = {**IS_SUBPERIODS, "Y2024_EX924": VAL_PERIODS["Y2024_EX924"], "Y2025H1": VAL_PERIODS["Y2025H1"]}
    yr_rows = []
    for nm, gnm, thr, rc, ec, tcol in finalists[:3]:
        sub = base[_apply_gate(base, gnm) & (base["amt_t_yi"] >= 1.5) & (base["sc_w2_14f_pro"] >= thr)]
        evy = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, yr_pds, costs_bps=(30,), tie_col=tcol)
        row = {"finalist": nm}
        for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_EX924", "Y2025H1"):
            w = evy[yk]
            s1 = w["costs"]["30bps"]["s1"] if w.get("days", 0) > 0 else {"n": 0, "mult": 1.0, "wr_pct": 0.0}
            row[yk] = f"{s1['mult']:.2f}x(n={s1['n']},wr={s1['wr_pct']:.0f}%)"
        yr_rows.append(row)
    print("\n--- Yearly IS + VAL Breakdown ---")
    print(pd.DataFrame(yr_rows).to_string(index=False))

    # 2. +-20% Neighborhood Perturbations on F1 (G16 thr85 TP15D7) AND F2 (G16 thr85 TP16D7) AND F3 (G18 thr83 TP15D7 PK)
    print("\n=== ROUND 9B: +-20% PARAMETER NEIGHBORHOOD STRESS (IS + VAL_EX924) ===")
    neigh_rows = []
    # 2a. Scorecard feature cutoffs +-20% on F1 and F3
    for cfg_nm, gnm, thr, rc, ec, tcol in [
        ("F1_G16_85_TP15D7", "G16", 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi"),
        ("F3_G18_83_TP15D7_PK", "G18", 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "d1_pk_amt_yi"),
    ]:
        liq_g = base[_apply_gate(base, gnm) & (base["amt_t_yi"] >= 1.5)].copy()
        perts = [("BASE", {})]
        for k in ("turn", "vpk", "ma20", "hr10", "amp", "zb", "lsh"):
            perts.append((f"{k}_0.8x", {k: 0.8}))
            perts.append((f"{k}_1.2x", {k: 1.2}))
        perts.append(("ALL_0.8x", {k: 0.8 for k in ("turn", "vpk", "ma20", "hr10", "amp", "zb", "lsh")}))
        perts.append(("ALL_1.2x", {k: 1.2 for k in ("turn", "vpk", "ma20", "hr10", "amp", "zb", "lsh")}))

        for pnm, pdct in perts:
            sc_p, _ = compute_w2_14f_pro(liq_g, perturb=pdct)
            liq_g["scp_tmp"] = sc_p
            sub = liq_g[liq_g["scp_tmp"] >= thr]
            res = _eval_pair(sub, rc, ec, "scp_tmp", dates, csi, tcol)
            neigh_rows.append({"cfg": cfg_nm, "pert": pnm, **res})

        # 2b. Threshold, Amt Floor & Gate +-20% neighborhood
        for pnm, thr_v, amt_v, mew_v, zb_v in [
            ("thr_minus2", thr - 2, 1.5, -0.03, 0.36),
            ("thr_minus1", thr - 1, 1.5, -0.03, 0.36),
            ("thr_plus1", thr + 1, 1.5, -0.03, 0.36),
            ("thr_plus2", thr + 2, 1.5, -0.03, 0.36),
            ("amt_1.2yi(-20%)", thr, 1.2, -0.03, 0.36),
            ("amt_1.8yi(+20%)", thr, 1.8, -0.03, 0.36),
            ("gate_tight(-20%)", thr, 1.5, -0.024, 0.29),
            ("gate_loose(+20%)", thr, 1.5, -0.036, 0.43),
        ]:
            sub = base[_apply_gate(base, gnm, mew_v, zb_v) & (base["amt_t_yi"] >= amt_v) & (base["sc_w2_14f_pro"] >= thr_v)]
            res = _eval_pair(sub, rc, ec, "sc_w2_14f_pro", dates, csi, tcol)
            neigh_rows.append({"cfg": cfg_nm, "pert": pnm, **res})

    ndf = pd.DataFrame(neigh_rows)
    for cnm in ("F1_G16_85_TP15D7", "F3_G18_83_TP15D7_PK"):
        print(f"\n--- Neighborhood [{cnm}] ---")
        print(ndf[ndf["cfg"] == cnm][["pert", "is20_n", "is20_s1", "is20_ex3", "is20_mdd", "val_n", "val_s1", "val_ex3", "comb_is_val_s1", "comb_is_val_ex3"]].to_string(index=False))

    # 3. Exit Parameter +-20% Neighborhood (TP13..18, Stall D5/D7/D9, MaxHold 8/10/12)
    print("\n=== ROUND 9C: EXIT PARAMETER +-20% NEIGHBORHOOD ON F1 (IS + VAL_EX924) ===")
    sub_f1 = base[_apply_gate(base, "G16") & (base["amt_t_yi"] >= 1.5) & (base["sc_w2_14f_pro"] >= 85)].copy()
    sub_f3 = base[_apply_gate(base, "G18") & (base["amt_t_yi"] >= 1.5) & (base["sc_w2_14f_pro"] >= 83)].copy()
    ex_specs = [
        ("TP13_D7", {"tp": 0.13, "stall_day": 7, "max_hold": 10}),
        ("TP14_D7", {"tp": 0.14, "stall_day": 7, "max_hold": 10}),
        ("TP15_D7 (BASE)", {"tp": 0.15, "stall_day": 7, "max_hold": 10}),
        ("TP16_D7", {"tp": 0.16, "stall_day": 7, "max_hold": 10}),
        ("TP18_D7", {"tp": 0.18, "stall_day": 7, "max_hold": 10}),
        ("TP15_D6", {"tp": 0.15, "stall_day": 6, "max_hold": 10}),
        ("TP15_D8", {"tp": 0.15, "stall_day": 8, "max_hold": 10}),
        ("TP15_D7_M8", {"tp": 0.15, "stall_day": 7, "max_hold": 8}),
        ("TP15_D7_M12", {"tp": 0.15, "stall_day": 7, "max_hold": 12}),
    ]
    ex_rows = []
    for en, prm in ex_specs:
        sim1 = simulate_exits_batch(sh, sub_f1, ["X_TP_STALL_PARAM"], is_eod=True, params_map={"X_TP_STALL_PARAM": prm})
        res1 = _eval_pair(sim1, "eod_X_TP_STALL_PARAM_ret", "eod_X_TP_STALL_PARAM_ex", "sc_w2_14f_pro", dates, csi, "amt_t_yi")
        ex_rows.append({"cfg": "F1_G16_85", "exit_pert": en, **res1})
    print(pd.DataFrame(ex_rows)[["exit_pert", "is20_n", "is20_s1", "is20_ex3", "val_n", "val_s1", "val_ex3", "comb_is_val_s1"]].to_string(index=False))

    # 4. Leave-One-Out 14-Factor Ablation on F1 (recompute score without f_k and check top-quantile / proportional threshold!)
    print("\n=== ROUND 9D: LEAVE-ONE-OUT 14-FACTOR ABLATION (IS + VAL_EX924) ===")
    loo_rows = []
    liq_f1 = base[_apply_gate(base, "G16") & (base["amt_t_yi"] >= 1.5)].copy()
    max_pos_k = [float(liq_f1[f"f{k}"].max()) for k in range(1, 15)]
    tot_pos = sum(max(0.0, v) for v in max_pos_k)  # total positive room above base 24
    for k in range(1, 15):
        col = f"f{k}"
        # Subtract factor k contribution; test keeping same absolute score or rescaled threshold by 85 - max_pos_k[k-1]*0.5 (or exact rank preservation)
        sc_loo = np.clip(liq_f1["sc_w2_14f_pro"] - liq_f1[col], 0.0, 100.0)
        # To avoid arbitrary threshold cliff when removing a +16 positive factor vs -8 poison factor, keep top same count or proportional shift!
        # Wait: standard LOO keeps exact threshold adjusted by (expected mean diff or half-max) AND also raw same thr if <=0 max!
        liq_f1["sc_loo_tmp"] = sc_loo
        shift = round(max(0.0, max_pos_k[k - 1]) * 0.5)
        thr_adj = 85 - shift
        sub_l = liq_f1[liq_f1["sc_loo_tmp"] >= thr_adj]
        res = _eval_pair(sub_l, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "sc_loo_tmp", dates, csi, "amt_t_yi")
        loo_rows.append({"dropped": W2_14F_SPEC[k - 1][0], "col": W2_14F_SPEC[k - 1][1], "thr_adj": thr_adj, **res})
    print(pd.DataFrame(loo_rows)[["dropped", "col", "thr_adj", "is20_n", "is20_s1", "is20_ex3", "val_n", "val_s1", "comb_is_val_s1"]].to_string(index=False))

    # 5. Lock Official Primary Production Specification (100% FROZEN BEFORE ROUND 10 VAULT!)
    # Compare F1 vs F3 in IS+VAL strictly:
    # F1: W2_14F_Pro >= 85 | 10cm | amt >= 1.5yi | G16 (mew5>-3% & zb<36% & d_list>=180) | X_TP15_D7STALL | tie=amt_t_yi DESC
    # F3: W2_14F_Pro >= 83 | 10cm | amt >= 1.5yi | G18 (G16 & zt_tot>=35) | X_TP15_D7STALL | tie=d1_pk_amt_yi DESC
    locked_spec = {
        "primary": {
            "name": "E2_10R_W2_14F_Pro_G16_TP15D7",
            "scorecard": "W2_14F_Pro (0-100, 14 orthogonal PIT factors, max |corr| <= 0.55)",
            "score_threshold": 85,
            "board": "10cm_mainboard_only (is_20 == 0)",
            "min_amt_yi": 1.5,
            "regime_gate": "G16: d8_mkt_ew_ret_5d > -0.03 & d8_mkt_zhaban_rate_t < 0.36 & days_listed >= 180",
            "entry": "14:55 EOD (B1..B6 Wave-2 morphologies, zero true_veto_eod)",
            "exit": "X_TP15_D7STALL (TP +15%, ride ZT, stop max(-11%, 3d_low), Day-7 stall cut < +2%, MAX 10D, defer DT)",
            "ranking": "score DESC, amt_t_yi DESC",
            "slots": "S1 (1-slot sequential rotation)",
        },
        "secondary_variant": {
            "name": "E2_10R_W2_14F_Pro_G18_thr83_TP15D7_PK",
            "score_threshold": 83,
            "regime_gate": "G18: G16 & d8_mkt_zt_tot_t >= 35",
            "exit": "X_TP15_D7STALL",
            "ranking": "score DESC, d1_pk_amt_yi DESC",
        },
        "variant_tp16": {
            "name": "E2_10R_W2_14F_Pro_G16_TP16D7",
            "score_threshold": 85,
            "regime_gate": "G16",
            "exit": "X_TP16_D7STALL",
            "ranking": "score DESC, amt_t_yi DESC",
        },
    }

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 9]
    ledger["rounds"].append({
        "round": 9,
        "name": "Red-Team Stress Tests (+-20% Neighborhood, LOO 14-Factor Ablation, Exit Perturbation, VAL Checkpoint #3) & Parameter Lock",
        "finalists_is_val": fin_rows,
        "yearly_is_val": yr_rows,
        "neighborhood_20pct": neigh_rows,
        "exit_neighborhood": ex_rows,
        "loo_ablation_14f": loo_rows,
        "locked_spec_frozen_before_vault": locked_spec,
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 9 Logged & Parameters 100% LOCKED] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()