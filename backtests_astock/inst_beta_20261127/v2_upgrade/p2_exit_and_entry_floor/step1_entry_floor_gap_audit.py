#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_entry_floor_gap_audit.py
Module 1:
1) Score-bucket trade forensics & forward-return audit across IB1..IB6 + Regime_Router.
2) Empty-cash absolute score floor sweep (min_score_entry in [10, 60, 65, 68, 70, 72, 75, 78, 80])
   across 1-slot & 3-slot, IS (2021-2024) / OOS (2025-2026) / 5Y (2021-2026) / Guard (2015-2020).
3) Unclamped 09:25 opening gap sweet-zone sweep (gap_lo in [-0.06, -0.05, -0.03, -0.02],
   gap_hi in [0.025, 0.03, 0.04, 0.05, 0.06, 0.08]).
Writes v2_entry_score_floor_audit.csv and prints concise summary.
"""
from __future__ import annotations
import os, sys, gc, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

P2_DIR = os.path.dirname(os.path.abspath(__file__))
V1_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards"
sys.path.insert(0, P2_DIR)
sys.path.insert(0, V1_DIR)

from wave3_common import get_grid_meta, check_mem, rss_mb
from step2_build_and_backtest_scorecards import ensure_all_daily_scores, build_router_candidates, build_regimes
from exit_engine_v2 import MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras, ERAS_STD

STRAT_LIST = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
    "Regime_Router",
]

V1_BASE_CFG = {
    "IB1_PolicySurge": ("Fixed_20d", -0.03, 0.05),
    "IB2_MainTrend": ("MA20_1d", -0.03, 0.06),
    "IB3_SubBetaRotation": ("Regime_Defense", -0.03, 0.06),
    "IB4_USMappingScissor": ("Trail_12pct", -0.03, 0.06),
    "IB5_SlowBullQuality": ("Regime_Defense", -0.03, 0.05),
    "IB6_30cmPolicyRocket": ("MA20_2d", -0.03, 0.08),
    "Regime_Router": ("Hyst_Swap_15", -0.03, 0.06),
}

FLOOR_GRID = [10.0, 60.0, 65.0, 68.0, 70.0, 72.0, 75.0, 78.0, 80.0]


def main():
    t0 = time.time()
    meta = get_grid_meta()
    top_by_sid, mat_paths = ensure_all_daily_scores(meta)
    r_cands, r_mat_path = build_router_candidates(top_by_sid, mat_paths, meta)
    top_all = dict(top_by_sid)
    top_all["Regime_Router"] = r_cands
    mat_all = dict(mat_paths)
    mat_all["Regime_Router"] = r_mat_path
    act_reg = build_regimes(meta)
    mkt = MarketArraysV2(meta)

    audit_rows = []
    bucket_rows = []
    gap_rows = []

    for sid in STRAT_LIST:
        smat = np.load(mat_all[sid], mmap_mode="r")
        v1_em, v1_glo, v1_ghi = V1_BASE_CFG[sid]
        act_t = act_reg[sid]
        cands = top_all[sid]

        # 1) Trade-level score & gap buckets under V1 baseline (30bps RT, floor=10)
        for n_sl in (1, 3):
            sim0 = simulate_portfolio_v2(
                mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=v1_em,
                gap_lo=v1_glo, gap_hi=v1_ghi, min_score_entry=10.0,
                buy_cost=0.00125, sell_cost=0.00175,
            )
            tr = sim0["trades"]
            if not tr.empty:
                for elab, es, ee in [("5Y_21_26", "2021-01-04", "2026-11-26"), ("IS_21_24", "2021-01-04", "2024-12-31"), ("OOS_25_26", "2025-01-02", "2026-11-26")]:
                    idx = np.flatnonzero((mkt.dates >= es) & (mkt.dates <= ee))
                    i0, i1 = int(idx[0]), int(idx[-1])
                    sub = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy()
                    if sub.empty:
                        continue
                    sub["sc_bin"] = pd.cut(sub["entry_score"], [-1e9, 60, 65, 70, 75, 80, 1e9], labels=["<60", "60-65", "65-70", "70-75", "75-80", ">=80"])
                    for b_lbl, grp in sub.groupby("sc_bin", observed=False):
                        if len(grp) == 0:
                            continue
                        bucket_rows.append({
                            "audit_type": "trade_score_bucket",
                            "strategy": sid, "slots": n_sl, "exit_mode": v1_em, "era": elab,
                            "bucket": str(b_lbl), "n_trades": int(len(grp)),
                            "win_pct": round(float((grp["ret"] > 0).mean() * 100.0), 1),
                            "mean_ret_pct": round(float(grp["ret"].mean() * 100.0), 2),
                            "median_ret_pct": round(float(grp["ret"].median() * 100.0), 2),
                        })

        # 2) Empty-cash score floor sweep across V1 base AND V2 E2_Ratchet_Tiered / E5_Smart_SubBeta_Swap
        test_exits = list(dict.fromkeys([v1_em, "E2_Ratchet_Tiered", "E5_Smart_SubBeta_Swap"]))
        for em in test_exits:
            for n_sl in (1, 3):
                for fl in FLOOR_GRID:
                    sim = simulate_portfolio_v2(
                        mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                        gap_lo=v1_glo, gap_hi=v1_ghi, min_score_entry=fl,
                        buy_cost=0.00125, sell_cost=0.00175,
                    )
                    me_map = evaluate_all_eras(sim, mkt, n_slots=n_sl)
                    for elab, me in me_map.items():
                        tr_sub = sim["trades"]
                        idx = np.flatnonzero((mkt.dates >= [x[1] for x in ERAS_STD if x[0] == elab][0]) & (mkt.dates <= [x[2] for x in ERAS_STD if x[0] == elab][0]))
                        avg_tr_ret = 0.0
                        if not tr_sub.empty and len(idx) > 0:
                            sub = tr_sub[(tr_sub["entry_t"] >= int(idx[0])) & (tr_sub["entry_t"] <= int(idx[-1]))]
                            if len(sub) > 0:
                                avg_tr_ret = round(float(sub["ret"].mean() * 100.0), 2)
                        audit_rows.append({
                            "audit_type": "score_floor_sweep",
                            "strategy": sid, "slots": n_sl, "exit_mode": em,
                            "min_score_entry": fl, "gap_lo": v1_glo, "gap_hi": v1_ghi,
                            "era": elab, "avg_trade_ret_pct": avg_tr_ret, **me,
                        })

        # 3) Unclamped opening gap sweet-zone sweep (evaluated on E5_Smart_SubBeta_Swap & V1_em with floor=70 or 65)
        fl_ref = 75.0 if sid == "IB5_SlowBullQuality" else (65.0 if sid in ("IB4_USMappingScissor", "IB6_30cmPolicyRocket") else 70.0)
        gap_combos = [
            (-0.06, v1_ghi), (-0.05, v1_ghi), (-0.03, v1_ghi), (-0.02, v1_ghi),
            (-0.03, 0.025), (-0.03, 0.03), (-0.03, 0.04), (-0.03, 0.05), (-0.03, 0.06),
        ]
        if sid == "IB6_30cmPolicyRocket":
            gap_combos.extend([(-0.03, 0.08), (-0.05, 0.08)])
        gap_combos = list(dict.fromkeys(gap_combos))
        for em_g in list(dict.fromkeys([v1_em, "E5_Smart_SubBeta_Swap"])):
            for n_sl in (1, 3):
                for glo, ghi in gap_combos:
                    sim = simulate_portfolio_v2(
                        mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em_g,
                        gap_lo=glo, gap_hi=ghi, min_score_entry=fl_ref,
                        buy_cost=0.00125, sell_cost=0.00175, allow_sub_neg3_gap=True,
                    )
                    me_map = evaluate_all_eras(sim, mkt, n_slots=n_sl)
                    for elab, me in me_map.items():
                        gap_rows.append({
                            "audit_type": "gap_sweep",
                            "strategy": sid, "slots": n_sl, "exit_mode": em_g,
                            "min_score_entry": fl_ref, "gap_lo": glo, "gap_hi": ghi,
                            "era": elab, **me,
                        })

        del smat
        gc.collect()
        print(f"[step1] Finished {sid} | RSS={rss_mb():.1f} MB", flush=True)

    df_audit = pd.concat([
        pd.DataFrame(audit_rows),
        pd.DataFrame(gap_rows),
        pd.DataFrame(bucket_rows),
    ], ignore_index=True, sort=False)
    out_csv = f"{P2_DIR}/v2_entry_score_floor_audit.csv"
    df_audit.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Print crisp IS vs OOS summary of Floor Sweep & Gap Sweep
    df_fl = pd.DataFrame(audit_rows)
    print("\n=== MODULE 1: ENTRY FLOOR SWEEP (1-SLOT, E5_Smart_SubBeta_Swap, 5Y / IS / OOS) ===")
    p5 = df_fl[(df_fl["slots"] == 1) & (df_fl["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_fl["era"].isin(["5Y_21_26", "IS_21_24", "OOS_25_26", "Guard_15_20"]))]
    piv = p5.pivot_table(index=["strategy", "min_score_entry"], columns="era", values=["tot_ret_pct", "sharpe", "win_pct", "mdd_pct", "ex_top2_trade_comp_pct", "exposure_pct"])
    for sid in STRAT_LIST:
        print(f"\n-- {sid} (1-slot E5) --")
        sub = df_fl[(df_fl["strategy"] == sid) & (df_fl["slots"] == 1) & (df_fl["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_fl["era"] == "5Y_21_26")][
            ["min_score_entry", "tot_ret_pct", "mdd_pct", "sharpe", "exposure_pct", "n_trades", "win_pct", "payoff", "avg_trade_ret_pct", "ex_top2_trade_comp_pct"]
        ]
        sub_is = df_fl[(df_fl["strategy"] == sid) & (df_fl["slots"] == 1) & (df_fl["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_fl["era"] == "IS_21_24")][["min_score_entry", "tot_ret_pct", "sharpe"]].rename(columns={"tot_ret_pct": "is_ret", "sharpe": "is_sh"})
        sub_oos = df_fl[(df_fl["strategy"] == sid) & (df_fl["slots"] == 1) & (df_fl["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_fl["era"] == "OOS_25_26")][["min_score_entry", "tot_ret_pct", "sharpe"]].rename(columns={"tot_ret_pct": "oos_ret", "sharpe": "oos_sh"})
        sub_g = df_fl[(df_fl["strategy"] == sid) & (df_fl["slots"] == 1) & (df_fl["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_fl["era"] == "Guard_15_20")][["min_score_entry", "tot_ret_pct"]].rename(columns={"tot_ret_pct": "guard_ret"})
        m = sub.merge(sub_is, on="min_score_entry").merge(sub_oos, on="min_score_entry").merge(sub_g, on="min_score_entry")
        print(m.to_string(index=False))

    df_gp = pd.DataFrame(gap_rows)
    print("\n=== MODULE 1: OPENING GAP SWEET-ZONE SWEEP (1-SLOT, E5, 5Y / IS / OOS) ===")
    for sid in STRAT_LIST:
        sub5 = df_gp[(df_gp["strategy"] == sid) & (df_gp["slots"] == 1) & (df_gp["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_gp["era"] == "5Y_21_26")][
            ["gap_lo", "gap_hi", "tot_ret_pct", "mdd_pct", "sharpe", "n_trades", "win_pct", "ex_top2_trade_comp_pct"]
        ]
        sub_is = df_gp[(df_gp["strategy"] == sid) & (df_gp["slots"] == 1) & (df_gp["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_gp["era"] == "IS_21_24")][["gap_lo", "gap_hi", "tot_ret_pct"]].rename(columns={"tot_ret_pct": "is_ret"})
        sub_oos = df_gp[(df_gp["strategy"] == sid) & (df_gp["slots"] == 1) & (df_gp["exit_mode"] == "E5_Smart_SubBeta_Swap") & (df_gp["era"] == "OOS_25_26")][["gap_lo", "gap_hi", "tot_ret_pct"]].rename(columns={"tot_ret_pct": "oos_ret"})
        mg = sub5.merge(sub_is, on=["gap_lo", "gap_hi"]).merge(sub_oos, on=["gap_lo", "gap_hi"])
        print(f"\n-- {sid} gap sweep (floor={df_gp[df_gp['strategy']==sid]['min_score_entry'].iloc[0]}) --")
        print(mg.to_string(index=False))

    check_mem("step1 complete")
    print(f"\n[step1 DONE] Saved {out_csv} ({len(df_audit)} rows) in {time.time()-t0:.1f}s | peak RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
