#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Diagnose PRE (2016-2020) behavior + Wide_12F>=90 / >=85 Standalone MTM, Yearly Breakdown, and +-20% Perturbations."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v2_breakmold_20261202/engine2_v2_true_monster_wave2")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _scorecards_v2 import apply_locked_scorecards, recompute_clean_w2tr
from _stage5_blind_and_v23 import calc_nav_mdd_sharpe, load_v23_env, simulate_standalone_mtm_daily, simulate_v23_eod_fusion
from _wave2_exits import PERIODS_V2, build_sell_helpers, eval_d15_v2


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df_all = pd.read_parquet(CACHE_DIR / "v2_candidates_220f.parquet")
    df_all = recompute_clean_w2tr(sh, df_all)
    df_clean = df_all[df_all["true_veto_eod"] == 0].copy()
    df_scored = apply_locked_scorecards(df_clean)
    u1_df = df_scored[df_scored["is_u1_pool"] == 1].copy()

    # 1. Wide_12F >= 90 MTM & V23 comparison
    v23 = load_v23_env(d)
    cal5_arr = v23["cal_arr"]
    w_5y = [
        ("5Y", cal5_arr >= "2021-11-16"),
        ("OOS_ex924_1010", (cal5_arr >= "2024-07-01") & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-10"))),
        ("REC_25_26", cal5_arr >= "2025-01-01"),
    ]
    for lbl, sub, rkc in [
        ("Wide_12F>=90", df_scored[df_scored["sc_wide_12f"] >= 90], "sc_wide_12f"),
        ("Wide_12F>=85", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f"),
        ("U1_11F>=80", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f"),
    ]:
        for bps in (30.0, 50.0, 100.0):
            dr, ldg = simulate_standalone_mtm_daily(sub, d, sh, "eod_X_TP15_ret", "eod_X_TP15_ex", rkc, rt_bps=bps, cal_dates=cal5_arr)
            corr = float(np.corrcoef(dr, v23["dr_v23"])[0, 1])
            p80 = 0.80 * v23["dr_v23"] + 0.20 * dr
            p70 = 0.70 * v23["dr_v23"] + 0.30 * dr
            print(f"\n[{lbl} | X_TP15 | {int(bps)}bps] trades_5Y={len(ldg)}, corr={corr:+.4f}")
            print("  Standalone MTM:", {wn: calc_nav_mdd_sharpe(dr[m]) for wn, m in w_5y})
            print("  80%V23+20%E2 :", {wn: calc_nav_mdd_sharpe(p80[m]) for wn, m in w_5y})
            print("  70%V23+30%E2 :", {wn: calc_nav_mdd_sharpe(p70[m]) for wn, m in w_5y})

    # 2. Yearly Breakdown 2016..2026 for Wide_12F>=85, Wide_12F>=90, U1_11F>=80
    print("\n=== YEARLY BREAKDOWN (2016-2026, 30 bps, X_TP15) ===")
    yr_periods = {f"Y{y}": (f"{y}-01-01", f"{y}-12-31", None) for y in range(2016, 2027)}
    for lbl, sub, rkc in [
        ("Wide_12F>=90", df_scored[df_scored["sc_wide_12f"] >= 90], "sc_wide_12f"),
        ("Wide_12F>=85", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f"),
        ("U1_11F>=80", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f"),
    ]:
        ev = eval_d15_v2(sub, "eod_X_TP15_ret", "eod_X_TP15_ex", rkc, dates, csi, sh, costs_bps=(30,), periods=yr_periods)
        print(f"\n  [{lbl} | X_TP15]")
        for y in range(2016, 2027):
            w = ev[f"Y{y}"]
            if w.get("days", 0) == 0:
                print(f"    {y}: NO TRADES")
                continue
            c = w["costs"]["30bps"]
            s1 = c["s1"]
            csi_r = (w["csi300_mult"] - 1.0) * 100
            s1_r = (s1["mult"] - 1.0) * 100
            print(f"    {y}: ew_d={c['ew_days']:3d}, ew={c['ew_mult']:.2f}x(ex3={c['ew_ex3_mult']:.2f}x) | s1_n={s1['n']:2d}, s1={s1['mult']:.2f}x(wr={s1['wr_pct']}%,plr={s1['plr']:.2f},ex3={s1['ex3_mult']:.2f}x) | CSI={csi_r:+5.1f}%, S1_exCSI={s1_r - csi_r:+6.1f}pp")

    # 3. Inspect PRE (2016-2020) failure mechanism in Wide_12F>=90 & U1_11F>=80
    print("\n=== PRE (2016-2020) DIAGNOSTIC ===")
    pre = df_scored[df_scored["date"] < "2021-01-01"]
    is_s = df_scored[(df_scored["date"] >= "2021-01-01") & (df_scored["date"] <= "2023-12-31")]
    for lbl, psub, isub in [
        ("Wide>=90", pre[pre["sc_wide_12f"] >= 90], is_s[is_s["sc_wide_12f"] >= 90]),
        ("Wide>=85", pre[pre["sc_wide_12f"] >= 85], is_s[is_s["sc_wide_12f"] >= 85]),
        ("U1>=80", pre[(pre["is_u1_pool"] == 1) & (pre["sc_u1_11f"] >= 80)], is_s[(is_s["is_u1_pool"] == 1) & (is_s["sc_u1_11f"] >= 80)]),
    ]:
        print(f"\n  [{lbl}] PRE n={len(psub)} vs IS n={len(isub)}")
        for col in ["m_high_board", "m_trend", "m_big_cap", "m_leader", "one_word_wave_ratio" if "one_word_wave_ratio" in psub else "d1_one_word_ratio", "d1_max_streak_pk", "d1_wave_gain", "d6_turn_pct_t", "d2_vol_ratio_pk", "d5_min_hr10_wave", "d5_hr10_t", "d3_lhb_days_eod", "amt_t_yi", "d2_ret1_t"]:
            if col in psub.columns:
                print(f"    {col:22s}: PRE_mean={psub[col].mean():.3f} (med={psub[col].median():.3f}) | IS_mean={isub[col].mean():.3f} (med={isub[col].median():.3f})")
        # Check breakdown by one_word_ratio / list_days in PRE!
        if "d1_one_word_ratio" in psub.columns:
            low_ow = psub[psub["d1_one_word_ratio"] <= 0.3]
            hi_ow = psub[psub["d1_one_word_ratio"] > 0.3]
            print(f"    PRE split d1_one_word_ratio <=0.3: n={len(low_ow)}, tp15_mean={(low_ow['eod_X_TP15_ret'].mean()*100 if len(low_ow) else 0):.2f}% | >0.3: n={len(hi_ow)}, tp15_mean={(hi_ow['eod_X_TP15_ret'].mean()*100 if len(hi_ow) else 0):.2f}%")
        print("    Sample PRE worst 8 rows:")
        cols = [c for c in ["date", "code", "name", "d1_wave_gain", "d1_max_streak_pk", "d1_one_word_ratio", "w_days", "d6_turn_pct_t", "amt_t_yi", "eod_X_TP15_ret"] if c in psub.columns]
        print(psub.sort_values("eod_X_TP15_ret").head(8)[cols].to_string(index=False))

    # 4. +-20% Perturbation Test on Wide_12F>=90, Wide_12F>=85, U1_11F>=80
    print("\n=== +-20% PARAMETER PERTURBATION (30 bps, X_TP15) ===")
    perturbs = [
        ("Baseline", {}),
        ("turn_0.8x", {"turn": 0.8}), ("turn_1.2x", {"turn": 1.2}),
        ("vpk_0.8x", {"vpk": 0.8}), ("vpk_1.2x", {"vpk": 1.2}),
        ("ma20_0.8x", {"ma20": 0.8}), ("ma20_1.2x", {"ma20": 1.2}),
        ("hr10_0.8x", {"hr10": 0.8}), ("hr10_1.2x", {"hr10": 1.2}),
        ("amp_0.8x", {"amp": 0.8}), ("amp_1.2x", {"amp": 1.2}),
        ("zb_0.8x", {"zb": 0.8}), ("zb_1.2x", {"zb": 1.2}),
    ]
    sub_wins = {k: PERIODS_V2[k] for k in ("IS_21_23", "OOS_ex924_1010", "REC_25_26")}
    for p_nm, pdct in perturbs:
        df_p = apply_locked_scorecards(df_clean, perturb=pdct)
        for c_nm, mask_s, rkc in [
            ("Wide>=90", df_p["sc_wide_12f"] >= 90, "sc_wide_12f"),
            ("Wide>=85", df_p["sc_wide_12f"] >= 85, "sc_wide_12f"),
            ("U1>=80", (df_p["is_u1_pool"] == 1) & (df_p["sc_u1_11f"] >= 80), "sc_u1_11f"),
        ]:
            ev = eval_d15_v2(df_p[mask_s], "eod_X_TP15_ret", "eod_X_TP15_ex", rkc, dates, csi, sh, costs_bps=(30,), periods=sub_wins)
            is_s1 = ev["IS_21_23"]["costs"]["30bps"]["s1"]["mult"]
            oos_s1 = ev["OOS_ex924_1010"]["costs"]["30bps"]["s1"]["mult"]
            rec_s1 = ev["REC_25_26"]["costs"]["30bps"]["s1"]["mult"]
            oos_ew = ev["OOS_ex924_1010"]["costs"]["30bps"]["ew_mult"]
            print(f"  {p_nm:12s} | {c_nm:8s}: IS_S1={is_s1:.2f}x | OOS_ex924 S1={oos_s1:.2f}x EW={oos_ew:.2f}x | REC S1={rec_s1:.2f}x")


if __name__ == "__main__":
    main()
