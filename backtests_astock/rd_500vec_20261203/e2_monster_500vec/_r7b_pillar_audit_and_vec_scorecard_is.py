#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7b_pillar_audit_and_vec_scorecard_is.py — STRICT IS ONLY (<= 2023-12-31)!
1. Audit all 14 pillars of W2_14F_Pro on BOTH Liq10cm (17,871) and W2>=70 (2,048) across 3 IS sub-periods.
2. Test smart fractional exit ladder (be_floor=0.98/0.985/0.99, w1=0.25/0.30/0.35, tp1=0.07/0.08, tp2=0.15/0.16)
   WITHOUT premature Day-1/Day-2 stop-out of monster consolidations.
3. Evaluate orthogonal 3/3-yr cross-strategy vectors to upgrade W2_14F_Pro -> W2_500VEC_IS (0-100 Scorecard + 3-fold OOF Hybrid),
   letting strong W2=75..84 + cross-strategy alphas replace weak W2>=85 traps!
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    df_is = df[df["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del df
    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["days_listed_hub"] = d["days_listed"][df_is["ti_hub"].to_numpy(), df_is["j_hub"].to_numpy()]
    df_is["sc_w2"], comp = compute_w2_14f_pro(df_is)
    for c in comp.columns:
        df_is[f"w2_{c}"] = comp[c]

    g16 = (df_is["d8_mkt_ew_ret_5d"] > -0.03) & (df_is["d8_mkt_zhaban_rate_t"] < 0.36)
    base_m = (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180) & (df_is["true_veto_eod"] == 0)

    # Subsets
    sub70 = df_is[base_m & g16 & (df_is["sc_w2"] >= 70)].copy().reset_index(drop=True)

    # Part A: Test Smart Fractional Exit Matrix on W2>=85 in IS (fixing leg2 choke via be_floor=0.985 / 0.99 / -0.02, plus ZT unlock!)
    exit_specs = [
        ("BASE_TP15D7", "X_TP_STALL_15_7", None),
        ("BE7_TP15D7", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.01, "stall_day": 7}),
        ("SPL_w30_7_15_f985_D7", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
        ("SPL_w30_7_16_f985_D7", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
        ("SPL_w25_7_15_f985_D7", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.25, "be_floor": 0.985, "stall_day": 7}),
        ("SPL_w35_7_15_f990_D7", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.35, "be_floor": 0.990, "stall_day": 7}),
        ("SPL_w30_8_15_f985_D7", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
        ("SPL_w30_7_15_f995_D6", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.30, "be_floor": 0.995, "stall_day": 6}),
        ("SPL_w35_6_15_f990_D7", "X_SPLIT_LADDER", {"tp1": 0.06, "tp2": 0.15, "w1": 0.35, "be_floor": 0.990, "stall_day": 7}),
        ("SPL_w50_7_16_f100_D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
    ]
    sub70 = simulate_exits_batch(sh, sub70, exit_specs, is_eod=True)
    sub85 = sub70[sub70["sc_w2"] >= 85].copy()
    print("=== PART A: Smart Fractional Exit Matrix on W2>=85 (IS) ===")
    for pfx, _, _ in exit_specs:
        ev = eval_d15_modern(sub85, f"{pfx}_ret", f"{pfx}_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        s2 = ev["IS_20_23"]["costs"]["30bps"]["s2"]
        print(f"  {pfx:22s} | S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x mdd={s1['mdd_pct']:4.1f}% | S2={s2['mult']:5.2f}x wr2={s2['wr_pct']:4.1f}%")

    # Part B: Audit W2_14F pillars inside BOTH ALL Liq10cm (from is_600f_exits) & W2>=70!
    print("\n=== PART B: Audit W2_14F Pillars (f1..f14) inside W2>=70 (n=2048) vs Liq10cm (n=17871) ===")
    liq = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    liq["sc_w2"], comp_l = compute_w2_14f_pro(liq)
    for c in comp_l.columns:
        liq[f"w2_{c}"] = comp_l[c]
    y_liq = (1.0 + liq["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y70 = (1.0 + sub70["BASE_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y70_spl = (1.0 + sub70["SPL_w30_7_15_f985_D7_ret"].to_numpy(float)) * 0.997 - 1.0
    for k in range(1, 15):
        col = f"w2_f{k}"
        xl = liq[col].to_numpy(float)
        x70 = sub70[col].to_numpy(float)
        ic_l = float(spearmanr(xl, y_liq).statistic) if np.std(xl) > 1e-8 else 0.0
        ic_70 = float(spearmanr(x70, y70).statistic) if np.std(x70) > 1e-8 else 0.0
        ic_70s = float(spearmanr(x70, y70_spl).statistic) if np.std(x70) > 1e-8 else 0.0
        print(f"  {col:6s} | Liq10 IC={ic_l:+6.4f} | W2>=70 TP15 IC={ic_70:+6.4f} | W2>=70 SPL30 IC={ic_70s:+6.4f} | std70={np.std(x70):5.2f}")

    # Part C: Test Upgraded Cross-Strategy Scorecard (`W2_VEC20`) inside W2>=70 & ALL Liq10cm!
    # Look at what we found in Part B + Part 2 census:
    # Let's check exact distributions & ICs of candidate replacements/additions in `liq` (all 17,871 rows) & `sub70`!
    print("\n=== PART C: Check Cross-Strategy Vectors on ALL Liq10cm (17,871 rows) AND W2>=70 (2,048 rows) ===")
    new_vecs = [
        "cs_real_turn", "v33_etf22_amt_spike", "d6_rzyezb_pct", "rd35_l1_duanban_damian",
        "alt_fh_heat_20d_z", "d1_m_tier_cnt", "rd50_prim_etf_ret1", "d1_wave_len_days",
        "cs_3to4_org_sell_2kw", "d2_amp_ratio", "d6_free_float_ratio", "vec_cs_alt_xq_surge_5v60",
        "d8_mkt_zb_3d_avg", "d8_mkt_amt_vs_20d", "d1_m_trend_monster", "d1_pk_tot_open_cnt",
        "v33_sw2_dd120", "v33_clx_mine", "alt_xq_crowd_trap", "rd51_hist_zt_lb_rate",
        "cs_4to5_quant_sell", "d6_rzye_vs_amt", "d2_lsh_t", "d2_vol_shrink_slope",
    ]
    for vc in new_vecs:
        if vc not in liq.columns or vc not in sub70.columns:
            continue
        xl = pd.to_numeric(liq[vc], errors="coerce").to_numpy(float)
        x70 = pd.to_numeric(sub70[vc], errors="coerce").to_numpy(float)
        okl = np.isfinite(xl) & np.isfinite(y_liq)
        ok70 = np.isfinite(x70) & np.isfinite(y70)
        icl = float(spearmanr(xl[okl], y_liq[okl]).statistic) if np.std(xl[okl]) > 1e-8 else 0.0
        ic70 = float(spearmanr(x70[ok70], y70[ok70]).statistic) if np.std(x70[ok70]) > 1e-8 else 0.0
        ic70s = float(spearmanr(x70[ok70], y70_spl[ok70]).statistic) if np.std(x70[ok70]) > 1e-8 else 0.0
        q25, q50, q75 = np.nanpercentile(x70[ok70], [25, 50, 75])
        print(f"  {vc:25s} | Liq={icl:+.4f} | W70_TP15={ic70:+.4f} | W70_SPL={ic70s:+.4f} | Q25/50/75(W70)=[{q25:.3g}, {q50:.3g}, {q75:.3g}]")

    print(f"\n[R7b Audit Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
