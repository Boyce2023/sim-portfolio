#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_track3_dev.py — Strictly DEV-only (<= 2025-12-31) development & freeze for Track 3 (20cm Playbook 3 Rebuild)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_pit_upgrade_20261204")
sys.path.insert(0, str(OUT_DIR))
from _eval_lib import build_daily_index, load_csi300_series, batch_simulate, select_single_slot, eval_dual_epochs, pwl


def main() -> None:
    df_full = pd.read_parquet(OUT_DIR / "_cache/pit_panel_2025_2026.parquet")
    # STRICT DEV LOCK: physically slice <= 2025-12-31 so 2026 is NEVER touched during dev!
    df = df_full[(df_full["dt"] >= "2025-02-13") & (df_full["dt"] <= "2025-12-31")].copy()
    del df_full

    cal_dates = sorted(df["dt"].unique().tolist())
    c300_ret = load_csi300_series(cal_dates)
    idx_map = build_daily_index(df)

    # Hygiene gates (20cm, non-ST, post-IPO, buyable open, no 90d tox / 10d reg risk)
    hyg20 = (
        df["is_20cm"] & (~df["is_st"]) & (df["listed_days"] > 10)
        & (~df["is_yizi_open"]) & (df["open"] > 0)
        & (~df["prev_tox_90d"].fillna(False)) & (df["prev_reg_risk_10d"].fillna(0) == 0)
        & (df["prev_halt_10d"].fillna(0) == 0) & (~df["prev_zdjk_active"].fillna(False))
    )

    # Institutional 20cm filter (relative mcap & turnover + amp20 >= 3.5% + lasa <= 16%)
    # Note: 30-300 yi mcap in 2025 corresponds roughly to stk_rfmv_mkt_pct in [0.05%, 0.65%] or real_free_mcap_yi in [30, 300]
    inst_pool = (
        hyg20
        & (df["prev_real_free_mcap_yi"].fillna(0.0).between(30.0, 300.0))
        & (df["prev_amt_20d_mean"].fillna(0.0) >= 3.0)
        & (df["prev_amp_20d"].fillna(0.0) >= 0.035)
        & (df["prev_lhb_lasa_buy_pct"].fillna(0.0) <= 16.0)
        & ((df["prev_fund_cnt"].fillna(0) >= 5) | (df["prev_lhb_inst_net_1d_yi"].fillna(0.0) > 0.0))
    )

    # Channel: Order + Price + Policy burst (exclude pure chatter; daily cross-sectional normalized 60d burst)
    df["cnt_cat3"] = df["cnt_order"] + df["cnt_price"] + df["cnt_policy"]
    tot_cat3 = df.groupby("dt")["cnt_cat3"].transform("sum")
    df["share_cat3"] = np.where(tot_cat3 > 0, df["cnt_cat3"] / tot_cat3 * 10000.0, 0.0)
    g = df.groupby("c6", sort=False)
    b60_cat3 = g["share_cat3"].shift(1).rolling(60, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0.0)
    df["burst60_cat3"] = df["share_cat3"] / np.maximum(b60_cat3, 1.0)

    # 1-2d real capital inflow + NOT spiral-break climax
    money_in = (df["prev_amt_ratio_20d"].fillna(0.0) >= 1.2) & (df["prev_ret_1d"].fillna(0.0) > 0.0)
    no_climax = ~(
        ((df["prev_ret_5d"].fillna(0.0) >= 0.25) | (df["prev_ret_10d"].fillna(0.0) >= 0.40))
        & ((df["prev_intraday_ret"].fillna(0.0) < -0.02) | (df["sw2_prev_F_spiral_break_alert"].fillna(0.0) >= 1.0))
    ) & (df["cnt_risk"] == 0)

    # Continuous pwl() institutional + reflexivity + burst score (zero code6 tie-break)
    sc_inst = pwl(df["prev_fund_cnt"].fillna(0.0), [0.0, 5.0, 20.0, 60.0], [0.0, 4.0, 10.0, 14.0]) + pwl(df["prev_lhb_inst_net_1d_yi"].fillna(0.0), [0.0, 0.2, 1.0], [0.0, 4.0, 8.0])
    sc_flow = pwl(df["prev_amt_ratio_20d"].fillna(1.0), [0.8, 1.2, 2.0, 3.5], [-4.0, 4.0, 10.0, 14.0]) + pwl(df["sw2_prev_F_amt_share_2d_chg"].fillna(0.0), [-0.002, 0.0, 0.003, 0.008], [-4.0, 0.0, 5.0, 8.0])
    sc_burst = pwl(df["burst60_cat3"], [0.0, 1.5, 3.0, 8.0], [-10.0, 2.0, 8.0, 12.0]) + pwl(df["waves_10d_prev"].fillna(0.0), [0.0, 1.0, 2.0, 4.0], [0.0, 4.0, 8.0, 10.0])
    sc_demine = pwl(df["prev_lhb_lasa_buy_pct"].fillna(0.0), [0.0, 8.0, 16.0], [0.0, -2.0, -8.0])
    df["t3_score"] = sc_inst + sc_flow + sc_burst + sc_demine

    # Raw 20cm mild-open base pool for selection_alpha
    base_m = hyg20 & (df["open_ret"].between(-0.02, 0.05))
    base_sim_cache = {}
    for hm in ("t1_close", "t3_close", "t5_close", "ma5_trail"):
        # Vectorized fast base for t1/t3/t5, exact sim for ma5_trail
        b_cands = df.loc[base_m, ["dt", "c6"]].sample(frac=1.0, random_state=42) if hm == "ma5_trail" else df.loc[base_m, ["dt", "c6"]]
        if hm == "ma5_trail":
            # Compute ma5_trail on 20cm hyg20 subset of max 60/day or full inst_pool? Actually full base_m is ~100k rows; batch_simulate takes ~3s
            pass
    # Let's compute exact base_day_mean using batch_simulate on hyg20 & open_ret[-0.02, 0.05] & prev_amt_20d_mean>=3.0 (institutional 20cm base!)
    base_inst_m = hyg20 & (df["prev_amt_20d_mean"].fillna(0.0) >= 3.0) & (df["open_ret"].between(-0.02, 0.05))
    base_cands = df.loc[base_inst_m, ["dt", "c6"]].copy()

    variants = {
        "V1_burst_money_open_m2p5": inst_pool & money_in & no_climax & (df["burst60_cat3"] >= 2.0) & (df["open_ret"].between(-0.02, 0.05)),
        "V2_burst_money_open_p1p5": inst_pool & money_in & no_climax & (df["burst60_cat3"] >= 2.0) & (df["open_ret"].between(0.01, 0.05)),
        "V3_multiwave_spiral_m2p5": inst_pool & money_in & no_climax & (df["burst60_cat3"] >= 2.0) & (df["waves_10d_prev"] >= 1.0) & (df["open_ret"].between(-0.02, 0.05)),
        "V4_multiwave_spiral_p1p5": inst_pool & money_in & no_climax & (df["burst60_cat3"] >= 2.0) & (df["waves_10d_prev"] >= 1.0) & (df["open_ret"].between(0.01, 0.05)),
        "V5_pwl_top_m2p5": inst_pool & money_in & no_climax & (df["burst60_cat3"] >= 1.5) & (df["t3_score"] >= 24.0) & (df["open_ret"].between(-0.02, 0.05)),
    }

    print(f"Base inst 20cm rows in DEV_2025: {len(base_cands)}")
    for hm in ("t1_close", "t3_close", "t5_close", "ma5_trail"):
        bsim = batch_simulate(base_cands, idx_map, mode=hm, max_hold=10)
        bmean = bsim.groupby("dt")["ret_030"].mean()
        print(f"\n--- Horizon: {hm} (DEV_2025 base={bmean.mean()*100:.2f}%) ---")
        for vn, vm in variants.items():
            vc = df.loc[vm, ["dt", "c6", "t3_score", "prev_stk_amt_mkt_bps"]].copy()
            vsim = batch_simulate(vc, idx_map, mode=hm, max_hold=10)
            if vsim.empty:
                print(f"  {vn}: EMPTY")
                continue
            vslot = select_single_slot(vsim, "t3_score", "prev_stk_amt_mkt_bps")
            ev30 = eval_dual_epochs(vsim, vslot, bmean, cal_dates, c300_ret, "ret_030", "mtm_030")
            ev80 = eval_dual_epochs(vsim, vslot, bmean, cal_dates, c300_ret, "ret_080", "mtm_080")
            d25, s25 = ev30["daily_ew"]["DEV_2025"], ev30["slot"]["DEV_2025"]
            d80 = ev80["daily_ew"]["DEV_2025"]
            print(f"  {vn:26s} | n={d25['n_signals']:4d} ew30={d25['mean_pct']:+.2f}% (ex3={d25['ex3_pct']}, sel={d25['sel_alpha_pp']:+.2f}pp, 80bps={d80['mean_pct']:+.2f}%) | slot n={s25['n']:3d} mean={s25['mean_pct']:+.2f}% ex3={s25['ex3_pct']} csi_ex={s25['excess_pp']:+.1f}pp")


if __name__ == "__main__":
    main()
