#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5f_pure_ridge_cascade_is.py — Clean Two-Stage Evaluation inside W2>=82/85 + G16 in IS (<=2023-12-31).
Tests:
  1. Pure OOF Ridge inside W2>=82 (trained on stock+sector+alt orthogonal vectors, NO macro quirks).
  2. Surgical Mine Vetoes (v33_clx_mine, alt_xq_crowd_trap, d6_rzyezb_pct) + OOF Ridge Gate.
  3. Primary rank by sc_w2 vs blended sc_final, across EOD & T+1 Open & High-WR Exit Trees.
STRICT LOCK: IS ONLY (<= 2023-12-31). Zero VAL, Zero VAULT, Zero yfinance (D12).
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

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro


# Curated 16 Strictly Orthogonal Cross-Strategy Stock/Sector/Alt Vectors (verified 3/3 consistent inside W2>=75/83 in IS!)
COND_VEC_16 = [
    # Wave-1 Quality & Real Divergence
    "d1_m_trend_monster",
    "d1_pk_tot_open_cnt",
    "d1_wave_len_days",
    "vec_cs_d1_wave_gain",
    # Pullback Structure & Slope
    "d2_amp_ratio",
    "d2_vol_shrink_slope",
    "d2_lsh_t",
    # V3.3 Sector Washout & Climax/Overhang Traps
    "v33_sw2_dd120",
    "v33_clx_mine",
    "v33_pos180",
    # LHB Inst & Alt-Data Anti-Drift
    "d3_org_in_eod",
    "alt_fh_broker_cs_pct",
    "alt_fh_heat_20d_z",
    "alt_xq_crowd_trap",
    "vec_cs_alt_xq_surge_5v60",
    # Policy / Market Micro Liquidity & Leverage Overhang
    "v33_etf22_amt_spike",
    "d6_rzyezb_pct",
    "d4_kpl_w1_plate_zt_t",
]


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    assert df_is["date"].max() <= "2023-12-31"
    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["sc_w2"], _ = compute_w2_14f_pro(df_is)

    m75 = (
        (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180)
        & (df_is["d8_mkt_ew_ret_5d"] > -0.03) & (df_is["d8_mkt_zhaban_rate_t"] < 0.36) & (df_is["sc_w2"] >= 75)
    )
    sub75 = df_is[m75].copy().reset_index(drop=True)

    # Check max pairwise Spearman |r| among COND_VEC_16 in IS
    X_chk = sub75[COND_VEC_16].apply(pd.to_numeric, errors="coerce").fillna(0.0).corr(method="spearman").to_numpy()
    np.fill_diagonal(X_chk, 0.0)
    print(f"COND_VEC_18 max |Spearman corr| in IS = {float(np.nanmax(np.abs(X_chk))):.4f}")

    # 3-Fold OOF Ridge inside W2>=75
    Xc = sub75[COND_VEC_16].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y12 = (1.0 + sub75["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y15 = (1.0 + sub75["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    ysp = (1.0 + sub75["r4_SPL716D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y_dual = 0.45 * np.clip(y12 * 10.0, -1.5, 2.0) + 0.35 * ((y12 > 0).astype(float) - 0.40) + 0.20 * np.clip(y15 * 10.0, -1.5, 2.0)
    yr_a = sub75["date"].str[:4].to_numpy()

    oof_c = np.zeros(len(sub75), dtype=np.float64)
    alpha = 250.0
    for vm in (yr_a <= "2021", yr_a == "2022", yr_a == "2023"):
        tm = ~vm
        mu = np.nanmean(Xc[tm], axis=0)
        sd = np.where(np.nanstd(Xc[tm], axis=0) > 1e-8, np.nanstd(Xc[tm], axis=0), 1.0)
        Xtr = np.clip(np.nan_to_num((Xc[tm] - mu) / sd, nan=0.0), -3.0, 3.0)
        Xva = np.clip(np.nan_to_num((Xc[vm] - mu) / sd, nan=0.0), -3.0, 3.0)
        yt = np.nan_to_num(y_dual[tm] - np.nanmean(y_dual[tm]), nan=0.0)
        beta = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ yt)
        oof_c[vm] = Xva @ beta

    mu_all = np.nanmean(Xc, axis=0)
    sd_all = np.where(np.nanstd(Xc, axis=0) > 1e-8, np.nanstd(Xc, axis=0), 1.0)
    X_az = np.clip(np.nan_to_num((Xc - mu_all) / sd_all, nan=0.0), -3.0, 3.0)
    beta_all = np.linalg.solve(X_az.T @ X_az + alpha * np.eye(X_az.shape[1]), X_az.T @ np.nan_to_num(y_dual - np.nanmean(y_dual), nan=0.0))

    print("\n=== COND_VEC_18 Ridge Betas (IS Full) ===")
    for fn, b in sorted(zip(COND_VEC_16, beta_all), key=lambda x: -abs(x[1])):
        print(f"  {fn:28s}: {b:+.5f}")

    sub75["ridge_z"] = (oof_c - np.median(oof_c)) / max(np.std(oof_c), 1e-9)
    sub75["sc_blend"] = np.clip(sub75["sc_w2"] + 4.0 * np.clip(sub75["ridge_z"], -2.0, 2.0), 0.0, 100.0)

    # Check Ridge OOF quantiles specifically INSIDE W2 >= 85 (n=248) and W2 >= 82 (n=434)
    for cut in (85.0, 82.0):
        s_c = sub75[sub75["sc_w2"] >= cut].copy()
        print(f"\n=== Inside W2 >= {int(cut)} (n={len(s_c)}) by ridge_z Quartiles (TP12D5 / TP15D7 / SPL716D5) ===")
        qs = np.nanpercentile(s_c["ridge_z"].to_numpy(float), [0, 25, 50, 75, 100])
        for k in range(4):
            m = (s_c["ridge_z"] >= qs[k]) & (s_c["ridge_z"] <= qs[k+1] + 1e-9 if k == 3 else s_c["ridge_z"] < qs[k+1])
            g = s_c[m]
            r12 = (1.0 + g["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
            r15 = (1.0 + g["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
            rsp = (1.0 + g["r4_SPL716D5_ret"].to_numpy(float)) * 0.997 - 1.0
            print(f"  Q{k+1} (n={len(g):3d}): TP12 wr={(r12>0).mean()*100:4.1f}% mean={r12.mean()*100:+5.2f}% med={np.median(r12)*100:+5.2f}% | TP15 wr={(r15>0).mean()*100:4.1f}% mean={r15.mean()*100:+5.2f}% | SPL716 wr={(rsp>0).mean()*100:4.1f}% mean={rsp.mean()*100:+5.2f}%")

    # Test clean S1 strategies in IS (EOD)
    print("\n=== IS S1 Portfolio PK (EOD, 30 bps): Stage-1 W2 + Stage-2 Mine/Ridge Gate ===")
    no_mine = (sub75["v33_clx_mine"] < 0.5) & (sub75["alt_xq_crowd_trap"] < 0.5)
    configs = [
        ("Base_W2>=85", sub75["sc_w2"] >= 85, "sc_w2"),
        ("W2>=85_noMine", (sub75["sc_w2"] >= 85) & no_mine, "sc_w2"),
        ("W2>=85_ridge>-0.5", (sub75["sc_w2"] >= 85) & no_mine & (sub75["ridge_z"] >= -0.5), "sc_w2"),
        ("W2>=85_ridge>0.0", (sub75["sc_w2"] >= 85) & no_mine & (sub75["ridge_z"] >= 0.0), "sc_w2"),
        ("W2>=85_rkBlend", (sub75["sc_w2"] >= 85) & no_mine & (sub75["ridge_z"] >= -0.5), "sc_blend"),
        ("W2>=83_ridge>0.3", (sub75["sc_w2"] >= 83) & no_mine & (sub75["ridge_z"] >= 0.3), "sc_blend"),
        ("W2>=82_ridge>0.5", (sub75["sc_w2"] >= 82) & no_mine & (sub75["ridge_z"] >= 0.5), "sc_blend"),
        ("Blend>=87_W2>=82", (sub75["sc_w2"] >= 82) & no_mine & (sub75["sc_blend"] >= 87.0), "sc_blend"),
        ("Blend>=88_W2>=82", (sub75["sc_w2"] >= 82) & no_mine & (sub75["sc_blend"] >= 88.0), "sc_blend"),
    ]
    for lbl, m, rk in configs:
        pt = sub75[m]
        for ex_l, rc, ec in [
            ("TP15D7", "r4_TP15D7_ret", "r4_TP15D7_ex"),
            ("TP12D5", "r4_TP12D5_ret", "r4_TP12D5_ex"),
            ("BE715D5", "r4_BE715D5_ret", "r4_BE715D5_ex"),
            ("SPL716D5", "r4_SPL716D5_ret", "r4_SPL716D5_ex"),
            ("SPL818D5", "r4_SPL818D5_ret", "r4_SPL818D5_ex"),
        ]:
            ev = eval_d15_modern(pt, rc, ec, rk, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            c30 = ev["IS_20_23"]["costs"].get("30bps", {})
            s1 = c30.get("s1", {})
            if s1.get("n", 0) >= 20:
                print(f"  {lbl:20s} | {ex_l:8s} | cand={len(pt):3d} S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}% | ew_wr={c30['ew_wr_pct']:4.1f}%")

    # Also test T+1 Open (T1O) on same clean configs!
    print("\n=== IS S1 Portfolio PK (T+1 09:25 Open, 30 bps) ===")
    sub_t1 = sub75[(sub75["sc_w2"] >= 82) & (sub75["can_t1o"] == 1) & (sub75["true_veto_t1"] == 0)].copy().reset_index(drop=True)
    sub_t1["buy_ti_hub"] = sub_t1["ti_hub"] + 1
    sub_t1 = simulate_exits_batch(
        sh, sub_t1,
        [
            ("t1_TP15D7", "X_TP_STALL_15_7", None),
            ("t1_TP12D5", "X_TP_STALL_12_5", None),
            ("t1_BE715D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
            ("t1_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ],
        is_eod=False,
    )
    no_mine_t1 = (sub_t1["v33_clx_mine"] < 0.5) & (sub_t1["alt_xq_crowd_trap"] < 0.5)
    t1_configs = [
        ("T1O_Base_W2>=85", sub_t1["sc_w2"] >= 85, "sc_w2"),
        ("T1O_W2>=85_r>-0.5", (sub_t1["sc_w2"] >= 85) & no_mine_t1 & (sub_t1["ridge_z"] >= -0.5), "sc_w2"),
        ("T1O_W2>=85_r>0.0", (sub_t1["sc_w2"] >= 85) & no_mine_t1 & (sub_t1["ridge_z"] >= 0.0), "sc_w2"),
        ("T1O_W2>=85_r>-0.5_etf", (sub_t1["sc_w2"] >= 85) & no_mine_t1 & (sub_t1["ridge_z"] >= -0.5) & (sub_t1["t1o_rd50_etf_ex1000"] >= -0.005), "sc_w2"),
        ("T1O_Blend>=87_W2>=82", (sub_t1["sc_w2"] >= 82) & no_mine_t1 & (sub_t1["sc_blend"] >= 87.0), "sc_blend"),
        ("T1O_W2>=83_r>0.3", (sub_t1["sc_w2"] >= 83) & no_mine_t1 & (sub_t1["ridge_z"] >= 0.3), "sc_blend"),
    ]
    for lbl, m, rk in t1_configs:
        pt = sub_t1[m]
        for ex_l in ("t1_TP15D7", "t1_TP12D5", "t1_BE715D5", "t1_SPL716D5"):
            ev = eval_d15_modern(pt, f"{ex_l}_ret", f"{ex_l}_ex", rk, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            s1 = ev["IS_20_23"]["costs"].get("30bps", {}).get("s1", {})
            if s1.get("n", 0) >= 20:
                print(f"  {lbl:24s} | {ex_l:11s} | S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}%")

    # Save COND_VEC_18 Ridge spec
    spec_18 = {
        "features": COND_VEC_16,
        "mu": [round(float(x), 6) for x in mu_all],
        "sd": [round(float(x), 6) for x in sd_all],
        "beta": [round(float(x), 6) for x in beta_all],
        "med_oof": float(np.median(oof_c)),
        "sd_oof": float(np.std(oof_c)),
        "alpha": alpha,
    }
    (CACHE_DIR / "cond18_ridge_spec_is.json").write_text(json.dumps(spec_18, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R5f Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
