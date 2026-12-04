#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_is_anatomy_s2_w6b.py — Strictly IS-only (<= 2023-12-31) anatomy of winning S2 and W6B
binary primitives & pass-rate selectivity so pure equal-weight +1 rulesets capture true alpha.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

if str(W6B_DIR) not in sys.path:
    sys.path.insert(0, str(W6B_DIR))

from _wave6b_sim import precompute_swing_outcomes  # noqa: E402


def anatomy_s2_is() -> None:
    print("=== S2 IS-ONLY ANATOMY (<= 2023-12-31) ===", flush=True)
    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    is_df = df[(df["date"] <= "2023-12-31") & df["buyable_v3"].astype(bool) & np.isfinite(df["ret_10d_net"])].copy().reset_index(drop=True)
    is_df["yr"] = is_df["date"].str[:4]
    print(f"S2 IS rows={len(is_df):,}, base EW={is_df['ret_10d_net'].mean()*100:+.3f}%", flush=True)

    # Check single-feature binary conditional spreads & 3-year consistency across tighter thresholds
    cands = {
        "turn20_le_3": is_df["turn_20d_mean"] <= 3.0,
        "turn20_le_4": is_df["turn_20d_mean"] <= 4.0,
        "turn1_le_3": is_df["turn_pct"] <= 3.0,
        "turn1_le_5": is_df["turn_pct"] <= 5.0,
        "cap_top40": is_df["rfmv_mkt_pct"] >= 0.60,
        "cap_top50": is_df["rfmv_mkt_pct"] >= 0.50,
        "sw2_top10": (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 10),
        "sw2_top15": (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 15),
        "sw2_el_ge55": (is_df["valid_sw2"] > 0.5) & (is_df["sw2_el"] >= 0.55),
        "sw2_vol_up": (is_df["valid_sw2"] > 0.5) & (is_df["sw2_sh_ratio"] >= 1.10),
        "mr_rel5_ge1pct": is_df["mr_theme_rel_5d"].fillna(0.0) >= 0.01,
        "mr_bup_ge1": is_df["mr_F_big_core_up"].fillna(0.0) >= 1.0,
        "brk180_ge86": is_df["brk180"] >= 0.86,
        "brk180_ge90": is_df["brk180"] >= 0.90,
        "r1_ge_2pct": is_df["r1_col"] >= 0.02,
        "r1_ign_outp": (is_df["r1_col"] >= 0.02) & ((is_df["r1_col"] - is_df["mr_theme_r1"].fillna(0.0)) >= 0.01),
        "dd20_gt_neg8": is_df["dd_from_20d_high"] >= -0.08,
        "dist60_le_10": is_df["dist_ma60"] <= 0.10,
        "dist60_le_15": is_df["dist_ma60"] <= 0.15,
        "zt60_eq0": is_df["zt_cnt_60d"] == 0,
        "fh_sq_ge05": is_df["d11_fh_sweet_qoq"] >= 0.5,
        "fh_sq_ge08": is_df["d11_fh_sweet_qoq"] >= 0.8,
        "fh_qoq_le0": is_df["d11_fund_cnt_qoq"] <= 0.0,
        "fh_qoq_neg": is_df["d11_fund_cnt_qoq"] < 0.0,
        "pm_hold_ge1": is_df["d11_pm_hold"] >= 1.0,
        "pm_newface": is_df["d11_pm_newface_anti_old"] >= 0.5,
        "lhb_inst_pos": is_df["lhb_inst_to_amt"] > 0.02,
        "no_lhasa": is_df["lhb_lasa_fill"] < 0.12,
        "dead_sw2": is_df["dead_sw2"] > 0.5,
        "sc_orig_ge91": is_df["sc_orig"] >= 91.0,
    }
    print(f"  {'Feature':18s} | {'Freq':6s} | {'Mean1':7s} | {'Spread':7s} | {'Y21':7s} {'Y22':7s} {'Y23':7s} | {'3/3?':4s}")
    for nm, mk in cands.items():
        m = mk.to_numpy(bool)
        if m.sum() < 20 or (~m).sum() < 20:
            continue
        r = is_df["ret_10d_net"].to_numpy(float)
        m1 = r[m].mean() * 100.0
        sp = (r[m].mean() - r[~m].mean()) * 100.0
        ys = []
        for y in ("2021", "2022", "2023"):
            ym = is_df["yr"].to_numpy() == y
            if (ym & m).sum() >= 5 and (ym & ~m).sum() >= 5:
                ys.append((r[ym & m].mean() - r[ym & ~m].mean()) * 100.0)
            else:
                ys.append(np.nan)
        ok3 = sum(1 for v in ys if np.isfinite(v) and v > 0)
        print(f"  {nm:18s} | {m.mean():6.3f} | {m1:+6.2f}% | {sp:+6.2f} | {ys[0]:+6.2f} {ys[1]:+6.2f} {ys[2]:+6.2f} | {ok3}/3")

    # Compare sc_orig >= 91 subset on those features!
    print("\n  --- Inside sc_orig >= 85 (13,491 IS+VAL -> check IS only): ---")
    sub85 = is_df[is_df["sc_orig"] >= 85.0].copy()
    print(f"  sc_orig>=85 IS rows={len(sub85):,}, mean={sub85['ret_10d_net'].mean()*100:+.3f}%, sc_orig>=91 n={(sub85['sc_orig']>=91).sum()}, mean={sub85[sub85['sc_orig']>=91]['ret_10d_net'].mean()*100:+.3f}%")
    # What if we interact sw2_top15 with institutional + low_turn + anti-zt?
    # Look at intersection freq & mean
    combos = [
        ("cap50 & sw2_top15 & turn20<=3.5 & zt60==0 & fh_sq>=0.5",
         (is_df["rfmv_mkt_pct"] >= 0.50) & (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 15) & (is_df["turn_20d_mean"] <= 3.5) & (is_df["zt_cnt_60d"] == 0) & (is_df["d11_fh_sweet_qoq"] >= 0.5)),
        ("cap60 & sw2_top10 & turn20<=3.0 & dist60<=0.10 & fh_sq>=0.5",
         (is_df["rfmv_mkt_pct"] >= 0.60) & (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 10) & (is_df["turn_20d_mean"] <= 3.0) & (is_df["dist_ma60"] <= 0.10) & (is_df["d11_fh_sweet_qoq"] >= 0.5)),
        ("cap60 & sw2_top10 & turn1<=3.0 & zt60==0 & pm_hold>=1",
         (is_df["rfmv_mkt_pct"] >= 0.60) & (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 10) & (is_df["turn_pct"] <= 3.0) & (is_df["zt_cnt_60d"] == 0) & (is_df["d11_pm_hold"] >= 1.0)),
        ("sw2_top10 & mr_rel5>=1% & brk180>=0.86 & turn20<=4.0 & cap50 & no_lhasa",
         (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 10) & (is_df["mr_theme_rel_5d"].fillna(0) >= 0.01) & (is_df["brk180"] >= 0.86) & (is_df["turn_20d_mean"] <= 4.0) & (is_df["rfmv_mkt_pct"] >= 0.50) & (is_df["lhb_lasa_fill"] < 0.12)),
        ("cap60 & sw2_top15 & mr_rel5>=1% & turn20<=3.0 & zt60==0 & dist60<=0.10",
         (is_df["rfmv_mkt_pct"] >= 0.60) & (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 15) & (is_df["mr_theme_rel_5d"].fillna(0) >= 0.01) & (is_df["turn_20d_mean"] <= 3.0) & (is_df["zt_cnt_60d"] == 0) & (is_df["dist_ma60"] <= 0.10)),
        ("sw2_top10 & pm_hold>=1 & turn20<=3.0 & dist60<=0.10 & fh_qoq<=0",
         (is_df["valid_sw2"] > 0.5) & (is_df["sw2_rk_el"] <= 10) & (is_df["d11_pm_hold"] >= 1.0) & (is_df["turn_20d_mean"] <= 3.0) & (is_df["dist_ma60"] <= 0.10) & (is_df["d11_fund_cnt_qoq"] <= 0.0)),
    ]
    print("\n  --- IS Multi-Rule Intersections ---")
    r = is_df["ret_10d_net"].to_numpy(float)
    for cnm, cm in combos:
        m = cm.to_numpy(bool)
        if m.sum() == 0:
            continue
        nd = is_df.loc[m, "date"].nunique()
        ys = [r[(is_df["yr"].to_numpy() == y) & m].mean() * 100.0 if ((is_df["yr"].to_numpy() == y) & m).any() else np.nan for y in ("2021", "2022", "2023")]
        print(f"  {cnm:64s} | n={m.sum():4d} days={nd:3d} mean={r[m].mean()*100:+5.2f}% | yrs=[{ys[0]:+.2f}, {ys[1]:+.2f}, {ys[2]:+.2f}]")


def anatomy_w6b_is() -> None:
    print("\n=== W6B IS-ONLY ANATOMY (<= 2023-12-31, MODE_B) ===", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    is_df = pool.loc[is_m].reset_index(drop=True)
    is_fw = fwd.loc[is_m].reset_index(drop=True)
    oc = precompute_swing_outcomes(is_df, is_fw, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    r = np.where(oc["ok"].to_numpy(bool), (1.0 + oc["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ok = np.isfinite(r)
    is_df = is_df.loc[ok].reset_index(drop=True)
    r = r[ok]
    yrs = is_df["sig_date"].astype(str).str[:4].to_numpy()

    i20 = is_df["is_20cm"].to_numpy(int) == 1
    lm = np.where(i20, 0.20, 0.10)
    d60 = is_df["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(i20, 0.08, 0.0)
    pt = is_df["prev_turn"].fillna(4.0).to_numpy(float) / np.where(i20, 1.4, 1.0)
    rt = is_df["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(i20, 1.45, 1.0)
    cl1 = is_df["t1_cl_ret"].fillna(0.0).to_numpy(float) / lm
    op2 = is_df["t2_op_ret"].fillna(0.0).to_numpy(float) / lm

    print(f"W6B IS rows (ok)={len(is_df):,}, base EW={r.mean()*100:+.3f}%", flush=True)
    cands = {
        "d60_le_08": d60 <= 0.08,
        "d60_le_12": d60 <= 0.12,
        "pt_le_35": pt <= 3.5,
        "pt_le_45": pt <= 4.5,
        "rt_le_10": rt <= 10.0,
        "rt_le_13": rt <= 13.0,
        "no_t1_zt": is_df["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5,
        "cl1_le_40": cl1 <= 0.40,
        "cl1_sweet_n2_6": (cl1 >= -0.20) & (cl1 <= 0.60),
        "op2_le_20": op2 <= 0.20,
        "op2_sweet": (op2 >= -0.25) & (op2 <= 0.35),
        "seal_le_08": is_df["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 0.80,
        "seal_le_10": is_df["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.00,
        "lasa_le_8": is_df["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 8.0,
        "sp1_ge_40": is_df["t2_bsub_sp1"].fillna(0.3).to_numpy(float) >= 0.40,
        "extzt_ge_03": is_df["t2_dual_ext_zt_sh"].fillna(0.0).to_numpy(float) >= 0.03,
        "bcn_ge_05": is_df["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05,
        "lhb_thm_pos": is_df["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0,
        "scis_t4_ge50": is_df["t2_scis_t4"].fillna(50.0).to_numpy(float) >= 52.0,
        "pm_ge_1": is_df["top50_pm_cnt"].fillna(0.0).to_numpy(float) >= 1.0,
        "fh_pct_ge_1": is_df["fund_hold_pct_float"].fillna(0.0).to_numpy(float) >= 1.0,
        "mkt_up_ge_45": is_df["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.45,
        "mkt_amt_ge_105": is_df["mkt_amt_surge_20d"].fillna(1.0).to_numpy(float) >= 1.05,
        "no_brk": np.maximum(is_df["t2_dual_trans_12_brk"].fillna(0.0), is_df["t2_bsub_brk"].fillna(0.0)).to_numpy(float) < 0.5,
        "no_ma_align": is_df["ma_bull_align"].fillna(0.0).to_numpy(float) < 0.5,
        "ret20_le_08": is_df["ret_20d_ex_t0"].fillna(0.1).to_numpy(float) <= 0.08,
    }
    print(f"  {'Feature':18s} | {'Freq':6s} | {'Mean1':7s} | {'Spread':7s} | {'Y21':7s} {'Y22':7s} {'Y23':7s} | {'3/3?':4s}")
    for nm, m in cands.items():
        m1 = r[m].mean() * 100.0
        sp = (r[m].mean() - r[~m].mean()) * 100.0
        ys = [(r[(yrs == y) & m].mean() - r[(yrs == y) & ~m].mean()) * 100.0 if ((yrs == y) & m).sum() >= 5 else np.nan for y in ("2021", "2022", "2023")]
        ok3 = sum(1 for v in ys if np.isfinite(v) and v > 0)
        print(f"  {nm:18s} | {m.mean():6.3f} | {m1:+6.2f}% | {sp:+6.2f} | {ys[0]:+6.2f} {ys[1]:+6.2f} {ys[2]:+6.2f} | {ok3}/3")

    # Compare against original W6B score >= 59 in IS
    from _wave6b_scorecard import compute_wave6b_scorecard
    sc_orig_w6 = compute_wave6b_scorecard(is_df, {"buy_mode": "MODE_B", "w_wash": 1.0, "w_demine": 1.3})
    m59 = sc_orig_w6 >= 59.0
    print(f"\n  Orig W6B>=59 in IS: n={m59.sum()} ({m59.mean():.3f}), days={is_df.loc[m59, 'sig_date'].nunique()}, EW={r[m59].mean()*100:+.2f}%", flush=True)


if __name__ == "__main__":
    anatomy_s2_is()
    anatomy_w6b_is()
