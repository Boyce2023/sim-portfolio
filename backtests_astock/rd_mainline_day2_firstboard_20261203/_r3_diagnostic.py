#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""R3 Diagnostic (strictly <= 2025-06-30, ZERO VAULT!): audit why 20CM_HIT_ZT decayed in VAL & check seal predictors in IS."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import step3a_r1_to_r3_and_val_chk as s3a


def main():
    df_tr = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_230plus.parquet")
    df_25h1 = df_full[(df_full["buy_date"] >= "2025-01-01") & (df_full["buy_date"] <= "2025-06-30")].copy()
    del df_full
    df = pd.concat([df_tr[df_tr["buy_date"] <= "2024-12-31"], df_25h1], ignore_index=True)
    del df_tr, df_25h1

    # 1. R3 VAL Decay Audit on 20CM_HIT_ZT R1/R3 pillars
    p20 = df[(df["is_20cm"] == 1) & df["buy_touch_zt"]].copy()
    is_m = p20["buy_date"] <= "2023-12-31"
    val_m = (p20["buy_date"] >= "2024-01-01") & (~((p20["buy_date"] >= "2024-09-24") & (p20["buy_date"] <= "2024-10-10")))
    y = p20["r_touch_ztext"].to_numpy(float) - 0.0050  # 80bps

    print("=== [R3 Audit: 20CM_HIT_ZT Pillar Stability IS vs VAL_EX924] ===")
    conds = [
        ("best_sub_t4_nb>=65", p20["best_sub_t4_nb"] >= 65),
        ("any_bcn08==1", p20["any_bcn08"] == 1),
        ("best_sub_bcn08_net>=1", p20["best_sub_bcn08_net"] >= 1.0),
        ("any_q1==1", p20["any_q1"] == 1),
        ("best_sub_sp>=1.2", p20["best_sub_sp"] >= 1.2),
        ("reg_leader_turnover>=0.5", p20["reg_leader_turnover_20d"] >= 0.5),
        ("t_pion_yizi_0925==0", p20["t_pion_yizi_0925"] == 0),
        ("zt_cnt_120d==0", p20["zt_cnt_120d"] == 0),
        ("dist_ma5<=0.03", p20["dist_ma5"] <= 0.03),
        ("pos_20d_box<=0.70", p20["pos_20d_box"] <= 0.70),
        ("ix_rel_lag_5d>=0", p20["ix_rel_lag_5d"] >= 0.0),
        ("lhb_quant_net_yi>0", p20["lhb_quant_net_yi"].fillna(0) > 0),
        ("lhb_youzi_3d_sum<=0", p20["lhb_youzi_3d_sum"].fillna(0) <= 0),
        ("t_is_friday==1", p20["t_is_friday"] == 1),
        ("ml_t4_1d_chg<=10", p20["ml_t4_1d_chg"] <= 10.0),
        ("prev_any_brk==1", p20["prev_any_brk"] == 1),
        ("ih_top3_streak>=1", p20["ih_top3_streak"] >= 1),
        ("real_free_mcap<=50", p20["real_free_mcap_yi"].fillna(999) <= 50.0),
        ("buy_op_ret in [-2%,+6%]", (p20["buy_op_ret"] >= -0.02) & (p20["buy_op_ret"] <= 0.06)),
        ("amt_ratio_20d>=1.3", p20["amt_ratio_20d"] >= 1.3),
        ("sig_ret>=0.02", p20["ret"] >= 0.02),
    ]
    for nm, cm in conds:
        c = cm.to_numpy(bool)
        mi1, mi0 = is_m.to_numpy() & c, is_m.to_numpy() & (~c)
        mv1, mv0 = val_m.to_numpy() & c, val_m.to_numpy() & (~c)
        di = (np.nanmean(y[mi1]) - np.nanmean(y[mi0])) * 100 if mi1.sum() >= 5 and mi0.sum() >= 5 else np.nan
        dv = (np.nanmean(y[mv1]) - np.nanmean(y[mv0])) * 100 if mv1.sum() >= 5 and mv0.sum() >= 5 else np.nan
        print(f"  {nm:25s} | IS: n={int(mi1.sum()):4d} m={np.nanmean(y[mi1])*100:+5.2f}% diff={di:+5.2f}% | VAL: n={int(mv1.sum()):3d} m={np.nanmean(y[mv1])*100:+5.2f}% diff={dv:+5.2f}%")

    # 2. Seal-Rate + Return Predictors inside 10CM_HIT_ZT strictly on IS
    p10_is = df[(df["is_20cm"] == 0) & df["buy_touch_zt"] & (df["buy_date"] <= "2023-12-31")].copy()
    print(f"\n=== [IS 10CM_HIT_ZT (n={len(p10_is)}) Seal Rate & Return by Key Micro Features] ===")
    for nm, cm in [
        ("any_bcn08==1", p10_is["any_bcn08"] == 1),
        ("pos_20d_box<=0.60", p10_is["pos_20d_box"] <= 0.60),
        ("dist_ma5<=0.02", p10_is["dist_ma5"] <= 0.02),
        ("ret_5d<=0.05", p10_is["ret_5d"] <= 0.05),
        ("sig_ret>0.01 (T-1 green)", p10_is["ret"] > 0.01),
        ("sig_clv>=0.3", p10_is["clv"] >= 0.3),
        ("buy_op_ret in [-1%,+4%)", (p10_is["buy_op_ret"] >= -0.01) & (p10_is["buy_op_ret"] < 0.04)),
        ("real_free_mcap in [10,60]", (p10_is["real_free_mcap_yi"].fillna(0) >= 10) & (p10_is["real_free_mcap_yi"].fillna(999) <= 60)),
        ("amt_yi>=1.0", p10_is["amt_yi"] >= 1.0),
        ("t_pion_hiop<=2", p10_is["t_pion_hiop_0925"] <= 2),
        ("t_is_friday==1", p10_is["t_is_friday"] == 1),
        ("best_sub_t4_nb>=65 & no_brk", (p10_is["best_sub_t4_nb"] >= 65) & (p10_is["best_sub_nb_brk"] == 0)),
    ]:
        g = p10_is[cm]
        r = g["r_touch_ztext"].to_numpy(float) - 0.0050
        print(f"  {nm:28s}: n={len(g):5d}, seal={g['buy_is_zt'].mean()*100:5.1f}%, mean@80bps={r.mean()*100:+5.2f}%, wr={(r>0).mean()*100:4.1f}%")

    # 3. 20CM_EOD_D4C IS slices (checking mcap, amt, cl_ret, clv)
    e20_is = df[(df["is_20cm"] == 1) & df["eod_ok"] & (df["buy_date"] <= "2023-12-31")].copy()
    print(f"\n=== [IS 20CM_EOD_D4C Return by Liquidity & Intraday Strength] ===")
    for nm, cm in [
        ("amt_20d>=0.8 & close>=3.5", (e20_is["amt_20d_mean"] >= 0.8) & (e20_is["close"] >= 3.5)),
        ("cl_ret in [2%,8%) & clv>0.3", (e20_is["eod_cl_ret"] >= 0.02) & (e20_is["eod_cl_ret"] < 0.08) & (e20_is["eod_clv"] > 0.3)),
        ("cl_ret in [-1%,3%) & clv>0", (e20_is["eod_cl_ret"] >= -0.01) & (e20_is["eod_cl_ret"] < 0.03) & (e20_is["eod_clv"] > 0)),
        ("best_sub_t4_nb>=70 & dist_ma60<=0.05", (e20_is["best_sub_t4_nb"] >= 70) & (e20_is["dist_ma60"] <= 0.05) & (e20_is["amt_20d_mean"] >= 0.8)),
        ("bcn08==1 & dist_ma20<=0.05 & amt>=0.8", (e20_is["any_bcn08"] == 1) & (e20_is["dist_ma20"] <= 0.05) & (e20_is["amt_20d_mean"] >= 0.8)),
    ]:
        g = e20_is[cm]
        r = g["r_eod_d4c"].to_numpy(float)
        print(f"  {nm:38s}: n={len(g):5d}, d4c@30bps={r.mean()*100:+5.2f}%, wr={(r>0).mean()*100:4.1f}%")

if __name__ == "__main__":
    main()
