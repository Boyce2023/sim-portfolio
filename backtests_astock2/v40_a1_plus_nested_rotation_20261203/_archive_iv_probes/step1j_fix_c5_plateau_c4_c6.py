#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1j_fix_c5_plateau_c4_c6.py — Diagnose C4/C5 9-grid plateau & Entry/Exit on IS+VAL_EX924."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

W10 = Path(__file__).resolve().parent
W8 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")
sys.path.insert(0, str(W10))
sys.path.insert(0, str(W8))

from w10_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    load_parquet_sharded, load_px_hub, pwl, slice_d15_metrics,
)
from w10_sim_engine import build_w10_queue, eval_exit_paired_diff, run_w10_sim
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst
from _w8_atomic_scorers import compute_pure_atomic_components

ANCHORS_IV = [
    "2021-01-04", "2021-05-06", "2021-09-01", "2022-01-04", "2022-05-05", "2022-09-01",
    "2023-01-03", "2023-05-04", "2023-09-01", "2024-01-02", "2024-05-06", "2024-09-02",
]


def check_full_iv(px, df, sc, thr, h_arr, br_arr, tie, rcnt, ex_cfg, bg=None):
    qd = build_w10_queue(df, px, sc, thr - 2.0, h_arr, br_arr, tie_arr=tie, res_cnt_arr=rcnt, end_cutoff=VAL_HI)
    r0 = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr, ex_cfg, True, -2.0, 4.5, branch_gaps=bg)
    mi, mv, ma = slice_d15_metrics(r0, IS_LO, IS_HI, False), slice_d15_metrics(r0, VAL_LO, VAL_HI, True), slice_d15_metrics(r0, IS_LO, VAL_HI, True)
    gm = [slice_d15_metrics(run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr + dt, ex_cfg, True, -2.0, 4.5, branch_gaps=bg, hold_mult=hm), IS_LO, VAL_HI, True)["mult"] for hm in (0.8, 1.0, 1.2) for dt in (-1.0, 0.0, 1.0)]
    am = [slice_d15_metrics(run_w10_sim(px, qd, sd, VAL_HI, 30.0, thr, ex_cfg, True, -2.0, 4.5, branch_gaps=bg), sd, VAL_HI, True)["mult"] for sd in ANCHORS_IV]
    return mi["mult"], mv["mult"], ma["mult"], ma["ex3_mult"], ma["mdd_pct"], ma["n"], round(float(np.median(gm)), 2), round(float(np.min(gm)), 2), round(float(np.median(am)), 2), gm


def main() -> None:
    px = load_px_hub("2025-06-30")
    c300, _, idx20 = build_causal_indices(px)
    reg_dual = hyst(gt_ma(c300, 60) | gt_ma(idx20, 60), 3, 3) & (
        gt_ma(c300, 10) | gt_ma(idx20, 10) | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0)
    )
    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    ds = df["date"].astype(str).to_numpy()
    reg_d = reg_dual[np.array([px["d2i"][d] for d in ds], dtype=np.int32)]
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    y10, gap, in_w8 = fwd["fwd_10d"].to_numpy(float), fwd["gap_pct"].to_numpy(float), _a("in_w8") == 1
    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa, lasa5, fc, abps = _a("lhb_lasa_buy_pct"), _a("lhb_lasa_5d_max"), _a("fund_cnt"), _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    sw_r20, sw_dd, b180, rt20 = _a("sw2_pct_r20", 0.5), _a("sw2_dd120"), _a("brk_180d"), _a("real_turn_20d", 99.0)
    d60, d20, r60, fyl = _a("dist_ma60"), _a("dist_ma20"), _a("ret_60d"), _a("fund_yoy_log")
    c3_dd, ew_dd, ret = _a("csi300_dd120"), _a("ew_dd20"), _a("ret")
    tie_ortho = b180 - 0.05 * rt20
    rot_elig = safe & reg_d & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0) & (abps <= 40.0) & (d20 >= -0.01) & (d60 <= 0.22) & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)

    sc_rot_v10 = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(d60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0]) + inst_bonus * 0.7 + demine, -1e9,
    )
    # Clean Tidy ROT + simplified demine, centered to match rot_v10
    sc_rot_tidy = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.65, 1.00], [0.0, 10.0, 12.0])
        + pwl(-sw_dd, [0.0, 0.12, 0.24], [0.0, 10.0, 15.0])
        + pwl(b180, [0.84, 0.96, 1.00], [0.0, 17.0, 22.0])
        + pwl(rt20, [1.5, 5.5, 7.5], [21.0, 6.0, -4.0])
        + pwl(d60, [0.00, 0.14, 0.22], [16.0, 6.0, -2.0])
        + pwl(fyl, [-0.2, 0.2, 1.0], [0.0, 5.0, 8.0])
        + pwl(-c3_dd, [0.0, 0.12], [5.0, 13.0]) + inst_bonus * 0.7 + demine, -1e9,
    )

    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol, sc_us, sc_sg, sc_pb, sc_ign = [np.where(in_w8, comp8[k] + off, -1e9) for k, off in [("sc_pol", -22.0), ("sc_us", -10.0), ("sc_sg", 0.0), ("sc_pb", -12.0), ("sc_ign", 38.0)]]
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    # Check C4 Tidy with aligned offset
    print("=== [1. C4_Tidy Aligned Offset Check] ===")
    for roff4 in (1.0, 3.0, 5.0):
        s4 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_tidy + roff4]); i4 = np.argmax(s4, axis=0)
        br4 = np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i4], object); h4 = np.array([[15,20,10,10,5,10][k] for k in i4], np.int16)
        r = check_full_iv(px, df, s4[i4, np.arange(len(df))], 93.96, h4, br4, tie_ortho, None, ex_c0)
        print(f"  C4_Tidy(rt+{roff4:.0f}): IS={r[0]:5.2f}x VAL={r[1]:5.2f}x IV={r[2]:5.2f}x(ex3={r[3]:4.2f}x,mdd={r[4]:5.1f}%,n={r[5]:2d}) | 9g_med={r[6]:5.2f}x(min={r[7]:4.2f}x) | 12a_med={r[8]:4.2f}x")

    # Check why C5 9-grid dropped: print gentle resonance near >= 92.5 and near >= 93.0 at thr=94.0..95.0 vs pure re-rank!
    print("\n=== [2. C5 Resonance High-Plateau Search (r-3 & r-2)] ===")
    for roff in (-3.0, -2.0):
        s2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 + roff]); i2 = np.argmax(s2, axis=0)
        sc_b = s2[i2, np.arange(len(df))]; br_b = np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i2], object); h_b = np.array([[15,20,10,10,5,10][k] for k in i2], np.int16)
        rcnt = ((s2 >= 86.0).sum(axis=0) >= 2).astype(int) + ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int) + ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(int) + ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
        for nm, bn, th in [
            ("PureRerank(thr=93.96,+2/+4 on >=93.96)", np.where((sc_b >= 93.96) & (rcnt >= 3), 4.0, np.where((sc_b >= 93.96) & (rcnt == 2), 2.0, 0.0)), 93.96),
            ("Gate92(+2/+4)_thr94.2", np.where((sc_b >= 92.0) & (rcnt >= 3), 4.0, np.where((sc_b >= 92.0) & (rcnt == 2), 2.0, 0.0)), 94.2),
            ("Gate92(+2/+4)_thr94.5", np.where((sc_b >= 92.0) & (rcnt >= 3), 4.0, np.where((sc_b >= 92.0) & (rcnt == 2), 2.0, 0.0)), 94.5),
            ("Gate92(+3/+6)_thr95.0", np.where((sc_b >= 92.0) & (rcnt >= 3), 6.0, np.where((sc_b >= 92.0) & (rcnt == 2), 3.0, 0.0)), 95.0),
            ("Gate92(+3/+6)_thr95.5", np.where((sc_b >= 92.0) & (rcnt >= 3), 6.0, np.where((sc_b >= 92.0) & (rcnt == 2), 3.0, 0.0)), 95.5),
        ]:
            scu = np.where(sc_b > -1e8, sc_b + bn, -1e9)
            ok_i, ok_v = (scu >= th) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10), (scu >= th) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
            di = pd.Series(y10[ok_i]).groupby(ds[ok_i]).mean().mean()*100.0; dv = pd.Series(y10[ok_v]).groupby(ds[ok_v]).mean().mean()*100.0
            r = check_full_iv(px, df, scu, th, h_b, br_b, tie_ortho, rcnt, ex_c0)
            print(f"  r{roff:+.0f} {nm:38s}: DEW=({di:+.2f}%/{dv:+.2f}%) | IS={r[0]:5.2f}x VAL={r[1]:5.2f}x IV={r[2]:5.2f}x(ex3={r[3]:4.2f}x,mdd={r[4]:5.1f}%,n={r[5]:2d}) | 9g={r[6]:5.2f}x(min={r[7]:4.2f}x) 12a={r[8]:4.2f}x")

    # Check Entry & Exit on PureRerank (or best plateau C5) AND on C2(r-3)
    print("\n=== [3. Entry + Exit on C5_Best & C2(r-3)] ===")
    s2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 - 3.0]); i2 = np.argmax(s2, axis=0)
    sc_b = s2[i2, np.arange(len(df))]; br_b = np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i2], object); h_b = np.array([[15,20,10,10,5,10][k] for k in i2], np.int16)
    rcnt = ((s2 >= 86.0).sum(axis=0) >= 2).astype(int) + ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int) + ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(int) + ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
    sc_pr = np.where(sc_b > -1e8, sc_b + np.where((sc_b >= 93.96) & (rcnt >= 3), 4.0, np.where((sc_b >= 93.96) & (rcnt == 2), 2.0, 0.0)), -1e9)
    bg_sweet = {"POL":(-2.0,5.0),"US":(-2.0,5.0),"SG":(-2.0,5.0),"IGN":(-2.0,5.0),"PB":(-2.0,3.5),"ROT":(-2.0,3.0)}
    for lbl, scu, th, exu, bgu in [
        ("C2(r-3) Orig", sc_b, 93.96, ex_c0, None),
        ("C2(r-3) Thick20_dd9", sc_b, 93.96, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":0.20,"harv_dd":0.09}, None),
        ("C2(r-3) Sweet+Thick20_dd9", sc_b, 93.96, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":0.20,"harv_dd":0.09}, bg_sweet),
        ("C5_PR(r-3) Orig", sc_pr, 93.96, ex_c0, None),
        ("C5_PR(r-3) Thick20_dd9", sc_pr, 93.96, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":0.20,"harv_dd":0.09}, None),
        ("C5_PR(r-3) Sweet+Thick20_dd9", sc_pr, 93.96, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":0.20,"harv_dd":0.09}, bg_sweet),
        ("C5_PR(r-3) Sweet+Thick20+EC(-6.5,2d)", sc_pr, 93.96, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":0.20,"harv_dd":0.09,"early_cut_days":2,"early_cut_ret":-0.065}, bg_sweet),
    ]:
        r = check_full_iv(px, df, scu, th, h_b, br_b, tie_ortho, rcnt, exu, bgu)
        print(f"  {lbl:36s}: IS={r[0]:5.2f}x VAL={r[1]:5.2f}x IV={r[2]:5.2f}x(ex3={r[3]:4.2f}x,mdd={r[4]:5.1f}%,n={r[5]:2d}) | 9g={r[6]:5.2f}x(min={r[7]:4.2f}x) 12a={r[8]:4.2f}x")


if __name__ == "__main__":
    main()