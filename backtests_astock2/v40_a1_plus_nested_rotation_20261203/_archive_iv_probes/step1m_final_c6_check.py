#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1m_final_c6_check.py — Final IS+VAL audit for C6 Entry/Exit & 30x clean MC before freeze."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

W10 = Path(__file__).resolve().parent
W8 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")
sys.path.insert(0, str(W10))
sys.path.insert(0, str(W8))

from w10_common import CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO, load_parquet_sharded, load_px_hub, pwl, slice_d15_metrics
from w10_sim_engine import build_w10_queue, run_w10_sim
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst
from step1j_fix_c5_plateau_c4_c6 import check_full_iv
from _w8_atomic_scorers import compute_pure_atomic_components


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
    demine = pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0]) + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0]) + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    sw_r20, sw_dd, b180, rt20 = _a("sw2_pct_r20", 0.5), _a("sw2_dd120"), _a("brk_180d"), _a("real_turn_20d", 99.0)
    d60, d20, r60, fyl = _a("dist_ma60"), _a("dist_ma20"), _a("ret_60d"), _a("fund_yoy_log")
    c3_dd, ew_dd, ret, am20 = _a("csi300_dd120"), _a("ew_dd20"), _a("ret"), _a("stk_amt_vs_ma20")
    tie_ortho = b180 - 0.05 * rt20
    rot_elig = safe & reg_d & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0) & (abps <= 40.0) & (d20 >= -0.01) & (d60 <= 0.22) & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)

    sc_rot_v10 = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0]) + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0]) + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(d60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0]) + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0]) + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0]) + inst_bonus * 0.7 + demine, -1e9,
    )
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol, sc_us, sc_sg, sc_pb, sc_ign = [np.where(in_w8, comp8[k] + off, -1e9) for k, off in [("sc_pol", -22.0), ("sc_us", -10.0), ("sc_sg", 0.0), ("sc_pb", -12.0), ("sc_ign", 38.0)]]
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    s2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 - 3.0]); i2 = np.argmax(s2, axis=0)
    sc_b = s2[i2, np.arange(len(df))]; br_b = np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i2], object); h_b = np.array([[15,20,10,10,5,10][k] for k in i2], np.int16)
    rcnt = ((s2 >= 86.0).sum(axis=0) >= 2).astype(int) + ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int) + ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(int) + ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
    sc_c5 = np.where(sc_b > -1e8, sc_b + np.where((sc_b >= 92.0) & (rcnt >= 3), 6.0, np.where((sc_b >= 92.0) & (rcnt == 2), 3.0, 0.0)), -1e9)

    print("=== [1. Entry Crowding / Liquidity / Cat+4.8 checks] ===")
    for nm, extra_m, bg in [
        ("Orig[-2.0,+4.5]", np.ones(len(df), bool), {}),
        ("abps<=80", abps <= 80.0, {}),
        ("am20<=6.0", am20 <= 6.0, {}),
        ("Cat[-2.0,+5.0]/Pb[-2,+4.5]/Rot[-2,+4.0]", np.ones(len(df), bool), {"POL":(-2.0,5.0),"US":(-2.0,5.0),"SG":(-2.0,5.0),"IGN":(-2.0,5.0),"PB":(-2.0,4.5),"ROT":(-2.0,4.0)}),
    ]:
        gm = extra_m.copy()
        mg = np.zeros(len(df), bool)
        for b in ["POL","US","SG","PB","IGN","ROT"]:
            lo_g, hi_g = bg.get(b, (-2.0, 4.5))
            mg |= (br_b == b) & (gap >= lo_g) & (gap <= hi_g)
        ok_i, ok_v = (sc_c5 >= 95.0) & gm & mg & m_is & np.isfinite(y10), (sc_c5 >= 95.0) & gm & mg & m_val & np.isfinite(y10)
        di = pd.Series(y10[ok_i]).groupby(ds[ok_i]).mean().mean()*100.0; dv = pd.Series(y10[ok_v]).groupby(ds[ok_v]).mean().mean()*100.0
        r = check_full_iv(px, df, np.where(extra_m, sc_c5, -1e9), 95.0, h_b, br_b, tie_ortho, rcnt, ex_c0, bg)
        print(f"  {nm:40s}: DEW=({di:+.2f}%/{dv:+.2f}%) | IV={r[2]:5.2f}x(IS={r[0]:5.2f},VAL={r[1]:5.2f},mdd={r[4]:5.1f}) 9g={r[6]:5.2f}(min={r[7]:4.2f}) 12a={r[8]:4.2f}")

    print("\n=== [2. 30x Clean Joint +-10% MC on IS+VAL (offsets +-10%, thr +-2.0 pts, exit +-10%)] ===")
    rng = np.random.default_rng(7)
    res_mc = {k: {"is": [], "val": [], "iv": [], "mdd": []} for k in ["C0", "C2", "C5", "C6_Thick20", "C6_Thick22", "C6_ROT8_Thick20"]}
    for _ in range(30):
        fp, fu, fb, fi, fr, frs = rng.uniform(0.9, 1.1, 6)
        dt = rng.uniform(-2.0, 2.0)
        gp_hi = 4.5 * rng.uniform(0.9, 1.1)
        hp20, hd9 = 0.20 * rng.uniform(0.9, 1.1), 0.09 * rng.uniform(0.9, 1.1)
        hp22, hd10 = 0.22 * rng.uniform(0.9, 1.1), 0.10 * rng.uniform(0.9, 1.1)
        s_pol = np.where(in_w8, comp8["sc_pol"] - 22.0*fp, -1e9)
        s_us = np.where(in_w8, comp8["sc_us"] - 10.0*fu, -1e9)
        s_pb = np.where(in_w8, comp8["sc_pb"] - 12.0*fb, -1e9)
        s_ign = np.where(in_w8, comp8["sc_ign"] + 38.0*fi, -1e9)
        s_rot = sc_rot_v10 - 3.0*fr

        k0 = np.vstack([s_pol, s_us, sc_sg, s_pb, s_ign]); i0 = np.argmax(k0, axis=0)
        q0 = build_w10_queue(df, px, k0[i0, np.arange(len(df))], 93.96+dt, np.array([[15,20,10,10,5][x] for x in i0], np.int16), np.array([["POL","US","SG","PB","IGN"][x] for x in i0], object), tie_arr=tie_ortho, end_cutoff=VAL_HI)
        r0 = run_w10_sim(px, q0, IS_LO, VAL_HI, 30.0, 93.96+dt, ex_c0, True, -2.0, gp_hi)
        res_mc["C0"]["is"].append(slice_d15_metrics(r0, IS_LO, IS_HI, False)["mult"]); res_mc["C0"]["val"].append(slice_d15_metrics(r0, VAL_LO, VAL_HI, True)["mult"]); res_mc["C0"]["iv"].append(slice_d15_metrics(r0, IS_LO, VAL_HI, True)["mult"]); res_mc["C0"]["mdd"].append(slice_d15_metrics(r0, IS_LO, VAL_HI, True)["mdd_pct"])

        k2 = np.vstack([s_pol, s_us, sc_sg, s_pb, s_ign, s_rot]); i2d = np.argmax(k2, axis=0)
        sb = k2[i2d, np.arange(len(df))]; hd = np.array([[15,20,10,10,5,10][x] for x in i2d], np.int16); brd = np.array([["POL","US","SG","PB","IGN","ROT"][x] for x in i2d], object)
        q2 = build_w10_queue(df, px, sb, 93.96+dt, hd, brd, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        r2 = run_w10_sim(px, q2, IS_LO, VAL_HI, 30.0, 93.96+dt, ex_c0, True, -2.0, gp_hi)
        res_mc["C2"]["is"].append(slice_d15_metrics(r2, IS_LO, IS_HI, False)["mult"]); res_mc["C2"]["val"].append(slice_d15_metrics(r2, VAL_LO, VAL_HI, True)["mult"]); res_mc["C2"]["iv"].append(slice_d15_metrics(r2, IS_LO, VAL_HI, True)["mult"]); res_mc["C2"]["mdd"].append(slice_d15_metrics(r2, IS_LO, VAL_HI, True)["mdd_pct"])

        rcd = ((k2 >= 86.0).sum(axis=0) >= 2).astype(int) + ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int) + ((b180 >= 0.92) | (sc_sg >= 86.0) | (s_pb >= 86.0)).astype(int) + ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
        sc5d = np.where(sb > -1e8, sb + np.where((sb >= 92.0) & (rcd >= 3), 6.0*frs, np.where((sb >= 92.0) & (rcd == 2), 3.0*frs, 0.0)), -1e9)
        t5 = 95.0 + dt
        q5 = build_w10_queue(df, px, sc5d, t5, hd, brd, tie_arr=tie_ortho, res_cnt_arr=rcd, end_cutoff=VAL_HI)
        q6r8 = build_w10_queue(df, px, sc5d, t5, np.where(brd=="ROT",8,hd), brd, tie_arr=tie_ortho, res_cnt_arr=rcd, end_cutoff=VAL_HI)
        for key, qq, exu in [
            ("C5", q5, ex_c0),
            ("C6_Thick20", q5, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":hp20,"harv_dd":hd9}),
            ("C6_Thick22", q5, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":hp22,"harv_dd":hd10}),
            ("C6_ROT8_Thick20", q6r8, {"zt_ext_max":3,"ma5_harv":True,"harv_min_age":4,"harv_pk":hp20,"harv_dd":hd9}),
        ]:
            rr = run_w10_sim(px, qq, IS_LO, VAL_HI, 30.0, t5, exu, True, -2.0, gp_hi)
            res_mc[key]["is"].append(slice_d15_metrics(rr, IS_LO, IS_HI, False)["mult"]); res_mc[key]["val"].append(slice_d15_metrics(rr, VAL_LO, VAL_HI, True)["mult"]); res_mc[key]["iv"].append(slice_d15_metrics(rr, IS_LO, VAL_HI, True)["mult"]); res_mc[key]["mdd"].append(slice_d15_metrics(rr, IS_LO, VAL_HI, True)["mdd_pct"])
    for k, d in res_mc.items():
        print(f"  {k:16s}: IV_med={np.median(d['iv']):5.2f}x (IS_med={np.median(d['is']):4.2f}x VAL_med={np.median(d['val']):4.2f}x) | p25={np.quantile(d['iv'],0.25):4.2f}x min={np.min(d['iv']):4.2f}x worst_mdd={np.min(d['mdd']):5.1f}%")


if __name__ == "__main__":
    main()