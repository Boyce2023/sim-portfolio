#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1i_anchors_entry_exit_iv.py — 12-anchor stability, C4 Tidy, C5 Res, C6 Entry & Exit on IS+VAL_EX924."""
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


def eval_slot_grid_and_anchors(px, df, sc, thr, h_arr, br_arr, tie, rcnt, ex_cfg, b_gaps=None):
    qd = build_w10_queue(df, px, sc, thr - 2.0, h_arr, br_arr, tie_arr=tie, res_cnt_arr=rcnt, end_cutoff=VAL_HI)
    r0 = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr, ex_cfg, True, -2.0, 4.5, branch_gaps=b_gaps)
    mi, mv, ma = slice_d15_metrics(r0, IS_LO, IS_HI, False), slice_d15_metrics(r0, VAL_LO, VAL_HI, True), slice_d15_metrics(r0, IS_LO, VAL_HI, True)
    # 9-cell plateau around thr & hold
    g_mults = []
    for hm in (0.8, 1.0, 1.2):
        for dt in (-1.0, 0.0, 1.0):
            rg = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr + dt, ex_cfg, True, -2.0, 4.5, branch_gaps=b_gaps, hold_mult=hm)
            g_mults.append(slice_d15_metrics(rg, IS_LO, VAL_HI, True)["mult"])
    # 12 start anchors -> 2025-06-30
    anc_m = []
    for sd in ANCHORS_IV:
        ra = run_w10_sim(px, qd, sd, VAL_HI, 30.0, thr, ex_cfg, True, -2.0, 4.5, branch_gaps=b_gaps)
        anc_m.append(slice_d15_metrics(ra, sd, VAL_HI, True)["mult"])
    return {
        "is": mi["mult"], "val": mv["mult"], "iv": ma["mult"], "ex3": ma["ex3_mult"], "mdd": ma["mdd_pct"], "n": ma["n"],
        "g_med": round(float(np.median(g_mults)), 2), "g_min": round(float(np.min(g_mults)), 2),
        "a_med": round(float(np.median(anc_m)), 2), "a_min": round(float(np.min(anc_m)), 2),
    }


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
    sc_rot_tidy = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.65, 1.00], [0.0, 10.0, 12.0])
        + pwl(b180, [0.84, 0.96, 1.00], [0.0, 18.0, 24.0])
        + pwl(rt20, [1.5, 5.5, 7.5], [22.0, 6.0, -4.0])
        + pwl(d60, [0.00, 0.14, 0.22], [18.0, 6.0, -4.0])
        + pwl(fyl, [-0.2, 0.2, 1.0], [0.0, 5.0, 9.0])
        + pwl(-c3_dd, [0.0, 0.12], [6.0, 16.0]) + inst_bonus * 0.7 + demine, -1e9,
    )

    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol, sc_us, sc_sg, sc_pb, sc_ign = [np.where(in_w8, comp8[k] + off, -1e9) for k, off in [("sc_pol", -22.0), ("sc_us", -10.0), ("sc_sg", 0.0), ("sc_pb", -12.0), ("sc_ign", 38.0)]]
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    # 1. C0, C2 (roff -3/-2), C4 (Tidy aligned), C5 (Resonance) — 9-cell Plateau & 12-Anchor Median!
    print("=== [1. Plateau & 12-Anchor Check on IS+VAL_EX924] ===")
    candidates = []
    # C0
    s0 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign]); i0 = np.argmax(s0, axis=0)
    candidates.append(("C0_Orig", s0[i0, np.arange(len(df))], 93.96, np.array([[15,20,10,10,5][k] for k in i0], np.int16), np.array([["POL","US","SG","PB","IGN"][k] for k in i0], object), None, ex_c0, None))
    # C2 (-3, -2)
    for roff in (-3.0, -2.0):
        s2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 + roff]); i2 = np.argmax(s2, axis=0)
        candidates.append((f"C2_Rot(off={roff:+.0f})", s2[i2, np.arange(len(df))], 93.96, np.array([[15,20,10,10,5,10][k] for k in i2], np.int16), np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i2], object), None, ex_c0, None))
    # C4 Tidy aligned (+9.0 on rot_tidy so q85~81+9=90, roff=+9.0 -> aligns with rot_v10!)
    s4 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_tidy + 9.0]); i4 = np.argmax(s4, axis=0)
    candidates.append(("C4_Tidy(rt+9)", s4[i4, np.arange(len(df))], 93.96, np.array([[15,20,10,10,5,10][k] for k in i4], np.int16), np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i4], object), None, ex_c0, None))

    # C5 Resonance across thresholds
    for roff in (-3.0, -2.0):
        s2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 + roff]); i2 = np.argmax(s2, axis=0)
        sc_b = s2[i2, np.arange(len(df))]
        h_b = np.array([[15,20,10,10,5,10][k] for k in i2], np.int16)
        br_b = np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i2], object)
        rcnt = ((s2 >= 86.0).sum(axis=0) >= 2).astype(int) + ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int) + ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(int) + ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
        near = sc_b >= 90.0
        b24 = np.where(near & (rcnt >= 3), 4.0, np.where(near & (rcnt == 2), 2.0, 0.0))
        b36 = np.where(near & (rcnt >= 3), 6.0, np.where(near & (rcnt == 2), 3.0, 0.0))
        for nm, bn, th in [(f"C5(r{roff:+.0f}+2/+4)_95.0", b24, 95.0), (f"C5(r{roff:+.0f}+2/+4)_95.5", b24, 95.5), (f"C5(r{roff:+.0f}+3/+6)_96.0", b36, 96.0), (f"C5(r{roff:+.0f}+3/+6)_96.5", b36, 96.5)]:
            candidates.append((nm, np.where(sc_b > -1e8, sc_b + bn, -1e9), th, h_b, br_b, rcnt, ex_c0, None))

    for nm, scu, th, hu, bru, rcu, exu, bgu in candidates:
        res = eval_slot_grid_and_anchors(px, df, scu, th, hu, bru, tie_ortho, rcu, exu, bgu)
        print(f"  {nm:24s} | IS={res['is']:5.2f}x VAL={res['val']:5.2f}x IV={res['iv']:5.2f}x(ex3={res['ex3']:4.2f}x,mdd={res['mdd']:5.1f}%,n={res['n']:2d}) | 9g_med={res['g_med']:5.2f}x(min={res['g_min']:5.2f}x) | 12a_med={res['a_med']:4.2f}x(min={res['a_min']:4.2f}x)")

    # 2. Entry Daily-EW check by branch group (strictly IS & VAL!)
    print("\n=== [2. Entry Gap Daily-EW & Slot Check on C5(r-2,+2/+4,95.0)] ===")
    s2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot_v10 - 2.0]); i2 = np.argmax(s2, axis=0)
    sc_b = s2[i2, np.arange(len(df))]; br_b = np.array([["POL","US","SG","PB","IGN","ROT"][k] for k in i2], object); h_b = np.array([[15,20,10,10,5,10][k] for k in i2], np.int16)
    rcnt = ((s2 >= 86.0).sum(axis=0) >= 2).astype(int) + ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int) + ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(int) + ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
    sc_c5 = np.where(sc_b > -1e8, sc_b + np.where((sc_b >= 90.0) & (rcnt >= 3), 4.0, np.where((sc_b >= 90.0) & (rcnt == 2), 2.0, 0.0)), -1e9)
    for gnm, bg in [
        ("Orig[-2.0,+4.5]", {}),
        ("Tight[-1.5,+4.5]", {b: (-1.5, 4.5) for b in ["POL","US","SG","PB","IGN","ROT"]}),
        ("Cat[-1.5,+5.0]/PbRot[-2.0,+3.0]", {"POL":(-1.5,5.0),"US":(-1.5,5.0),"SG":(-1.5,5.0),"IGN":(-1.5,5.0),"PB":(-2.0,3.0),"ROT":(-2.0,3.0)}),
        ("Cat[-1.5,+5.5]/PbRot[-2.0,+3.5]", {"POL":(-1.5,5.5),"US":(-1.5,5.5),"SG":(-1.5,5.5),"IGN":(-1.5,5.5),"PB":(-2.0,3.5),"ROT":(-2.0,3.5)}),
    ]:
        gm = np.zeros(len(df), dtype=bool)
        for b in ["POL","US","SG","PB","IGN","ROT"]:
            lo_g, hi_g = bg.get(b, (-2.0, 4.5))
            gm |= (br_b == b) & (gap >= lo_g) & (gap <= hi_g)
        ok_i, ok_v = (sc_c5 >= 95.0) & gm & m_is & np.isfinite(y10), (sc_c5 >= 95.0) & gm & m_val & np.isfinite(y10)
        di = pd.Series(y10[ok_i]).groupby(ds[ok_i]).mean().mean()*100.0; dv = pd.Series(y10[ok_v]).groupby(ds[ok_v]).mean().mean()*100.0
        res = eval_slot_grid_and_anchors(px, df, sc_c5, 95.0, h_b, br_b, tie_ortho, rcnt, ex_c0, bg)
        print(f"  {gnm:32s}: DEW=({di:+.2f}%/{dv:+.2f}%) | IV={res['iv']:5.2f}x(IS={res['is']:5.2f},VAL={res['val']:5.2f},mdd={res['mdd']:5.1f}%) | 9g_med={res['g_med']:5.2f}x 12a_med={res['a_med']:4.2f}x")

    # 3. Exit Paired-Diff + 12-Anchor Check on C5(r-2, +2/+4, thr=95.0)
    print("\n=== [3. Exit Paired-Diff + 12-Anchor Check] ===")
    sig_m = (sc_c5 >= 95.0) & (gap >= -2.0) & (gap <= 4.5) & (m_is | m_val)
    ent_ti, jj_s, ds_s, h_old, br_s = (_a("sig_ti")[sig_m].astype(np.int32) + 1), _a("j")[sig_m].astype(np.int32), ds[sig_m], h_b[sig_m], br_b[sig_m]
    h_br_fast = np.where(br_s == "ROT", 8, h_old)
    for enm, hn, ecfg in [
        ("ThickTrail_pk20_dd9", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}),
        ("ThickTrail_pk22_dd10", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.22, "harv_dd": 0.10}),
        ("Thick20_dd9 + EarlyCut(-6.5%,2d)", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09, "early_cut_days": 2, "early_cut_ret": -0.065}),
        ("Thick20_dd9 + Climax(3.2x,0.28)", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09, "climax_vol_mult": 3.2, "climax_clv": 0.28}),
        ("Thick20_dd9 + Dead(6d,-3.5%)", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09, "dead_age": 6, "dead_max_ret": -0.035}),
        ("ROT8d + ThickTrail_pk20_dd9", h_br_fast, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}),
    ]:
        rpd = eval_exit_paired_diff(px, ds_s, ent_ti, jj_s, h_old, ex_c0, hn, ecfg)
        ai, av = rpd["is"], rpd["val_ex924"]
        h_all = np.where(br_b == "ROT", 8, h_b) if "ROT8d" in enm else h_b
        res = eval_slot_grid_and_anchors(px, df, sc_c5, 95.0, h_all, br_b, tie_ortho, rcnt, ecfg, None)
        print(f"  {enm:34s} | PD IS:{ai['d_mean_pp']:+.3f}pp(W{ai['better']}/L{ai['worse']},wr={ai['chg_wr_pct']}%,q05:{ai['q05_old_pct']}->{ai['q05_new_pct']}) VAL:{av['d_mean_pp']:+.3f}pp(W{av['better']}/L{av['worse']},wr={av['chg_wr_pct']}%,q05:{av['q05_old_pct']}->{av['q05_new_pct']}) | IV={res['iv']:5.2f}x 9g_med={res['g_med']:5.2f}x 12a_med={res['a_med']:4.2f}x mdd={res['mdd']:5.1f}%")


if __name__ == "__main__":
    main()