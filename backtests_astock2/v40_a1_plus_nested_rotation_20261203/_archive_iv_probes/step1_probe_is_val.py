#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_probe_is_val.py — Strictly IS + VAL_EX924 (<= 2025-06-30) design exploration.
ZERO VAULT ACCESS. Tests clean ROT continuous scorers (R1..R3), C2 nesting offsets,
10cmFB (C3), Tidy (C4), Resonance (C5), Entry gaps, and Exit paired-difference mirror.
"""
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
    compute_quantile_mono, load_parquet_sharded, load_px_hub, pwl, slice_d15_metrics,
)
from w10_sim_engine import build_w10_queue, eval_exit_paired_diff, run_w10_sim
from _w8_atomic_scorers import compute_pure_atomic_components


def main() -> None:
    px = load_px_hub("2025-06-30")
    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    mkt_ew = pd.read_parquet(CACHE_DIR / "w10_mkt_ew_iv.parquet").set_index("date")
    ds = df["date"].astype(str).to_numpy()
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    y5 = fwd["fwd_5d"].to_numpy(float)
    y8 = fwd["fwd_8d"].to_numpy(float)
    y10 = fwd["fwd_10d"].to_numpy(float)
    gap = fwd["gap_pct"].to_numpy(float)
    in_w8 = _a("in_w8") == 1

    # Compute exact A1_Orig_5Branch components on in_w8 == 1
    comp8 = compute_pure_atomic_components(
        df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0}
    )
    sc_pol = np.where(in_w8, comp8["sc_pol"], -1e9)
    sc_us = np.where(in_w8, comp8["sc_us"], -1e9)
    sc_sg = np.where(in_w8, comp8["sc_sg"], -1e9)
    sc_pb = np.where(in_w8, comp8["sc_pb"], -1e9)
    sc_ign = np.where(in_w8, comp8["sc_ign"], -1e9)

    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa = _a("lhb_lasa_buy_pct"); lasa5 = _a("lhb_lasa_5d_max"); fc = _a("fund_cnt"); abps = _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])

    # Shared variables for ROT designs
    sw_r20 = _a("sw2_pct_r20", 0.5); sw_r5 = _a("sw2_pct_r5", 0.5); sw_t4 = _a("sw2_pct_t4", 0.5)
    sw_dd = _a("sw2_dd120"); sw_shr = _a("sw2_sh_ratio", 1.0)
    b180 = _a("brk_180d"); rt20 = _a("real_turn_20d", 99.0); t20 = _a("turn_20d_mean", 99.0)
    rt1 = _a("real_turn", 99.0); d60 = _a("dist_ma60"); d20 = _a("dist_ma20")
    r20 = _a("ret_20d"); cr20 = _a("csrk_ret20", 0.5); irk20 = _a("intra_sw2_rk_r20", 0.5)
    fyl = _a("fund_yoy_log"); hpy = _a("hold_pct_float_yoy"); pmh = _a("pm_hold"); pmn = _a("pm_new_or_add")
    ew_dd = _a("ew_dd20"); c3_dd = _a("csi300_dd120"); ret = _a("ret"); pos60 = _a("prev_pos_60d_box", 0.5)

    # Clean ROT eligible universe (smooth, non-ZT, no 5-way AND needle!)
    rot_elig = (
        safe & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0)
        & (_a("ma20_gt_ma60") == 1) & (d20 >= -0.02) & (b180 >= 0.82)
        & (rt20 <= 11.0) & (ret >= -0.02) & (ret <= 0.085) & (ew_dd >= -0.055)
    )

    # R1: Balanced Wave-Rotation (SW2 strength + brk180 + mild turn + wave + same-caliber inst YoY/PM + macro + demine)
    sc_r1 = np.where(
        rot_elig,
        pwl(sw_r20, [0.40, 0.70, 0.90, 1.00], [0.0, 10.0, 18.0, 22.0])
        + pwl(sw_r5, [0.40, 0.75, 0.95], [0.0, 6.0, 10.0])
        + pwl(b180, [0.82, 0.89, 0.95, 1.00], [0.0, 10.0, 18.0, 22.0])
        + pwl(rt20, [1.5, 4.0, 7.0, 11.0], [16.0, 14.0, 4.0, -10.0])
        + pwl(cr20, [0.35, 0.65, 0.85, 0.96], [0.0, 8.0, 14.0, 10.0])
        + pwl(d60, [0.0, 0.12, 0.28, 0.50], [8.0, 10.0, 4.0, -10.0])
        + pwl(fyl, [-0.5, 0.0, 0.5, 1.5], [-4.0, 2.0, 9.0, 14.0])
        + pwl(pmh, [0.0, 1.0, 3.0], [0.0, 6.0, 10.0])
        + pwl(ew_dd, [-0.055, -0.025, 0.0], [-10.0, 4.0, 10.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 6.0, 12.0])
        + inst_bonus * 0.5 + demine,
        -1e9,
    )

    # R2: Anti-Crowding Coiled Rotation (emphasizes low extension d60, sector pullback recovery -sw_dd, low turnover, same-caliber inst)
    sc_r2 = np.where(
        rot_elig,
        pwl(sw_r20, [0.30, 0.65, 0.88, 1.00], [0.0, 8.0, 14.0, 16.0])
        + pwl(-sw_dd, [0.0, 0.06, 0.15, 0.28], [0.0, 9.0, 16.0, 20.0])
        + pwl(b180, [0.82, 0.89, 0.96, 1.00], [0.0, 8.0, 16.0, 18.0])
        + pwl(rt20, [1.5, 3.5, 6.5, 11.0], [20.0, 18.0, 6.0, -12.0])
        + pwl(d60, [-0.02, 0.08, 0.20, 0.40], [15.0, 15.0, 5.0, -12.0])
        + pwl(fyl, [-0.5, 0.0, 0.5, 1.5], [-3.0, 2.0, 8.0, 12.0])
        + pwl(pmh, [0.0, 1.0, 3.0], [0.0, 8.0, 12.0])
        + pwl(ew_dd, [-0.055, -0.025, 0.0], [-10.0, 4.0, 10.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 6.0, 12.0])
        + inst_bonus * 0.5 + demine,
        -1e9,
    )

    # R3: Coiled Ignition Rotation (only mild positive day ret >= 0.01 & sw2_pct_r5 >= 0.55, low turn, near 180d high, non-extended)
    rot_elig3 = rot_elig & (ret >= 0.01) & (sw_r5 >= 0.50) & (d60 <= 0.30)
    sc_r3 = np.where(
        rot_elig3,
        pwl(sw_r20, [0.30, 0.65, 0.90, 1.00], [0.0, 8.0, 16.0, 20.0])
        + pwl(sw_r5, [0.50, 0.75, 0.95], [2.0, 8.0, 12.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.26], [0.0, 7.0, 13.0, 16.0])
        + pwl(b180, [0.82, 0.89, 0.96, 1.00], [0.0, 10.0, 17.0, 21.0])
        + pwl(rt20, [1.5, 3.5, 6.5, 11.0], [18.0, 16.0, 6.0, -10.0])
        + pwl(d60, [-0.02, 0.10, 0.22, 0.30], [12.0, 12.0, 4.0, -4.0])
        + pwl(fyl, [-0.5, 0.0, 0.5, 1.5], [-3.0, 2.0, 8.0, 12.0])
        + pwl(pmh, [0.0, 1.0, 3.0], [0.0, 7.0, 11.0])
        + pwl(ew_dd, [-0.055, -0.025, 0.0], [-10.0, 4.0, 10.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 6.0, 12.0])
        + inst_bonus * 0.5 + demine,
        -1e9,
    )

    tie_ortho = _a("csrk_ret20") * 0.5 + _a("sw2_pct_r20") * 0.5
    hold_10 = np.full(len(df), 10, dtype=np.int16)
    br_rot = np.full(len(df), "ROT", dtype=object)

    print("================ [PART 1: CLEAN ROT SOLO (C1) ON IS + VAL_EX924] ================")
    for rnm, sc, mask_e in [("R1_WaveRot", sc_r1, rot_elig), ("R2_AntiCrowdRot", sc_r2, rot_elig), ("R3_CoiledIgnRot", sc_r3, rot_elig3)]:
        mi = compute_quantile_mono(sc[mask_e & m_is], y10[mask_e & m_is], 5)
        mv = compute_quantile_mono(sc[mask_e & m_val], y10[mask_e & m_val], 5)
        print(f"\n[{rnm}] IS_mono={mi['bin_spearman']} {[b['mean_pct'] for b in mi['bins']]} | VAL_mono={mv['bin_spearman']} {[b['mean_pct'] for b in mv['bins']]}")
        for q in (0.90, 0.94, 0.97, 0.985):
            thr = float(np.quantile(sc[mask_e & m_is], q))
            mm_i = mask_e & (sc >= thr) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10)
            mm_v = mask_e & (sc >= thr) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
            di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean()
            dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
            qd = build_w10_queue(df, px, sc, thr, hold_10, br_rot, tie_arr=tie_ortho, end_cutoff=VAL_HI)
            ri = run_w10_sim(px, qd, IS_LO, IS_HI, 30.0, thr, {"zt_ext_max": 3}, False, -2.0, 4.5)
            rv = run_w10_sim(px, qd, VAL_LO, VAL_HI, 30.0, thr, {"zt_ext_max": 3}, True, -2.0, 4.5)
            mis = slice_d15_metrics(ri, IS_LO, IS_HI, False)
            mvl = slice_d15_metrics(rv, VAL_LO, VAL_HI, True)
            print(
                f"  q={q:.3f} (thr={thr:5.1f}): DEW_IS={di.mean()*100 if len(di) else 0:+5.2f}%({len(di)}d) DEW_VAL={dv.mean()*100 if len(dv) else 0:+5.2f}%({len(dv)}d) | "
                f"SLOT IS={mis['mult']:5.2f}x(n={mis['n']:2d},mdd={mis['mdd_pct']:5.1f}%) VAL={mvl['mult']:5.2f}x(n={mvl['n']:2d},mdd={mvl['mdd_pct']:5.1f}%) ties={ri['n_code6_ties']+rv['n_code6_ties']}"
            )

    print("\n================ [PART 2: C0 BASELINE + C2 NESTED ROT + C3 10cmFB IN IS+VAL] ================")
    # Reconstruct exact C0 on w10_feat_iv (strictly in_w8)
    sc_pol_1c = sc_pol - 22.0
    sc_us_1c = sc_us - 10.0
    sc_sg_1c = sc_sg + 0.0
    sc_pb_1c = sc_pb - 12.0
    sc_ign_1c = sc_ign + 38.0
    arrs_c0 = [sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c]
    names_c0 = ["POL", "US", "SG", "PB", "IGN"]
    holds_c0 = [15, 20, 10, 10, 5]
    stk_c0 = np.vstack(arrs_c0)
    idx_c0 = np.argmax(stk_c0, axis=0)
    sc_c0 = stk_c0[idx_c0, np.arange(len(df))]
    br_c0 = np.array([names_c0[i] for i in idx_c0], dtype=object)
    h_c0 = np.array([holds_c0[i] for i in idx_c0], dtype=np.int16)

    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}
    qd0 = build_w10_queue(df, px, sc_c0, 93.96, h_c0, br_c0, tie_arr=tie_ortho, end_cutoff=VAL_HI)
    r0_is = run_w10_sim(px, qd0, IS_LO, IS_HI, 30.0, 93.96, ex_c0, False, -2.0, 4.5)
    r0_vl = run_w10_sim(px, qd0, VAL_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
    m0_is, m0_vl = slice_d15_metrics(r0_is, IS_LO, IS_HI, False), slice_d15_metrics(r0_vl, VAL_LO, VAL_HI, True)
    print(f"C0_Orig (thr=93.96): IS={m0_is['mult']:5.2f}x(n={m0_is['n']},mdd={m0_is['mdd_pct']}%) | VAL={m0_vl['mult']:5.2f}x(n={m0_vl['n']},mdd={m0_vl['mdd_pct']}%) | IV={m0_is['mult']*m0_vl['mult']:5.2f}x")
    tr0 = pd.concat([r0_is["trades"], r0_vl["trades"]], ignore_index=True)
    print("  C0 IV branch counts:", tr0.groupby("strat")["ret_pct"].agg(["count", "mean"]).to_dict("index"))

    # Test nesting R1 / R2 / R3 into A1 at various rot_off!
    for rnm, sc_rx in [("R1", sc_r1), ("R2", sc_r2), ("R3", sc_r3)]:
        print(f"\n--- Nesting {rnm} into A1_Plus ---")
        for roff in (-10.0, -5.0, 0.0, 5.0):
            stk = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rx + roff])
            idx = np.argmax(stk, axis=0)
            sc_u = stk[idx, np.arange(len(df))]
            brs = ["POL", "US", "SG", "PB", "IGN", "ROT"]
            hds = [15, 20, 10, 10, 5, 10]
            br_u = np.array([brs[i] for i in idx], dtype=object)
            h_u = np.array([hds[i] for i in idx], dtype=np.int16)
            qd = build_w10_queue(df, px, sc_u, 93.96, h_u, br_u, tie_arr=tie_ortho, end_cutoff=VAL_HI)
            ri = run_w10_sim(px, qd, IS_LO, IS_HI, 30.0, 93.96, ex_c0, False, -2.0, 4.5)
            rv = run_w10_sim(px, qd, VAL_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
            mi_s, mv_s = slice_d15_metrics(ri, IS_LO, IS_HI, False), slice_d15_metrics(rv, VAL_LO, VAL_HI, True)
            tr_iv = pd.concat([ri["trades"], rv["trades"]], ignore_index=True)
            rcnt = int((tr_iv["strat"] == "ROT").sum()) if not tr_iv.empty else 0
            print(f"  rot_off={roff:+5.1f}: IS={mi_s['mult']:5.2f}x(n={mi_s['n']:2d},mdd={mi_s['mdd_pct']:5.1f}%) VAL={mv_s['mult']:5.2f}x(n={mv_s['n']:2d},mdd={mv_s['mdd_pct']:5.1f}%) IV={mi_s['mult']*mv_s['mult']:5.2f}x rot_trades={rcnt}")

    # Test C3: 10cmFB added to sc_ign (in_w8 == 1, 5d hold!)
    cold_max = np.maximum(_a("t2_bsub_cold_ign"), _a("kpl_best_cold_ign"))
    bcn = _a("t2_bsub_bcn08")
    inst = _a("stk_lhb_inst_to_amt")
    ign10_elig = (
        in_w8 & safe & (_a("is_20cm") == 0) & (_a("is_zt") == 1) & (_a("streak") == 1)
        & (abps >= 2.5) & (pos60 <= 0.68) & (d20 <= 0.22) & (rt1 <= 26.0)
        & ((cold_max >= 1.2) | (bcn >= 1.0) | (inst >= 0.03))
    )
    sc_ign10_raw = np.where(
        ign10_elig,
        pwl(_a("ix_sp_x_lowpos60"), [0.0, 0.15, 0.35, 0.60], [0.0, 10.0, 20.0, 28.0])
        + pwl(cold_max, [0.0, 1.2, 2.5, 4.5], [0.0, 9.0, 16.0, 22.0])
        + pwl(bcn, [0.0, 1.0, 2.0, 4.0], [0.0, 9.0, 16.0, 22.0])
        + pwl(_a("t2_bcn_rel_mkt_2d"), [0.0, 1.0, 2.0, 4.0], [0.0, 4.0, 8.0, 11.0])
        + pwl(_a("t2_dual_t4", 40.0), [45.0, 62.0, 75.0], [0.0, 8.0, 15.0])
        + ((_a("intra_sub_fb_time_rk", 99.0) <= 2.0) | (_a("intra_kpl_fb_time_rk", 99.0) <= 2.0)) * 3.0
        - pwl(_a("stk_seal_to_fmv_pct"), [1.5, 3.5, 7.0], [0.0, 5.0, 12.0])
        + inst_bonus + demine,
        -1e9,
    )
    print("\n--- C3: 10cmFB added to A1 (5d hold) ---")
    for off10 in (32.0, 35.0, 38.0):
        stk3 = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_ign10_raw + off10])
        idx3 = np.argmax(stk3, axis=0)
        sc_3 = stk3[idx3, np.arange(len(df))]
        brs3 = ["POL", "US", "SG", "PB", "IGN", "IGN10"]
        hds3 = [15, 20, 10, 10, 5, 5]
        qd3 = build_w10_queue(df, px, sc_3, 93.96, np.array([hds3[i] for i in idx3], dtype=np.int16), np.array([brs3[i] for i in idx3], dtype=object), tie_arr=tie_ortho, end_cutoff=VAL_HI)
        r3i = run_w10_sim(px, qd3, IS_LO, IS_HI, 30.0, 93.96, ex_c0, False, -2.0, 4.5)
        r3v = run_w10_sim(px, qd3, VAL_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
        m3i, m3v = slice_d15_metrics(r3i, IS_LO, IS_HI, False), slice_d15_metrics(r3v, VAL_LO, VAL_HI, True)
        t3 = pd.concat([r3i["trades"], r3v["trades"]], ignore_index=True)
        n10 = int((t3["strat"] == "IGN10").sum()) if not t3.empty else 0
        print(f"  off10={off10:.1f}: IS={m3i['mult']:5.2f}x(n={m3i['n']},mdd={m3i['mdd_pct']}%) VAL={m3v['mult']:5.2f}x(n={m3v['n']},mdd={m3v['mdd_pct']}%) IV={m3i['mult']*m3v['mult']:5.2f}x ign10_n={n10}")


if __name__ == "__main__":
    main()
