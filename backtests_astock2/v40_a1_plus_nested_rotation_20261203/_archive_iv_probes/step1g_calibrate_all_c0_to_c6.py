#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1g_calibrate_all_c0_to_c6.py — Final pre-VAULT design & freeze for C0..C6 (L4) on IS + VAL_EX924."""
from __future__ import annotations

import json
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
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst
from _w8_atomic_scorers import compute_pure_atomic_components


def main() -> None:
    px = load_px_hub("2025-06-30")
    c300, ew_idx, idx20 = build_causal_indices(px)
    g_bull = hyst(gt_ma(c300, 60) | gt_ma(idx20, 60), 3, 3)
    r_reb = gt_ma(c300, 10) | gt_ma(idx20, 10) | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0)
    reg_dual_day = g_bull & r_reb

    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    ds = df["date"].astype(str).to_numpy()
    ti_arr = np.array([px["d2i"][d] for d in ds], dtype=np.int32)
    reg_d = reg_dual_day[ti_arr]

    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    y5, y10 = fwd["fwd_5d"].to_numpy(float), fwd["fwd_10d"].to_numpy(float)
    gap = fwd["gap_pct"].to_numpy(float)
    in_w8 = _a("in_w8") == 1

    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa = _a("lhb_lasa_buy_pct"); lasa5 = _a("lhb_lasa_5d_max"); fc = _a("fund_cnt"); abps = _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])

    sw_r20 = _a("sw2_pct_r20", 0.5); sw_dd = _a("sw2_dd120")
    b180 = _a("brk_180d"); rt20 = _a("real_turn_20d", 99.0); d60 = _a("dist_ma60")
    d20 = _a("dist_ma20"); r60 = _a("ret_60d"); fyl = _a("fund_yoy_log")
    c3_dd = _a("csi300_dd120"); ew_dd = _a("ew_dd20"); ret = _a("ret"); cr20 = _a("csrk_ret20", 0.5)

    # Test sc_rot_v10 vs v10b (milder macro bonus so top tail doesn't concentrate in bear bounces)
    rot_elig = (
        safe & reg_d & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0) & (abps <= 40.0)
        & (d20 >= -0.01) & (d60 <= 0.22) & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot_b = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 12.0, 9.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 11.0, 14.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 17.0, 23.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(d60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 7.0, 10.0])
        + pwl(-c3_dd, [0.0, 0.08, 0.16], [0.0, 5.0, 9.0])
        + pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 5.0, 2.0])
        + inst_bonus * 0.7 + demine,
        -1e9,
    )
    tie_ortho = b180 - 0.05 * rt20
    h10 = np.full(len(df), 10, dtype=np.int16); br_r = np.full(len(df), "ROT", dtype=object)

    mi = compute_quantile_mono(sc_rot_b[rot_elig & m_is], y10[rot_elig & m_is], 5)
    mv = compute_quantile_mono(sc_rot_b[rot_elig & m_val], y10[rot_elig & m_val], 5)
    print(f"[sc_rot_b] Mono IS={mi['bin_spearman']} {[b['mean_pct'] for b in mi['bins']]} | VAL={mv['bin_spearman']} {[b['mean_pct'] for b in mv['bins']]}")
    for q in (0.85, 0.90, 0.94):
        thr = float(np.quantile(sc_rot_b[rot_elig & m_is], q))
        qd = build_w10_queue(df, px, sc_rot_b, thr, h10, br_r, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr, {"zt_ext_max": 3}, True, -2.0, 3.5)
        mis, mvl = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        mm_i = rot_elig & (sc_rot_b >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_is & np.isfinite(y10)
        mm_v = rot_elig & (sc_rot_b >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        print(f"  q={q:.2f}(thr={thr:5.1f}): DEW_IS={di.mean()*100:+5.2f}% DEW_VAL={dv.mean()*100:+5.2f}% | SLOT IS={mis['mult']:5.2f}x(n={mis['n']:2d}) VAL={mvl['mult']:5.2f}x(n={mvl['n']:2d}) IV={mis['mult']*mvl['mult']:5.2f}x")

    # Original A1 5 branches
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol_1c = np.where(in_w8, comp8["sc_pol"] - 22.0, -1e9)
    sc_us_1c = np.where(in_w8, comp8["sc_us"] - 10.0, -1e9)
    sc_sg_1c = np.where(in_w8, comp8["sc_sg"], -1e9)
    sc_pb_1c = np.where(in_w8, comp8["sc_pb"] - 12.0, -1e9)
    sc_ign_1c = np.where(in_w8, comp8["sc_ign"] + 38.0, -1e9)
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    print("\n=== [C2 Nested sc_rot_b into A1] ===")
    for roff in (-4.0, -2.0, 0.0, 2.0):
        stk = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot_b + roff])
        idx = np.argmax(stk, axis=0)
        sc_u = stk[idx, np.arange(len(df))]
        brs = ["POL", "US", "SG", "PB", "IGN", "ROT"]; hds = [15, 20, 10, 10, 5, 10]
        qd = build_w10_queue(df, px, sc_u, 93.96, np.array([hds[i] for i in idx], dtype=np.int16), np.array([brs[i] for i in idx], dtype=object), tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
        mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        tr = riv["trades"]; rcnt = int((tr["strat"] == "ROT").sum()) if not tr.empty else 0
        r_mean = round(float(tr.loc[tr["strat"] == "ROT", "ret_pct"].mean()), 2) if rcnt else 0.0
        print(f"  rot_off={roff:+4.1f}: IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%,n={m_all['n']}) rot={rcnt}(avg={r_mean:+.2f}%)")

    # C3: 10cmFB on C2 (rot_off = 0.0)
    cold_max = np.maximum(_a("t2_bsub_cold_ign"), _a("kpl_best_cold_ign"))
    bcn = _a("t2_bsub_bcn08"); inst = _a("stk_lhb_inst_to_amt"); pos60 = _a("prev_pos_60d_box", 0.5)
    ign10_elig = (
        in_w8 & safe & (_a("is_20cm") == 0) & (_a("is_zt") == 1) & (_a("streak") == 1)
        & (abps >= 2.5) & (pos60 <= 0.68) & (d20 <= 0.22) & (_a("real_turn") <= 26.0)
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
    print("\n=== [C3: 10cmFB added to C2 (rot_off=0.0)] ===")
    for off10 in (32.0, 35.0, 38.0):
        stk3 = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot_b + 0.0, sc_ign10_raw + off10])
        idx3 = np.argmax(stk3, axis=0)
        sc_3 = stk3[idx3, np.arange(len(df))]
        brs3 = ["POL", "US", "SG", "PB", "IGN", "ROT", "IGN10"]; hds3 = [15, 20, 10, 10, 5, 10, 5]
        qd3 = build_w10_queue(df, px, sc_3, 93.96, np.array([hds3[i] for i in idx3], dtype=np.int16), np.array([brs3[i] for i in idx3], dtype=object), tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv3 = run_w10_sim(px, qd3, IS_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
        m3i, m3v, m3a = slice_d15_metrics(riv3, IS_LO, IS_HI, False), slice_d15_metrics(riv3, VAL_LO, VAL_HI, True), slice_d15_metrics(riv3, IS_LO, VAL_HI, True)
        tr3 = riv3["trades"]; n10 = int((tr3["strat"] == "IGN10").sum()) if not tr3.empty else 0
        print(f"  off10={off10:.1f}: IS={m3i['mult']:5.2f}x VAL={m3v['mult']:5.2f}x IV={m3a['mult']:5.2f}x(ex3={m3a['ex3_mult']:5.2f}x,mdd={m3a['mdd_pct']:5.1f}%,n={m3a['n']}) ign10={n10}")

    # C5: Coarse Resonance on C2 (rot_off = 0.0)
    print("\n=== [C5: Coarse Resonance (+4/+8) on C2 (rot_off=0.0)] ===")
    stk2 = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot_b + 0.0])
    idx2 = np.argmax(stk2, axis=0)
    sc_base2 = stk2[idx2, np.arange(len(df))]
    brs2 = ["POL", "US", "SG", "PB", "IGN", "ROT"]; hds2 = [15, 20, 10, 10, 5, 10]
    br_2 = np.array([brs2[i] for i in idx2], dtype=object)
    h_2 = np.array([hds2[i] for i in idx2], dtype=np.int16)

    # 3 orthogonal resonance dims + multi-branch (>=2 branches >= 86)
    n_br_86 = (stk2 >= 86.0).sum(axis=0)
    dim_theme = ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int)
    dim_tech = ((b180 >= 0.92) | (sc_sg_1c >= 86.0) | (sc_pb_1c >= 86.0)).astype(int)
    dim_inst = ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (fyl >= 0.30))).astype(int)
    res_cnt = (n_br_86 >= 2).astype(int) + dim_theme + dim_tech + dim_inst

    # Notice: only apply resonance bonus when at least ONE branch already >= 88.0 (near trigger zone) so weak rows don't get boosted!
    near_elig = sc_base2 >= 88.0
    for nm_r, bonus, thr_r in [
        ("C2_NoRes", np.zeros(len(df)), 93.96),
        ("MB_only(+4/+8) t94.5", np.where(near_elig & (n_br_86 >= 3), 8.0, np.where(near_elig & (n_br_86 == 2), 4.0, 0.0)), 94.5),
        ("4Dim(+4/+8) t97.5", np.where(near_elig & (res_cnt >= 3), 8.0, np.where(near_elig & (res_cnt == 2), 4.0, 0.0)), 97.5),
        ("4Dim(+4/+8) t99.0", np.where(near_elig & (res_cnt >= 3), 8.0, np.where(near_elig & (res_cnt == 2), 4.0, 0.0)), 99.0),
        ("4Dim(+3/+6) t96.5", np.where(near_elig & (res_cnt >= 3), 6.0, np.where(near_elig & (res_cnt == 2), 3.0, 0.0)), 96.5),
        ("4Dim(+3/+6) t97.5", np.where(near_elig & (res_cnt >= 3), 6.0, np.where(near_elig & (res_cnt == 2), 3.0, 0.0)), 97.5),
    ]:
        sc_r = np.where(sc_base2 > -1e8, sc_base2 + bonus, -1e9)
        mm_i = (sc_r >= thr_r) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10)
        mm_v = (sc_r >= thr_r) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        qd = build_w10_queue(df, px, sc_r, thr_r, h_2, br_2, tie_arr=tie_ortho, res_cnt_arr=res_cnt, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr_r, ex_c0, True, -2.0, 4.5)
        mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        print(f"  {nm_r:22s}: DEW_IS={di.mean()*100:+5.2f}% DEW_VAL={dv.mean()*100:+5.2f}% | SLOT IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%,n={m_all['n']})")

    # C6 Entry & Exit test on C5/C2 signals!
    print("\n=== [C6: Entry Gap & ThickTrail_pk20_dd9 / ZT-Ride Exit Paired-Diff on C2/C5] ===")
    sc_c5 = np.where(sc_base2 > -1e8, sc_base2 + np.where(near_elig & (res_cnt >= 3), 6.0, np.where(near_elig & (res_cnt == 2), 3.0, 0.0)), -1e9)
    sig_m = (sc_c5 >= 96.5) & (gap >= -2.0) & (gap <= 4.5) & (m_is | m_val)
    ent_ti = (_a("sig_ti")[sig_m].astype(np.int32) + 1); jj_s = _a("j")[sig_m].astype(np.int32)
    ds_s = ds[sig_m]; h_old = h_2[sig_m]
    for ex_nm, cfg_n in [
        ("ZT_ext=0 vs ZT_ext=3", {"zt_ext_max": 0, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}),
        ("ZT_ext=5 vs ZT_ext=3", {"zt_ext_max": 5, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}),
        ("ThickTrail_pk20_dd9", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}),
        ("ThickTrail_pk22_dd10", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.22, "harv_dd": 0.10}),
    ]:
        rpd = eval_exit_paired_diff(px, ds_s, ent_ti, jj_s, h_old, ex_c0, h_old, cfg_n)
        ai, av = rpd["is"], rpd["val_ex924"]
        print(f"  {ex_nm:24s} | IS: dMean={ai['d_mean_pp']:+.3f}pp chg={ai['n_chg']}(W{ai['better']}/L{ai['worse']},wr={ai['chg_wr_pct']}%) | VAL: dMean={av['d_mean_pp']:+.3f}pp chg={av['n_chg']}(W{av['better']}/L{av['worse']},wr={av['chg_wr_pct']}%)")

    # Entry branch sweet zone test on C5 slot & DEW
    is_cat = np.isin(br_2, ["POL", "US", "SG", "IGN"]); is_pbr = np.isin(br_2, ["PB", "ROT"])
    for nm_g, bg in [
        ("Orig [-2.0, +4.5]", {}),
        ("BranchSweet Cat[-1.5,+5.0]/PbRot[-2.0,+3.0]", {"POL": (-1.5, 5.0), "US": (-1.5, 5.0), "SG": (-1.5, 5.0), "IGN": (-1.5, 5.0), "PB": (-2.0, 3.0), "ROT": (-2.0, 3.0)}),
        ("BranchSweet Cat[-1.5,+5.5]/PbRot[-2.0,+3.5]", {"POL": (-1.5, 5.5), "US": (-1.5, 5.5), "SG": (-1.5, 5.5), "IGN": (-1.5, 5.5), "PB": (-2.0, 3.5), "ROT": (-2.0, 3.5)}),
    ]:
        for ex_nm_s, ex_u in [("OrigExit(pk16/dd6)", ex_c0), ("ThickTrail(pk20/dd9)", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09})]:
            qd = build_w10_queue(df, px, sc_c5, 96.5, h_2, br_2, tie_arr=tie_ortho, res_cnt_arr=res_cnt, end_cutoff=VAL_HI)
            riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, 96.5, ex_u, True, -2.0, 4.5, branch_gaps=bg)
            mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
            print(f"  [{nm_g:42s} | {ex_nm_s:20s}]: IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%,n={m_all['n']})")


if __name__ == "__main__":
    main()
