#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_calibrate_is_val.py — Systematic IS+VAL_EX924 Calibration & Paired-Diff Exit Mirror.
Strictly <= 2025-06-30 (ZERO VAULT ACCESS).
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
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst
from _w8_atomic_scorers import compute_pure_atomic_components


def main() -> None:
    px = load_px_hub("2025-06-30")
    c300, ew_idx, idx20 = build_causal_indices(px)
    g_bull = hyst(gt_ma(c300, 60) | gt_ma(ew_idx, 60) | gt_ma(idx20, 60), 3, 3)
    r_reb = gt_ma(c300, 10) | gt_ma(ew_idx, 10) | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(ew_idx).pct_change(5).fillna(0).to_numpy() > 0)
    reg_rot_day = g_bull & r_reb

    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    ds = df["date"].astype(str).to_numpy()
    ti_arr = np.array([px["d2i"][d] for d in ds], dtype=np.int32)
    reg_rot = reg_rot_day[ti_arr]

    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    y5, y8, y10 = fwd["fwd_5d"].to_numpy(float), fwd["fwd_8d"].to_numpy(float), fwd["fwd_10d"].to_numpy(float)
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

    sw_r20 = _a("sw2_pct_r20", 0.5); sw_r5 = _a("sw2_pct_r5", 0.5); sw_t4 = _a("sw2_pct_t4", 0.5)
    sw_dd = _a("sw2_dd120"); b180 = _a("brk_180d"); rt20 = _a("real_turn_20d", 99.0); d60 = _a("dist_ma60")
    d20 = _a("dist_ma20"); cr20 = _a("csrk_ret20", 0.5); irk20 = _a("intra_sw2_rk_r20", 0.5)
    fyl = _a("fund_yoy_log"); hpy = _a("hold_pct_float_yoy"); pmh = _a("pm_hold"); pmn = _a("pm_new_or_add")
    ret = _a("ret"); ma_gt = _a("ma20_gt_ma60")

    # Zero raw fund_cnt in ROT scoring! Strictly same-caliber YoY (fund_yoy_log, hold_pct_float_yoy) + Top50 PM + LHB inst!
    rot_elig = (
        safe & reg_rot & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0)
        & (ma_gt == 1) & (d20 >= -0.02) & (d60 <= 0.25) & (b180 >= 0.84) & (rt20 <= 8.0)
        & (ret >= -0.02) & (ret <= 0.085) & (sw_r20 >= 0.45)
    )
    sc_rot_clean = np.where(
        rot_elig,
        pwl(sw_r20, [0.45, 0.70, 0.90, 1.00], [2.0, 12.0, 20.0, 24.0])
        + pwl(sw_r5, [0.30, 0.65, 0.92], [0.0, 6.0, 11.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.25], [0.0, 6.0, 12.0, 16.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [4.0, 12.0, 20.0, 24.0])
        + pwl(rt20, [1.2, 3.5, 6.0, 8.0], [20.0, 17.0, 7.0, -4.0])
        + pwl(d60, [-0.02, 0.10, 0.18, 0.25], [16.0, 14.0, 4.0, -4.0])
        + pwl(fyl, [-0.4, 0.0, 0.4, 1.4], [-3.0, 3.0, 10.0, 16.0])
        + pwl(hpy, [-0.5, 0.0, 0.5, 2.0], [-2.0, 2.0, 6.0, 10.0])
        + pwl(pmh, [0.0, 1.0, 3.0], [0.0, 6.0, 10.0])
        + inst_bonus * 0.5 + demine,
        -1e9,
    )

    tie_ortho = cr20 * 0.5 + sw_r20 * 0.5
    h8 = np.full(len(df), 8, dtype=np.int16)
    h10 = np.full(len(df), 10, dtype=np.int16)
    br_r = np.full(len(df), "ROT", dtype=object)

    print("=== [1. CLEAN ROT SOLO (C1, zero fund_cnt caliber bug) IS + VAL_EX924] ===")
    mi = compute_quantile_mono(sc_rot_clean[rot_elig & m_is], y10[rot_elig & m_is], 5)
    mv = compute_quantile_mono(sc_rot_clean[rot_elig & m_val], y10[rot_elig & m_val], 5)
    print(f"  5-Bin Mono: IS={mi['bin_spearman']} {[b['mean_pct'] for b in mi['bins']]} | VAL={mv['bin_spearman']} {[b['mean_pct'] for b in mv['bins']]}")
    for q in (0.85, 0.92, 0.96, 0.985):
        thr = float(np.quantile(sc_rot_clean[rot_elig & m_is], q))
        mm_i = rot_elig & (sc_rot_clean >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_is & np.isfinite(y10)
        mm_v = rot_elig & (sc_rot_clean >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean()
        dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        qd = build_w10_queue(df, px, sc_rot_clean, thr, h10, br_r, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr, {"zt_ext_max": 3}, True, -2.0, 3.5)
        mis, mvl = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        print(f"  q={q:.3f}(thr={thr:5.1f}): DEW_IS={di.mean()*100:+5.2f}%({len(di)}d) DEW_VAL={dv.mean()*100:+5.2f}%({len(dv)}d) | SLOT IS={mis['mult']:5.2f}x(n={mis['n']:2d}) VAL={mvl['mult']:5.2f}x(n={mvl['n']:2d}) IV={mis['mult']*mvl['mult']:5.2f}x")

    # 2. Nesting into A1 (C2): sweep rot_off finely in IS+VAL
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol_1c = np.where(in_w8, comp8["sc_pol"] - 22.0, -1e9)
    sc_us_1c = np.where(in_w8, comp8["sc_us"] - 10.0, -1e9)
    sc_sg_1c = np.where(in_w8, comp8["sc_sg"], -1e9)
    sc_pb_1c = np.where(in_w8, comp8["sc_pb"] - 12.0, -1e9)
    sc_ign_1c = np.where(in_w8, comp8["sc_ign"] + 38.0, -1e9)
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    print("\n=== [2. C2 NESTED ROT CALIBRATION (IS + VAL_EX924)] ===")
    for roff in (-20.0, -17.0, -14.0, -11.0):
        stk = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot_clean + roff])
        idx = np.argmax(stk, axis=0)
        sc_u = stk[idx, np.arange(len(df))]
        brs = ["POL", "US", "SG", "PB", "IGN", "ROT"]
        hds = [15, 20, 10, 10, 5, 10]
        br_u = np.array([brs[i] for i in idx], dtype=object)
        h_u = np.array([hds[i] for i in idx], dtype=np.int16)
        qd = build_w10_queue(df, px, sc_u, 93.96, h_u, br_u, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, 93.96, ex_c0, True, -2.0, 4.5)
        mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        tr = riv["trades"]
        rcnt = int((tr["strat"] == "ROT").sum()) if not tr.empty else 0
        r_mean = round(float(tr.loc[tr["strat"] == "ROT", "ret_pct"].mean()), 2) if rcnt else 0.0
        # Daily EW on sc_u >= 93.96
        mm_i = (sc_u >= 93.96) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10)
        mm_v = (sc_u >= 93.96) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        print(f"  rot_off={roff:+5.1f}: DEW_IS={di.mean()*100:+5.2f}% DEW_VAL={dv.mean()*100:+5.2f}% | SLOT IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%) rot={rcnt}(avg={r_mean:+.2f}%)")

    # 3. C5 Resonance Test (multi-branch >=2 hit OR mainline+stock+inst coarse +4/+8 integer tiers)
    print("\n=== [3. C5 MULTI-BRANCH & MULTI-DIM RESONANCE ON C2 (rot_off=-14.0)] ===")
    roff_use = -14.0
    sc_rot_1c = sc_rot_clean + roff_use
    stk2 = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot_1c])
    idx2 = np.argmax(stk2, axis=0)
    sc_base2 = stk2[idx2, np.arange(len(df))]
    brs = ["POL", "US", "SG", "PB", "IGN", "ROT"]
    hds = [15, 20, 10, 10, 5, 10]
    br_2 = np.array([brs[i] for i in idx2], dtype=object)
    h_2 = np.array([hds[i] for i in idx2], dtype=np.int16)

    # Branch fire counts (coarse thresholds near active zone >= 84.0 in 1CORE scale!)
    n_br_84 = (stk2 >= 84.0).sum(axis=0)
    # Orthogonal 3-dim resonance: (1) Mainline sector/theme strong (t2_dual_t4>=60 or sw2_pct_r20>=0.80)
    # (2) Technical breakout/pullback (brk180>=0.90 or sc_pb_1c>=84 or sc_sg_1c>=84)
    # (3) Institutional & low Lhasa (lasa<=10 & (lhb_inst>0.02 or pm_hold>=1 or fyl>=0.30))
    dim_theme = ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int)
    dim_tech = ((b180 >= 0.90) | (sc_sg_1c >= 84.0) | (sc_pb_1c >= 84.0)).astype(int)
    dim_inst = ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (pmh >= 1.0) | (fyl >= 0.30))).astype(int)
    res_3d = dim_theme + dim_tech + dim_inst + (n_br_84 >= 2).astype(int)

    for res_nm, bonus in [
        ("No_Res(C2)", np.zeros(len(df))),
        ("MultiBranch(+4/+8)", np.where(n_br_84 >= 3, 8.0, np.where(n_br_84 == 2, 4.0, 0.0))),
        ("4Dim_Coarse(+3/+6)", np.where(res_3d >= 3, 6.0, np.where(res_3d == 2, 3.0, 0.0))),
        ("4Dim_Coarse(+4/+8)", np.where(res_3d >= 3, 8.0, np.where(res_3d == 2, 4.0, 0.0))),
        ("Combo_MB_or_3Dim(+4/+8)", np.where((n_br_84 >= 2) | (res_3d >= 3), np.where((n_br_84 >= 2) & (res_3d >= 3), 8.0, 4.0), 0.0)),
    ]:
        sc_res = np.where(sc_base2 > -1e8, sc_base2 + bonus, -1e9)
        thr_use = float(np.quantile(sc_res[(sc_res > -1e8) & m_is], 0.88)) if bonus.max() > 0 else 93.96
        # Test both fixed thr=95.0/96.0 and IS q88 matched selectivity!
        for thr_t in (93.96 if bonus.max() == 0 else thr_use,):
            mm_i = (sc_res >= thr_t) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10)
            mm_v = (sc_res >= thr_t) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
            di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
            qd = build_w10_queue(df, px, sc_res, thr_t, h_2, br_2, tie_arr=tie_ortho, res_cnt_arr=res_3d, end_cutoff=VAL_HI)
            riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr_t, ex_c0, True, -2.0, 4.5)
            mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
            print(f"  {res_nm:24s} thr={thr_t:5.2f}: DEW_IS={di.mean()*100:+5.2f}% DEW_VAL={dv.mean()*100:+5.2f}% | SLOT IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%,n={m_all['n']})")

    # 4. Entry Gap Optimization (Daily-EW on C2 signals!)
    print("\n=== [4. ENTRY GAP OPTIMIZATION ON C2 SIGNALS (IS + VAL_EX924 Daily-EW)] ===")
    base_sig = sc_base2 >= 93.96
    is_cat_mom = np.isin(br_2, ["POL", "US", "SG", "IGN"])
    is_pb_rot = np.isin(br_2, ["PB", "ROT"])
    for nm_g, gm in [
        ("Orig [-2.0, +4.5]", (gap >= -2.0) & (gap <= 4.5)),
        ("Wide [-3.0, +5.5]", (gap >= -3.0) & (gap <= 5.5)),
        ("BranchSweet: CatMom[-1.5,+5.5] + PbRot[-2.0,+3.0]", (is_cat_mom & (gap >= -1.5) & (gap <= 5.5)) | (is_pb_rot & (gap >= -2.0) & (gap <= 3.0))),
        ("BranchSweet2: CatMom[-1.0,+5.0] + PbRot[-2.0,+3.0]", (is_cat_mom & (gap >= -1.0) & (gap <= 5.0)) | (is_pb_rot & (gap >= -2.0) & (gap <= 3.0))),
        ("BranchSweet3: CatMom[-2.0,+5.0] + PbRot[-2.0,+3.5]", (is_cat_mom & (gap >= -2.0) & (gap <= 5.0)) | (is_pb_rot & (gap >= -2.0) & (gap <= 3.5))),
    ]:
        mi_m = base_sig & gm & m_is & np.isfinite(y10)
        mv_m = base_sig & gm & m_val & np.isfinite(y10)
        di = pd.Series(y10[mi_m]).groupby(ds[mi_m]).mean(); dv = pd.Series(y10[mv_m]).groupby(ds[mv_m]).mean()
        print(f"  {nm_g:50s}: IS={di.mean()*100:+5.2f}%({mi_m.sum()}) VAL={dv.mean()*100:+5.2f}%({mv_m.sum()})")

    # 5. Exit Paired-Difference Mirror (IDENTICAL signal set: C2 signals with gap[-2, 4.5]!)
    print("\n=== [5. EXIT PAIRED-DIFFERENCE MIRROR ON IDENTICAL C2 SIGNALS (IS + VAL_EX924)] ===")
    sig_m = (sc_base2 >= 93.96) & (gap >= -2.0) & (gap <= 4.5) & (m_is | m_val)
    ent_ti = (_a("sig_ti")[sig_m].astype(np.int32) + 1)
    jj_s = _a("j")[sig_m].astype(np.int32)
    ds_s = ds[sig_m]
    br_s = br_2[sig_m]
    h_old = h_2[sig_m]

    # Define 2-3 coarse branch hold mappings to test
    h_short = np.array([12 if b == "POL" else (15 if b == "US" else (8 if b in ("SG", "PB", "ROT") else 5)) for b in br_s], dtype=np.int16)
    h_8d = np.array([10 if b in ("POL", "US") else (8 if b in ("SG", "PB", "ROT") else 5) for b in br_s], dtype=np.int16)

    for ex_nm, h_use, ex_cfg in [
        ("H_Short(FB5/Sw8/Cat12-15)", h_short, ex_c0),
        ("H_8d(FB5/Sw8/Cat10)", h_8d, ex_c0),
        ("ZT_Ride_5(zt_ext=5)", h_old, {**ex_c0, "zt_ext_max": 5}),
        ("EarlyCut_2d_-6%", h_old, {**ex_c0, "early_cut_days": 2, "early_cut_ret": 0.06, "early_cut_weak": True}),
        ("EarlyCut_2d_-5%", h_old, {**ex_c0, "early_cut_days": 2, "early_cut_ret": 0.05, "early_cut_weak": True}),
        ("ClimaxExit_3x_clv0.30", h_old, {**ex_c0, "climax_vol_mult": 3.0, "climax_clv": 0.30}),
        ("ThickTrail_pk18_dd8", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.18, "harv_dd": 0.08}),
        ("ThickTrail_pk20_dd9", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}),
        ("Combo_H8_EC6_Clx3_TT18", h_8d, {"zt_ext_max": 5, "early_cut_days": 2, "early_cut_ret": 0.06, "early_cut_weak": True, "climax_vol_mult": 3.0, "climax_clv": 0.30, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.18, "harv_dd": 0.08}),
        ("Combo_HoldOrig_EC6_Clx3_TT18", h_old, {"zt_ext_max": 5, "early_cut_days": 2, "early_cut_ret": 0.06, "early_cut_weak": True, "climax_vol_mult": 3.0, "climax_clv": 0.30, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.18, "harv_dd": 0.08}),
    ]:
        res_pd = eval_exit_paired_diff(px, ds_s, ent_ti, jj_s, h_old, ex_c0, h_use, ex_cfg)
        ai, av = res_pd["is"], res_pd["val_ex924"]
        print(
            f"  {ex_nm:30s} | IS: dMean={ai['d_mean_pp']:+.3f}pp dDEW={ai['d_daily_ew_pp']:+.3f}pp chg={ai['n_chg']}(W{ai['better']}/L{ai['worse']},wr={ai['chg_wr_pct']}%) q05={ai['q05_old_pct']}->{ai['q05_new_pct']}% | "
            f"VAL: dMean={av['d_mean_pp']:+.3f}pp dDEW={av['d_daily_ew_pp']:+.3f}pp chg={av['n_chg']}(W{av['better']}/L{av['worse']},wr={av['chg_wr_pct']}%) q05={av['q05_old_pct']}->{av['q05_new_pct']}%"
        )


if __name__ == "__main__":
    main()
