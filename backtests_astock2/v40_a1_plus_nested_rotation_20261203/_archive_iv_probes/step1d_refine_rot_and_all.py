#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_refine_rot_and_all.py — Refine clean ROT & test C0..C6 strictly on IS + VAL_EX924."""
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
    # Test clean dual-index regime (CSI300 or 20cm growth index > MA60, without micro-cap EW noise)
    g_bull = hyst(gt_ma(c300, 60) | gt_ma(idx20, 60), 3, 3)
    r_reb = gt_ma(c300, 10) | gt_ma(idx20, 10) | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0)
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

    y8, y10 = fwd["fwd_8d"].to_numpy(float), fwd["fwd_10d"].to_numpy(float)
    gap = fwd["gap_pct"].to_numpy(float)
    in_w8 = _a("in_w8") == 1

    print(f"Dual-Idx (c300|20cm) active days: IS={reg_rot_day[px['dates'] <= IS_HI].sum()}, VAL_EX924={reg_rot_day[(px['dates'] >= VAL_LO) & (px['dates'] <= VAL_HI) & (~((px['dates'] >= CUTOFF_924_LO) & (px['dates'] <= CUTOFF_924_HI)))].sum()}")

    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa = _a("lhb_lasa_buy_pct"); lasa5 = _a("lhb_lasa_5d_max"); fc = _a("fund_cnt"); abps = _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])

    sw_r20 = _a("sw2_pct_r20", 0.5); sw_r5 = _a("sw2_pct_r5", 0.5); sw_dd = _a("sw2_dd120")
    b180 = _a("brk_180d"); rt20 = _a("real_turn_20d", 99.0); t20 = _a("turn_20d_mean", 99.0)
    d60 = _a("dist_ma60"); d20 = _a("dist_ma20"); cr20 = _a("csrk_ret20", 0.5)
    fyl = _a("fund_yoy_log"); hpy = _a("hold_pct_float_yoy"); pmh = _a("pm_hold")
    ret = _a("ret"); ma_gt = _a("ma20_gt_ma60"); p60 = _a("prev_pos_60d_box", 0.5)

    # Clean ROT Coiled-Leader Universe (no 5-way AND needle, uses pwl!)
    # Notice: coiled base (d60 <= 0.22, p60 <= 0.90) + mild turnover (rt20 <= 7.5) + strong sector (sw_r20 >= 0.55) + brk_180d >= 0.84
    rot_elig = (
        safe & reg_rot & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0) & (abps >= 2.0)
        & (d20 >= 0.0) & (d60 <= 0.22) & (b180 >= 0.84) & (rt20 <= 7.5)
        & (sw_r20 >= 0.50) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot = np.where(
        rot_elig,
        pwl(sw_r20, [0.50, 0.72, 0.90, 1.00], [4.0, 14.0, 22.0, 26.0])
        + pwl(sw_r5, [0.30, 0.65, 0.92], [0.0, 6.0, 10.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.25], [0.0, 6.0, 11.0, 14.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [4.0, 12.0, 18.0, 22.0])
        + pwl(rt20, [1.2, 3.2, 5.5, 7.5], [18.0, 16.0, 8.0, -2.0])
        + pwl(d60, [-0.02, 0.08, 0.16, 0.22], [16.0, 14.0, 6.0, 0.0])
        + pwl(fyl, [-0.4, 0.0, 0.4, 1.4], [-3.0, 3.0, 10.0, 16.0])
        + pwl(hpy, [-0.5, 0.0, 0.5, 2.0], [-2.0, 2.0, 6.0, 10.0])
        + pwl(pmh, [0.0, 1.0, 3.0], [0.0, 6.0, 10.0])
        + inst_bonus * 0.5 + demine,
        -1e9,
    )

    tie_ortho = cr20 * 0.5 + sw_r20 * 0.5
    h10 = np.full(len(df), 10, dtype=np.int16)
    br_r = np.full(len(df), "ROT", dtype=object)

    mi = compute_quantile_mono(sc_rot[rot_elig & m_is], y10[rot_elig & m_is], 5)
    mv = compute_quantile_mono(sc_rot[rot_elig & m_val], y10[rot_elig & m_val], 5)
    print(f"\n=== [CLEAN COILED ROT SOLO (C1) IS={mi['bin_spearman']} {[b['mean_pct'] for b in mi['bins']]} | VAL={mv['bin_spearman']} {[b['mean_pct'] for b in mv['bins']]}] ===")
    for q in (0.60, 0.75, 0.85, 0.92, 0.96):
        thr = float(np.quantile(sc_rot[rot_elig & m_is], q))
        mm_i = rot_elig & (sc_rot >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_is & np.isfinite(y10)
        mm_v = rot_elig & (sc_rot >= thr) & (gap >= -2.0) & (gap <= 3.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        qd = build_w10_queue(df, px, sc_rot, thr, h10, br_r, tie_arr=tie_ortho, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr, {"zt_ext_max": 3}, True, -2.0, 3.5)
        mis, mvl = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        print(f"  q={q:.2f}(thr={thr:5.1f}): DEW_IS={di.mean()*100 if len(di) else 0:+5.2f}%({len(di)}d) DEW_VAL={dv.mean()*100 if len(dv) else 0:+5.2f}%({len(dv)}d) | SLOT IS={mis['mult']:5.2f}x(n={mis['n']:2d},mdd={mis['mdd_pct']:5.1f}%) VAL={mvl['mult']:5.2f}x(n={mvl['n']:2d},mdd={mvl['mdd_pct']:5.1f}%) IV={mis['mult']*mvl['mult']:5.2f}x")

    # Test nesting into A1 (C2)
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    sc_pol_1c = np.where(in_w8, comp8["sc_pol"] - 22.0, -1e9)
    sc_us_1c = np.where(in_w8, comp8["sc_us"] - 10.0, -1e9)
    sc_sg_1c = np.where(in_w8, comp8["sc_sg"], -1e9)
    sc_pb_1c = np.where(in_w8, comp8["sc_pb"] - 12.0, -1e9)
    sc_ign_1c = np.where(in_w8, comp8["sc_ign"] + 38.0, -1e9)
    ex_c0 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}

    print("\n=== [C2 NESTING CLEAN COILED ROT INTO A1 (IS + VAL_EX924)] ===")
    for roff in (-22.0, -18.0, -14.0, -10.0, -6.0):
        stk = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot + roff])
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
        mm_i = (sc_u >= 93.96) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10)
        mm_v = (sc_u >= 93.96) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        print(f"  rot_off={roff:+5.1f}: DEW_IS={di.mean()*100:+5.2f}% DEW_VAL={dv.mean()*100:+5.2f}% | SLOT IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%) rot={rcnt}(avg={r_mean:+.2f}%)")

    # Test C5 Resonance properly WITHOUT dropping threshold to 83! Keep thr in [94, 96, 98]
    print("\n=== [C5 RESONANCE (KEEPING THR IN 94..97 ON C2 rot_off=-14.0)] ===")
    sc_rot_1c = sc_rot - 14.0
    stk2 = np.vstack([sc_pol_1c, sc_us_1c, sc_sg_1c, sc_pb_1c, sc_ign_1c, sc_rot_1c])
    idx2 = np.argmax(stk2, axis=0)
    sc_base2 = stk2[idx2, np.arange(len(df))]
    brs = ["POL", "US", "SG", "PB", "IGN", "ROT"]
    hds = [15, 20, 10, 10, 5, 10]
    br_2 = np.array([brs[i] for i in idx2], dtype=object)
    h_2 = np.array([hds[i] for i in idx2], dtype=np.int16)

    n_br_85 = (stk2 >= 85.0).sum(axis=0)
    dim_theme = ((_a("t2_dual_t4") >= 58.0) | (sw_r20 >= 0.80)).astype(int)
    dim_tech = ((b180 >= 0.90) | (sc_sg_1c >= 85.0) | (sc_pb_1c >= 85.0)).astype(int)
    dim_inst = ((lasa <= 12.0) & ((_a("stk_lhb_inst_to_amt") >= 0.02) | (_a("stk_lhb_inst_10d_to_amt20") >= 0.05) | (pmh >= 1.0) | (fyl >= 0.30))).astype(int)
    res_dim = dim_theme + dim_tech + dim_inst + (n_br_85 >= 2).astype(int)

    for res_nm, bonus, thr_t in [
        ("C2_Base(no_res)", np.zeros(len(df)), 93.96),
        ("MB_only(+4/+8) t94", np.where(n_br_85 >= 3, 8.0, np.where(n_br_85 == 2, 4.0, 0.0)), 93.96),
        ("MB_only(+4/+8) t96", np.where(n_br_85 >= 3, 8.0, np.where(n_br_85 == 2, 4.0, 0.0)), 96.0),
        ("4Dim(+4/+8) t96", np.where(res_dim >= 3, 8.0, np.where(res_dim == 2, 4.0, 0.0)), 96.0),
        ("4Dim(+4/+8) t98", np.where(res_dim >= 3, 8.0, np.where(res_dim == 2, 4.0, 0.0)), 98.0),
        ("4Dim(+3/+6) t96", np.where(res_dim >= 3, 6.0, np.where(res_dim == 2, 3.0, 0.0)), 96.0),
    ]:
        sc_r = np.where(sc_base2 > -1e8, sc_base2 + bonus, -1e9)
        mm_i = (sc_r >= thr_t) & (gap >= -2.0) & (gap <= 4.5) & m_is & np.isfinite(y10)
        mm_v = (sc_r >= thr_t) & (gap >= -2.0) & (gap <= 4.5) & m_val & np.isfinite(y10)
        di = pd.Series(y10[mm_i]).groupby(ds[mm_i]).mean(); dv = pd.Series(y10[mm_v]).groupby(ds[mm_v]).mean()
        qd = build_w10_queue(df, px, sc_r, thr_t, h_2, br_2, tie_arr=tie_ortho, res_cnt_arr=res_dim, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr_t, ex_c0, True, -2.0, 4.5)
        mi_s, mv_s, m_all = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        print(f"  {res_nm:22s}: DEW_IS={di.mean()*100:+5.2f}% DEW_VAL={dv.mean()*100:+5.2f}% | SLOT IS={mi_s['mult']:5.2f}x VAL={mv_s['mult']:5.2f}x IV={m_all['mult']:5.2f}x(ex3={m_all['ex3_mult']:5.2f}x,mdd={m_all['mdd_pct']:5.1f}%,n={m_all['n']})")


if __name__ == "__main__":
    main()
