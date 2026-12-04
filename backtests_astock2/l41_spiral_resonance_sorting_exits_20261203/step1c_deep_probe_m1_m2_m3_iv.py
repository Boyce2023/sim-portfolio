#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_deep_probe_m1_m2_m3_iv.py — Deep IS + VAL_EX924 probe (ZERO VAULT) for B1/B2/B3/B4."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import (  # noqa: E402
    CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    col_f32, compute_quantile_mono, load_l41_fwd, load_l41_mkt_ew,
    load_l41_pool, load_px_hub, pwl, slice_d15_metrics,
)
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from step1b_calibrate_m1_m2_m3_iv import EX_C6, eval_slot_and_grid  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402
from w10_sim_engine import build_w10_queue, run_w10_sim  # noqa: E402

assert "yfinance" not in sys.modules


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI
    fwd = load_l41_fwd("iv")
    mkt_df = load_l41_mkt_ew("iv")
    feat = prepare_w10_features(df, px)

    ds = feat["ds"]
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_iv = m_is | m_val
    gap = fwd["gap_pct"].to_numpy(float)
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

    sp2 = col_f32(df, "t2_bsub_sp2")
    bcn08 = col_f32(df, "t2_bsub_bcn08")
    ext_zt = col_f32(df, "t2_bsub_ext_zt_sh")
    cold = col_f32(df, "t2_bsub_cold_ign")
    cold_max = np.maximum(cold, col_f32(df, "kpl_best_cold_ign"))
    t2_dual = col_f32(df, "t2_dual_t4")
    t2_brk = col_f32(df, "t2_any_brk")
    lasa = col_f32(df, "lhb_lasa_buy_pct")
    inst1 = col_f32(df, "stk_lhb_inst_to_amt")
    inst10 = col_f32(df, "stk_lhb_inst_10d_to_amt20")
    b180 = feat["b180"]
    tie_base = feat["tie_ortho"]

    c8 = feat["comp8"]
    iw = feat["in_w8"]
    sc_pol = np.where(iw, c8["sc_pol"] - 22.0, -1e9)
    sc_us = np.where(iw, c8["sc_us"] - 10.0, -1e9)
    sc_sg = np.where(iw, c8["sc_sg"], -1e9)
    sc_pb = np.where(iw, c8["sc_pb"] - 12.0, -1e9)
    sc_ign = np.where(iw, c8["sc_ign"] + 38.0, -1e9)

    dim2 = ((t2_dual >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)

    # 1. Baseline B0 & B1 9-grid check for apples-to-apples reference
    print("=== [1. B0 & B1 Baseline 9-Grid Check on IS+VAL] ===")
    for nm, use_ign in [("B0_C6", True), ("B1_5Core_NoIGN", False)]:
        stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb] + ([sc_ign] if use_ign else []) + [feat["sc_rot_v10"] - 3.0])
        names = ["POL", "US", "SG", "PB"] + (["IGN"] if use_ign else []) + ["ROT"]
        holds = [15, 20, 10, 10] + ([5] if use_ign else []) + [8]
        idx = np.argmax(stk, axis=0)
        sc_b = stk[idx, np.arange(len(df))]
        br = np.array([names[k] for k in idx], dtype=object)
        hd = np.array([holds[k] for k in idx], dtype=np.int16)
        rcnt = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16) + dim2 + dim3 + dim4
        bonus = np.where((sc_b >= 92.0) & (rcnt >= 3), 6.0, np.where((sc_b >= 92.0) & (rcnt == 2), 3.0, 0.0))
        sc = np.where(sc_b > -1e8, sc_b + bonus, -1e9)
        t1_iv = eval_daily_top1_ew(sc, tie_base, gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_iv)
        ev = eval_slot_and_grid(px, df, sc, 95.0, hd, br, tie_base, rcnt, EX_C6)
        print(f"  {nm:16s}: Top1_IV={t1_iv['mean']:+.3f}%(a={t1_iv['alpha']:+.3f}%,n={t1_iv['n_day']}) | IS={ev['is']:5.2f} VAL={ev['val']:4.2f} IV={ev['iv']:5.2f}(ex3={ev['ex3']:4.2f},mdd={ev['mdd']:5.1f}%,n={ev['n']}) 9g={ev['g9_med']:5.2f}(min={ev['g9_min']:4.2f})")

    # 2. Clean Centered ROT Spiral (only positive verified features: t2_dual_t4, sp2, ext_zt, bcn08, -t2_brk)
    rot_elig = feat["sc_rot_v10"] > -1e8
    rot_sp_clean = (
        pwl(t2_dual, [20.0, 40.0, 62.0], [-2.0, 0.0, 4.0])
        + pwl(sp2, [0.0, 0.18, 0.35], [-2.0, 0.0, 4.0])
        + pwl(ext_zt, [0.015, 0.028, 0.050], [-2.0, 0.0, 4.0])
        + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        - t2_brk * 2.0
    )
    print(f"\n  rot_sp_clean mean on rot_elig(sc>=86): {np.mean(rot_sp_clean[rot_elig & (feat['sc_rot_v10']>=86.0)]):.2f}")

    # Test B2 grid: ROT spiral + 5-Dim Resonance (+3/+6/+9) with thr around 95..97 and res_gate 91..92
    print("\n=== [2. B2 Clean Spiral ROT + 5-Dim Resonance Plateau Check (IS+VAL)] ===")
    names5 = ["POL", "US", "SG", "PB", "ROT"]
    holds5 = [15, 20, 10, 10, 8]
    for w_sp in (0.5, 0.8, 1.0):
        for roff in (-4.0, -3.0, -2.0):
            sc_rot_c = np.where(rot_elig, feat["sc_rot_v10"] + w_sp * rot_sp_clean + roff, -1e9)
            stk5 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_c])
            idx5 = np.argmax(stk5, axis=0)
            sc_b = stk5[idx5, np.arange(len(df))]
            br5 = np.array([names5[k] for k in idx5], dtype=object)
            hd5 = np.array([holds5[k] for k in idx5], dtype=np.int16)
            dim5 = (((sp2 >= 0.25).astype(np.int16) + (bcn08 >= 1.0).astype(np.int16) + (ext_zt >= 0.04).astype(np.int16)) >= 2).astype(np.int16)
            rcnt5 = ((stk5 >= 86.0).sum(axis=0) >= 2).astype(np.int16) + dim2 + dim3 + dim4 + dim5
            for rg, thr_c in [(91.0, 95.0), (92.0, 95.0), (92.0, 96.0), (92.0, 97.0)]:
                bonus = np.where((sc_b >= rg) & (rcnt5 >= 4), 9.0, np.where((sc_b >= rg) & (rcnt5 == 3), 6.0, np.where((sc_b >= rg) & (rcnt5 == 2), 3.0, 0.0)))
                sc_r = np.where(sc_b > -1e8, sc_b + bonus, -1e9)
                t1_iv = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br5, hd5, fwd_cols, mkt_maps, thr_c, -2.0, 4.5, m_iv)
                t1_i = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br5, hd5, fwd_cols, mkt_maps, thr_c, -2.0, 4.5, m_is)
                t1_v = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br5, hd5, fwd_cols, mkt_maps, thr_c, -2.0, 4.5, m_val)
                ev = eval_slot_and_grid(px, df, sc_r, thr_c, hd5, br5, tie_base, rcnt5, EX_C6)
                print(f"  w={w_sp:.1f} r{roff:+.0f} g{rg:.0f} t{thr_c:.0f}: Top1(IS={t1_i['mean']:+.2f}/VAL={t1_v['mean']:+.2f}/IV={t1_iv['mean']:+.3f}%,a={t1_iv['alpha']:+.3f}%) | IS={ev['is']:5.2f} VAL={ev['val']:4.2f} IV={ev['iv']:5.2f}(ex3={ev['ex3']:4.2f},mdd={ev['mdd']:5.1f}%,n={ev['n']}) 9g={ev['g9_med']:5.2f}(min={ev['g9_min']:4.2f})")

    # 3. Inspect WHY 9g dropped (thr vs hold_mult) on a representative B2 (w=0.8, r-3, g92, t96)
    print("\n=== [3. Diagnose 9-Grid Breakdown on B2 (w=0.8, r-3, g92, t96) vs B1] ===")
    sc_rot_x = np.where(rot_elig, feat["sc_rot_v10"] + 0.8 * rot_sp_clean - 3.0, -1e9)
    stk_x = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_x])
    idx_x = np.argmax(stk_x, axis=0)
    sc_bx = stk_x[idx_x, np.arange(len(df))]
    br_x = np.array([names5[k] for k in idx_x], dtype=object)
    hd_x = np.array([holds5[k] for k in idx_x], dtype=np.int16)
    dim5_x = (((sp2 >= 0.25).astype(np.int16) + (bcn08 >= 1.0).astype(np.int16) + (ext_zt >= 0.04).astype(np.int16)) >= 2).astype(np.int16)
    rcnt_x = ((stk_x >= 86.0).sum(axis=0) >= 2).astype(np.int16) + dim2 + dim3 + dim4 + dim5_x
    sc_x = np.where(sc_bx > -1e8, sc_bx + np.where((sc_bx >= 92.0) & (rcnt_x >= 4), 9.0, np.where((sc_bx >= 92.0) & (rcnt_x == 3), 6.0, np.where((sc_bx >= 92.0) & (rcnt_x == 2), 3.0, 0.0))), -1e9)
    qd_x = build_w10_queue(df, px, sc_x, 94.0, hd_x, br_x, tie_arr=tie_base, res_cnt_arr=rcnt_x, end_cutoff=VAL_HI)
    for hm in (0.8, 1.0, 1.2):
        row_s = []
        for dt in (-1.0, 0.0, 1.0):
            r = run_w10_sim(px, qd_x, IS_LO, VAL_HI, 30.0, 96.0 + dt, EX_C6, True, -2.0, 4.5, hold_mult=hm)
            ma = slice_d15_metrics(r, IS_LO, VAL_HI, True)
            row_s.append(f"t{96+dt:.0f}:{ma['mult']:5.2f}x(n={ma['n']})")
        print(f"  hm={hm:.1f}: " + " | ".join(row_s))

    # 4. Inspect Module 3 (10cmFB) deeper: what happens inside sp2>=0.25 & bcn08>=1 & lasa<=10 across gap & non-crowding?
    print("\n=== [4. Deep Probe 10cmFB Gap & Non-Crowding (IS+VAL)] ===")
    buy_ok = (col_f32(df, "buyable_t1o") == 1) & (col_f32(df, "tox_90d_t1_0925") == 0) & (col_f32(df, "reg_risk_10d") == 0) & (col_f32(df, "is_yizi") == 0)
    abps = col_f32(df, "stk_amt_mkt_bps"); fc = col_f32(df, "fund_cnt")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    fb_core = (
        iw & safe & (col_f32(df, "is_20cm") == 0) & (col_f32(df, "is_zt") == 1) & (col_f32(df, "streak") == 1)
        & (abps >= 2.5) & (col_f32(df, "prev_pos_60d_box", 0.5) <= 0.68) & (col_f32(df, "dist_ma20") <= 0.22)
        & (col_f32(df, "real_turn") <= 24.0) & (lasa <= 12.0) & (sp2 >= 0.25) & (bcn08 >= 1.0)
    )
    y5 = fwd_cols[5]
    for g_lo, g_hi in [(-2.0, 4.5), (0.5, 5.5), (1.0, 5.5), (1.0, 6.5)]:
        mm = fb_core & m_iv & (gap >= g_lo) & (gap <= g_hi) & np.isfinite(y5)
        mi_m = mm & m_is; mv_m = mm & m_val
        print(f"  fb_core gap[{g_lo:+.1f},{g_hi:+.1f}]: n={mm.sum():3d} (IS={mi_m.sum():3d},VAL={mv_m.sum():2d}) | y5={np.mean(y5[mm])*100:+.2f}% (IS={np.mean(y5[mi_m])*100 if mi_m.any() else 0:+.2f}%, VAL={np.mean(y5[mv_m])*100 if mv_m.any() else 0:+.2f}%) wr={(y5[mm]>0).mean()*100:.1f}%")
    # Check ONLY on days when NO 5-core candidate already passes thr (non-crowding fill!)
    has_5core_day = set(ds[(sc_x >= 96.0) & (gap >= -2.0) & (gap <= 4.5)].tolist())
    no_5core = np.array([str(d) not in has_5core_day for d in ds], dtype=bool)
    for g_lo, g_hi in [(-2.0, 4.5), (1.0, 5.5)]:
        mm = fb_core & m_iv & no_5core & (gap >= g_lo) & (gap <= g_hi) & np.isfinite(y5)
        mi_m = mm & m_is; mv_m = mm & m_val
        print(f"  fb_core NON-CROWD gap[{g_lo:+.1f},{g_hi:+.1f}]: n={mm.sum():3d} (IS={mi_m.sum():3d},VAL={mv_m.sum():2d}) | y5={np.mean(y5[mm])*100:+.2f}% (IS={np.mean(y5[mi_m])*100 if mi_m.any() else 0:+.2f}%, VAL={np.mean(y5[mv_m])*100 if mv_m.any() else 0:+.2f}%) wr={(y5[mm]>0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
