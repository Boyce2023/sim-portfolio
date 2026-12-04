#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_calibrate_m1_m2_m3_iv.py — Calibrate Modules 1, 2, 3 strictly on IS + VAL_EX924 (ZERO VAULT)."""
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
from w10_common_scorers import prepare_w10_features  # noqa: E402
from w10_sim_engine import build_w10_queue, run_w10_sim  # noqa: E402

assert "yfinance" not in sys.modules

EX_C6 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}


def eval_slot_and_grid(
    px: dict[str, Any], df: pd.DataFrame, sc: np.ndarray, thr: float,
    hd: np.ndarray, br: np.ndarray, tie: np.ndarray, rcnt: np.ndarray,
    ex_cfg: dict[str, Any], tier: np.ndarray | None = None,
) -> dict[str, Any]:
    sort_sc = sc if tier is None else np.where(sc >= thr, sc + tier * 1000.0, sc)
    thr_eff = thr if tier is None else thr
    # Wait: if tier * 1000.0 is added only when sc >= thr, then sort_sc >= thr is identical mask!
    # For 9-grid threshold dt in (-1, 0, +1), re-apply threshold on original sc!
    qd = build_w10_queue(df, px, sort_sc, thr - 2.0, hd, br, tie_arr=tie, res_cnt_arr=rcnt, end_cutoff=VAL_HI)
    # Wait: for 9-grid on tiered sort, thr+dt checks sort_sc >= thr+dt which fails if +1000*tier added!
    # Solution: if tier is passed, evaluate fixed thr for nominal and build queue per dt for grid!
    def _run(dt: float, hm: float) -> dict[str, Any]:
        if tier is None:
            r = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr + dt, ex_cfg, True, -2.0, 4.5, hold_mult=hm)
        else:
            sc_dt = np.where(sc >= (thr + dt), sc + tier * 1000.0, -1e9)
            q_dt = build_w10_queue(df, px, sc_dt, thr + dt, hd, br, tie_arr=tie, res_cnt_arr=rcnt, end_cutoff=VAL_HI)
            r = run_w10_sim(px, q_dt, IS_LO, VAL_HI, 30.0, thr + dt, ex_cfg, True, -2.0, 4.5, hold_mult=hm)
        return r

    r0 = _run(0.0, 1.0)
    mi = slice_d15_metrics(r0, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r0, VAL_LO, VAL_HI, True)
    ma = slice_d15_metrics(r0, IS_LO, VAL_HI, True)
    gm = []
    for hm in (0.8, 1.0, 1.2):
        for dt in (-1.0, 0.0, 1.0):
            rg = _run(dt, hm)
            gm.append(slice_d15_metrics(rg, IS_LO, VAL_HI, True)["mult"])
    return {
        "is": mi["mult"], "val": mv["mult"], "iv": ma["mult"],
        "ex3": ma["ex3_mult"], "mdd": ma["mdd_pct"], "n": ma["n"],
        "ties": r0["n_code6_ties"],
        "g9_med": round(float(np.median(gm)), 2),
        "g9_min": round(float(np.min(gm)), 2),
        "trades": r0["trades"],
    }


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
    rt20 = col_f32(df, "real_turn_20d", 99.0)
    tie_base = feat["tie_ortho"]

    c8 = feat["comp8"]
    iw = feat["in_w8"]
    sc_pol = np.where(iw, c8["sc_pol"] - 22.0, -1e9)
    sc_us = np.where(iw, c8["sc_us"] - 10.0, -1e9)
    sc_sg = np.where(iw, c8["sc_sg"], -1e9)
    sc_pb = np.where(iw, c8["sc_pb"] - 12.0, -1e9)

    # =========================================================
    # PART A: Module 1 Gap (1) — ROT Spiral + Beacon Smoothing
    # =========================================================
    rot_elig = feat["sc_rot_v10"] > -1e8
    rot_spiral_term = (
        pwl(t2_dual, [20.0, 35.0, 55.0, 72.0], [-2.0, 0.0, 4.0, 7.0])
        + pwl(sp2, [0.0, 0.15, 0.30, 0.45], [-2.0, 0.0, 4.0, 7.0])
        + pwl(ext_zt, [0.015, 0.028, 0.045, 0.065], [-2.0, 0.0, 4.0, 7.0])
        + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 2.0, 4.0])
        + pwl(cold, [0.0, 0.5, 2.0], [0.0, 1.5, 3.0])
        - t2_brk * 2.5
    )
    # Test mild (0.5x) vs standard (1.0x) spiral term on ROT solo first!
    print("=== [Module 1A: ROT Solo with Spiral+Beacon pwl() on IS + VAL_EX924] ===")
    for scale_lbl, w_sp in [("ROT_Base (w=0.0)", 0.0), ("ROT_Spiral_Mild (w=0.5)", 0.5), ("ROT_Spiral_Full (w=1.0)", 1.0)]:
        sc_r = np.where(rot_elig, feat["sc_rot_v10"] + w_sp * rot_spiral_term, -1e9)
        mi_m = compute_quantile_mono(sc_r[rot_elig & m_is], fwd_cols[8][rot_elig & m_is], 5)
        mv_m = compute_quantile_mono(sc_r[rot_elig & m_val], fwd_cols[8][rot_elig & m_val], 5)
        thr_r = float(np.quantile(sc_r[rot_elig & m_is], 0.90))
        h8 = np.full(len(df), 8, dtype=np.int16); br_r = np.full(len(df), "ROT", dtype=object)
        t1_i = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br_r, h8, fwd_cols, mkt_maps, thr_r, -2.0, 4.5, m_is)
        t1_v = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br_r, h8, fwd_cols, mkt_maps, thr_r, -2.0, 4.5, m_val)
        qd = build_w10_queue(df, px, sc_r, thr_r, h8, br_r, tie_arr=tie_base, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, thr_r, EX_C6, True, -2.0, 4.5)
        sm_i, sm_v, sm_a = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        print(f"  {scale_lbl:24s}: Mono(IS={mi_m['bin_spearman']}/VAL={mv_m['bin_spearman']}) | Top1=({t1_i['mean']:+.2f}%/{t1_v['mean']:+.2f}%) | SLOT IS={sm_i['mult']:.2f}x VAL={sm_v['mult']:.2f}x IV={sm_a['mult']:.2f}x(mdd={sm_a['mdd_pct']}%)")

    # =========================================================
    # PART B: Module 1 Gap (2) — 5-Dim Resonance (4 Base + Independent Spiral Breakout Dim)
    # =========================================================
    print("\n=== [Module 1B: 5-Core + ROT Spiral + 5-Dim Resonance (+3/+6/+9) Calibration on IS + VAL] ===")
    # Check w_sp in (0.5, 1.0) and rot_off in (-5, -4, -3) and 5th dim thresholds
    names5 = ["POL", "US", "SG", "PB", "ROT"]
    holds5 = [15, 20, 10, 10, 8]
    dim1_fn = lambda stk_m: ((stk_m >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((t2_dual >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)

    for w_sp in (0.5, 1.0):
        for roff in (-5.0, -3.0):
            sc_rot_c = np.where(rot_elig, feat["sc_rot_v10"] + w_sp * rot_spiral_term + roff, -1e9)
            stk5 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_c])
            idx5 = np.argmax(stk5, axis=0)
            sc_b = stk5[idx5, np.arange(len(df))]
            br5 = np.array([names5[k] for k in idx5], dtype=object)
            hd5 = np.array([holds5[k] for k in idx5], dtype=np.int16)
            rcnt_4 = dim1_fn(stk5) + dim2 + dim3 + dim4

            for sp_th, ez_th in [(0.25, 0.04), (0.30, 0.04)]:
                dim5 = (((sp2 >= sp_th).astype(np.int16) + (bcn08 >= 1.0).astype(np.int16) + (ext_zt >= ez_th).astype(np.int16)) >= 2).astype(np.int16)
                rcnt_5 = rcnt_4 + dim5
                for res_gate in (91.0, 92.0):
                    for thr_c in (95.0, 96.0, 97.0):
                        bonus = np.where(
                            (sc_b >= res_gate) & (rcnt_5 >= 4), 9.0,
                            np.where((sc_b >= res_gate) & (rcnt_5 == 3), 6.0,
                                     np.where((sc_b >= res_gate) & (rcnt_5 == 2), 3.0, 0.0)),
                        )
                        sc_r = np.where(sc_b > -1e8, sc_b + bonus, -1e9)
                        t1_i = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br5, hd5, fwd_cols, mkt_maps, thr_c, -2.0, 4.5, m_is)
                        t1_v = eval_daily_top1_ew(sc_r, tie_base, gap, ds, br5, hd5, fwd_cols, mkt_maps, thr_c, -2.0, 4.5, m_val)
                        ev = eval_slot_and_grid(px, df, sc_r, thr_c, hd5, br5, tie_base, rcnt_5, EX_C6)
                        print(f"  w={w_sp:.1f} r{roff:+.0f} sp({sp_th:.2f},{ez_th:.2f}) g{res_gate:.0f} t{thr_c:.0f}: Top1=({t1_i['mean']:+.2f}%/{t1_v['mean']:+.2f}%,a={t1_i['alpha']:+.2f}%/{t1_v['alpha']:+.2f}%) | IS={ev['is']:5.2f} VAL={ev['val']:4.2f} IV={ev['iv']:5.2f}(ex3={ev['ex3']:4.2f},mdd={ev['mdd']:5.1f}%,n={ev['n']}) 9g={ev['g9_med']:5.2f}(min={ev['g9_min']:4.2f})")

    # Also test B1 + 4-dim vs w_sp=0.5/1.0 cleanly side-by-side at matched default (roff=-4, sp0.28, g92, t96)
    # Wait: let's freeze our candidate B2 cleanly before testing Module 2 & 3!
    # Let's check Module 2 (4 Sorters) on a clean B2 candidate (say w_sp=0.5, roff=-4.0 or -3.0, sp0.25/0.30, res_gate=92.0, thr=96.0)
    print("\n=== [Module 2: Same-Day Multi-Candidate Sorting Engines (on B2 Candidate)] ===")
    w_sp_b2, roff_b2, sp_th_b2, ez_th_b2, rg_b2, thr_b2 = 0.5, -3.0, 0.25, 0.04, 92.0, 96.0
    sc_rot_b2 = np.where(rot_elig, feat["sc_rot_v10"] + w_sp_b2 * rot_spiral_term + roff_b2, -1e9)
    stk_b2 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_b2])
    idx_b2 = np.argmax(stk_b2, axis=0)
    sc_b_b2 = stk_b2[idx_b2, np.arange(len(df))]
    br_b2 = np.array([names5[k] for k in idx_b2], dtype=object)
    hd_b2 = np.array([holds5[k] for k in idx_b2], dtype=np.int16)
    dim5_b2 = (((sp2 >= sp_th_b2).astype(np.int16) + (bcn08 >= 1.0).astype(np.int16) + (ext_zt >= ez_th_b2).astype(np.int16)) >= 2).astype(np.int16)
    rcnt_b2 = dim1_fn(stk_b2) + dim2 + dim3 + dim4 + dim5_b2
    bonus_b2 = np.where((sc_b_b2 >= rg_b2) & (rcnt_b2 >= 4), 9.0, np.where((sc_b_b2 >= rg_b2) & (rcnt_b2 == 3), 6.0, np.where((sc_b_b2 >= rg_b2) & (rcnt_b2 == 2), 3.0, 0.0)))
    sc_b2 = np.where(sc_b_b2 > -1e8, sc_b_b2 + bonus_b2, -1e9)

    # Sorter 1: Sort_Base: (sc_b2, tie_base)
    # Sorter 2: Sort_SpiralFirst: rank score = sc_b2 + spiral_sort_bonus, tie = tie_base + 1e-4*sp2
    spiral_strength = pwl(sp2, [0.0, 0.20, 0.40], [0.0, 2.5, 5.0]) + np.minimum(bcn08, 3.0) * 2.0 + pwl(ext_zt, [0.0, 0.03, 0.07], [0.0, 2.0, 4.0])
    # Sorter 3: Sort_ResTier: tier = np.clip(rcnt_b2, 0, 4) (or >=3 vs <3), then sc_b2, then tie_base
    # Sorter 4: Sort_InstClean: sc_b2 + pwl(lasa,[0,8,20],[2,0,-3]) + pwl(inst1,[0,0.03,0.10],[0,2,4]) + pwl(b180,[0.88,0.96,1.0],[0,1.5,3])
    inst_clean_adj = pwl(lasa, [0.0, 8.0, 20.0], [2.0, 0.0, -3.0]) + pwl(inst1, [0.0, 0.03, 0.10], [0.0, 2.0, 4.0]) + pwl(b180, [0.88, 0.96, 1.0], [0.0, 1.5, 3.0])

    sorters = [
        ("Sort_Base", sc_b2, tie_base, None),
        ("Sort_SpiralFirst(+sp_str)", np.where(sc_b2 >= thr_b2, sc_b2 + spiral_strength, -1e9), tie_base + 1e-4 * sp2, None),
        ("Sort_ResTier(rcnt_tier)", sc_b2, tie_base, rcnt_b2.astype(np.int32)),
        ("Sort_ResTier3Plus(>=3 tier)", sc_b2, tie_base, (rcnt_b2 >= 3).astype(np.int32)),
        ("Sort_InstClean(+clean_adj)", np.where(sc_b2 >= thr_b2, sc_b2 + inst_clean_adj, -1e9), tie_base + 1e-4 * inst1, None),
    ]
    for snm, s_rank, t_rank, tier_v in sorters:
        # Careful: for Sort_SpiralFirst and Sort_InstClean, threshold MUST remain sc_b2 >= thr_b2!
        # Let's pass sc_eff = np.where(sc_b2 >= thr_b2, s_rank, -1e9) when no tier, and for 9-grid check on base sc_b2!
        t1_i = eval_daily_top1_ew(s_rank if tier_v is not None else s_rank, t_rank, gap, ds, br_b2, hd_b2, fwd_cols, mkt_maps, thr_b2, -2.0, 4.5, m_is, tier_arr=tier_v)
        t1_v = eval_daily_top1_ew(s_rank if tier_v is not None else s_rank, t_rank, gap, ds, br_b2, hd_b2, fwd_cols, mkt_maps, thr_b2, -2.0, 4.5, m_val, tier_arr=tier_v)
        # Evaluate slot cleanly keeping thr gate on sc_b2!
        if snm in ("Sort_Base", "Sort_ResTier", "Sort_ResTier3Plus(>=3 tier)"):
            ev = eval_slot_and_grid(px, df, sc_b2, thr_b2, hd_b2, br_b2, t_rank, rcnt_b2, EX_C6, tier=tier_v)
        else:
            # custom grid preserving sc_b2 >= thr_b2 + dt
            adj = s_rank - sc_b2
            def _run_adj(dt: float, hm: float) -> dict[str, Any]:
                sc_dt = np.where(sc_b2 >= (thr_b2 + dt), sc_b2 + adj, -1e9)
                q_dt = build_w10_queue(df, px, sc_dt, thr_b2 + dt - 10.0, hd_b2, br_b2, tie_arr=t_rank, res_cnt_arr=rcnt_b2, end_cutoff=VAL_HI)
                return run_w10_sim(px, q_dt, IS_LO, VAL_HI, 30.0, thr_b2 + dt - 10.0, EX_C6, True, -2.0, 4.5, hold_mult=hm)
            r0 = _run_adj(0.0, 1.0)
            mi, mv, ma = slice_d15_metrics(r0, IS_LO, IS_HI, False), slice_d15_metrics(r0, VAL_LO, VAL_HI, True), slice_d15_metrics(r0, IS_LO, VAL_HI, True)
            gm = [slice_d15_metrics(_run_adj(dt, hm), IS_LO, VAL_HI, True)["mult"] for hm in (0.8, 1.0, 1.2) for dt in (-1.0, 0.0, 1.0)]
            ev = {"is": mi["mult"], "val": mv["mult"], "iv": ma["mult"], "ex3": ma["ex3_mult"], "mdd": ma["mdd_pct"], "n": ma["n"], "ties": r0["n_code6_ties"], "g9_med": round(float(np.median(gm)), 2), "g9_min": round(float(np.min(gm)), 2)}
        print(f"  {snm:28s}: Top1_IS={t1_i['mean']:+.3f}%(a={t1_i['alpha']:+.3f}%) Top1_VAL={t1_v['mean']:+.3f}%(a={t1_v['alpha']:+.3f}%) | IS={ev['is']:5.2f} VAL={ev['val']:4.2f} IV={ev['iv']:5.2f}(ex3={ev['ex3']:4.2f},mdd={ev['mdd']:5.1f}%,n={ev['n']},ties={ev['ties']}) 9g={ev['g9_med']:5.2f}(min={ev['g9_min']:4.2f})")

    # =========================================================
    # PART C: Module 3 — Strict Spiral-Resonant 10cm Mainline First-Board
    # =========================================================
    print("\n=== [Module 3: Strict Spiral-Resonant 10cm Mainline First-Board (on B2 Candidate)] ===")
    buy_ok = (col_f32(df, "buyable_t1o") == 1) & (col_f32(df, "tox_90d_t1_0925") == 0) & (col_f32(df, "reg_risk_10d") == 0) & (col_f32(df, "is_yizi") == 0)
    abps = col_f32(df, "stk_amt_mkt_bps"); fc = col_f32(df, "fund_cnt")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(col_f32(df, "lhb_lasa_5d_max"), [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + col_f32(df, "climax_mine") * -9.0 + t2_brk * -3.5 + pwl(col_f32(df, "pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = pwl(inst1, [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + pwl(inst10, [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    # Strict spiral-resonant 10cmFB prerequisites:
    # 1) Spiral breakout active: sp2 >= 0.25 & ((bcn08 >= 1.0) | (ext_zt >= 0.04)) & dim5_b2 == 1
    # 2) Low lasa <= 12.0, clean 10cm first board, low/mid 60d box <= 0.68
    ign10_strict_elig = (
        iw & safe & (col_f32(df, "is_20cm") == 0) & (col_f32(df, "is_zt") == 1) & (col_f32(df, "streak") == 1)
        & (abps >= 2.5) & (col_f32(df, "prev_pos_60d_box", 0.5) <= 0.68) & (col_f32(df, "dist_ma20") <= 0.22)
        & (col_f32(df, "real_turn") <= 24.0) & (lasa <= 12.0)
        & (sp2 >= 0.25) & ((bcn08 >= 1.0) | (ext_zt >= 0.04)) & (dim5_b2 == 1)
    )
    sc_ign10_raw = np.where(
        ign10_strict_elig,
        pwl(sp2, [0.25, 0.35, 0.50], [8.0, 16.0, 24.0])
        + pwl(bcn08, [0.0, 1.0, 2.0, 4.0], [0.0, 12.0, 18.0, 24.0])
        + pwl(ext_zt, [0.02, 0.04, 0.07], [0.0, 8.0, 14.0])
        + pwl(cold_max, [0.0, 1.2, 2.5, 4.5], [0.0, 8.0, 14.0, 18.0])
        + pwl(t2_dual, [45.0, 62.0, 75.0], [0.0, 8.0, 14.0])
        + ((col_f32(df, "intra_sub_fb_time_rk", 99.0) <= 2.0) | (col_f32(df, "intra_kpl_fb_time_rk", 99.0) <= 2.0)) * 4.0
        - pwl(col_f32(df, "stk_seal_to_fmv_pct"), [1.5, 3.5, 7.0], [0.0, 4.0, 10.0])
        + inst_bonus + demine,
        -1e9,
    )
    names6 = ["POL", "US", "SG", "PB", "ROT", "IGN10"]
    holds6 = [15, 20, 10, 10, 8, 5]
    for off10 in (24.0, 28.0, 32.0, 36.0, 40.0):
        sc_i10 = sc_ign10_raw + off10
        stk6 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_b2, sc_i10])
        idx6 = np.argmax(stk6, axis=0)
        sc_b6 = stk6[idx6, np.arange(len(df))]
        br6 = np.array([names6[k] for k in idx6], dtype=object)
        hd6 = np.array([holds6[k] for k in idx6], dtype=np.int16)
        rcnt_6 = dim1_fn(stk6) + dim2 + dim3 + dim4 + dim5_b2
        # Require rcnt_6 >= 3 for IGN10 to enter!
        bonus6 = np.where((sc_b6 >= rg_b2) & (rcnt_6 >= 4), 9.0, np.where((sc_b6 >= rg_b2) & (rcnt_6 == 3), 6.0, np.where((sc_b6 >= rg_b2) & (rcnt_6 == 2), 3.0, 0.0)))
        sc6 = np.where(sc_b6 > -1e8, sc_b6 + bonus6, -1e9)
        sc6 = np.where((br6 == "IGN10") & (rcnt_6 < 3), -1e9, sc6)
        t1_i = eval_daily_top1_ew(sc6, tie_base, gap, ds, br6, hd6, fwd_cols, mkt_maps, thr_b2, -2.0, 4.5, m_is)
        t1_v = eval_daily_top1_ew(sc6, tie_base, gap, ds, br6, hd6, fwd_cols, mkt_maps, thr_b2, -2.0, 4.5, m_val)
        ev = eval_slot_and_grid(px, df, sc6, thr_b2, hd6, br6, tie_base, rcnt_6, EX_C6)
        tr = ev["trades"]
        sub10 = tr[tr["strat"] == "IGN10"] if not tr.empty else tr
        n10 = len(sub10)
        m10 = round(float(sub10["ret_pct"].mean()), 2) if n10 else 0.0
        wr10 = round(float((sub10["ret_pct"] > 0).mean() * 100.0), 1) if n10 else 0.0
        print(f"  off10={off10:.0f}: IGN10_tr={n10:2d}(wr={wr10:4.1f}%,avg={m10:+5.2f}%) | Top1=({t1_i['mean']:+.2f}%/{t1_v['mean']:+.2f}%) | IS={ev['is']:5.2f} VAL={ev['val']:4.2f} IV={ev['iv']:5.2f}(ex3={ev['ex3']:4.2f},mdd={ev['mdd']:5.1f}%,n={ev['n']}) 9g={ev['g9_med']:5.2f}(min={ev['g9_min']:4.2f})")


if __name__ == "__main__":
    main()
