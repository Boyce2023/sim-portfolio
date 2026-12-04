#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_m2_sorters_and_m3_iv.py — Systematic Module 2 Sorter & Module 3 10cmFB test on IS+VAL_EX924."""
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
    col_f32, load_l41_fwd, load_l41_mkt_ew, load_l41_pool, load_px_hub,
    pwl, slice_d15_metrics,
)
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from step1b_calibrate_m1_m2_m3_iv import EX_C6, eval_slot_and_grid  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402
from w10_sim_engine import build_w10_queue, run_w10_sim  # noqa: E402

assert "yfinance" not in sys.modules


def eval_custom_sorter(
    px: dict[str, Any], df: pd.DataFrame, sc_gate: np.ndarray, thr: float,
    rank_score: np.ndarray, tier: np.ndarray | None, tie: np.ndarray,
    hd: np.ndarray, br: np.ndarray, rcnt: np.ndarray,
    gap: np.ndarray, ds: np.ndarray, fwd_cols: dict[int, np.ndarray],
    mkt_maps: dict[int, dict[str, float]], m_is: np.ndarray, m_val: np.ndarray, m_iv: np.ndarray,
) -> dict[str, Any]:
    t1_is = eval_daily_top1_ew(rank_score if tier is not None else np.where(sc_gate >= thr, rank_score, -1e9), tie, gap, ds, br, hd, fwd_cols, mkt_maps, -1e8 if tier is None else thr, -2.0, 4.5, m_is & (sc_gate >= thr), tier_arr=tier)
    # Wait: pass sc_gate >= thr explicitly via mask! Let's be 100% clean:
    t1_i = eval_daily_top1_ew(np.where(sc_gate >= thr, rank_score, -1e9), tie, gap, ds, br, hd, fwd_cols, mkt_maps, -1e8, -2.0, 4.5, m_is, tier_arr=tier)
    t1_v = eval_daily_top1_ew(np.where(sc_gate >= thr, rank_score, -1e9), tie, gap, ds, br, hd, fwd_cols, mkt_maps, -1e8, -2.0, 4.5, m_val, tier_arr=tier)
    t1_iv = eval_daily_top1_ew(np.where(sc_gate >= thr, rank_score, -1e9), tie, gap, ds, br, hd, fwd_cols, mkt_maps, -1e8, -2.0, 4.5, m_iv, tier_arr=tier)

    def _run(dt: float, hm: float) -> dict[str, Any]:
        pass_m = sc_gate >= (thr + dt)
        eff_sc = rank_score if tier is None else (rank_score + tier * 1000.0)
        sc_in = np.where(pass_m, eff_sc, -1e9)
        qd = build_w10_queue(df, px, sc_in, -1e8, hd, br, tie_arr=tie, res_cnt_arr=rcnt, end_cutoff=VAL_HI)
        return run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, -1e8, EX_C6, True, -2.0, 4.5, hold_mult=hm)

    r0 = _run(0.0, 1.0)
    mi = slice_d15_metrics(r0, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r0, VAL_LO, VAL_HI, True)
    ma = slice_d15_metrics(r0, IS_LO, VAL_HI, True)
    gm = [slice_d15_metrics(_run(dt, hm), IS_LO, VAL_HI, True)["mult"] for hm in (0.8, 1.0, 1.2) for dt in (-1.0, 0.0, 1.0)]
    return {
        "t1_is": t1_i["mean"], "t1_val": t1_v["mean"], "t1_iv": t1_iv["mean"], "t1_alpha": t1_iv["alpha"],
        "is": mi["mult"], "val": mv["mult"], "iv": ma["mult"], "ex3": ma["ex3_mult"],
        "mdd": ma["mdd_pct"], "n": ma["n"], "ties": r0["n_code6_ties"],
        "g9_med": round(float(np.median(gm)), 2), "g9_min": round(float(np.min(gm)), 2),
        "trades": r0["trades"],
    }


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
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
    dim2 = ((t2_dual >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)
    dim5 = (((sp2 >= 0.25).astype(np.int16) + (bcn08 >= 1.0).astype(np.int16) + (ext_zt >= 0.04).astype(np.int16)) >= 2).astype(np.int16)

    rot_elig = feat["sc_rot_v10"] > -1e8
    rot_sp_clean = (
        pwl(t2_dual, [20.0, 40.0, 62.0], [-2.0, 0.0, 4.0])
        + pwl(sp2, [0.0, 0.18, 0.35], [-2.0, 0.0, 4.0])
        + pwl(ext_zt, [0.015, 0.028, 0.050], [-2.0, 0.0, 4.0])
        + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        - t2_brk * 2.0
    )

    # Check top two B2 candidates across all 4 sorters
    for b2_nm, w_sp, roff, thr_b2 in [
        ("B2_A (w=0.8 r-4 g92 t97)", 0.8, -4.0, 97.0),
        ("B2_B (w=0.5 r-4 g92 t96)", 0.5, -4.0, 96.0),
        ("B2_C (w=0.8 r-2 g92 t96)", 0.8, -2.0, 96.0),
    ]:
        print(f"\n=== [Module 2 Sorters on {b2_nm}] ===")
        sc_rot_c = np.where(rot_elig, feat["sc_rot_v10"] + w_sp * rot_sp_clean + roff, -1e9)
        stk5 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_c])
        idx5 = np.argmax(stk5, axis=0)
        sc_b = stk5[idx5, np.arange(len(df))]
        br5 = np.array([["POL", "US", "SG", "PB", "ROT"][k] for k in idx5], dtype=object)
        hd5 = np.array([[15, 20, 10, 10, 8][k] for k in idx5], dtype=np.int16)
        rcnt5 = ((stk5 >= 86.0).sum(axis=0) >= 2).astype(np.int16) + dim2 + dim3 + dim4 + dim5
        bonus = np.where((sc_b >= 92.0) & (rcnt5 >= 4), 9.0, np.where((sc_b >= 92.0) & (rcnt5 == 3), 6.0, np.where((sc_b >= 92.0) & (rcnt5 == 2), 3.0, 0.0)))
        sc_b2 = np.where(sc_b > -1e8, sc_b + bonus, -1e9)

        # Clean spiral score for Sort_SpiralFirst
        spiral_str = (
            pwl(sp2, [0.10, 0.25, 0.45], [0.0, 2.0, 4.0])
            + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.5, 3.0])
            + pwl(ext_zt, [0.02, 0.04, 0.07], [0.0, 1.5, 3.0])
        )
        clean_adj = (
            pwl(lasa, [0.0, 8.0, 18.0], [2.0, 0.0, -3.0])
            + pwl(inst1, [0.0, 0.02, 0.08], [0.0, 1.5, 3.0])
            + pwl(b180, [0.88, 0.96, 1.00], [0.0, 1.5, 3.0])
        )
        sorters = [
            ("Sort_Base", sc_b2, None, tie_base),
            ("Sort_SpiralFirst(0.5x)", sc_b2 + 0.5 * spiral_str, None, tie_base + 1e-4 * sp2),
            ("Sort_SpiralFirst(1.0x)", sc_b2 + 1.0 * spiral_str, None, tie_base + 1e-4 * sp2),
            ("Sort_ResTier(full)", sc_b2, rcnt5.astype(np.int32), tie_base),
            ("Sort_ResTier(>=3 tier)", sc_b2, (rcnt5 >= 3).astype(np.int32), tie_base),
            ("Sort_InstClean(0.5x)", sc_b2 + 0.5 * clean_adj, None, tie_base + 1e-4 * inst1),
            ("Sort_InstClean(1.0x)", sc_b2 + 1.0 * clean_adj, None, tie_base + 1e-4 * inst1),
        ]
        for snm, r_sc, tr_arr, t_arr in sorters:
            res = eval_custom_sorter(px, df, sc_b2, thr_b2, r_sc, tr_arr, t_arr, hd5, br5, rcnt5, gap, ds, fwd_cols, mkt_maps, m_is, m_val, m_iv)
            print(f"  {snm:23s}: Top1(IS={res['t1_is']:+.2f}/VAL={res['t1_val']:+.2f}/IV={res['t1_iv']:+.3f}%,a={res['t1_alpha']:+.3f}%) | IS={res['is']:5.2f} VAL={res['val']:4.2f} IV={res['iv']:5.2f}(ex3={res['ex3']:4.2f},mdd={res['mdd']:5.1f}%,n={res['n']},t={res['ties']}) 9g={res['g9_med']:5.2f}(min={res['g9_min']:4.2f})")

    # Module 3: Test Strict Spiral-Resonant 10cmFB on B2_A (w=0.8 r-4 g92 t97)
    print("\n=== [Module 3: Strict Spiral 10cmFB on B2_A (w=0.8 r-4 g92 t97)] ===")
    sc_rot_a = np.where(rot_elig, feat["sc_rot_v10"] + 0.8 * rot_sp_clean - 4.0, -1e9)
    buy_ok = (col_f32(df, "buyable_t1o") == 1) & (col_f32(df, "tox_90d_t1_0925") == 0) & (col_f32(df, "reg_risk_10d") == 0) & (col_f32(df, "is_yizi") == 0)
    abps = col_f32(df, "stk_amt_mkt_bps"); fc = col_f32(df, "fund_cnt")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(col_f32(df, "lhb_lasa_5d_max"), [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + col_f32(df, "climax_mine") * -9.0 + t2_brk * -3.5 + pwl(col_f32(df, "pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    # Require strictly bcn08 >= 1 AND sp2 >= 0.25 AND lasa <= 12 (the proven +1.69%..+1.93% core!)
    fb_elig = (
        iw & safe & (col_f32(df, "is_20cm") == 0) & (col_f32(df, "is_zt") == 1) & (col_f32(df, "streak") == 1)
        & (abps >= 2.5) & (col_f32(df, "prev_pos_60d_box", 0.5) <= 0.68) & (col_f32(df, "dist_ma20") <= 0.22)
        & (col_f32(df, "real_turn") <= 24.0) & (lasa <= 12.0) & (sp2 >= 0.25) & (bcn08 >= 1.0)
    )
    sc_fb_raw = np.where(
        fb_elig,
        pwl(sp2, [0.25, 0.35, 0.50], [16.0, 24.0, 32.0])
        + pwl(bcn08, [1.0, 2.0, 4.0], [16.0, 24.0, 30.0])
        + pwl(ext_zt, [0.02, 0.04, 0.07], [8.0, 16.0, 22.0])
        + pwl(t2_dual, [45.0, 62.0, 75.0], [8.0, 16.0, 22.0])
        + pwl(col_f32(df, "prev_pos_60d_box", 0.5), [0.15, 0.40, 0.68], [14.0, 8.0, 0.0])
        + ((col_f32(df, "intra_sub_fb_time_rk", 99.0) <= 2.0) | (col_f32(df, "intra_kpl_fb_time_rk", 99.0) <= 2.0)) * 4.0
        + demine,
        -1e9,
    )
    for off10 in (18.0, 22.0, 26.0, 30.0):
        sc_i10 = sc_fb_raw + off10
        stk6 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_a, sc_i10])
        idx6 = np.argmax(stk6, axis=0)
        sc_b6 = stk6[idx6, np.arange(len(df))]
        br6 = np.array([["POL", "US", "SG", "PB", "ROT", "IGN10"][k] for k in idx6], dtype=object)
        hd6 = np.array([[15, 20, 10, 10, 8, 5][k] for k in idx6], dtype=np.int16)
        rcnt6 = ((stk6 >= 86.0).sum(axis=0) >= 2).astype(np.int16) + dim2 + dim3 + dim4 + dim5
        bonus6 = np.where((sc_b6 >= 92.0) & (rcnt6 >= 4), 9.0, np.where((sc_b6 >= 92.0) & (rcnt6 == 3), 6.0, np.where((sc_b6 >= 92.0) & (rcnt6 == 2), 3.0, 0.0)))
        sc6 = np.where(sc_b6 > -1e8, sc_b6 + bonus6, -1e9)
        sc6 = np.where((br6 == "IGN10") & ((rcnt6 < 3) | (dim5 == 0)), -1e9, sc6)
        res = eval_custom_sorter(px, df, sc6, 97.0, sc6, None, tie_base, hd6, br6, rcnt6, gap, ds, fwd_cols, mkt_maps, m_is, m_val, m_iv)
        tr = res["trades"]
        s10 = tr[tr["strat"] == "IGN10"] if not tr.empty else tr
        n10 = len(s10)
        m10 = round(float(s10["ret_pct"].mean()), 2) if n10 else 0.0
        wr10 = round(float((s10["ret_pct"] > 0).mean() * 100.0), 1) if n10 else 0.0
        print(f"  off10={off10:.0f}: IGN10_tr={n10:2d}(wr={wr10:4.1f}%,avg={m10:+5.2f}%) | Top1(IS={res['t1_is']:+.2f}/VAL={res['t1_val']:+.2f}/IV={res['t1_iv']:+.3f}%) | IS={res['is']:5.2f} VAL={res['val']:4.2f} IV={res['iv']:5.2f}(ex3={res['ex3']:4.2f},mdd={res['mdd']:5.1f}%,n={res['n']}) 9g={res['g9_med']:5.2f}(min={res['g9_min']:4.2f})")


if __name__ == "__main__":
    main()
