#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1e_diagnose_contested_days_and_fb10_iv.py — Inspect contested days for Module 2 sorters & non-crowding 10cmFB on IS+VAL_EX924."""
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
from step1b_calibrate_m1_m2_m3_iv import EX_C6  # noqa: E402
from step1d_m2_sorters_and_m3_iv import eval_custom_sorter  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules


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

    # Use B2_A (w=0.8, r-4, g92, t97)
    sc_rot_a = np.where(rot_elig, feat["sc_rot_v10"] + 0.8 * rot_sp_clean - 4.0, -1e9)
    stk5 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot_a])
    idx5 = np.argmax(stk5, axis=0)
    sc_b = stk5[idx5, np.arange(len(df))]
    br5 = np.array([["POL", "US", "SG", "PB", "ROT"][k] for k in idx5], dtype=object)
    hd5 = np.array([[15, 20, 10, 10, 8][k] for k in idx5], dtype=np.int16)
    rcnt5 = ((stk5 >= 86.0).sum(axis=0) >= 2).astype(np.int16) + dim2 + dim3 + dim4 + dim5
    bonus = np.where((sc_b >= 92.0) & (rcnt5 >= 4), 9.0, np.where((sc_b >= 92.0) & (rcnt5 == 3), 6.0, np.where((sc_b >= 92.0) & (rcnt5 == 2), 3.0, 0.0)))
    sc_b2 = np.where(sc_b > -1e8, sc_b + bonus, -1e9)
    thr_b2 = 97.0

    # Inspect contested days (where >= 2 stocks pass thr_b2 and gap in [-2.0, 4.5])
    pass_m = m_iv & (sc_b2 >= thr_b2) & (gap >= -2.0) & (gap <= 4.5)
    y_mat = np.full(len(df), np.nan)
    for h_v in (8, 10, 15, 20):
        mh = pass_m & (hd5 == h_v)
        y_mat[mh] = fwd_cols[h_v][mh]
    pass_m &= np.isfinite(y_mat)

    dfc = pd.DataFrame({
        "d": ds[pass_m], "code": df["code6"].to_numpy()[pass_m], "br": br5[pass_m],
        "sc": sc_b2[pass_m], "sc_raw": sc_b[pass_m], "rcnt": rcnt5[pass_m], "dim5": dim5[pass_m],
        "sp2": sp2[pass_m], "bcn08": bcn08[pass_m], "ext_zt": ext_zt[pass_m],
        "lasa": lasa[pass_m], "inst1": inst1[pass_m], "b180": b180[pass_m],
        "tie": tie_base[pass_m], "y": y_mat[pass_m],
    })
    vc = dfc["d"].value_counts()
    multi_days = set(vc[vc >= 2].index.tolist())
    print(f"Total signal days in IV: {len(vc)}, Multi-candidate contested days (>=2): {len(multi_days)} ({len(multi_days)/len(vc)*100:.1f}%)")
    dfm = dfc[dfc["d"].isin(multi_days)].copy()

    # Compare gentle / structured sorters specifically on CONTESTED days AND full IV!
    spiral_mild = pwl(dfc["sp2"].to_numpy(), [0.10, 0.25, 0.45], [0.0, 1.0, 2.0]) + pwl(dfc["bcn08"].to_numpy(), [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]) + pwl(dfc["ext_zt"].to_numpy(), [0.02, 0.04, 0.07], [0.0, 0.5, 1.5])
    clean_mild = pwl(dfc["lasa"].to_numpy(), [0.0, 8.0, 18.0], [1.0, 0.0, -2.0]) + pwl(dfc["inst1"].to_numpy(), [0.0, 0.02, 0.08], [0.0, 1.0, 2.0]) + pwl(dfc["b180"].to_numpy(), [0.90, 0.96, 1.0], [0.0, 0.5, 1.5])

    # Also test: branch-preserving or gentle secondary sort (e.g. Sort_ResTier4Plus, Sort_SpiralTie, Sort_InstCleanTie)
    sp_all = pwl(sp2, [0.10, 0.25, 0.45], [0.0, 1.0, 2.0]) + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]) + pwl(ext_zt, [0.02, 0.04, 0.07], [0.0, 0.5, 1.5])
    cl_all = pwl(lasa, [0.0, 8.0, 18.0], [1.0, 0.0, -2.0]) + pwl(inst1, [0.0, 0.02, 0.08], [0.0, 1.0, 2.0]) + pwl(b180, [0.90, 0.96, 1.0], [0.0, 0.5, 1.5])

    print("\n=== [Contested Days Only (n_days=%d) & Full IV Comparison] ===" % len(multi_days))
    cand_sorters = [
        ("Sort_Base", sc_b2, None, tie_base),
        ("Sort_SpiralFirst_Mild", sc_b2 + 0.5 * sp_all, None, tie_base + 1e-4 * sp2),
        ("Sort_SpiralTie(tie=sp+ortho)", sc_b2, None, 0.05 * sp_all + tie_base),
        ("Sort_ResTier(>=4 tier)", sc_b2, (rcnt5 >= 4).astype(np.int32), tie_base),
        ("Sort_ResTier(>=3 tier)", sc_b2, (rcnt5 >= 3).astype(np.int32), tie_base),
        ("Sort_ResTier(full)", sc_b2, rcnt5.astype(np.int32), tie_base),
        ("Sort_InstClean_Mild", sc_b2 + 0.5 * cl_all, None, tie_base + 1e-4 * inst1),
        ("Sort_InstCleanTie(tie=cl+ortho)", sc_b2, None, 0.05 * cl_all + tie_base),
    ]
    for snm, r_sc, tr_arr, t_arr in cand_sorters:
        # Compute contested-day Top1 return directly on dfc
        dfc["_tier"] = tr_arr[pass_m] if tr_arr is not None else 0
        dfc["_sc"] = r_sc[pass_m]
        dfc["_tie"] = t_arr[pass_m]
        top_m = dfc[dfc["d"].isin(multi_days)].sort_values(["d", "_tier", "_sc", "_tie"], ascending=[True, False, False, False], kind="mergesort").groupby("d").first()
        top_is_m = top_m[top_m.index <= IS_HI]["y"].mean() * 100.0
        top_val_m = top_m[top_m.index >= VAL_LO]["y"].mean() * 100.0
        top_iv_m = top_m["y"].mean() * 100.0
        br_vc = top_m["br"].value_counts().to_dict()

        res = eval_custom_sorter(px, df, sc_b2, thr_b2, r_sc, tr_arr, t_arr, hd5, br5, rcnt5, gap, ds, fwd_cols, mkt_maps, m_is, m_val, m_iv)
        print(f"  {snm:30s}: MultiTop1=(IS:{top_is_m:+5.2f}%,VAL:{top_val_m:+5.2f}%,IV:{top_iv_m:+5.2f}%) | AllTop1=({res['t1_is']:+.2f}/{res['t1_val']:+.2f}/{res['t1_iv']:+.3f}%,a={res['t1_alpha']:+.3f}%) | SLOT={res['iv']:5.2f}x(IS={res['is']:5.2f},VAL={res['val']:4.2f},mdd={res['mdd']:5.1f}%,n={res['n']}) 9g={res['g9_med']:5.2f}(min={res['g9_min']:4.2f}) | {br_vc}")

    # Test Non-Crowding 10cmFB (strict gap-filler: sc_ign10 capped at 97.1 so NEVER beats any 5-core passing >= 97.0!)
    print("\n=== [Module 3B: Non-Crowding Gap-Filler Strict 10cmFB Check on B2_A] ===")
    buy_ok = (col_f32(df, "buyable_t1o") == 1) & (col_f32(df, "tox_90d_t1_0925") == 0) & (col_f32(df, "reg_risk_10d") == 0) & (col_f32(df, "is_yizi") == 0)
    abps = col_f32(df, "stk_amt_mkt_bps"); fc = col_f32(df, "fund_cnt")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    fb_elig = (
        iw & safe & (col_f32(df, "is_20cm") == 0) & (col_f32(df, "is_zt") == 1) & (col_f32(df, "streak") == 1)
        & (abps >= 2.5) & (col_f32(df, "prev_pos_60d_box", 0.5) <= 0.68) & (col_f32(df, "dist_ma20") <= 0.22)
        & (col_f32(df, "real_turn") <= 24.0) & (lasa <= 12.0) & (sp2 >= 0.25) & (bcn08 >= 1.0) & (dim5 == 1)
    )
    sc_fb_raw = np.where(
        fb_elig,
        pwl(sp2, [0.25, 0.35, 0.50], [16.0, 24.0, 32.0])
        + pwl(bcn08, [1.0, 2.0, 4.0], [16.0, 24.0, 30.0])
        + pwl(ext_zt, [0.02, 0.04, 0.07], [8.0, 16.0, 22.0])
        + pwl(t2_dual, [45.0, 62.0, 75.0], [8.0, 16.0, 22.0])
        + pwl(col_f32(df, "prev_pos_60d_box", 0.5), [0.15, 0.40, 0.68], [14.0, 8.0, 0.0]),
        -1e9,
    )
    for off10 in (24.0, 28.0, 32.0):
        # Cap IGN10 score at 97.05 when it passes thr_b2=97.0, and tier=0 vs 5-core tier=1 so 5-core ALWAYS wins same day!
        sc_i10 = np.where(sc_fb_raw + off10 >= 97.0, 97.0 + np.clip((sc_fb_raw + off10 - 97.0) * 0.05, 0.0, 0.5), -1e9)
        use_10 = (sc_b2 < 97.0) & (sc_i10 >= 97.0) & (rcnt5 >= 3)
        sc_u = np.where(sc_b2 >= 97.0, sc_b2, np.where(use_10, sc_i10, sc_b2))
        br_u = np.where(sc_b2 >= 97.0, br5, np.where(use_10, "IGN10", br5))
        hd_u = np.where(sc_b2 >= 97.0, hd5, np.where(use_10, np.int16(5), hd5))
        res = eval_custom_sorter(px, df, sc_u, 97.0, sc_u, None, tie_base, hd_u, br_u, rcnt5, gap, ds, fwd_cols, mkt_maps, m_is, m_val, m_iv)
        tr = res["trades"]
        s10 = tr[tr["strat"] == "IGN10"] if not tr.empty else tr
        n10 = len(s10)
        m10 = round(float(s10["ret_pct"].mean()), 2) if n10 else 0.0
        wr10 = round(float((s10["ret_pct"] > 0).mean() * 100.0), 1) if n10 else 0.0
        print(f"  GapFill off10={off10:.0f}: IGN10_tr={n10:2d}(wr={wr10:4.1f}%,avg={m10:+5.2f}%) | Top1(IS={res['t1_is']:+.2f}/VAL={res['t1_val']:+.2f}/IV={res['t1_iv']:+.3f}%) | IS={res['is']:5.2f} VAL={res['val']:4.2f} IV={res['iv']:5.2f}(ex3={res['ex3']:4.2f},mdd={res['mdd']:5.1f}%,n={res['n']}) 9g={res['g9_med']:5.2f}(min={res['g9_min']:4.2f})")


if __name__ == "__main__":
    main()
