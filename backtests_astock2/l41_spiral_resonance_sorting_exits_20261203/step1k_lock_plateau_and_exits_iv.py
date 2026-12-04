#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1k_lock_plateau_and_exits_iv.py — Lock wide-plateau B2/B3/B4/B5 strictly on IS+VAL_EX924 (ZERO VAULT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import (  # noqa: E402
    CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, L41_CACHE, VAL_HI, VAL_LO,
    col_f32, compute_cscv_pbo, load_l41_fwd, load_l41_mkt_ew, load_l41_pool,
    load_px_hub, pwl, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, eval_paired_diff_subset, run_l41_sim  # noqa: E402
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from step1d_m2_sorters_and_m3_iv import eval_custom_sorter  # noqa: E402
from step1i_mc_and_freeze_iv import EX_C6, FROZEN_SPECS, prepare_l41_extras, score_l41_scheme  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI
    fwd = load_l41_fwd("iv")
    mkt_df = load_l41_mkt_ew("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)

    ds = feat["ds"]
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_iv = m_is | m_val
    gap = fwd["gap_pct"].to_numpy(float)
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

    sp2, bcn08, ext_zt = extras["sp2"], extras["bcn08"], extras["ext_zt"]
    lasa = col_f32(df, "lhb_lasa_buy_pct")
    inst1 = col_f32(df, "stk_lhb_inst_to_amt")
    b180 = feat["b180"]
    tie_base = feat["tie_ortho"]

    # Base B2 wide plateau: w_rot_spiral=0.8, rot_off=-2.0, res_gate=92.0, thr=95.0, +3/+6/+9
    sp_b2 = {
        **FROZEN_SPECS["B2"],
        "w_rot_spiral": 0.8, "rot_off": -2.0, "res_gate": 92.0, "thr": 95.0, "sort_mode": "base",
    }
    sc_b2, hd_b2, br_b2, rc_b2, _ = score_l41_scheme(feat, extras, sp_b2)

    spiral_str = pwl(sp2, [0.10, 0.25, 0.45], [0.0, 1.5, 3.0]) + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.5, 3.0]) + pwl(ext_zt, [0.02, 0.04, 0.07], [0.0, 1.0, 2.0])
    clean_adj = pwl(lasa, [0.0, 8.0, 18.0], [1.5, 0.0, -3.0]) + pwl(inst1, [0.0, 0.02, 0.08], [0.0, 1.5, 3.0]) + pwl(b180, [0.88, 0.96, 1.0], [0.0, 1.5, 3.0])

    print("=== [1. Module 2 Sorters on Wide-Plateau B2 (w=0.8, r-2, g92, t95.0)] ===")
    pass_m = m_iv & (sc_b2 >= 95.0) & (gap >= -2.0) & (gap <= 4.5)
    y_mat = np.full(len(df), np.nan)
    for h_v in (8, 10, 15, 20):
        mh = pass_m & (hd_b2 == h_v)
        y_mat[mh] = fwd_cols[h_v][mh]
    pass_m &= np.isfinite(y_mat)
    dfc = pd.DataFrame({"d": ds[pass_m], "y": y_mat[pass_m]})
    vc = dfc["d"].value_counts()
    multi_days = set(vc[vc >= 2].index.tolist())
    print(f"  Signal days in IV: {len(vc)}, Contested days (>=2): {len(multi_days)}")

    sorters = [
        ("Sort_Base", sc_b2, None, tie_base),
        ("Sort_SpiralFirst(0.5x)", sc_b2 + 0.5 * spiral_str, None, tie_base + 1e-4 * sp2),
        ("Sort_SpiralFirst(1.0x)", sc_b2 + 1.0 * spiral_str, None, tie_base + 1e-4 * sp2),
        ("Sort_ResTier(>=4 tier)", sc_b2, (rc_b2 >= 4).astype(np.int32), tie_base),
        ("Sort_ResTier(>=3 tier)", sc_b2, (rc_b2 >= 3).astype(np.int32), tie_base),
        ("Sort_ResTier(full)", sc_b2, rc_b2.astype(np.int32), tie_base),
        ("Sort_InstClean(0.5x)", sc_b2 + 0.5 * clean_adj, None, tie_base + 1e-4 * inst1),
        ("Sort_InstClean(1.0x)", sc_b2 + 1.0 * clean_adj, None, tie_base + 1e-4 * inst1),
    ]
    for snm, r_sc, tr_arr, t_arr in sorters:
        dfc["_tier"] = tr_arr[pass_m] if tr_arr is not None else 0
        dfc["_sc"] = r_sc[pass_m]
        dfc["_tie"] = t_arr[pass_m]
        top_m = dfc[dfc["d"].isin(multi_days)].sort_values(["d", "_tier", "_sc", "_tie"], ascending=[True, False, False, False], kind="mergesort").groupby("d").first()
        top_is_m = top_m[top_m.index <= IS_HI]["y"].mean() * 100.0
        top_val_m = top_m[top_m.index >= VAL_LO]["y"].mean() * 100.0
        top_iv_m = top_m["y"].mean() * 100.0
        res = eval_custom_sorter(px, df, sc_b2, 95.0, r_sc, tr_arr, t_arr, hd_b2, br_b2, rc_b2, gap, ds, fwd_cols, mkt_maps, m_is, m_val, m_iv)
        print(f"  {snm:24s}: MultiTop1=(IS:{top_is_m:+5.2f},VAL:{top_val_m:+5.2f},IV:{top_iv_m:+5.2f}%) | AllTop1=({res['t1_is']:+.2f}/{res['t1_val']:+.2f}/{res['t1_iv']:+.3f}%,a={res['t1_alpha']:+.3f}%) | SLOT={res['iv']:5.2f}x(IS={res['is']:5.2f},VAL={res['val']:4.2f},mdd={res['mdd']:5.1f}%,n={res['n']},t={res['ties']}) 9g={res['g9_med']:5.2f}")

    # 2. Check Module 4 (Per-branch exits Paired_Diff on this B2/B3 threshold=95.0 signal set!)
    print("\n=== [2. Module 4 Per-Branch Paired_Diff on B2/B3 (thr=95.0)] ===")
    sig_all = (sc_b2 >= 95.0) & (gap >= -2.0) & (gap <= 4.5) & m_iv
    for b_nm, hd0, cands in [
        ("SG", 10, [("hold_8d", 8, EX_C6), ("hold_12d", 12, EX_C6), ("pk15_dd7", 10, {**EX_C6, "harv_pk": 0.15, "harv_dd": 0.07}), ("pk25_dd11", 10, {**EX_C6, "harv_pk": 0.25, "harv_dd": 0.11})]),
        ("POL", 15, [("hold_12d", 12, EX_C6), ("hold_18d", 18, EX_C6), ("pk15_dd7", 15, {**EX_C6, "harv_pk": 0.15, "harv_dd": 0.07}), ("pk25_dd11", 15, {**EX_C6, "harv_pk": 0.25, "harv_dd": 0.11}), ("zt0", 15, {**EX_C6, "zt_ext_max": 0})]),
        ("ROT", 8, [("hold_6d", 6, EX_C6), ("hold_10d", 10, EX_C6), ("pk12_dd6", 8, {**EX_C6, "harv_pk": 0.12, "harv_dd": 0.06}), ("dead5d", 8, {**EX_C6, "dead_age": 5, "dead_max_ret": -0.02})]),
        ("PB", 10, [("hold_8d", 8, EX_C6), ("hold_12d", 12, EX_C6), ("pk15_dd7", 10, {**EX_C6, "harv_pk": 0.15, "harv_dd": 0.07}), ("fat15_75", 10, {**EX_C6, "fat_arm": 0.15, "fat_keep": 0.75})]),
        ("US", 20, [("hold_15d", 15, EX_C6), ("hold_25d", 25, EX_C6), ("pk25_dd11", 20, {**EX_C6, "harv_pk": 0.25, "harv_dd": 0.11})]),
    ]:
        mb = sig_all & (br_b2 == b_nm)
        ent_ti = df["sig_ti"].to_numpy(np.int32)[mb] + 1
        jj_s = df["j"].to_numpy(np.int32)[mb]
        ds_s = ds[mb]
        h_old = np.full(int(mb.sum()), hd0, dtype=np.int16)
        print(f"  Branch {b_nm} (n={mb.sum()}, IS={(mb&m_is).sum()}, VAL={(mb&m_val).sum()}):")
        for lnm, hv, cfg_n in cands:
            rpd = eval_paired_diff_subset(px, ds_s, ent_ti, jj_s, h_old, EX_C6, np.full(int(mb.sum()), hv, dtype=np.int16), cfg_n)
            ri, rv, riv = rpd["is"], rpd["val_ex924"], rpd["iv"]
            ok = (ri["d_mean_pp"] > 0 and rv["d_mean_pp"] > 0 and riv["d_ex1_pp"] > 0 and riv["chg_wr_pct"] >= 55.0 and riv["n_chg"] >= 4 and riv["q05_new_pct"] >= riv["q05_old_pct"] - 1.5)
            print(f"    [{'PASS' if ok else 'FAIL'}] {lnm:12s} | IS:{ri['d_mean_pp']:+.3f}({ri['n_chg']},{ri['chg_wr_pct']}%) | VAL:{rv['d_mean_pp']:+.3f}({rv['n_chg']},{rv['chg_wr_pct']}%) | IV:{riv['d_mean_pp']:+.3f}(ex1={riv['d_ex1_pp']:+.3f},chg={riv['n_chg']},wr={riv['chg_wr_pct']}%,q05:{riv['q05_old_pct']}->{riv['q05_new_pct']})")


if __name__ == "__main__":
    main()
