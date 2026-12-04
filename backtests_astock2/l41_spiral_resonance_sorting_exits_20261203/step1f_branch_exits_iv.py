#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1f_branch_exits_iv.py — Calibrate Module 4 (Per-Branch Physical Exits via Paired_Diff) strictly on IS+VAL_EX924."""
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
    col_f32, load_l41_fwd, load_l41_pool, load_px_hub, pwl, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, eval_paired_diff_subset, run_l41_sim  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules

EX_C6 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}


def build_b3_arrays(df: pd.DataFrame, feat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build B3 (5-Core + ROT Spiral w=0.8 r-4 + 5-Dim Resonance +3/+6/+9 + SuperRes >=4 Tier Sort) arrays."""
    sp2 = col_f32(df, "t2_bsub_sp2")
    bcn08 = col_f32(df, "t2_bsub_bcn08")
    ext_zt = col_f32(df, "t2_bsub_ext_zt_sh")
    t2_dual = col_f32(df, "t2_dual_t4")
    t2_brk = col_f32(df, "t2_any_brk")
    lasa = col_f32(df, "lhb_lasa_buy_pct")
    inst1 = col_f32(df, "stk_lhb_inst_to_amt")
    inst10 = col_f32(df, "stk_lhb_inst_10d_to_amt20")
    b180 = feat["b180"]
    c8 = feat["comp8"]
    iw = feat["in_w8"]

    sc_pol = np.where(iw, c8["sc_pol"] - 22.0, -1e9)
    sc_us = np.where(iw, c8["sc_us"] - 10.0, -1e9)
    sc_sg = np.where(iw, c8["sc_sg"], -1e9)
    sc_pb = np.where(iw, c8["sc_pb"] - 12.0, -1e9)

    rot_elig = feat["sc_rot_v10"] > -1e8
    rot_sp_clean = (
        pwl(t2_dual, [20.0, 40.0, 62.0], [-2.0, 0.0, 4.0])
        + pwl(sp2, [0.0, 0.18, 0.35], [-2.0, 0.0, 4.0])
        + pwl(ext_zt, [0.015, 0.028, 0.050], [-2.0, 0.0, 4.0])
        + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        - t2_brk * 2.0
    )
    sc_rot = np.where(rot_elig, feat["sc_rot_v10"] + 0.8 * rot_sp_clean - 4.0, -1e9)

    stk5 = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot])
    idx5 = np.argmax(stk5, axis=0)
    sc_b = stk5[idx5, np.arange(len(df))]
    br5 = np.array([["POL", "US", "SG", "PB", "ROT"][k] for k in idx5], dtype=object)
    hd5 = np.array([[15, 20, 10, 10, 8][k] for k in idx5], dtype=np.int16)

    dim1 = ((stk5 >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((t2_dual >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)
    dim5 = (((sp2 >= 0.25).astype(np.int16) + (bcn08 >= 1.0).astype(np.int16) + (ext_zt >= 0.04).astype(np.int16)) >= 2).astype(np.int16)
    rcnt5 = dim1 + dim2 + dim3 + dim4 + dim5

    bonus = np.where((sc_b >= 92.0) & (rcnt5 >= 4), 9.0, np.where((sc_b >= 92.0) & (rcnt5 == 3), 6.0, np.where((sc_b >= 92.0) & (rcnt5 == 2), 3.0, 0.0)))
    sc_out = np.where(sc_b > -1e8, sc_b + bonus, -1e9)
    tier_out = (rcnt5 >= 4).astype(np.int32)
    return sc_out, hd5, br5, rcnt5, feat["tie_ortho"], tier_out


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI
    fwd = load_l41_fwd("iv")
    feat = prepare_w10_features(df, px)
    ds = feat["ds"]
    gap = fwd["gap_pct"].to_numpy(float)

    sc, hd, br, rcnt, tie, tier = build_b3_arrays(df, feat)
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    sig_all = (sc >= 97.0) & (gap >= -2.0) & (gap <= 4.5) & (m_is | m_val)

    print("=== [Module 4: Per-Branch Paired-Diff Exit Optimization on Fixed B3 Signals (IS + VAL_EX924)] ===")
    branch_grid: dict[str, tuple[int, list[int], list[float], list[float], list[int]]] = {
        "SG":  (10, [8, 10, 12],   [0.15, 0.20, 0.25], [0.07, 0.09, 0.11], [2, 3, 5]),
        "POL": (15, [12, 15, 18],  [0.15, 0.20, 0.25], [0.07, 0.09, 0.11], [2, 3, 5]),
        "ROT": (8,  [6, 8, 10],    [0.12, 0.15, 0.20], [0.06, 0.07, 0.09], [2, 3]),
        "PB":  (10, [8, 10, 12],   [0.15, 0.20, 0.25], [0.07, 0.09, 0.11], [2, 3, 5]),
        "US":  (20, [15, 20],      [0.15, 0.20, 0.25], [0.07, 0.09, 0.11], [2, 3]),
    }

    best_branch_cfgs: dict[str, dict[str, Any]] = {}
    for b_nm, (h_def, h_list, pk_list, dd_list, zt_list) in branch_grid.items():
        mb = sig_all & (br == b_nm)
        ent_ti = df["sig_ti"].to_numpy(np.int32)[mb] + 1
        jj_s = df["j"].to_numpy(np.int32)[mb]
        ds_s = ds[mb]
        h_old = np.full(int(mb.sum()), h_def, dtype=np.int16)
        n_is = int((mb & m_is).sum())
        n_val = int((mb & m_val).sum())
        print(f"\n--- Branch [{b_nm}] Total Signals={mb.sum()} (IS={n_is}, VAL={n_val}) | Default: hold={h_def}d, zt=3, pk=20%/dd=9% ---")

        cands: list[tuple[str, int, dict[str, Any], dict[str, Any]]] = []
        for h_new_v in h_list:
            for pk_v in pk_list:
                for dd_v in dd_list:
                    for zt_v in zt_list:
                        if h_new_v == h_def and abs(pk_v - 0.20) < 1e-6 and abs(dd_v - 0.09) < 1e-6 and zt_v == 3:
                            continue
                        cfg_new = {"zt_ext_max": zt_v, "ma5_harv": True, "harv_min_age": 4, "harv_pk": pk_v, "harv_dd": dd_v}
                        h_new = np.full(int(mb.sum()), h_new_v, dtype=np.int16)
                        rpd = eval_paired_diff_subset(px, ds_s, ent_ti, jj_s, h_old, EX_C6, h_new, cfg_new)
                        ri, rv, riv = rpd["is"], rpd["val_ex924"], rpd["iv"]
                        passed = (
                            ri["d_mean_pp"] > 0.0
                            and rv["d_mean_pp"] > 0.0
                            and riv["d_ex1_pp"] > 0.0
                            and riv["chg_wr_pct"] >= 55.0
                            and riv["n_chg"] >= 3
                            and (riv["q05_new_pct"] >= riv["q05_old_pct"] - 1.5)
                        )
                        lbl = f"h={h_new_v}d pk={int(pk_v*100)}% dd={int(dd_v*100)}% zt={zt_v}"
                        cands.append((lbl, int(passed), rpd, {"hold_days": h_new_v, **cfg_new}))

        # Print all passing candidates sorted by IV d_mean_pp (or top 5 if none pass)
        cands_pass = [c for c in cands if c[1] == 1]
        cands_pass.sort(key=lambda x: (x[2]["iv"]["d_ex1_pp"], x[2]["iv"]["d_mean_pp"]), reverse=True)
        cands_all = sorted(cands, key=lambda x: (x[1], x[2]["iv"]["d_mean_pp"]), reverse=True)
        show = cands_pass[:8] if cands_pass else cands_all[:5]
        print(f"  Passing strict Paired_Diff (IS>0 & VAL>0 & chg_wr>=55% & ex1>0): {len(cands_pass)} / {len(cands)}")
        for lbl, ok_f, rpd, _ in show:
            ri, rv, riv = rpd["is"], rpd["val_ex924"], rpd["iv"]
            print(f"    [{'PASS' if ok_f else 'FAIL'}] {lbl:24s} | IS:{ri['d_mean_pp']:+.3f}pp(chg={ri['n_chg']},wr={ri['chg_wr_pct']}%) | VAL:{rv['d_mean_pp']:+.3f}pp(chg={rv['n_chg']},wr={rv['chg_wr_pct']}%) | IV:{riv['d_mean_pp']:+.3f}pp(ex1={riv['d_ex1_pp']:+.3f}pp,chg={riv['n_chg']},W{riv['better']}/L{riv['worse']},wr={riv['chg_wr_pct']}%,q05:{riv['q05_old_pct']}->{riv['q05_new_pct']})")
        if cands_pass:
            best_branch_cfgs[b_nm] = cands_pass[0][3]
        else:
            best_branch_cfgs[b_nm] = {"hold_days": h_def, **EX_C6}

    # Test combined B5 (best passing branch exits) vs B3 (default EX_C6) on IS+VAL Slot & 9-grid!
    print("\n=== [B3 vs B5 (Per-Branch Accepted Exits) on IS+VAL_EX924] ===")
    for nm, bex in [("B3_DefaultExits", {}), ("B5_BranchExits", best_branch_cfgs)]:
        def _run_b(dt: float, hm: float) -> dict[str, Any]:
            qd = build_l41_queue(df, px, sc, 97.0 + dt, hd, br, tie, rcnt, tier_arr=tier, end_cutoff=VAL_HI)
            return run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, 97.0 + dt, EX_C6, bex, True, -2.0, 4.5, hold_mult=hm)
        r0 = _run_b(0.0, 1.0)
        mi, mv, ma = slice_d15_metrics(r0, IS_LO, IS_HI, False), slice_d15_metrics(r0, VAL_LO, VAL_HI, True), slice_d15_metrics(r0, IS_LO, VAL_HI, True)
        gm = [slice_d15_metrics(_run_b(dt, hm), IS_LO, VAL_HI, True)["mult"] for hm in (0.8, 1.0, 1.2) for dt in (-1.0, 0.0, 1.0)]
        print(f"  {nm:16s}: IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,cal={ma['calmar']:4.2f},n={ma['n']},ties={r0['n_code6_ties']}) 9g_med={np.median(gm):5.2f}x(min={np.min(gm):4.2f}x)")


if __name__ == "__main__":
    main()
