#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1a_iv_diagnostics.py — Strictly IS + VAL_EX924 (<= 2025-06-30, ZERO VAULT) diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import (  # noqa: E402
    CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    col_f32, compute_quantile_mono, load_l41_fwd, load_l41_mkt_ew,
    load_l41_pool, load_px_hub, pwl, slice_d15_metrics,
)
from w10_common_scorers import prepare_w10_features, score_l4_scheme  # noqa: E402
from w10_sim_engine import build_w10_queue, run_w10_sim  # noqa: E402

assert "yfinance" not in sys.modules


def eval_daily_top1_ew(
    sc: np.ndarray, tie: np.ndarray, gap: np.ndarray, ds: np.ndarray,
    br: np.ndarray, hold_arr: np.ndarray, fwd_cols: dict[int, np.ndarray],
    mkt_maps: dict[int, dict[str, float]], thr: float, min_gap: float, max_gap: float, mask: np.ndarray,
    tier_arr: np.ndarray | None = None,
) -> dict[str, float]:
    """Clock-noise-free Daily Top-1 Equal-Weight (same tiebreak as simulator, no code6 lottery)."""
    ok = mask & (sc >= thr) & (gap >= min_gap) & (gap <= max_gap)
    y_mat = np.full(len(sc), np.nan, dtype=np.float64)
    mk_mat = np.full(len(sc), np.nan, dtype=np.float64)
    for h_v in (5, 8, 10, 15, 20):
        mh = ok & (hold_arr == h_v)
        if mh.any():
            y_mat[mh] = fwd_cols[h_v][mh]
            mp = mkt_maps[h_v]
            mk_mat[mh] = np.array([mp.get(str(d), np.nan) for d in ds[mh]], dtype=np.float64)
    ok &= np.isfinite(y_mat)
    if not ok.any():
        return {"n_day": 0, "wr": 0.0, "mean": 0.0, "ex1": 0.0, "alpha": 0.0}
    tmp = pd.DataFrame({
        "d": ds[ok],
        "tier": tier_arr[ok] if tier_arr is not None else np.zeros(int(ok.sum()), dtype=np.int32),
        "sc": sc[ok],
        "tie": tie[ok],
        "y": y_mat[ok],
        "mk": mk_mat[ok],
        "br": br[ok],
    })
    tmp = tmp.sort_values(["d", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort")
    top1 = tmp.groupby("d", sort=True).first()
    arr = top1["y"].to_numpy(float)
    mk = top1["mk"].to_numpy(float)
    ex1 = float(np.delete(arr, np.argmax(arr)).mean()) if len(arr) > 1 else float(arr.mean())
    return {
        "n_day": int(len(arr)),
        "wr": round(float((arr > 0).mean() * 100.0), 2),
        "mean": round(float(arr.mean() * 100.0), 3),
        "ex1": round(ex1 * 100.0, 3),
        "alpha": round(float(np.nanmean(arr - mk) * 100.0), 3),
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
    m_iv = m_is | m_val

    gap = fwd["gap_pct"].to_numpy(float)
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

    # 1. Compare B0 (L4 C6) vs B1 (5-Core NoIGN)
    c6_spec = {
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 8, "thr": 95.0,
        "use_resonance": True, "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09},
    }
    print("=== [1. B0 vs B1 (Drop 20cm IGN) on IS + VAL_EX924] ===")
    for nm, use_ign in [("B0_C6", True), ("B1_NoIGN", False)]:
        sp = dict(c6_spec)
        if not use_ign:
            sp["ign_off"] = -1e6
        c8 = feat["comp8"]; iw = feat["in_w8"]
        sc_pol = np.where(iw, c8["sc_pol"] + sp["pol_off"], -1e9)
        sc_us = np.where(iw, c8["sc_us"] + sp["us_off"], -1e9)
        sc_sg = np.where(iw, c8["sc_sg"] + sp["sg_off"], -1e9)
        sc_pb = np.where(iw, c8["sc_pb"] + sp["pb_off"], -1e9)
        sc_ign = np.where(iw & use_ign, c8["sc_ign"] + sp["ign_off"], -1e9)
        sc_rot = feat["sc_rot_v10"] + sp["rot_off"]
        stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot])
        idx = np.argmax(stk, axis=0)
        sc_b = stk[idx, np.arange(len(df))]
        names = ["POL", "US", "SG", "PB", "IGN", "ROT"]
        holds = [15, 20, 10, 10, 5, 8]
        br = np.array([names[k] for k in idx], dtype=object)
        hd = np.array([holds[k] for k in idx], dtype=np.int16)
        rcnt = (
            ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
            + ((feat["t2_dual"] >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
            + ((feat["b180"] >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
            + ((feat["lasa"] <= 12.0) & ((feat["inst1"] >= 0.02) | (feat["inst10"] >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)
        )
        bonus = np.where((sc_b >= 92.0) & (rcnt >= 3), 6.0, np.where((sc_b >= 92.0) & (rcnt == 2), 3.0, 0.0))
        sc = np.where(sc_b > -1e8, sc_b + bonus, -1e9)
        qd = build_w10_queue(df, px, sc, 95.0, hd, br, tie_arr=feat["tie_ortho"], res_cnt_arr=rcnt, end_cutoff=VAL_HI)
        riv = run_w10_sim(px, qd, IS_LO, VAL_HI, 30.0, 95.0, sp["exit_cfg"], True, -2.0, 4.5)
        mi, mv, ma = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        t1_i = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_is)
        t1_v = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_val)
        print(f"  {nm:10s}: Top1_IS={t1_i['mean']:+.2f}%(a={t1_i['alpha']:+.2f}%,n={t1_i['n_day']}) Top1_VAL={t1_v['mean']:+.2f}%(a={t1_v['alpha']:+.2f}%,n={t1_v['n_day']}) | SLOT IS={mi['mult']:.2f}x VAL={mv['mult']:.2f}x IV={ma['mult']:.2f}x(ex3={ma['ex3_mult']:.2f}x,mdd={ma['mdd_pct']}%,n={ma['n']})")

    # 2. Inspect Table 2 spiral features inside rot_elig (IS + VAL)
    print("\n=== [2. ROT Eligible Table 2 Spiral Distributions & Forward 8d/10d Quintiles (IS+VAL)] ===")
    rot_elig = feat["sc_rot_v10"] > -1e8
    sp2 = col_f32(df, "t2_bsub_sp2")
    bcn08 = col_f32(df, "t2_bsub_bcn08")
    ext_zt = col_f32(df, "t2_bsub_ext_zt_sh")
    cold = col_f32(df, "t2_bsub_cold_ign")
    t4 = col_f32(df, "t2_dual_t4")
    brk = col_f32(df, "t2_any_brk")
    y8 = fwd_cols[8]
    y10 = fwd_cols[10]
    m_re = rot_elig & m_iv & np.isfinite(y8) & (gap >= -2.0) & (gap <= 4.5)
    print(f"  rot_elig clean rows in IV: {m_re.sum():,}")
    for cnm, arr in [("t2_dual_t4", t4), ("t2_bsub_sp2", sp2), ("t2_bsub_bcn08", bcn08), ("t2_bsub_ext_zt_sh", ext_zt), ("t2_bsub_cold_ign", cold), ("t2_any_brk", brk)]:
        v = arr[m_re]
        qs = [round(float(np.quantile(v, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)]
        print(f"  {cnm:18s}: nz={(v>0).mean()*100:5.1f}% qs(10/25/50/75/90/95)={qs}")
        if cnm in ("t2_bsub_bcn08", "t2_any_brk"):
            v0 = y8[m_re & (arr <= 0.5)]; v1 = y8[m_re & (arr >= 0.5)]
            print(f"    split==0 ({len(v0)}): y8={np.mean(v0)*100:+.3f}% | >=1 ({len(v1)}): y8={np.mean(v1)*100:+.3f}%")
        else:
            q25, q75 = np.quantile(v, 0.25), np.quantile(v, 0.75)
            lo = y8[m_re & (arr <= q25)]; hi = y8[m_re & (arr >= q75)]
            print(f"    Q1 ({len(lo)}): y8={np.mean(lo)*100:+.3f}% vs Q4 ({len(hi)}): y8={np.mean(hi)*100:+.3f}% (diff={(np.mean(hi)-np.mean(lo))*100:+.3f}%)")

    # 3. Inspect 5th Resonance Dim ("Spiral Acceleration") on near-eligible rows (sc_base >= 86)
    print("\n=== [3. 5th Resonance Dim (Spiral Breakout) Firing & Outcomes on sc_base >= 86 (IS+VAL)] ===")
    c8 = feat["comp8"]; iw = feat["in_w8"]
    stk5 = np.vstack([
        np.where(iw, c8["sc_pol"] - 22.0, -1e9),
        np.where(iw, c8["sc_us"] - 10.0, -1e9),
        np.where(iw, c8["sc_sg"], -1e9),
        np.where(iw, c8["sc_pb"] - 12.0, -1e9),
        feat["sc_rot_v10"] - 3.0,
    ])
    sc_base5 = np.max(stk5, axis=0)
    near_m = (sc_base5 >= 86.0) & m_iv & (gap >= -2.0) & (gap <= 4.5) & np.isfinite(y10)
    print(f"  near_m (sc_base5>=86 in IV): {near_m.sum():,}")
    for sp_th in (0.20, 0.25, 0.30, 0.35):
        for ez_th in (0.03, 0.04, 0.05):
            hit_cnt = (sp2 >= sp_th).astype(int) + (bcn08 >= 1.0).astype(int) + (ext_zt >= ez_th).astype(int)
            d5 = hit_cnt >= 2
            y_on = y10[near_m & d5]; y_off = y10[near_m & (~d5)]
            print(f"    sp2>={sp_th:.2f}, bcn>=1, ext_zt>={ez_th:.2f} (>=2/3): hit={d5[near_m].sum():4d} ({d5[near_m].mean()*100:4.1f}%) | y10_on={np.mean(y_on)*100:+.2f}% vs y10_off={np.mean(y_off)*100:+.2f}%")

    # 4. Inspect Strict 10cm Mainline First-Board under Reflexive Spiral Resonance (IS+VAL)
    print("\n=== [4. Strict Spiral-Resonant 10cm Mainline First-Board Diagnostics (IS+VAL)] ===")
    buy_ok = (col_f32(df, "buyable_t1o") == 1) & (col_f32(df, "tox_90d_t1_0925") == 0) & (col_f32(df, "reg_risk_10d") == 0) & (col_f32(df, "is_yizi") == 0)
    lasa = col_f32(df, "lhb_lasa_buy_pct"); abps = col_f32(df, "stk_amt_mkt_bps"); fc = col_f32(df, "fund_cnt")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    fb10 = (
        iw & safe & (col_f32(df, "is_20cm") == 0) & (col_f32(df, "is_zt") == 1) & (col_f32(df, "streak") == 1)
        & (abps >= 2.5) & (col_f32(df, "prev_pos_60d_box", 0.5) <= 0.68) & (col_f32(df, "dist_ma20") <= 0.22)
        & (col_f32(df, "real_turn") <= 26.0) & m_iv & np.isfinite(fwd_cols[5]) & (gap >= -2.0) & (gap <= 4.5)
    )
    y5 = fwd_cols[5]
    cold_max = np.maximum(cold, col_f32(df, "kpl_best_cold_ign"))
    inst1 = col_f32(df, "stk_lhb_inst_to_amt")
    sub_rk = col_f32(df, "intra_sub_fb_time_rk", 99.0)
    kpl_rk = col_f32(df, "intra_kpl_fb_time_rk", 99.0)
    seal_fmv = col_f32(df, "stk_seal_to_fmv_pct")
    print(f"  Base 10cm ZT streak=1 clean pool in IV: n={fb10.sum():,} | y5={np.mean(y5[fb10])*100:+.2f}% wr={(y5[fb10]>0).mean()*100:.1f}%")
    for lbl, cond in [
        ("sp2>=0.25 & bcn08>=1", (sp2 >= 0.25) & (bcn08 >= 1.0)),
        ("sp2>=0.30 & (bcn>=1|ext>=0.04)", (sp2 >= 0.30) & ((bcn08 >= 1.0) | (ext_zt >= 0.04))),
        ("sp2>=0.30 & bcn>=1 & lasa<=10", (sp2 >= 0.30) & (bcn08 >= 1.0) & (lasa <= 10.0)),
        ("sp2>=0.25 & bcn>=1 & t4>=60 & lasa<=10", (sp2 >= 0.25) & (bcn08 >= 1.0) & (t4 >= 60.0) & (lasa <= 10.0)),
        ("sp2>=0.30 & bcn>=1 & rk<=2 & lasa<=10", (sp2 >= 0.30) & (bcn08 >= 1.0) & ((sub_rk <= 2) | (kpl_rk <= 2)) & (lasa <= 10.0)),
        ("sp2>=0.35 & ext>=0.05 & cold>=1.5 & lasa<=10", (sp2 >= 0.35) & (ext_zt >= 0.05) & (cold_max >= 1.5) & (lasa <= 10.0)),
        ("sp2>=0.30 & bcn>=1 & inst>=0.02 & lasa<=10", (sp2 >= 0.30) & (bcn08 >= 1.0) & (inst1 >= 0.02) & (lasa <= 10.0)),
        ("W10 C3 sc_ign10+35>=95", feat["sc_ign10_raw"] + 35.0 >= 95.0),
    ]:
        mm = fb10 & cond
        if mm.sum() > 0:
            yy = y5[mm]
            print(f"    {lbl:42s}: n={mm.sum():4d} (IS={(mm&m_is).sum():3d}/VAL={(mm&m_val).sum():3d}) | y5={np.mean(yy)*100:+.2f}% (IS={np.mean(y5[mm&m_is])*100 if (mm&m_is).any() else 0:+.2f}% VAL={np.mean(y5[mm&m_val])*100 if (mm&m_val).any() else 0:+.2f}%) wr={(yy>0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
