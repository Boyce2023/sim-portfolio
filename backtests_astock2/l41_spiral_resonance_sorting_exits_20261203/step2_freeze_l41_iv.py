#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_freeze_l41_iv.py — Freeze B0..B5 (L4.1) strictly on IS + VAL_EX924 (<= 2025-06-30, ZERO VAULT)."""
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
    col_f32, compute_cscv_pbo, compute_quantile_mono, load_l41_fwd,
    load_l41_mkt_ew, load_l41_pool, load_px_hub, pwl, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, eval_paired_diff_subset, run_l41_sim  # noqa: E402
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from w10_audit_helpers import eval_daily_ew_slice  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

EX_C6 = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}

FROZEN_SPECS: dict[str, dict[str, Any]] = {
    "B0": {
        "label": "B0: L4_Full (C6 Repro)",
        "use_ign": True, "use_ign10": False,
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 8, "w_rot_spiral": 0.0,
        "use_5th_dim": False, "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "res_b4": 6.0,
        "sort_mode": "base", "thr": 95.0,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": EX_C6, "branch_exits": {},
    },
    "B1": {
        "label": "B1: L41_5Core_NoIGN",
        "use_ign": False, "use_ign10": False,
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": -1e6,
        "rot_off": -3.0, "rot_hold": 8, "w_rot_spiral": 0.0,
        "use_5th_dim": False, "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "res_b4": 6.0,
        "sort_mode": "base", "thr": 95.0,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": EX_C6, "branch_exits": {},
    },
    "B2": {
        "label": "B2: L41_Spiral_Res",
        "use_ign": False, "use_ign10": False,
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": -1e6,
        "rot_off": -2.0, "rot_hold": 8, "w_rot_spiral": 0.8,
        "use_5th_dim": True, "sp2_th": 0.25, "ext_zt_th": 0.04,
        "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "res_b4": 9.0,
        "sort_mode": "base", "thr": 95.0,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": EX_C6, "branch_exits": {},
    },
    "B3": {
        "label": "B3: L41_Spiral_Sort",
        "use_ign": False, "use_ign10": False,
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": -1e6,
        "rot_off": -2.0, "rot_hold": 8, "w_rot_spiral": 0.8,
        "use_5th_dim": True, "sp2_th": 0.25, "ext_zt_th": 0.04,
        "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "res_b4": 9.0,
        "sort_mode": "res_tier3", "thr": 95.0,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": EX_C6, "branch_exits": {},
    },
    "B4": {
        "label": "B4: L41_Plus_Spiral10cmFB",
        "use_ign": False, "use_ign10": True, "ign10_off": 28.0, "ign10_mode": "gap_fill",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": -1e6,
        "rot_off": -2.0, "rot_hold": 8, "w_rot_spiral": 0.8,
        "use_5th_dim": True, "sp2_th": 0.25, "ext_zt_th": 0.04,
        "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "res_b4": 9.0,
        "sort_mode": "res_tier3", "thr": 95.0,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": EX_C6, "branch_exits": {},
    },
    "B5": {
        "label": "B5: L41_Final",
        "use_ign": False, "use_ign10": False,
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": -1e6,
        "rot_off": -2.0, "rot_hold": 8, "w_rot_spiral": 0.8,
        "use_5th_dim": True, "sp2_th": 0.25, "ext_zt_th": 0.04,
        "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "res_b4": 9.0,
        "sort_mode": "res_tier3", "thr": 95.0,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": EX_C6,
        "branch_exits": {
            "POL": {"hold_days": 15, "zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.25, "harv_dd": 0.11},
        },
    },
}


def prepare_l41_extras(df: pd.DataFrame) -> dict[str, np.ndarray]:
    sp2 = col_f32(df, "t2_bsub_sp2")
    bcn08 = col_f32(df, "t2_bsub_bcn08")
    ext_zt = col_f32(df, "t2_bsub_ext_zt_sh")
    t2_dual = col_f32(df, "t2_dual_t4")
    t2_brk = col_f32(df, "t2_any_brk")
    lasa = col_f32(df, "lhb_lasa_buy_pct")
    abps = col_f32(df, "stk_amt_mkt_bps")
    fc = col_f32(df, "fund_cnt")
    buy_ok = (col_f32(df, "buyable_t1o") == 1) & (col_f32(df, "tox_90d_t1_0925") == 0) & (col_f32(df, "reg_risk_10d") == 0) & (col_f32(df, "is_yizi") == 0)
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))

    rot_sp_clean = (
        pwl(t2_dual, [20.0, 40.0, 62.0], [-2.0, 0.0, 4.0])
        + pwl(sp2, [0.0, 0.18, 0.35], [-2.0, 0.0, 4.0])
        + pwl(ext_zt, [0.015, 0.028, 0.050], [-2.0, 0.0, 4.0])
        + pwl(bcn08, [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        - t2_brk * 2.0
    ).astype(np.float32)

    fb_elig = (
        (col_f32(df, "in_w8") == 1) & safe & (col_f32(df, "is_20cm") == 0)
        & (col_f32(df, "is_zt") == 1) & (col_f32(df, "streak") == 1)
        & (abps >= 2.5) & (col_f32(df, "prev_pos_60d_box", 0.5) <= 0.68)
        & (col_f32(df, "dist_ma20") <= 0.22) & (col_f32(df, "real_turn") <= 24.0)
        & (lasa <= 12.0) & (sp2 >= 0.25) & (bcn08 >= 1.0)
    )
    sc_fb_raw = np.where(
        fb_elig,
        pwl(sp2, [0.25, 0.35, 0.50], [16.0, 24.0, 32.0])
        + pwl(bcn08, [1.0, 2.0, 4.0], [16.0, 24.0, 30.0])
        + pwl(ext_zt, [0.02, 0.04, 0.07], [8.0, 16.0, 22.0])
        + pwl(t2_dual, [45.0, 62.0, 75.0], [8.0, 16.0, 22.0])
        + pwl(col_f32(df, "prev_pos_60d_box", 0.5), [0.15, 0.40, 0.68], [14.0, 8.0, 0.0]),
        -1e9,
    ).astype(np.float32)

    return {
        "sp2": sp2, "bcn08": bcn08, "ext_zt": ext_zt,
        "rot_sp_clean": rot_sp_clean, "sc_fb_raw": sc_fb_raw,
    }


def score_l41_scheme(
    feat: dict[str, Any], extras: dict[str, np.ndarray], spec: dict[str, Any],
    mc: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (scores, hold_days, branches, res_cnt, tier_arr) for B0..B5."""
    mc = mc or {}
    fp = float(mc.get("f_pol", 1.0)); fu = float(mc.get("f_us", 1.0))
    fb = float(mc.get("f_pb", 1.0)); fi = float(mc.get("f_ign", 1.0))
    fr = float(mc.get("f_rot", 1.0)); frs = float(mc.get("f_res", 1.0))
    fsp = float(mc.get("f_rot_sp", 1.0))

    c8, iw, n = feat["comp8"], feat["in_w8"], feat["n"]
    sc_pol = np.where(iw, c8["sc_pol"] + float(spec["pol_off"]) * fp, -1e9)
    sc_us = np.where(iw, c8["sc_us"] + float(spec["us_off"]) * fu, -1e9)
    sc_sg = np.where(iw, c8["sc_sg"] + float(spec["sg_off"]), -1e9)
    sc_pb = np.where(iw, c8["sc_pb"] + float(spec["pb_off"]) * fb, -1e9)

    w_sp = float(spec.get("w_rot_spiral", 0.0)) * fsp
    rot_elig = feat["sc_rot_v10"] > -1e8
    sc_rot = np.where(
        rot_elig,
        feat["sc_rot_v10"] + w_sp * extras["rot_sp_clean"] + float(spec["rot_off"]) * fr,
        -1e9,
    )

    arrs = [sc_pol, sc_us, sc_sg, sc_pb, sc_rot]
    names = ["POL", "US", "SG", "PB", "ROT"]
    holds = [15, 20, 10, 10, int(spec.get("rot_hold", 8))]
    if spec.get("use_ign", False):
        sc_ign = np.where(iw, c8["sc_ign"] + float(spec["ign_off"]) * fi, -1e9)
        arrs.append(sc_ign); names.append("IGN"); holds.append(5)

    stk = np.vstack(arrs)
    idx = np.argmax(stk, axis=0)
    sc_base = stk[idx, np.arange(n)]
    br_arr = np.array([names[k] for k in idx], dtype=object)
    h_arr = np.array([holds[k] for k in idx], dtype=np.int16)

    dim1 = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((feat["t2_dual"] >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((feat["b180"] >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((feat["lasa"] <= 12.0) & ((feat["inst1"] >= 0.02) | (feat["inst10"] >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)
    rcnt = dim1 + dim2 + dim3 + dim4

    if spec.get("use_5th_dim", False):
        dim5 = (
            (
                (extras["sp2"] >= float(spec.get("sp2_th", 0.25))).astype(np.int16)
                + (extras["bcn08"] >= 1.0).astype(np.int16)
                + (extras["ext_zt"] >= float(spec.get("ext_zt_th", 0.04))).astype(np.int16)
            ) >= 2
        ).astype(np.int16)
        rcnt = rcnt + dim5
    else:
        dim5 = np.zeros(n, dtype=np.int16)

    gate = float(spec.get("res_gate", 92.0))
    b2 = float(spec.get("res_b2", 3.0)) * frs
    b3 = float(spec.get("res_b3", 6.0)) * frs
    b4 = float(spec.get("res_b4", 6.0)) * frs
    bonus = np.where(
        (sc_base >= gate) & (rcnt >= 4), b4,
        np.where((sc_base >= gate) & (rcnt == 3), b3,
                 np.where((sc_base >= gate) & (rcnt == 2), b2, 0.0)),
    )
    sc_out = np.where(sc_base > -1e8, sc_base + bonus, -1e9)

    if spec.get("use_ign10", False):
        off10 = float(spec.get("ign10_off", 28.0))
        thr_v = float(spec["thr"])
        sc10_raw = extras["sc_fb_raw"] + off10
        sc10_cap = np.where(
            sc10_raw >= thr_v,
            thr_v + np.clip((sc10_raw - thr_v) * 0.05, 0.0, 0.5),
            -1e9,
        )
        use_10 = (sc_out < thr_v) & (sc10_cap >= thr_v) & (rcnt >= 3) & (dim5 == 1)
        sc_out = np.where(use_10, sc10_cap, sc_out)
        br_arr = np.where(use_10, "IGN10", br_arr)
        h_arr = np.where(use_10, np.int16(5), h_arr)

    sm = spec.get("sort_mode", "base")
    if sm == "res_tier3":
        tier_arr = (rcnt >= 3).astype(np.int32)
    elif sm == "res_tier4":
        tier_arr = (rcnt >= 4).astype(np.int32)
    elif sm == "res_tier_full":
        tier_arr = rcnt.astype(np.int32)
    else:
        tier_arr = np.zeros(n, dtype=np.int32)
    return sc_out, h_arr, br_arr, rcnt, tier_arr


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT leakage forbidden in Step 2!"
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

    summary: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []
    for bid, sp in FROZEN_SPECS.items():
        sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, sp)
        qd = build_l41_queue(df, px, sc, sp["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VAL_HI)
        riv = run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        assert riv["n_code6_ties"] == 0, f"{bid} code6 tie violation: {riv['n_code6_ties']}"
        mi, mv, ma = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        t1_is = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, sp["thr"], sp["min_gap"], sp["max_gap"], m_is, tier_arr=tier)
        t1_val = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, sp["thr"], sp["min_gap"], sp["max_gap"], m_val, tier_arr=tier)
        t1_iv = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, sp["thr"], sp["min_gap"], sp["max_gap"], m_iv, tier_arr=tier)
        daily_cols.append(riv["daily_ret"])
        summary[bid] = {
            "label": sp["label"], "is_mult": mi["mult"], "val_mult": mv["mult"],
            "iv_mult": ma["mult"], "ex3_mult": ma["ex3_mult"], "mdd_pct": ma["mdd_pct"],
            "calmar": ma["calmar"], "n": ma["n"], "ties": riv["n_code6_ties"],
            "top1_is_pct": t1_is["mean"], "top1_val_pct": t1_val["mean"],
            "top1_iv_pct": t1_iv["mean"], "top1_iv_alpha": t1_iv["alpha"],
        }
        print(f"  {bid} ({sp['label']:26s}): Top1=({t1_is['mean']:+.2f}%/{t1_val['mean']:+.2f}%/IV={t1_iv['mean']:+.3f}%,a={t1_iv['alpha']:+.3f}%) | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']})")

    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"  [CSCV PBO across 6 frozen schemes B0..B5 on IS+VAL] PBO={pbo:.4f}")
    out_obj = {"frozen_at_cutoff": VAL_HI, "cscv_pbo_iv": pbo, "specs": FROZEN_SPECS, "iv_summary": summary}
    (L41_CACHE / "l41_frozen_specs.json").write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
    print("[FROZEN] Saved -> _cache/l41_frozen_specs.json (VAULT remains sealed)")


if __name__ == "__main__":
    main()
