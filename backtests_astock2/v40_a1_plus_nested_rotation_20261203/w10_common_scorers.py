#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w10_common_scorers.py — Unified shared scorer for C0..C6 (L4) calibration, unboxing & MC."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

W8 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")
if str(W8) not in sys.path:
    sys.path.insert(0, str(W8))

from w10_common import pwl
from step1b_probe_rot_clean import build_causal_indices, gt_ma, hyst
from _w8_atomic_scorers import compute_pure_atomic_components

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def prepare_w10_features(df: pd.DataFrame, px: dict[str, Any]) -> dict[str, Any]:
    """Pre-extract float32 arrays & Wave 8A components once for fast nominal + MC scoring."""
    c300, _, idx20 = build_causal_indices(px)
    reg_dual = hyst(gt_ma(c300, 60) | gt_ma(idx20, 60), 3, 3) & (
        gt_ma(c300, 10) | gt_ma(idx20, 10)
        | (pd.Series(c300).pct_change(5).fillna(0).to_numpy() > 0)
        | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0)
    )
    ds = df["date"].astype(str).to_numpy()
    ti_arr = np.array([px["d2i"][d] for d in ds], dtype=np.int32)
    reg_d = reg_dual[ti_arr]

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    in_w8 = _a("in_w8") == 1
    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa, lasa5, fc, abps = _a("lhb_lasa_buy_pct"), _a("lhb_lasa_5d_max"), _a("fund_cnt"), _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = (
        pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0])
        + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    )
    sw_r20, sw_dd, b180, rt20 = _a("sw2_pct_r20", 0.5), _a("sw2_dd120"), _a("brk_180d"), _a("real_turn_20d", 99.0)
    d60, d20, r60, fyl = _a("dist_ma60"), _a("dist_ma20"), _a("ret_60d"), _a("fund_yoy_log")
    c3_dd, ew_dd, ret = _a("csi300_dd120"), _a("ew_dd20"), _a("ret")
    t2_dual = _a("t2_dual_t4")
    inst1, inst10 = _a("stk_lhb_inst_to_amt"), _a("stk_lhb_inst_10d_to_amt20")

    rot_elig = (
        safe & reg_d & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0)
        & (abps >= 2.0) & (abps <= 40.0) & (d20 >= -0.01) & (d60 <= 0.22)
        & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot_v10 = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(d60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0]) + inst_bonus * 0.7 + demine,
        -1e9,
    )
    sc_rot_tidy = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.65, 1.00], [0.0, 10.0, 12.0])
        + pwl(-sw_dd, [0.0, 0.12, 0.24], [0.0, 10.0, 15.0])
        + pwl(b180, [0.84, 0.96, 1.00], [0.0, 17.0, 22.0])
        + pwl(rt20, [1.5, 5.5, 7.5], [21.0, 6.0, -4.0])
        + pwl(d60, [0.00, 0.14, 0.22], [16.0, 6.0, -2.0])
        + pwl(fyl, [-0.2, 0.2, 1.0], [0.0, 5.0, 8.0])
        + pwl(-c3_dd, [0.0, 0.12], [5.0, 13.0]) + inst_bonus * 0.7 + demine,
        -1e9,
    )
    cold_max = np.maximum(_a("t2_bsub_cold_ign"), _a("kpl_best_cold_ign"))
    bcn, pos60 = _a("t2_bsub_bcn08"), _a("prev_pos_60d_box", 0.5)
    ign10_elig = (
        in_w8 & safe & (_a("is_20cm") == 0) & (_a("is_zt") == 1) & (_a("streak") == 1)
        & (abps >= 2.5) & (pos60 <= 0.68) & (d20 <= 0.22) & (_a("real_turn") <= 26.0)
        & ((cold_max >= 1.2) | (bcn >= 1.0) | (inst1 >= 0.03))
    )
    sc_ign10_raw = np.where(
        ign10_elig,
        pwl(_a("ix_sp_x_lowpos60"), [0.0, 0.15, 0.35, 0.60], [0.0, 10.0, 20.0, 28.0])
        + pwl(cold_max, [0.0, 1.2, 2.5, 4.5], [0.0, 9.0, 16.0, 22.0])
        + pwl(bcn, [0.0, 1.0, 2.0, 4.0], [0.0, 9.0, 16.0, 22.0])
        + pwl(_a("t2_bcn_rel_mkt_2d"), [0.0, 1.0, 2.0, 4.0], [0.0, 4.0, 8.0, 11.0])
        + pwl(t2_dual, [45.0, 62.0, 75.0], [0.0, 8.0, 15.0])
        + ((_a("intra_sub_fb_time_rk", 99.0) <= 2.0) | (_a("intra_kpl_fb_time_rk", 99.0) <= 2.0)) * 3.0
        - pwl(_a("stk_seal_to_fmv_pct"), [1.5, 3.5, 7.0], [0.0, 5.0, 12.0])
        + inst_bonus + demine,
        -1e9,
    )
    comp8 = compute_pure_atomic_components(df, {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0})
    return {
        "n": len(df), "in_w8": in_w8, "ds": ds, "comp8": comp8,
        "sc_rot_v10": sc_rot_v10, "sc_rot_tidy": sc_rot_tidy, "sc_ign10_raw": sc_ign10_raw,
        "tie_ortho": b180 - 0.05 * rt20, "b180": b180, "sw_r20": sw_r20, "t2_dual": t2_dual,
        "lasa": lasa, "inst1": inst1, "inst10": inst10, "fyl": fyl,
    }


def score_l4_scheme(feat: dict[str, Any], scheme_id: str, spec: dict[str, Any], mc: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (scores, hold_days, branches, res_cnt) for C0..C6 using frozen spec & optional MC factors."""
    mc = mc or {}
    fp = float(mc.get("f_pol", 1.0)); fu = float(mc.get("f_us", 1.0))
    fb = float(mc.get("f_pb", 1.0)); fi = float(mc.get("f_ign", 1.0))
    fr = float(mc.get("f_rot", 1.0)); frs = float(mc.get("f_res", 1.0))
    c8, iw = feat["comp8"], feat["in_w8"]
    sc_pol = np.where(iw, c8["sc_pol"] + float(spec.get("pol_off", -22.0)) * fp, -1e9)
    sc_us = np.where(iw, c8["sc_us"] + float(spec.get("us_off", -10.0)) * fu, -1e9)
    sc_sg = np.where(iw, c8["sc_sg"] + float(spec.get("sg_off", 0.0)), -1e9)
    sc_pb = np.where(iw, c8["sc_pb"] + float(spec.get("pb_off", -12.0)) * fb, -1e9)
    sc_ign = np.where(iw, c8["sc_ign"] + float(spec.get("ign_off", 38.0)) * fi, -1e9)
    n = feat["n"]

    if scheme_id == "C0":
        stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign])
        names, holds = ["POL", "US", "SG", "PB", "IGN"], [15, 20, 10, 10, 5]
    elif scheme_id == "C1":
        sc_r = feat["sc_rot_v10"]
        return sc_r, np.full(n, int(spec.get("rot_hold", 10)), np.int16), np.full(n, "ROT", object), np.ones(n, np.int16)
    elif scheme_id in ("C2", "C4", "C5", "C6"):
        rot_src = feat["sc_rot_tidy"] if scheme_id == "C4" else feat["sc_rot_v10"]
        sc_rot = rot_src + float(spec.get("rot_off", -3.0)) * fr
        stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot])
        names = ["POL", "US", "SG", "PB", "IGN", "ROT"]
        holds = [15, 20, 10, 10, 5, int(spec.get("rot_hold", 10))]
    elif scheme_id == "C3":
        sc_rot = feat["sc_rot_v10"] + float(spec.get("rot_off", -3.0)) * fr
        sc_i10 = feat["sc_ign10_raw"] + float(spec.get("ign10_off", 35.0))
        stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_ign, sc_rot, sc_i10])
        names = ["POL", "US", "SG", "PB", "IGN", "ROT", "IGN10"]
        holds = [15, 20, 10, 10, 5, int(spec.get("rot_hold", 10)), 5]
    else:
        raise ValueError(f"Unknown scheme_id={scheme_id}")

    idx = np.argmax(stk, axis=0)
    sc_base = stk[idx, np.arange(n)]
    br_arr = np.array([names[k] for k in idx], dtype=object)
    h_arr = np.array([holds[k] for k in idx], dtype=np.int16)

    rcnt = (
        ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
        + ((feat["t2_dual"] >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(np.int16)
        + ((feat["b180"] >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
        + ((feat["lasa"] <= 12.0) & ((feat["inst1"] >= 0.02) | (feat["inst10"] >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)
    )
    if spec.get("use_resonance", False):
        gate = float(spec.get("res_gate", 92.0))
        b2, b3 = float(spec.get("res_b2", 3.0)) * frs, float(spec.get("res_b3", 6.0)) * frs
        bonus = np.where((sc_base >= gate) & (rcnt >= 3), b3, np.where((sc_base >= gate) & (rcnt == 2), b2, 0.0))
        sc_out = np.where(sc_base > -1e8, sc_base + bonus, -1e9)
    else:
        sc_out = sc_base
    return sc_out, h_arr, br_arr, rcnt
