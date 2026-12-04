#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44b_scorers.py — Zero-inflation IS+VAL-locked L4.4-B Reflexivity Scorers."""
from __future__ import annotations

from typing import Any
import numpy as np

from l44b_common import B1_SPEC, pwl


def _strip_t4_base(feat: dict[str, Any], mc: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Extract B1 branch scores and t4-stripped SG/PB base scores."""
    mc = mc or {}
    fp = float(mc.get("f_pol", 1.0))
    fu = float(mc.get("f_us", 1.0))
    fb = float(mc.get("f_pb", 1.0))
    fr = float(mc.get("f_rot", 1.0))
    c8, iw, n = feat["comp8"], feat["in_w8"], int(feat["n"])
    t4_a = feat["t2_dual"]

    sc_pol = np.where(iw, c8["sc_pol"] + float(B1_SPEC["pol_off"]) * fp, -1e9)
    sc_us = np.where(iw, c8["sc_us"] + float(B1_SPEC["us_off"]) * fu, -1e9)
    sc_sg = np.where(iw, c8["sc_sg"] + float(B1_SPEC["sg_off"]), -1e9)
    sc_pb = np.where(iw, c8["sc_pb"] + float(B1_SPEC["pb_off"]) * fb, -1e9)
    rot_elig = feat["sc_rot_v10"] > -1e8
    sc_rot = np.where(rot_elig, feat["sc_rot_v10"] + float(B1_SPEC["rot_off"]) * fr, -1e9)

    sg_t4_part = pwl(t4_a, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
    pb_t4_part = pwl(t4_a, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0])
    sc_sg_not4 = np.where(sc_sg > -1e8, sc_sg - sg_t4_part, -1e9)
    sc_pb_not4 = np.where(sc_pb > -1e8, sc_pb - pb_t4_part, -1e9)

    return {
        "n": n, "sc_pol": sc_pol, "sc_us": sc_us, "sc_sg": sc_sg, "sc_pb": sc_pb,
        "sc_rot": sc_rot, "sc_sg_not4": sc_sg_not4, "sc_pb_not4": sc_pb_not4,
    }


def score_l44b_scheme(
    feat: dict[str, Any], proj: dict[str, Any], d5: dict[str, np.ndarray],
    model_id: str, mc: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score E0 and 6 IS+VAL-locked L4.4-B challengers. Returns (sc, hold, br, rcnt, tier)."""
    mc = mc or {}
    fd1, fd2, fd3 = float(mc.get("f_d1", 1.0)), float(mc.get("f_d2", 1.0)), float(mc.get("f_d3", 1.0))
    fd4, fd5 = float(mc.get("f_d4", 1.0)), float(mc.get("f_d5", 1.0))
    fq2, fq3, frotv, frs = float(mc.get("f_q2", 1.0)), float(mc.get("f_q3", 1.0)), float(mc.get("f_rot_v", 1.0)), float(mc.get("f_res", 1.0))

    b = _strip_t4_base(feat, mc)
    n = b["n"]
    sc_pol, sc_us, sc_sg, sc_pb, sc_rot = b["sc_pol"], b["sc_us"], b["sc_sg"], b["sc_pb"], b["sc_rot"]
    sc_sg0, sc_pb0 = b["sc_sg_not4"], b["sc_pb_not4"]

    d1_m, d2_m, d3_m = proj["d1_inst_max"], proj["d2_breadth_max"], proj["d3_waves_max"]
    d2_d, d3_d = proj["d2_breadth_dual"], proj["d3_waves_dual"]
    is_q2 = proj["is_q2_pri"].astype(np.float64)
    is_q3 = proj["is_q3_pri"].astype(np.float64)
    brk = proj["brk_f_max"].astype(np.float64)
    ovh = proj["ovh_f_max"].astype(np.float64)
    rot_v = proj["rot_vel_dual"].astype(np.float64)

    neg_pol = (3.5 * is_q3 * fq3 + 2.5 * brk) * fd4
    neg_us = (4.0 * brk) * fd4
    neg_sg = (4.5 * is_q3 * fq3 + 2.5 * brk + 6.0 * ovh) * fd4
    neg_rot = (3.0 * is_q3 * fq3 + 5.0 * ovh) * fd4
    dim2 = (feat["t2_dual"] >= 58.0) | (feat["sw_r20"] >= 0.80)
    if model_id == "E0":
        pass
    elif model_id == "D_CLEAN":
        r_pos = 0.70 * d2_m * fd2 + 0.30 * d3_m * fd3
        sc_sg = np.where(sc_sg0 > -1e8, sc_sg0 + pwl(r_pos, [28.0, 46.0, 62.0, 74.0], [-8.0, 2.0, 10.0, 16.0]) - neg_sg, -1e9)
        sc_pb = np.where(sc_pb0 > -1e8, sc_pb0 + pwl(r_pos, [38.0, 54.0, 66.0, 76.0], [-10.0, 2.0, 10.0, 16.0]), -1e9)
        sc_pol = np.where(sc_pol > -1e8, sc_pol - neg_pol, -1e9)
        sc_us = np.where(sc_us > -1e8, sc_us - neg_us, -1e9)
        sc_rot = np.where(sc_rot > -1e8, sc_rot - neg_rot, -1e9)
        dim2 = (r_pos >= 54.0) | (feat["sw_r20"] >= 0.80)
    elif model_id == "D_STAGE":
        r_stg = 0.65 * d2_m * fd2 + 0.35 * d3_m * fd3
        st_adj = 1.5 * is_q2 * fq2 - 3.5 * is_q3 * fq3 - 5.0 * ovh * fd4 - 2.5 * np.clip((d1_m * fd1 - 65.0) / 20.0, 0.0, 1.0)
        sc_sg = np.where(sc_sg0 > -1e8, sc_sg0 + pwl(r_stg, [28.0, 46.0, 62.0, 74.0], [-8.0, 2.0, 10.0, 16.0]) + st_adj - 2.5 * brk * fd4, -1e9)
        sc_pb = np.where(sc_pb0 > -1e8, sc_pb0 + pwl(r_stg, [38.0, 54.0, 66.0, 76.0], [-10.0, 2.0, 10.0, 16.0]) + 1.5 * is_q2 * fq2 - 3.0 * np.clip((d1_m * fd1 - 65.0) / 20.0, 0.0, 1.0), -1e9)
        sc_pol = np.where(sc_pol > -1e8, sc_pol + st_adj - 2.5 * brk * fd4, -1e9)
        sc_us = np.where(sc_us > -1e8, sc_us + st_adj - 3.5 * brk * fd4, -1e9)
        sc_rot = np.where(sc_rot > -1e8, sc_rot + st_adj, -1e9)
        dim2 = (r_stg >= 54.0) | ((is_q2 > 0.5) & (d2_m * fd2 >= 40.0)) | (feat["sw_r20"] >= 0.80)
    elif model_id in ("D_BRANCH", "D_OPEN"):
        d23_m = 0.65 * d2_m * fd2 + 0.35 * d3_m * fd3
        d23_d = 0.65 * d2_d * fd2 + 0.35 * d3_d * fd3
        sc_pol = np.where(sc_pol > -1e8, sc_pol + pwl(d23_d, [15.0, 40.0, 65.0], [-2.0, 0.0, 2.0]) - neg_pol, -1e9)
        sc_us = np.where(sc_us > -1e8, sc_us + pwl(d3_d * fd3, [10.0, 35.0, 65.0], [-2.0, 0.0, 2.0]) - neg_us, -1e9)
        sc_sg = np.where(sc_sg0 > -1e8, sc_sg0 + pwl(d2_m * fd2, [30.0, 48.0, 62.0, 74.0], [-8.0, 2.0, 10.0, 16.0]) - neg_sg, -1e9)
        sc_pb = np.where(sc_pb0 > -1e8, sc_pb0 + pwl(d23_m, [38.0, 54.0, 66.0, 76.0], [-10.0, 2.0, 10.0, 16.0]) - pwl(rot_v * frotv, [0.0, 0.25], [0.0, 4.0]), -1e9)
        sc_rot = np.where(sc_rot > -1e8, sc_rot + pwl(d2_d * fd2, [15.0, 38.0, 60.0], [-1.5, 0.0, 1.5]) + 1.5 * is_q2 * fq2 - neg_rot, -1e9)
        dim2 = (d2_m * fd2 >= 56.0) | (feat["sw_r20"] >= 0.80)
    elif model_id in ("D_SPARSE2", "D_SPARSE2_OPEN"):
        k1 = d2_m * fd2
        sc_sg = np.where(sc_sg0 > -1e8, sc_sg0 + pwl(k1, [30.0, 48.0, 62.0, 74.0], [-8.0, 2.0, 10.0, 16.0]) - neg_sg, -1e9)
        sc_pb = np.where(sc_pb0 > -1e8, sc_pb0 + pwl(k1, [42.0, 58.0, 70.0, 80.0], [-10.0, 2.0, 10.0, 16.0]), -1e9)
        sc_pol = np.where(sc_pol > -1e8, sc_pol - neg_pol, -1e9)
        sc_us = np.where(sc_us > -1e8, sc_us - neg_us, -1e9)
        sc_rot = np.where(sc_rot > -1e8, sc_rot + pwl(d2_d * fd2, [15.0, 38.0, 60.0], [-1.5, 0.0, 1.5]) - neg_rot, -1e9)
        dim2 = (k1 >= 56.0) | (feat["sw_r20"] >= 0.80)
    else:
        raise ValueError(f"Unknown model_id={model_id}")

    op_m = d5["d5_open_mean"].astype(np.float64)
    op_zt = d5["d5_open_zt"].astype(np.float64)
    zt_pr = d5["d5_zt_prem"].astype(np.float64)
    dr5 = d5["d5_drop5_r"].astype(np.float64)
    if model_id == "D_OPEN":
        pos_09 = fd5 * (pwl(zt_pr, [-0.02, 0.01, 0.04], [-2.0, 0.0, 1.5]) + 1.0 * (op_zt >= 1.0) - 1.0 * ((op_zt < 0.5) & (zt_pr < 0.0)))
        sc_sg = np.where(sc_sg > -1e8, sc_sg + pos_09 - fd5 * 4.0 * (dr5 >= 0.05), -1e9)
        sc_us = np.where(sc_us > -1e8, sc_us + pos_09 - fd5 * 4.0 * (dr5 >= 0.05), -1e9)
        sc_rot = np.where(sc_rot > -1e8, sc_rot + pos_09, -1e9)
        sc_pb = np.where(sc_pb > -1e8, sc_pb - fd5 * pwl(op_m, [0.0, 0.012], [0.0, 3.0]), -1e9)
    elif model_id == "D_SPARSE2_OPEN":
        p09 = fd5 * (1.5 * ((op_zt >= 1.0) & (zt_pr >= 0.0)) - 2.0 * (zt_pr < -0.01))
        sc_sg = np.where(sc_sg > -1e8, sc_sg + p09 - fd5 * 3.5 * (dr5 >= 0.05), -1e9)
        sc_us = np.where(sc_us > -1e8, sc_us + p09 - fd5 * 3.5 * (dr5 >= 0.05), -1e9)
        sc_rot = np.where(sc_rot > -1e8, sc_rot + p09, -1e9)
        sc_pb = np.where(sc_pb > -1e8, sc_pb - fd5 * 2.5 * (op_m >= 0.008), -1e9)

    arrs = [sc_pol, sc_us, sc_sg, sc_pb, sc_rot]
    names_arr = np.array(["POL", "US", "SG", "PB", "ROT"], dtype=object)
    holds_arr = np.array([15, 20, 10, 10, 8], dtype=np.int16)
    stk = np.vstack(arrs)
    idx = np.argmax(stk, axis=0)
    sc_base = stk[idx, np.arange(n)]
    br_arr = names_arr[idx]
    h_arr = holds_arr[idx]

    dim1 = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim3 = ((feat["b180"] >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((feat["lasa"] <= 12.0) & ((feat["inst1"] >= 0.02) | (feat["inst10"] >= 0.05) | (feat["fyl"] >= 0.30))).astype(np.int16)
    rcnt = dim1 + dim2.astype(np.int16) + dim3 + dim4

    gate = float(B1_SPEC["res_gate"])
    b2, b3 = float(B1_SPEC["res_b2"]) * frs, float(B1_SPEC["res_b3"]) * frs
    bonus = np.where((sc_base >= gate) & (rcnt >= 3), b3, np.where((sc_base >= gate) & (rcnt == 2), b2, 0.0))
    sc_out = np.where(sc_base > -1e8, sc_base + bonus, -1e9)
    return sc_out, h_arr, br_arr, rcnt, np.zeros(n, dtype=np.int32)
