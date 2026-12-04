#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44b_project.py — Project causal Table-2 D1..D4 & T+1 09:25 D5 onto candidate rows."""
from __future__ import annotations

import gc
from typing import Any
import numpy as np
import pandas as pd


def project_t2_atoms_to_df(df: pd.DataFrame, tctx: dict[str, Any]) -> dict[str, np.ndarray]:
    """Project SW2 & SUB_THEME Table-2 dimensions onto stock-day rows without using t4 to pick theme."""
    M = len(df)
    ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    T = int(tctx["T"])
    ti_c = np.minimum(np.maximum(ti, 0), T - 1)
    sw_k = tctx["stock_sw2"][ti_c, jj]
    has_sw2 = (ti >= 0) & (ti < T) & (sw_k >= 0) & (sw_k != tctx["unk_k"])
    sw_safe = np.maximum(sw_k, 0)

    KS = int(tctx["KS"])
    bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)
    sub_mask = tctx["sub_mask"]
    sub_nc = tctx["sub"]["n_const"]
    sub_t2 = tctx["sub"]["t2_money"]
    sub_d1 = tctx["sub"]["d1_inst"]

    has_sub = np.zeros(M, dtype=bool)
    b_idx = np.zeros(M, dtype=np.int32)
    for lo in range(0, M, 80_000):
        hi = min(M, lo + 80_000)
        tc, jc = ti_c[lo:hi], jj[lo:hi]
        mem = (sub_mask[tc, jc, None] & bits[None, :]) != 0
        m_big = mem & (sub_nc[tc] >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1) & (ti[lo:hi] >= 0) & (ti[lo:hi] < T)
        has_sub[lo:hi] = hs
        sc = np.where(mem_eff, sub_t2[tc] + 1e-4 * sub_d1[tc], -1e9)
        b_idx[lo:hi] = np.argmax(sc, axis=1).astype(np.int32)

    b_safe = np.where(has_sub, np.maximum(b_idx, 0), 0)
    out: dict[str, Any] = {"has_sub": has_sub, "has_sw2": has_sw2, "b_idx": b_idx, "sw_k": sw_k}

    keys_cont = [
        "d1_inst", "d2_breadth", "d3_waves", "d4_risk", "rot_vel", "drain_v",
        "ex10", "amts", "news7", "irz", "t1_info", "t2_money", "t4_reflex",
        "is_q1", "is_q2", "is_q3", "is_q4", "brk_f", "reg_f", "ovh_f", "us_dec",
    ]
    for k in keys_cont:
        vs = tctx["sub"][k][ti_c, b_safe]
        vw = tctx["sw2"][k][ti_c, sw_safe]
        vs = np.where(has_sub, vs, 0.0)
        vw = np.where(has_sw2, vw, 0.0)
        dual = np.where(has_sub & has_sw2, 0.65 * vs + 0.35 * vw, np.where(has_sub, vs, vw)).astype(np.float32)
        out[f"{k}_sub"] = vs.astype(np.float32)
        out[f"{k}_sw2"] = vw.astype(np.float32)
        out[f"{k}_dual"] = dual
        out[f"{k}_max"] = np.where(has_sub & has_sw2, np.maximum(vs, vw), np.where(has_sub, vs, vw)).astype(np.float32)

    # Primary quadrant: active best_sub if has_sub and (sub_t2 >= 0.85*sw2_t2 or ~has_sw2) else sw2
    use_sub_q = has_sub & ((~has_sw2) | (out["t2_money_sub"] >= 0.85 * out["t2_money_sw2"]))
    for qk in ("is_q1", "is_q2", "is_q3", "is_q4"):
        out[f"{qk}_pri"] = np.where(use_sub_q, out[f"{qk}_sub"] > 0.5, out[f"{qk}_sw2"] > 0.5)
    out["use_sub_pri"] = use_sub_q
    gc.collect()
    return out


def build_d5_open0925(px: dict[str, Any], tctx: dict[str, Any], df: pd.DataFrame, proj: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute strictly causal T+1 09:25 sector confirmation (D5) for every candidate row."""
    T, N = int(px["T"]), int(px["N"])
    K2, KS, unk_k = int(tctx["K2"]), int(tctx["KS"]), int(tctx["unk_k"])
    stock_sw2, sub_mask = tctx["stock_sw2"], tctx["sub_mask"]

    ht, st, ao, pac, bid = px["ht"], px["is_st"], px["ao"], px["pac"], px["board_id"]
    valid = ht & (~st) & np.isfinite(ao) & (ao > 0) & np.isfinite(pac) & (pac > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(valid, ao / pac - 1.0, 0.0).astype(np.float64)
    op_zt = valid & np.where((bid == 3)[None, :], op_ret >= 0.295, np.where((bid == 2)[None, :], op_ret >= 0.195, op_ret >= 0.096))
    op_drop5 = valid & (op_ret <= -0.05)
    zt_clean = ht & (~st) & px["is_zt"]

    sw2_op_m = np.zeros((T, K2), dtype=np.float32)
    sw2_op_zt = np.zeros((T, K2), dtype=np.float32)
    sw2_drop5_r = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_prem = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_pcnt = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_nuke_r = np.zeros((T, K2), dtype=np.float32)

    for t in range(1, T):
        v = valid[t]
        sw_p = stock_sw2[t - 1]
        m_sw = v & (sw_p >= 0) & (sw_p != unk_k)
        if m_sw.any():
            kv = sw_p[m_sw]
            cnt = np.bincount(kv, minlength=K2)
            sw2_op_m[t] = np.where(cnt >= 3, np.bincount(kv, weights=op_ret[t, m_sw], minlength=K2) / np.maximum(cnt, 1), 0.0)
            sw2_op_zt[t] = np.bincount(kv, weights=op_zt[t, m_sw].astype(np.float64), minlength=K2)
            sw2_drop5_r[t] = np.where(cnt >= 3, np.bincount(kv, weights=op_drop5[t, m_sw].astype(np.float64), minlength=K2) / np.maximum(cnt, 1), 0.0)
        mp_sw = zt_clean[t - 1] & m_sw
        if mp_sw.any():
            kp = sw_p[mp_sw]
            cp = np.bincount(kp, minlength=K2)
            sw2_zt_pcnt[t] = cp
            sw2_zt_prem[t] = np.where(cp > 0, np.bincount(kp, weights=op_ret[t, mp_sw], minlength=K2) / np.maximum(cp, 1), 0.0)
            sw2_zt_nuke_r[t] = np.where(cp > 0, np.bincount(kp, weights=op_drop5[t, mp_sw].astype(np.float64), minlength=K2) / np.maximum(cp, 1), 0.0)

    sub_op_m = np.zeros((T, KS), dtype=np.float32)
    sub_op_zt = np.zeros((T, KS), dtype=np.float32)
    sub_drop5_r = np.zeros((T, KS), dtype=np.float32)
    sub_zt_prem = np.zeros((T, KS), dtype=np.float32)
    sub_zt_pcnt = np.zeros((T, KS), dtype=np.float32)
    sub_zt_nuke_r = np.zeros((T, KS), dtype=np.float32)
    pzt_full = np.zeros((T, N), dtype=bool)
    pzt_full[1:] = zt_clean[:-1] & valid[1:]

    for s in range(KS):
        bit = np.uint64(1) << np.uint64(s)
        mem = (sub_mask[:-1] & bit) != 0
        ms = valid[1:] & mem
        cs = ms.sum(axis=1)
        sub_op_m[1:, s] = np.where(cs >= 3, np.where(ms, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cs, 1), 0.0)
        sub_op_zt[1:, s] = (ms & op_zt[1:]).sum(axis=1)
        sub_drop5_r[1:, s] = np.where(cs >= 3, (ms & op_drop5[1:]).sum(axis=1) / np.maximum(cs, 1), 0.0)
        mp = pzt_full[1:] & mem
        cp = mp.sum(axis=1)
        sub_zt_pcnt[1:, s] = cp
        sub_zt_prem[1:, s] = np.where(cp > 0, np.where(mp, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cp, 1), 0.0)
        sub_zt_nuke_r[1:, s] = np.where(cp > 0, (mp & op_drop5[1:]).sum(axis=1) / np.maximum(cp, 1), 0.0)

    ent_t = df["sig_ti"].to_numpy(np.int32) + 1
    ok_e = (ent_t >= 1) & (ent_t < T)
    ec = np.minimum(np.maximum(ent_t, 0), T - 1)
    has_sub, has_sw2 = proj["has_sub"], proj["has_sw2"]
    b_safe = np.where(has_sub, np.maximum(proj["b_idx"], 0), 0)
    sw_safe = np.where(has_sw2, np.maximum(proj["sw_k"], 0), 0)

    def _dual_e(sub_a: np.ndarray, sw2_a: np.ndarray) -> np.ndarray:
        vs = np.where(has_sub & ok_e, sub_a[ec, b_safe], 0.0)
        vw = np.where(has_sw2 & ok_e, sw2_a[ec, sw_safe], 0.0)
        return np.where(has_sub & has_sw2, 0.65 * vs + 0.35 * vw, np.where(has_sub, vs, vw)).astype(np.float32)

    op_mean = _dual_e(sub_op_m, sw2_op_m)
    op_zt_cnt = np.maximum(
        np.where(has_sub & ok_e, sub_op_zt[ec, b_safe], 0.0),
        np.where(has_sw2 & ok_e, sw2_op_zt[ec, sw_safe], 0.0),
    ).astype(np.float32)
    drop5_r = _dual_e(sub_drop5_r, sw2_drop5_r)
    s_pc = np.where(has_sub & ok_e, sub_zt_pcnt[ec, b_safe], 0.0)
    w_pc = np.where(has_sw2 & ok_e, sw2_zt_pcnt[ec, sw_safe], 0.0)
    s_pr = np.where(s_pc > 0, sub_zt_prem[ec, b_safe], 0.0)
    w_pr = np.where(w_pc > 0, sw2_zt_prem[ec, sw_safe], 0.0)
    zt_prem = np.where((s_pc > 0) & (w_pc > 0), 0.65 * s_pr + 0.35 * w_pr, np.where(s_pc > 0, s_pr, w_pr)).astype(np.float32)
    s_nk = np.where(s_pc > 0, sub_zt_nuke_r[ec, b_safe], 0.0)
    w_nk = np.where(w_pc > 0, sw2_zt_nuke_r[ec, sw_safe], 0.0)
    zt_nuke = np.where((s_pc > 0) & (w_pc > 0), 0.65 * s_nk + 0.35 * w_nk, np.where(s_pc > 0, s_nk, w_nk)).astype(np.float32)

    d5_score = (
        40.0 * np.clip((op_mean + 0.005) / 0.025, 0.0, 1.0)
        + 25.0 * np.clip(op_zt_cnt / 2.0, 0.0, 1.0)
        + 35.0 * np.clip((zt_prem + 0.01) / 0.05, 0.0, 1.0)
        - 30.0 * np.clip(drop5_r / 0.15, 0.0, 1.0)
        - 20.0 * zt_nuke
    ).astype(np.float32)

    return {
        "d5_open_mean": op_mean, "d5_open_zt": op_zt_cnt,
        "d5_zt_prem": zt_prem, "d5_drop5_r": drop5_r,
        "d5_zt_nuke_r": zt_nuke, "d5_has_zt_cnt": (s_pc + w_pc).astype(np.float32),
        "d5_confirm": d5_score,
    }
