#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_fwd_builder.py — Build compact causal forward execution & Table 2 daily-state matrices."""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd

from _wave6b_common import COEV_DIR, FWD_H

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
if str(W4A_DIR) not in sys.path:
    sys.path.insert(0, str(W4A_DIR))
import table2_pit_bridge as t2b  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx, query_daily_t2_state  # noqa: E402


def build_forward_df(cand: pd.DataFrame, hub: dict[str, Any], cutoff: str) -> pd.DataFrame:
    """Extract 28-day forward execution paths + MA lags + daily Table 2 exit states."""
    T = hub["T"]
    n = len(cand)
    sig_ti = cand["sig_ti"].to_numpy(np.int32)
    jj = cand["j"].to_numpy(np.int32)

    cols: dict[str, Any] = {
        "sig_date": cand["sig_date"].to_numpy(),
        "code6": cand["code6"].to_numpy(),
        "sig_ti": sig_ti,
    }
    for lag in range(1, 10):
        lc = f"_ac_lag{lag}"
        cols[f"ac_lag{lag}"] = cand[lc].to_numpy(np.float32) if lc in cand.columns else np.full(n, np.nan, dtype=np.float32)

    for h in range(FWD_H):
        th = np.minimum(sig_ti + h, T - 1)
        in_b = (sig_ti + h) < T
        cols[f"f_ht_{h}"] = np.where(in_b, hub["ht"][th, jj], False).astype(np.int8)
        cols[f"f_ao_{h}"] = np.where(in_b, hub["ao"][th, jj], np.nan).astype(np.float32)
        cols[f"f_ah_{h}"] = np.where(in_b, hub["ah"][th, jj], np.nan).astype(np.float32)
        cols[f"f_al_{h}"] = np.where(in_b, hub["al"][th, jj], np.nan).astype(np.float32)
        cols[f"f_ac_{h}"] = np.where(in_b, hub["ac_ff"][th, jj], np.nan).astype(np.float32)
        cols[f"f_sello_{h}"] = np.where(in_b, hub["sellable_open"][th, jj], False).astype(np.int8)
        cols[f"f_sellnl_{h}"] = np.where(in_b, hub["sellable_close"][th, jj], False).astype(np.int8)
        cols[f"f_zt_{h}"] = np.where(in_b, hub["is_zt"][th, jj], False).astype(np.int8)
        cols[f"f_dt_{h}"] = np.where(in_b, hub["is_dt"][th, jj], False).astype(np.int8)

    # Causal Table 2 daily states (SpiralBreak & Q1->Q3/Q4 decay) on holding days h=0..FWD_H-1
    ctx_t2 = t2b.load_table2_context(cutoff)
    req_c6 = set(cand["code6"].astype(str).tolist())
    slim = build_slim_daily_t2_ctx(ctx_t2, keep_tickers=req_c6)
    del ctx_t2
    gc.collect()

    cal = hub["cal"]
    c6_list = cand["code6"].astype(str).tolist()
    # Map (ti, c6) once for all required (ti+h, c6) pairs
    slim_d2i = slim["d2i"]
    slim_c2j = slim["c2j"]
    sub_m = slim["sub_mats"]
    sw2_m = slim["sw2_mats"]
    n_sub = slim["n_sub"]

    # Vectorize lookup via slim arrays using cand's (sig_ti + h, j_slim)
    j_slim = np.array([slim_c2j.get(c, -1) for c in c6_list], dtype=np.int32)
    t2_d_map = np.array([slim_d2i.get(str(d), -1) for d in cal], dtype=np.int32)

    sub_t4 = np.nan_to_num(sub_m["score_track4_reflex"], nan=50.0)
    sub_nc = np.nan_to_num(sub_m["n_const"], nan=0.0)
    sub_qc = np.nan_to_num(sub_m["q_code"], nan=0.0)
    sub_brk = np.nan_to_num(sub_m["F_spiral_break_alert"], nan=0.0)
    sub_deg = np.nan_to_num(sub_m["trans_q1_to_q3q4"], nan=0.0)
    sw2_qc = np.nan_to_num(sw2_m["q_code"], nan=0.0)
    sw2_brk = np.nan_to_num(sw2_m["F_spiral_break_alert"], nan=0.0)
    sw2_deg = np.nan_to_num(sw2_m["trans_q1_to_q3q4"], nan=0.0)
    bits = np.uint64(1) << np.arange(n_sub, dtype=np.uint64)

    for h in range(FWD_H):
        th_hub = np.minimum(sig_ti + h, T - 1)
        in_b = ((sig_ti + h) < T) & (j_slim >= 0)
        ti_s = np.where(in_b, t2_d_map[th_hub], -1)
        ok = in_b & (ti_s >= 0)
        ti_ok = np.where(ok, ti_s, 0)
        js_ok = np.where(ok, j_slim, 0)

        mval = slim["sub_mask"][ti_ok, js_ok]
        mem = (mval[:, None] & bits[None, :]) != 0
        mem_act = mem & (sub_nc[ti_ok] >= 5.0)
        mem_eff = np.where(mem_act.any(axis=1)[:, None], mem_act, mem)
        has_sub = mem_eff.any(axis=1)
        bs = np.argmax(np.where(mem_eff, sub_t4[ti_ok], -1e9), axis=1)
        sw2_i = slim["stock_sw2"][ti_ok, js_ok]
        has_sw2 = sw2_i >= 0
        sw2_safe = np.maximum(sw2_i, 0)

        qc_v = np.where(ok, np.where(has_sub, sub_qc[ti_ok, bs], np.where(has_sw2, sw2_qc[ti_ok, sw2_safe], 0.0)), 0.0)
        brk_v = np.where(ok, np.where(has_sub, sub_brk[ti_ok, bs], np.where(has_sw2, sw2_brk[ti_ok, sw2_safe], 0.0)), 0.0)
        any_brk_v = np.where(ok, np.where(has_sub, (mem_eff & (sub_brk[ti_ok] > 0.5)).any(axis=1), brk_v > 0.5), False)
        deg_v = np.where(ok, np.where(has_sub, sub_deg[ti_ok, bs], np.where(has_sw2, sw2_deg[ti_ok, sw2_safe], 0.0)), 0.0)

        cols[f"f_t2_qc_{h}"] = np.round(qc_v).astype(np.int8)
        cols[f"f_t2_brk_{h}"] = (brk_v > 0.5).astype(np.int8)
        cols[f"f_t2_abrk_{h}"] = any_brk_v.astype(np.int8)
        cols[f"f_t2_deg_{h}"] = (deg_v > 0.5).astype(np.int8)

    del slim
    gc.collect()
    return pd.DataFrame(cols)
