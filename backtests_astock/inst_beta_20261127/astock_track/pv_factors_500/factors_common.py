#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
factors_common.py
Precompute shared base tensors (returns, MAs, ATR, CLV, benchmarks, sector masks) once on (T, N).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from factor_eval_core import rolling_mean, rolling_sum, rolling_std, rolling_max, rolling_min


def build_base_tensors(d, reg, sw_lhb=None):
    """Build shared float32 matrices once from panel_2d.npz + regimes.parquet + sw_lhb.npz."""
    import warnings
    adj_o = d["adj_open"]
    adj_h = d["adj_high"]
    adj_l = d["adj_low"]
    adj_c = d["adj_close"]
    adj_v = d["adj_vwap"]
    amount = d["amount"]
    volume = d["volume"]
    turn = d["turn"]
    fcap = d["fcap"]
    has_trade = d["has_trade"]
    tradable = d["tradable_T"]
    is_zt = d["is_zt"]
    board_type = d["board_type"]
    kpl_cnt = d["kpl_cnt"]
    T, N = adj_c.shape
    if sw_lhb is not None:
        sw_l1 = sw_lhb["sw_l1"]
        sw_l2 = sw_lhb["sw_l2"]
        sw_l3 = sw_lhb["sw_l3"]
        lhb_inst_net = sw_lhb["lhb_inst_net"]
    else:
        sw_l1 = np.broadcast_to(d["l1_id"][None, :], (T, N))
        sw_l2 = np.broadcast_to(d["l2_id"][None, :], (T, N))
        sw_l3 = sw_l2
        lhb_inst_net = np.zeros((T, N), dtype=np.float32)

    adj_c_ff = pd.DataFrame(np.where(has_trade, adj_c, np.nan)).ffill().values.astype(np.float32)
    prev_c_ff = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_c_ff[:-1]])
    prev_h_ff = pd.DataFrame(np.where(has_trade, adj_h, np.nan)).ffill().shift(1).values.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        ret_cal = np.where(prev_c_ff > 0, adj_c_ff / prev_c_ff - 1.0, np.nan).astype(np.float32)
    ret_1d = np.where(has_trade, ret_cal, np.nan).astype(np.float32)

    # Market benchmarks aligned to T
    r_300 = reg["csi300_cc_ret"].fillna(0.0).values.astype(np.float32)
    r_cx = reg["chinext_cc_ret"].fillna(0.0).values.astype(np.float32)
    r_1000 = reg["csi1000_cc_ret"].fillna(0.0).values.astype(np.float32)
    # All-A tradable median 1d ret computed directly on panel (100% covered to 2026-11-26)
    r_mkt_med = np.nanmedian(np.where(tradable, ret_1d, np.nan), axis=1).astype(np.float32)
    r_mkt_med = np.nan_to_num(r_mkt_med, nan=0.0)
    tot_mkt_amt = np.nansum(np.where(has_trade, amount, 0.0), axis=1).astype(np.float32)

    # Cumulative index proxies (log-space for fast multi-horizon diff)
    def _cumlog(r):
        return np.cumsum(np.log1p(np.clip(r, -0.5, 1.0)), dtype=np.float64)

    cl_300 = _cumlog(r_300)
    cl_cx = _cumlog(r_cx)
    cl_1000 = _cumlog(r_1000)
    cl_med = _cumlog(r_mkt_med)
    log_c = np.log(np.maximum(adj_c_ff, 1e-4)).astype(np.float32)

    # Trade-only amount & turnover (NaN on halts)
    amt_tr = np.where(has_trade & (amount > 0), amount, np.nan).astype(np.float32)
    vol_tr = np.where(has_trade & (volume > 0), volume, np.nan).astype(np.float32)
    turn_tr = np.where(has_trade & (turn > 0), turn, np.nan).astype(np.float32)
    amt_0 = np.where(has_trade & (amount > 0), amount, 0.0).astype(np.float32)

    # Moving averages on adj_c_ff
    ma = {}
    for w in (5, 10, 20, 30, 40, 50, 60, 120, 150, 200, 250):
        ma[w] = rolling_mean(adj_c_ff, w, min_p=max(2, w // 2))

    # Amount moving averages
    amt_ma = {}
    for w in (3, 5, 10, 20, 40, 60, 120):
        amt_ma[w] = rolling_mean(amt_tr, w, min_p=max(2, w // 2))

    # True Range & ATR / close
    tr_raw = np.maximum(
        adj_h - adj_l,
        np.maximum(np.abs(adj_h - prev_c_ff), np.abs(adj_l - prev_c_ff))
    )
    tr_pct = np.where(has_trade & (adj_c > 0), tr_raw / np.maximum(prev_c_ff, 1e-4), np.nan).astype(np.float32)
    atr = {w: rolling_mean(tr_pct, w, min_p=max(2, w // 2)) for w in (5, 10, 20, 40, 60, 120)}

    # CLV
    hl_rng = np.where(has_trade, adj_h - adj_l, np.nan)
    clv = np.where(has_trade & (hl_rng > 1e-5), (2.0 * adj_c - adj_h - adj_l) / np.maximum(hl_rng, 1e-5), 0.0).astype(np.float32)
    clv = np.where(has_trade, np.clip(clv, -1.0, 1.0), np.nan).astype(np.float32)

    # Rolling std of returns
    rstd = {w: rolling_std(ret_1d, w, min_p=max(3, w // 2)) for w in (5, 10, 20, 40, 60, 120)}

    # Rolling max high / min low
    hi_max = {w: rolling_max(np.where(has_trade, adj_h, np.nan).astype(np.float32), w, min_p=max(2, w // 3)) for w in (5, 10, 20, 40, 60, 80, 120, 250, 500)}
    lo_min = {w: rolling_min(np.where(has_trade, adj_l, np.nan).astype(np.float32), w, min_p=max(2, w // 3)) for w in (5, 10, 20, 40, 60, 80, 120, 250, 500)}

    # Industry L1 / L2 / L3 PIT equal-weight daily returns & amount shares
    n_l1 = int(sw_l1.max()) + 1
    n_l2 = int(sw_l2.max()) + 1
    n_l3 = int(sw_l3.max()) + 1
    ret_tr_ok = np.where(tradable & np.isfinite(ret_1d), ret_1d, np.nan)

    def _calc_ind_agg(ind_mat, n_cat):
        ind_ret = np.zeros((T, N), dtype=np.float32)
        ind_amt_sh = np.zeros((T, N), dtype=np.float32)
        for lid in range(n_cat):
            cols = np.flatnonzero((ind_mat == lid).any(axis=0))
            if len(cols) == 0:
                continue
            m = ind_mat[:, cols] == lid
            r_sub = np.where(m, ret_tr_ok[:, cols], np.nan)
            a_sub = np.where(m, amt_0[:, cols], 0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sub_r = np.nan_to_num(np.nanmean(r_sub, axis=1), nan=0.0)
            sub_a = np.nansum(a_sub, axis=1) / np.maximum(tot_mkt_amt, 1.0)
            ind_ret[:, cols] = np.where(m, sub_r[:, None], ind_ret[:, cols])
            ind_amt_sh[:, cols] = np.where(m, sub_a[:, None], ind_amt_sh[:, cols])
        return ind_ret, ind_amt_sh

    l1_ret, l1_amt_sh = _calc_ind_agg(sw_l1, n_l1)
    l2_ret, l2_amt_sh = _calc_ind_agg(sw_l2, n_l2)
    l3_ret, l3_amt_sh = _calc_ind_agg(sw_l3, n_l3)

    return {
        "T": T, "N": N,
        "adj_o": adj_o, "adj_h": adj_h, "adj_l": adj_l, "adj_c": adj_c, "adj_v": adj_v,
        "adj_c_ff": adj_c_ff, "prev_c_ff": prev_c_ff, "prev_h_ff": prev_h_ff, "log_c": log_c,
        "ret_cal": ret_cal, "ret_1d": ret_1d, "amount": amount, "volume": volume, "turn": turn,
        "amt_tr": amt_tr, "vol_tr": vol_tr, "turn_tr": turn_tr, "amt_0": amt_0,
        "fcap": fcap, "amt20": d["amt20"], "has_trade": has_trade, "tradable": tradable,
        "is_zt": is_zt, "board_type": board_type, "sw_l1": sw_l1, "sw_l2": sw_l2, "sw_l3": sw_l3,
        "lhb_inst_net": lhb_inst_net, "kpl_cnt": kpl_cnt,
        "r_300": r_300, "r_cx": r_cx, "r_1000": r_1000, "r_mkt_med": r_mkt_med,
        "cl_300": cl_300, "cl_cx": cl_cx, "cl_1000": cl_1000, "cl_med": cl_med,
        "tot_mkt_amt": tot_mkt_amt, "ma": ma, "amt_ma": amt_ma, "atr": atr, "clv": clv,
        "rstd": rstd, "hi_max": hi_max, "lo_min": lo_min,
        "l1_ret": l1_ret, "l2_ret": l2_ret, "l3_ret": l3_ret,
        "l1_amt_sh": l1_amt_sh, "l2_amt_sh": l2_amt_sh, "l3_amt_sh": l3_amt_sh,
        "n_l1": n_l1, "n_l2": n_l2, "n_l3": n_l3,
    }
