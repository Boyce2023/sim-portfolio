#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_exits.py — Strictly causal, conservative OHLC exit-tree simulator (0/100 zero lookahead).
- Intraday SL checked strictly BEFORE TP or trailing on same day.
- Locked limit-down (is_locked_dt) defers cleanly to next sellable close.
- Limit-up (is_zt) never caps intraday TP; rides uncapped up to zt_cap_h.
- Covers baselines (TP15_H5, TP20_EXT8) + 1..5 day fast/slow asymmetric branch trees.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EXIT_CONFIGS: dict[str, dict[str, Any]] = {
    "E0_V2_TP15_H5": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=5,
        tp_intra=0.15, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E0_R10_TP20_EXT8": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E1_FAST_TP12_H3_ZT": dict(
        base_h=3, ext_h=4, ext_min_cum=0.03, zt_cap_h=6,
        tp_intra=0.12, sl_close=-0.065, sl_intra=-0.075, brk_low=True,
        t1_cut=0.985, t1_mid=False, t2_cut=1.005, t3_cut=None, ma_win=None,
        trail=None, sell_zb=True, extend_zt=True,
    ),
    "E2_FAST_TP15_H4_BRANCH": dict(
        base_h=4, ext_h=5, ext_min_cum=0.04, zt_cap_h=7,
        tp_intra=0.15, sl_close=-0.07, sl_intra=-0.08, brk_low=True,
        t1_cut=0.99, t1_mid=True, t2_cut=1.015, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=True, extend_zt=True,
    ),
    "E3_BRANCH_T1STR_TP20_H5": dict(
        base_h=3, ext_h=5, ext_min_cum=0.02, zt_cap_h=8,
        tp_intra=0.20, sl_close=-0.07, sl_intra=None, brk_low=True,
        t1_cut=0.99, t1_mid=False, t2_cut=1.01, t3_cut=None, ma_win=3,
        trail="close_dyn", sell_zb=True, extend_zt=True,
    ),
    "E4_HIGHWR_TP10_H3_ZT": dict(
        base_h=3, ext_h=3, ext_min_cum=None, zt_cap_h=5,
        tp_intra=0.10, sl_close=-0.06, sl_intra=-0.07, brk_low=True,
        t1_cut=0.985, t1_mid=False, t2_cut=1.00, t3_cut=None, ma_win=None,
        trail=None, sell_zb=True, extend_zt=True,
    ),
    "E5_CLV_TRAIL_H5": dict(
        base_h=3, ext_h=5, ext_min_cum=0.02, zt_cap_h=8,
        tp_intra=None, sl_close=-0.07, sl_intra=None, brk_low=True,
        t1_cut=0.985, t1_mid=False, t2_cut=1.005, t3_cut=None, ma_win=3,
        trail="close_dyn", sell_zb=True, extend_zt=True,
    ),
    "E6_TP18_T2STAG_H5": dict(
        base_h=4, ext_h=5, ext_min_cum=0.02, zt_cap_h=8,
        tp_intra=0.18, sl_close=-0.075, sl_intra=None, brk_low=True,
        t1_cut=0.985, t1_mid=False, t2_cut=1.01, t3_cut=None, ma_win=None,
        trail=None, sell_zb=True, extend_zt=True,
    ),
    "E7_TP15_T1SOFT_H5": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=8,
        tp_intra=0.15, sl_close=-0.075, sl_intra=None, brk_low=True,
        t1_cut=0.98, t1_mid=False, t2_cut=1.00, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E8_TP20_T2STAG_H5": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=1.005, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E9_ASYM_TP16_MA5_H5": dict(
        base_h=4, ext_h=5, ext_min_cum=0.03, zt_cap_h=8,
        tp_intra=0.16, sl_close=-0.07, sl_intra=None, brk_low=True,
        t1_cut=0.982, t1_mid=False, t2_cut=1.005, t3_cut=None, ma_win=5,
        trail="close_65", sell_zb=True, extend_zt=True,
    ),
    "E10_TP20_H5_PURE": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E11_TP15_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.15, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E12_TP15_EXT8": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.15, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E13_TP16_EXT7": dict(
        base_h=4, ext_h=7, ext_min_cum=0.01, zt_cap_h=11,
        tp_intra=0.16, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E14_TP15_H5": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9,
        tp_intra=0.15, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E15_TP14_H4": dict(
        base_h=4, ext_h=4, ext_min_cum=None, zt_cap_h=8,
        tp_intra=0.14, sl_close=-0.08, sl_intra=None, brk_low=True,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E16_TP18_EXT7_NBL": dict(
        base_h=4, ext_h=7, ext_min_cum=0.01, zt_cap_h=11,
        tp_intra=0.18, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "E17_TP12_H5_NBL": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9,
        tp_intra=0.12, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
}


def first_sellable_close(d: dict[str, Any], start_ti: int, j: int, max_scan: int = 10) -> tuple[int, float]:
    T = d["T"]
    ht, ac, is_ldt = d["has_trade"], d["adj_close"], d["is_locked_dt"]
    for tc in range(start_ti, min(T, start_ti + max_scan)):
        if ht[tc, j] and (not is_ldt[tc, j]) and np.isfinite(ac[tc, j]) and ac[tc, j] > 0:
            return tc, float(ac[tc, j])
    return -1, np.nan


def simulate_exit(d: dict[str, Any], buy_ti: int, j: int, rule: str, buy_mode: str = "EOD") -> tuple[float, int, str]:
    cfg = EXIT_CONFIGS[rule]
    T = d["T"]
    ht, ao, ah, al, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    is_zt, touched_zt, is_ldt = d["is_zt"], d["touched_zt"], d["is_locked_dt"]
    ma5 = d["ma5"]

    p_in = float(ac[buy_ti, j] if buy_mode == "EOD" else ao[buy_ti, j])
    if not (np.isfinite(p_in) and p_in > 0) or buy_ti + 1 >= T:
        return np.nan, -1, "INVALID"

    entry_low = float(al[buy_ti, j]) if (np.isfinite(al[buy_ti, j]) and al[buy_ti, j] > 0) else p_in * 0.94
    entry_open = float(ao[buy_ti, j]) if (np.isfinite(ao[buy_ti, j]) and ao[buy_ti, j] > 0) else p_in
    entry_mid = 0.5 * (entry_open + p_in)

    base_h = int(cfg["base_h"])
    ext_h = int(cfg["ext_h"])
    ext_min_cum = cfg["ext_min_cum"]
    zt_cap_ti = min(T - 1, buy_ti + int(cfg["zt_cap_h"]))
    max_scan_ti = min(T - 1, buy_ti + max(ext_h, int(cfg["zt_cap_h"])))

    riding_zt = False
    prev_pk_close = 0.0
    ex_i, ex_px, rsn = -1, np.nan, "MAX_H"

    for tc in range(buy_ti + 1, max_scan_ti + 1):
        if not ht[tc, j]:
            continue
        s_o = (not is_ldt[tc, j]) and np.isfinite(ao[tc, j])
        s_c = (not is_ldt[tc, j]) and np.isfinite(ac[tc, j])
        o_p = float(ao[tc, j]) if np.isfinite(ao[tc, j]) else np.nan
        h_p = float(ah[tc, j]) if np.isfinite(ah[tc, j]) else np.nan
        l_p = float(al[tc, j]) if np.isfinite(al[tc, j]) else np.nan
        c_p = float(ac[tc, j]) if np.isfinite(ac[tc, j]) else np.nan
        age = tc - buy_ti

        # 1. Always check intraday stop-loss FIRST (conservative SL before TP)
        if cfg["sl_intra"] is not None:
            sl_px = p_in * (1.0 + float(cfg["sl_intra"]))
            if np.isfinite(o_p) and o_p <= sl_px and s_o:
                ex_i, ex_px, rsn = tc, o_p, "SL_OPEN"
                break
            if np.isfinite(l_p) and l_p <= sl_px and s_c:
                ex_i, ex_px, rsn = tc, sl_px, "SL_INTRA"
                break

        # 2. Check closing stop-loss BEFORE TP if no intraday SL (exact R10 conservative tie rule)
        if s_c and float(c_p) <= p_in * (1.0 + float(cfg["sl_close"])):
            ex_i, ex_px, rsn = tc, c_p, "SL_CLOSE"
            break

        # 3. If already riding prior limit-up, hold while ZT persists up to zt_cap_ti
        if riding_zt:
            if is_zt[tc, j]:
                if ((not cfg["extend_zt"] and age >= ext_h) or tc >= zt_cap_ti) and s_c:
                    ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"
                    break
                if np.isfinite(c_p):
                    prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
                continue
            if s_c:
                ex_i, ex_px, rsn = tc, c_p, "ZT_BREAK"
                break
            continue

        # 4. Uncapped ZT ride if today closes at limit-up
        if is_zt[tc, j]:
            riding_zt = True
            if ((not cfg["extend_zt"] and age >= ext_h) or tc >= zt_cap_ti) and s_c:
                ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"
                break
            if np.isfinite(c_p):
                prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
            continue

        # 5. Intraday TP limit order (non-ZT)
        if cfg["tp_intra"] is not None and np.isfinite(h_p):
            tp_px = p_in * (1.0 + float(cfg["tp_intra"]))
            if h_p >= tp_px:
                if np.isfinite(o_p) and o_p >= tp_px and s_o:
                    ex_i, ex_px, rsn = tc, o_p, "TP_OPEN"
                    break
                if s_c:
                    ex_i, ex_px, rsn = tc, tp_px, "TP_HIT"
                    break

        # 6. Remaining closing exits (realizable at 14:55 / 15:00)
        if s_c:
            cum = c_p / p_in - 1.0
            if cfg["sell_zb"] and touched_zt[tc, j] and (not is_zt[tc, j]):
                ex_i, ex_px, rsn = tc, c_p, "ZHA_BAN"
                break
            if cfg["brk_low"] and c_p < entry_low * 0.99:
                ex_i, ex_px, rsn = tc, c_p, "BRK_LOW"
                break
            if age == 1 and cfg["t1_cut"] is not None:
                cut_m = c_p < p_in * float(cfg["t1_cut"])
                if cfg["t1_mid"]:
                    cut_m = cut_m or (c_p < entry_mid * 0.99)
                if cut_m:
                    ex_i, ex_px, rsn = tc, c_p, "T1_WEAK"
                    break
            if age == 2 and cfg["t2_cut"] is not None and c_p < p_in * float(cfg["t2_cut"]):
                ex_i, ex_px, rsn = tc, c_p, "T2_STAG"
                break
            if cfg["trail"] == "close_65" and prev_pk_close >= 0.12 and cum < prev_pk_close * 0.65:
                ex_i, ex_px, rsn = tc, c_p, "TRAIL_CLOSE"
                break
            if cfg["trail"] == "close_dyn" and prev_pk_close >= 0.10 and cum < max(0.03, prev_pk_close * 0.60):
                ex_i, ex_px, rsn = tc, c_p, "TRAIL_CLOSE"
                break
            if age >= 2 and cfg["ma_win"] == 5 and np.isfinite(ma5[tc, j]) and c_p < float(ma5[tc, j]):
                ex_i, ex_px, rsn = tc, c_p, "BRK_MA5"
                break
            if age >= 2 and cfg["ma_win"] == 3 and tc >= 2:
                vals3 = [ac[tk, j] for tk in (tc, tc - 1, tc - 2) if np.isfinite(ac[tk, j])]
                if vals3 and c_p < float(np.mean(vals3)):
                    ex_i, ex_px, rsn = tc, c_p, "BRK_MA3"
                    break
            if age >= base_h:
                if age >= ext_h or ext_min_cum is None or cum < float(ext_min_cum):
                    ex_i, ex_px, rsn = tc, c_p, ("EXT_CLOSE" if age > base_h else f"H{base_h}_CLOSE")
                    break

        if np.isfinite(c_p):
            prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)

    if ex_i == -1:
        ex_i, ex_px = first_sellable_close(d, min(T - 1, buy_ti + ext_h), j)
        rsn = "DEFER_LDT"
    return ((ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan), ex_i, rsn


def simulate_exit_vec(df: pd.DataFrame, d: dict[str, Any], rule: str, buy_mode: str = "EOD") -> tuple[np.ndarray, np.ndarray, list[str]]:
    gs = np.full(len(df), np.nan, dtype=np.float64)
    exs = np.full(len(df), -1, dtype=np.int32)
    rsns: list[str] = []
    for idx, r in enumerate(df.itertuples(index=False)):
        g, ex_i, rsn = simulate_exit(d, int(r.buy_ti), int(r.j), rule, buy_mode=buy_mode)
        gs[idx] = g
        exs[idx] = ex_i
        rsns.append(rsn)
    return gs, exs, rsns

