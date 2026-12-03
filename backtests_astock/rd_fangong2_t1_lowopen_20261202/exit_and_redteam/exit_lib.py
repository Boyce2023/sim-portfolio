#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
exit_lib.py — Pools, calendars, and 6 executable A-share exit trees (E1..E6)
with strict T+1, limit-down deferral, and +0.30% TP penetration buffer.
Zero yfinance (D12).
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def detect_bd(b_m: np.ndarray, d_m: np.ndarray, max_lag: int = 3, cooldown: int = 3) -> list[tuple[int, int]]:
    evs: list[tuple[int, int]] = []
    T = len(b_m)
    i, last_d = 0, -999
    while i < T:
        if b_m[i]:
            j, found = i, None
            while j < T:
                adv = False
                for k in range(1, max_lag + 1):
                    if j + k >= T:
                        break
                    if b_m[j + k]:
                        j += k
                        adv = True
                        break
                    if d_m[j + k]:
                        found = j + k
                        break
                if found is not None or not adv:
                    break
            if found is not None and (found - last_d >= cooldown):
                evs.append((j, found))
                last_d = found
                i = found + 1
                continue
        i += 1
    return evs


def build_derived_matrices(d: dict[str, Any]) -> dict[str, Any]:
    dates = d["dates"]
    T, N = d["T"], d["N"]
    is_zt = d["is_zt"]
    is_ow_zt = d["is_one_word_zt"]
    r3 = d["r3"]

    # Causal veto known by T+1 09:25:00
    veto_t1 = np.zeros((T, N), dtype=bool)
    d_m90 = {str(x): (pd.Timestamp(str(x)) - pd.Timedelta(days=90)).strftime("%Y-%m-%d") for x in dates}
    d_m10 = {str(x): (pd.Timestamp(str(x)) - pd.Timedelta(days=10)).strftime("%Y-%m-%d") for x in dates}
    for j, c6 in enumerate(d["codes"]):
        for mp, win_d in ((d["tox_dt_by_code"], d_m90), (d["reg_dt_by_code"], d_m10)):
            if c6 in mp:
                arr = mp[c6]
                for ti_d in range(1, T):
                    ds_curr = str(dates[ti_d])
                    if ds_curr < "2020-09-12":
                        continue
                    if np.searchsorted(arr, ds_curr + " 09:25:00", side="right") > np.searchsorted(arr, win_d[ds_curr], side="left"):
                        veto_t1[ti_d - 1, j] = True

    zt_123 = (
        np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
        | np.vstack([np.zeros((2, N), dtype=bool), is_zt[:-2]])
        | np.vstack([np.zeros((3, N), dtype=bool), is_zt[:-3]])
    )
    ow_123 = (
        np.vstack([np.zeros((1, N), dtype=bool), is_ow_zt[:-1]])
        | np.vstack([np.zeros((2, N), dtype=bool), is_ow_zt[:-2]])
        | np.vstack([np.zeros((3, N), dtype=bool), is_ow_zt[:-3]])
    )
    r3_pre = np.vstack([np.full((1, N), np.nan, dtype=np.float32), r3[:-1]])

    ht = d["has_trade"]
    dt_px = d["dt_px"]
    zt_px = d["zt_px"]
    qfq = d["qfq"]
    oraw = d["open_raw"]
    ao = d["adj_open"]
    ac = d["adj_close"]
    is_dt = d["is_dt"]

    sellable_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)
    sellable_close = ht & (~is_dt) & np.isfinite(ac) & (ac > 0)
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)

    return {
        "veto_t1": veto_t1,
        "zt_123": zt_123,
        "ow_123": ow_123,
        "r3_pre": r3_pre,
        "sellable_open": sellable_open,
        "sellable_close": sellable_close,
        "zt_px_adj": zt_px_adj,
    }


def get_calendars(
    d: dict[str, Any],
    b_ew_s: float = 0.020, b_up_s: float = 0.80, b_zt_s: int = 70,
    b_ew_w: float = 0.014, b_up_w: float = 0.72, b_zt_w: int = 45,
    div_up: float = 0.42, div_ew: float = 0.0, dt_cap: int = 20,
) -> dict[str, list[tuple[int, int]]]:
    dates = d["dates"]
    ew_ret, up_r, zt, dt_tot = d["mkt_ew_ret"], d["mkt_up_ratio"], d["mkt_zt_tot"], d["mkt_dt_tot"]
    ew_idx, ew_ma10 = d["ew_idx"], d["ew_ma10"]
    d_div = (up_r < div_up) & (ew_ret < div_ew)
    clean = (ew_idx > ew_ma10) & (dt_tot < dt_cap)
    ev_s = [(b, t) for b, t in detect_bd((ew_ret >= b_ew_s) & (up_r >= b_up_s) & (zt >= b_zt_s), d_div)
            if clean[t] and "2016-01-01" <= str(dates[t]) <= "2026-12-01"]
    ev_w = [(b, t) for b, t in detect_bd((ew_ret >= b_ew_w) & (up_r >= b_up_w) & (zt >= b_zt_w), d_div)
            if clean[t] and "2016-01-01" <= str(dates[t]) <= "2026-12-01"]
    return {"Cal_Strict": ev_s, "Cal_MidWide": ev_w}


def select_pool_candidates(
    d: dict[str, Any],
    m: dict[str, Any],
    ti: int,
    pool: str,
    sel_mode: str = "ALL_EW",
    r1_lo: float = -0.09, r1_hi: float = -0.01,
    gap_lo: float = -0.07, gap_hi: float = -0.015,
    min_amt: float = 5e7,
    b_r3_lo: float = 0.05, b_r3_hi: float = 0.15,
) -> np.ndarray:
    T = d["T"]
    t1 = ti + 1
    if t1 >= T - 1:
        return np.array([], dtype=np.int32)
    ht, is_st, dl, cr = d["has_trade"], d["is_st"], d["days_listed"], d["close_raw"]
    oraw, ao, ac, amt, r1 = d["open_raw"], d["adj_open"], d["adj_close"], d["amt"], d["ret1"]
    is_dt, is_ow_zt, dt_px = d["is_dt"], d["is_one_word_zt"], d["dt_px"]

    base_t = ht[ti] & (~is_st[ti]) & (dl[ti] >= 20) & (cr[ti] >= 2.0) & (~is_dt[ti]) & (~m["veto_t1"][ti])
    base_t &= (r1[ti] >= r1_lo) & (r1[ti] <= r1_hi) & (amt[ti] >= min_amt)

    gap = ao[t1] / ac[ti] - 1.0
    not_one_dt = np.isfinite(dt_px[t1]) & (oraw[t1] > dt_px[t1] + 0.005)
    buy_t1 = ht[t1] & (~is_st[t1]) & (~is_ow_zt[t1]) & not_one_dt & np.isfinite(ao[t1]) & (ao[t1] > 0)
    buy_t1 &= (gap >= gap_lo) & (gap <= gap_hi)

    pA = m["zt_123"][ti] & (~m["ow_123"][ti])
    pB = (~m["zt_123"][ti]) & (m["r3_pre"][ti] >= b_r3_lo) & (m["r3_pre"][ti] <= b_r3_hi)
    if pool == "Pool_A_ZT":
        pm = pA
    elif pool == "Pool_B_MidNoZT":
        pm = pB
    elif pool == "Pool_AB_Merge":
        pm = pA | pB
    else:
        raise ValueError(f"Unknown pool {pool}")

    js = np.flatnonzero(base_t & buy_t1 & pm)
    if len(js) == 0 or sel_mode == "ALL_EW":
        return js
    if sel_mode == "TOP3_AMT":
        return js[np.argsort(-amt[ti, js])[:3]]
    if sel_mode == "TOP3_GAP":
        return js[np.argsort(gap[js])[:3]]
    raise ValueError(f"Unknown sel_mode {sel_mode}")
