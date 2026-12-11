#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_exits.py — Causal exit simulator (E1/E2/E3 + limit-down deferral + MTM pairs)."""
from __future__ import annotations

import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np


def _defer_yizi_dt(dc: dict[str, Any], k: int) -> int:
    n = len(dc["dates"])
    k = min(max(0, k), n - 1)
    while k < n - 1 and bool(dc["is_yizi_dt"][k]):
        k += 1
    return k


def _ret_mtm(dc: dict[str, Any], b0: int, buy_adj: float, ex_i: int, ex_raw: float, fee: float) -> tuple[float, list[list]]:
    ex_adj = float(ex_raw) * float(dc["adjf"][ex_i])
    net_ret = (ex_adj / buy_adj) * (1.0 - fee) - 1.0
    pairs: list[list] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_i + 1):
        dt_s = dc["dates"][tk]
        if tk < ex_i:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((ex_adj * (1.0 - fee)) / prev_adj)])
    return float(net_ret), pairs


def _finish_close(dc: dict[str, Any], k: int, b0: int, buy_adj: float, fee: float) -> tuple[str, int, float, list[list]]:
    n = len(dc["dates"])
    if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k)
        nr, pairs = _ret_mtm(dc, b0, buy_adj, kd, float(dc["open"][kd]), fee)
        return dc["dates"][kd], 925, nr, pairs
    if bool(dc["is_dt_exact"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k + 1)
        px = float(dc["open"][kd]) if kd > k else float(dc["close"][kd])
        hh = 925 if kd > k else 1500
        nr, pairs = _ret_mtm(dc, b0, buy_adj, kd, px, fee)
        return dc["dates"][kd], hh, nr, pairs
    nr, pairs = _ret_mtm(dc, b0, buy_adj, k, float(dc["close"][k]), fee)
    return dc["dates"][k], 1500, nr, pairs


def _finish_open_sell(dc: dict[str, Any], k: int, b0: int, buy_adj: float, fee: float) -> tuple[str, int, float, list[list]]:
    n = len(dc["dates"])
    if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k)
        nr, pairs = _ret_mtm(dc, b0, buy_adj, kd, float(dc["open"][kd]), fee)
        return dc["dates"][kd], 925, nr, pairs
    if bool(dc["is_open_dt"][k]) and not bool(dc["is_yizi_dt"][k]):
        return _finish_close(dc, k, b0, buy_adj, fee)
    nr, pairs = _ret_mtm(dc, b0, buy_adj, k, float(dc["open"][k]), fee)
    return dc["dates"][k], 925, nr, pairs


def sim_trade_exit(dc: dict[str, Any], bd: str, mode: str, fee: float = 0.0080) -> dict[str, Any]:
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    buy_adj = float(dc["ao"][b0])
    if b0 + 1 >= n:
        ed, eh, nr, pairs = _finish_close(dc, b0, b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    k1 = b0 + 1
    if mode == "E1_T1Close":
        ed, eh, nr, pairs = _finish_close(dc, k1, b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}

    n1_op = float(dc["ao"][k1]) / float(dc["ac"][b0]) - 1.0
    if n1_op < -0.01:
        ed, eh, nr, pairs = _finish_open_sell(dc, k1, b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}

    if mode in ("E2_T1Cut_T2C", "E2b_T12Cut_T2C"):
        k2 = min(b0 + 2, n - 1)
        if mode == "E2b_T12Cut_T2C" and k2 > k1 and (float(dc["ao"][k2]) / float(dc["ac"][k1]) - 1.0) < -0.01:
            ed, eh, nr, pairs = _finish_open_sell(dc, k2, b0, buy_adj, fee)
        else:
            ed, eh, nr, pairs = _finish_close(dc, k2, b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}

    # E3_T1Cut_T3MA5 or E3b_T1Cut_T3MA5_ZTRide
    for k in range(k1, min(n, b0 + 4)):
        if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
            ed, eh, nr, pairs = _finish_close(dc, k, b0, buy_adj, fee)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
        if bool(dc["is_zt"][k]):
            continue
        ma5_k = float(dc["ma5"][k])
        if k < min(n - 1, b0 + 3) and np.isfinite(ma5_k) and float(dc["ac"][k]) < ma5_k:
            ed, eh, nr, pairs = _finish_close(dc, k, b0, buy_adj, fee)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    k_end = min(n - 1, b0 + 3)
    if mode == "E3b_T1Cut_T3MA5_ZTRide":
        while k_end < n - 1 and bool(dc["is_zt"][k_end]) and (k_end - b0) < 10:
            k_end += 1
    ed, eh, nr, pairs = _finish_close(dc, k_end, b0, buy_adj, fee)
    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
