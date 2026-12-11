#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b4_exits_and_eval.py — 6 paired exit engines (incl. T+1 10:30, n1_open<-1% cut, MA5 hold) & MTM."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

EXIT_RULES = [
    "X1_T1Open",
    "X2_T1_1030",
    "X3_T1Close",
    "X4_T3Close",
    "X5_Asym_N1OpenCut_T3",
    "X6_MA5_TrendHold",
]


def _dt_px(pc: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return float(np.floor(pc * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def _is_dt_locked_day(stk: dict[str, Any], j: int) -> bool:
    dp = _dt_px(float(stk["pre_close"][j]), str(stk["mkt"]))
    return (float(stk["open"][j]) <= dp + 0.005) and (float(stk["high"][j]) <= dp + 0.005)


def _resolve_dt_carry(stk: dict[str, Any], k: int, want_open: bool) -> tuple[int, int, float, bool]:
    n = len(stk["dates"])
    k = min(k, n - 1)
    if want_open:
        j = k
        while j < n - 1 and _is_dt_locked_day(stk, j):
            j += 1
        return j, 925, float(stk["open"][j]), (j > k)
    if (not bool(stk["is_dt"][k])) and (not _is_dt_locked_day(stk, k)):
        return k, 1500, float(stk["close"][k]), False
    j = min(k + 1, n - 1)
    while j < n - 1 and _is_dt_locked_day(stk, j):
        j += 1
    hh = 925 if j > k else 1500
    px = float(stk["open"][j]) if j > k else float(stk["close"][j])
    return j, hh, px, True


def sim_6_exits(
    stk_c: dict[str, Any],
    c6: str,
    buy_date: str,
    buy_px: float,
    bars_5m: dict[tuple[str, str], np.ndarray],
) -> dict[str, dict[str, Any]] | None:
    """Simulate X1..X6 strictly >= T+1 using corporate-action adj_mult & 10cm/20cm limit-down carry."""
    i0 = stk_c["d2i"].get(buy_date)
    n = len(stk_c["dates"])
    if i0 is None or i0 + 1 >= n or buy_px <= 0.0:
        return None
    dts, am, ac, ma5, iz = stk_c["dates"], stk_c["adj_mult"], stk_c["adj_close"], stk_c["ma5_adj"], stk_c["is_zt"]
    mkt = str(stk_c["mkt"])
    buy_adj = float(buy_px) * float(am[i0])
    c0_adj = float(ac[i0])

    x1_spec = _resolve_dt_carry(stk_c, i0 + 1, want_open=True)
    x3_spec = _resolve_dt_carry(stk_c, i0 + 1, want_open=False)
    x4_spec = _resolve_dt_carry(stk_c, min(i0 + 3, n - 1), want_open=False)

    # X2_T1_1030 using eo=1 5m bar at T+1 10:30 (causal execute at bar[12] = 10:35 open)
    t1_dt = str(dts[i0 + 1])
    arr_t1 = bars_5m.get((c6, t1_dt))
    x2_used_5m = False
    x2_spec = x3_spec
    if (not _is_dt_locked_day(stk_c, i0 + 1)) and (arr_t1 is not None) and len(arr_t1) == 48:
        dp_t1 = _dt_px(float(stk_c["pre_close"][i0 + 1]), mkt)
        if int(arr_t1[11, 0]) == 1030 and int(arr_t1[12, 0]) == 1035 and arr_t1[12, 5] > 0.0:
            dt_sealed_1030 = (arr_t1[11, 4] <= dp_t1 + 0.005) and (arr_t1[12, 1] <= dp_t1 + 0.005)
            if not dt_sealed_1030:
                x2_spec = (i0 + 1, 1030, float(arr_t1[12, 1]), False)
                x2_used_5m = True

    # X5_Asym_N1OpenCut_T3: T+1 open < -1% (vs T0 close) -> cut at T+1 open, else hold to T+3 close
    t1_op_adj = float(stk_c["open"][i0 + 1]) * float(am[i0 + 1])
    if _is_dt_locked_day(stk_c, i0 + 1) or (c0_adj > 0 and t1_op_adj / c0_adj - 1.0 < -0.01):
        x5_spec = x1_spec
    else:
        x5_spec = x4_spec

    # X6_MA5_TrendHold: break below MA5 (max 10d, hold ZT unless max day)
    max_k = min(i0 + 10, n - 1)
    chosen_k = max_k
    for k in range(i0 + 1, max_k + 1):
        if k < max_k and bool(iz[k]):
            continue
        if k == max_k or (np.isfinite(ma5[k]) and float(ac[k]) < float(ma5[k]) and not bool(iz[k])):
            chosen_k = k
            break
    x6_spec = _resolve_dt_carry(stk_c, chosen_k, want_open=False)

    ex_specs = {
        "X1_T1Open": x1_spec,
        "X2_T1_1030": x2_spec,
        "X3_T1Close": x3_spec,
        "X4_T3Close": x4_spec,
        "X5_Asym_N1OpenCut_T3": x5_spec,
        "X6_MA5_TrendHold": x6_spec,
    }
    out: dict[str, dict[str, Any]] = {}
    for xname, (ed_i, ex_hh, ex_px, dt_car) in ex_specs.items():
        ex_adj = ex_px * float(am[ed_i])
        r080 = (ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0
        r120 = (ex_adj / buy_adj) * (1.0 - 0.0120) - 1.0
        t0_c_to_ex80 = (ex_adj / c0_adj) * (1.0 - 0.0080) - 1.0 if c0_adj > 0 else 0.0
        out[xname] = {
            "exit_date": str(dts[ed_i]), "exit_hhmm": int(ex_hh), "dt_carry": bool(dt_car),
            "t0_zt": bool(iz[i0]), "hold_days": int(ed_i - i0),
            "used_5m_exit": bool(x2_used_5m if xname == "X2_T1_1030" else False),
            "net_ret_080": float(r080), "net_ret_120": float(r120),
            "t0_c_to_ex80": float(t0_c_to_ex80),
        }
    return out


def build_trade_mtm_map(stk_c: dict[str, Any], buy_date: str, buy_px: float, exit_date: str, net_ret: float) -> dict[str, float]:
    """Compute exact daily MTM multiplier dict {date: mult} from buy_date to exit_date."""
    if buy_date == exit_date:
        return {buy_date: 1.0 + net_ret}
    d2i = stk_c["d2i"]
    i0, ed_i = d2i[buy_date], d2i[exit_date]
    dts, ac, am = stk_c["dates"], stk_c["adj_close"], stk_c["adj_mult"]
    buy_adj = float(buy_px) * float(am[i0])
    c0_adj = float(ac[i0])
    out = {str(dts[i0]): float(c0_adj / buy_adj)}
    prev_a = c0_adj
    for k in range(i0 + 1, ed_i):
        ck_a = float(ac[k])
        out[str(dts[k])] = float(ck_a / prev_a)
        prev_a = ck_a
    out[str(dts[ed_i])] = (1.0 + net_ret) / max(prev_a / buy_adj, 1e-12)
    return out
