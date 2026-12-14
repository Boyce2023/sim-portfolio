#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_sim_daily.py — Strict-PIT daily exit tree simulator (with causal 93% abn TP & DT defer)."""
from __future__ import annotations

import json, math
from typing import Any

import numpy as np


def _defer_open(stk: dict[str, Any], k_start: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    kd = min(k_start, n - 1)
    while kd < n - 1:
        halt = (stk["open"][kd] <= 0) or (stk["close"][kd] <= 0)
        locked_dt = stk["open_at_dt"][kd] and (stk["high"][kd] <= stk["open"][kd] + 1e-4)
        if (not halt) and (not locked_dt):
            return kd, float(stk["open"][kd]), 925, ("DT_Defer_Open" if kd > k_start else "Open")
        kd += 1
    return kd, float(stk["close"][kd]), 1500, "Defer_Last"


def _defer_close(stk: dict[str, Any], k_start: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    k = min(k_start, n - 1)
    halt = (stk["open"][k] <= 0) or (stk["close"][k] <= 0)
    if (not stk["close_at_dt"][k]) and (not halt):
        return k, float(stk["close"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["close"][k]), 1500, "Close_Last"
    return _defer_open(stk, k + 1)


def double_dev_px_93(
    stk: dict[str, Any], k: int, idx_m: dict[str, float], t10: list[str], t30: list[str],
) -> float:
    if k < 1 or not idx_m:
        return 99999.0
    dt_prev = str(stk["dates"][k - 1])[:10]
    ir = idx_m.get(dt_prev, 0.0)
    qf_k = float(stk["qfq"][k]) if float(stk["qfq"][k]) > 0 else 1.0
    if ir <= 0.0:
        return 99999.0
    f10 = max([d for d in t10 if d <= dt_prev], default="1900-01-01")
    f30 = max([d for d in t30 if d <= dt_prev], default="1900-01-01")
    bp = 99999.0
    for win, dev, fl in ((10, 0.93, f10), (30, 1.93, f30)):
        for m in range(1, min(win + 1, k + 1)):
            p = k - m
            dp = str(stk["dates"][p])[:10]
            if dp < fl:
                break
            bi = idx_m.get(dp, 0.0)
            bc = float(stk["adj_close"][p]) * qf_k
            if bi > 0.0 and bc > 0.0:
                bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
    return float(bp)


def finish_trade(stk: dict[str, Any], b0: int, ex_k: int, ex_px: float, ex_hh: int, rsn: str, fee_rt: float) -> dict[str, Any]:
    qf0 = float(stk["qfq"][b0]) if float(stk["qfq"][b0]) > 0 else 1.0
    qfe = float(stk["qfq"][ex_k]) if float(stk["qfq"][ex_k]) > 0 else 1.0
    buy_px = float(stk["open"][b0])
    buy_adj, ex_adj = buy_px / qf0, ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    segs = [[stk["dates"][b0], float(stk["adj_close"][b0] / buy_adj)]]
    prev = float(stk["adj_close"][b0])
    for j in range(b0 + 1, ex_k):
        segs.append([stk["dates"][j], float(stk["adj_close"][j] / prev)])
        prev = float(stk["adj_close"][j])
    if ex_k == b0:
        segs = [[stk["dates"][b0], float((ex_adj * (1.0 - fee_rt)) / buy_adj)]]
    else:
        segs.append([stk["dates"][ex_k], float((ex_adj * (1.0 - fee_rt)) / prev)])
    return {
        "ok": True, "buy_date": str(stk["dates"][b0])[:10], "buy_hhmm": 925,
        "buy_px": round(buy_px, 4), "exit_date": str(stk["dates"][ex_k])[:10],
        "exit_hhmm": int(ex_hh), "sell_px": round(float(ex_px), 4),
        "exit_reason": rsn, "hold_days": int(ex_k - b0), "gross_ret": float(gr),
        "net_ret_080": float((1.0 + gr) * (1.0 - fee_rt) - 1.0),
        "mtm_pairs_json": json.dumps(segs),
    }


def sim_daily_exit(
    stk: dict[str, Any], buy_date: str, exit_mode: str,
    idx_m: dict[str, float] | None = None, t10: list[str] | None = None,
    t30: list[str] | None = None, fee_rt: float = 0.0080,
) -> dict[str, Any]:
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or float(stk["open"][b0]) <= 0 or float(stk["qfq"][b0]) <= 0:
        return {"ok": False}

    if exit_mode in ("T1_C", "T2_C", "T3_C"):
        h = int(exit_mode[1:-2])
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + h, n - 1))
        return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_{rsn}", fee_rt)

    use_93 = "93" in exit_mode
    use_ty1 = "TY1" in exit_mode
    d0_yin_o = ("D0YinO" in exit_mode) or ("D0Yin_T1O" in exit_mode)
    d0_loss2 = "D0Loss2" in exit_mode
    d1_weak_o = "D1WeakO" in exit_mode

    if not bool(stk["is_zt"][b0]):
        if d0_yin_o and (float(stk["close"][b0]) < float(stk["open"][b0]) or float(stk["ret"][b0]) < 0.0):
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, b0 + 1)
            return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_D0Yin_{rsn}", fee_rt)
        if d0_loss2 and (float(stk["close"][b0]) / float(stk["open"][b0]) - 1.0 <= -0.02):
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, b0 + 1)
            return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_D0Loss2_{rsn}", fee_rt)
        if d1_weak_o and (float(stk["open"][b0 + 1]) < float(stk["close"][b0])):
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, b0 + 1)
            return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_D1Weak_{rsn}", fee_rt)
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
        return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_D1_{rsn}", fee_rt)

    k, used_ty = b0 + 1, 0
    while k < n and (k - b0) <= 10:
        if use_93 and idx_m is not None:
            pl = double_dev_px_93(stk, k, idx_m, t10 or [], t30 or [])
            op_k, hi_k = float(stk["open"][k]), float(stk["high"][k])
            dt_k = float(stk["dt_px"][k]) if np.isfinite(stk["dt_px"][k]) else 0.0
            if op_k >= pl and op_k > dt_k + 0.005:
                return finish_trade(stk, b0, k, op_k, 925, f"{exit_mode}_DEV93_Open", fee_rt)
            if hi_k >= pl and hi_k > dt_k + 0.005:
                return finish_trade(stk, b0, k, max(op_k, pl), 1400, f"{exit_mode}_DEV93_Intra", fee_rt)
        if bool(stk["is_zt"][k]) and k < n - 1 and (k - b0) < 10:
            k += 1
            continue
        if use_ty1 and used_ty == 0 and k < n - 1 and (not bool(stk["close_at_dt"][k])) and float(stk["close"][k]) > float(stk["open"][k]) and float(stk["ret"][k]) >= 0.0:
            used_ty = 1
            k += 1
            continue
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_{rsn}", fee_rt)
    ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(k, n - 1))
    return finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_Max_{rsn}", fee_rt)
