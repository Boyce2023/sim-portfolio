#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_sim_5m.py — Strict same-sample 5m exit simulator (all_strategies_5m_complete_pit.parquet only)."""
from __future__ import annotations

from typing import Any

import numpy as np

from _sim_daily import _defer_close, _defer_open, double_dev_px_93, finish_trade


def sim_5m_exit(
    stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray],
    c6: str, buy_date: str, exit_mode: str,
    idx_m: dict[str, float] | None = None, t10: list[str] | None = None,
    t30: list[str] | None = None, fee_rt: float = 0.0080,
) -> dict[str, Any]:
    """Simulate 5m exits strictly T+1 onwards; returns has_5m_eval flag for zero-backfill subset check."""
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or float(stk["open"][b0]) <= 0 or float(stk["qfq"][b0]) <= 0:
        return {"ok": False}

    # Walk ZT ride up to first non-ZT day k (or 93% dev TP on ZT days)
    k = b0 + 1
    use_93 = "ZT93" in exit_mode
    if bool(stk["is_zt"][b0]):
        while k < n and (k - b0) <= 10:
            if use_93 and idx_m is not None:
                pl = double_dev_px_93(stk, k, idx_m, t10 or [], t30 or [])
                op_k, hi_k = float(stk["open"][k]), float(stk["high"][k])
                dt_k = float(stk["dt_px"][k]) if np.isfinite(stk["dt_px"][k]) else 0.0
                if op_k >= pl and op_k > dt_k + 0.005:
                    res = finish_trade(stk, b0, k, op_k, 925, f"{exit_mode}_DEV93_Open", fee_rt)
                    res["eval_day"] = stk["dates"][k]
                    return res
                if hi_k >= pl and hi_k > dt_k + 0.005:
                    res = finish_trade(stk, b0, k, max(op_k, pl), 1400, f"{exit_mode}_DEV93_Intra", fee_rt)
                    res["eval_day"] = stk["dates"][k]
                    return res
            if bool(stk["is_zt"][k]) and k < n - 1 and (k - b0) < 10:
                k += 1
                continue
            break
    k = min(k, n - 1)
    eval_day = str(stk["dates"][k])[:10]

    # Check D0 yin -> D1 09:25 open cut if requested and D0 not ZT
    if ("D0YinO" in exit_mode) and (not bool(stk["is_zt"][b0])):
        if float(stk["close"][b0]) < float(stk["open"][b0]) or float(stk["ret"][b0]) < 0.0:
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, b0 + 1)
            res = finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_D0Yin_{rsn}", fee_rt)
            res["eval_day"] = eval_day
            return res

    bmat = bars_5m.get((c6, eval_day))
    if bmat is not None and bmat.shape[0] == 48 and (not bool(stk["open_at_dt"][k])):
        vol = np.maximum(bmat[:, 5], 0.0)
        c_vol = np.cumsum(vol)
        c_pv = np.cumsum(bmat[:, 4] * vol)
        vwap = np.where(c_vol > 0, c_pv / np.maximum(c_vol, 1e-9), bmat[:, 4])
        zt_k = float(stk["zt_px"][k]) if np.isfinite(stk["zt_px"][k]) else 1e9
        dt_k = float(stk["dt_px"][k]) if np.isfinite(stk["dt_px"][k]) else -1.0
        pc_k = float(stk["pre_close"][k]) if np.isfinite(stk["pre_close"][k]) and stk["pre_close"][k] > 0 else float(stk["close"][k - 1])
        pk = float(bmat[0, 2])
        buy_px = float(stk["open"][b0])
        for j in range(1, 47):
            pk = max(pk, float(bmat[j, 2]))
            hh = int(bmat[j, 0])
            px_c = float(bmat[j, 4])
            not_zt = px_c < zt_k - 0.011
            trig, rsn_t = False, ""
            if exit_mode == "E5m_Youzi1000":
                if hh >= 1000 and not_zt and (px_c < vwap[j] or px_c <= pk * 0.96):
                    trig, rsn_t = True, "5m_BreakVWAP_or_Fade4"
            elif exit_mode == "E5m_FastCut":
                spk = (pk / buy_px - 1.0) >= 0.05 and px_c <= pk * 0.97
                brk_t0 = px_c < float(stk["low"][b0])
                if (hh >= 1000 and not_zt and px_c < vwap[j]) or (not_zt and (spk or brk_t0)):
                    trig, rsn_t = True, "5m_FastCut"
            elif exit_mode == "E5m_1030VWAP_1455":
                if hh == 1030 and not_zt and px_c < vwap[j]:
                    trig, rsn_t = True, "5m_1030_BelowVWAP"
            elif exit_mode in ("E5m_ZT93_G1345_1030", "E5m_ZT93_G1345_D0YinO_1030"):
                if bool(stk["is_zt"][b0]):
                    fade85 = (pk / pc_k - 1.0) >= 0.085 and (px_c / pc_k - 1.0) <= 0.065
                    if hh >= 1345 and not_zt and (fade85 or px_c < vwap[j]):
                        trig, rsn_t = True, "5m_1345_Guard"
                else:
                    if hh == 1030 and not_zt and px_c < vwap[j]:
                        trig, rsn_t = True, "5m_1030_BelowVWAP"
                    elif hh >= 1345 and not_zt and (pk / pc_k - 1.0) >= 0.085 and (px_c / pc_k - 1.0) <= 0.065:
                        trig, rsn_t = True, "5m_1345_Fade"
            elif exit_mode == "E5m_ZT93_G1345_Only":
                if bool(stk["is_zt"][b0]):
                    fade85 = (pk / pc_k - 1.0) >= 0.085 and (px_c / pc_k - 1.0) <= 0.065
                    if hh >= 1345 and not_zt and (fade85 or px_c < vwap[j]):
                        trig, rsn_t = True, "5m_1345_Guard"
            if trig:
                nx_op, nx_hh = float(bmat[j + 1, 1]), int(bmat[j + 1, 0])
                if nx_op > 0 and nx_op > dt_k + 0.011:
                    res = finish_trade(stk, b0, k, nx_op, nx_hh, rsn_t, fee_rt)
                    res["eval_day"] = eval_day
                    return res
        # If not triggered intraday and not ZT at close, exit at 14:55 (bar 46 close) if not DT, else defer
        if ("1455" in exit_mode or "1030" in exit_mode) and (not bool(stk["is_zt"][k])) and (not bool(stk["close_at_dt"][k])):
            px_1455 = float(bmat[46, 4])
            if px_1455 > 0 and px_1455 > dt_k + 0.011:
                res = finish_trade(stk, b0, k, px_1455, 1455, f"{exit_mode}_1455", fee_rt)
                res["eval_day"] = eval_day
                return res

    ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
    res = finish_trade(stk, b0, ex_k, ex_px, ex_hh, f"{exit_mode}_{rsn}", fee_rt)
    res["eval_day"] = eval_day
    return res
