#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l3_entry_rules.py — Strictly causal 5m intraday entry replacement rules."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import calc_zt_px  # noqa: E402

RULES_CORE = [
    "R0_BASE",
    "R1a_Delay_0935", "R1b_Delay_0945", "R1c_Delay_1030",
    "R2a_DipLimit_1pct", "R2b_DipLimit_2pct", "R2c_DipLimit_3pct", "R2d_Dip2_Fallback1030",
    "R2a_DipConf_1pct", "R2b_DipConf_2pct", "R2c_DipConf_3pct", "R2d_Dip2_Fallback1030_Conf",
    "R3a_Confirm_RedVWAP", "R3b_Confirm_1040", "R3b_Uncond_1040",
    "R3c_Confirm_1345", "R3c_Uncond_1345", "R3d_PM_BreakAM_VWAP",
    "R4_ToOpen925", "R4a_Brk_Op15_Conf", "R4a_Brk_Op15_Lim", "R4b_Brk_Pre65_Conf",
]


def _causal_fill(arr: np.ndarray, t: int, zt_cut: float) -> dict[str, Any]:
    if t < 0 or t >= 47:
        return {"status": "MISSED_OTHER", "buy_hhmm": 0, "buy_px": np.nan, "sig_hhmm": 0}
    c_t = float(arr[t, 4])
    o1, h1, l1 = float(arr[t + 1, 1]), float(arr[t + 1, 2]), float(arr[t + 1, 3])
    unbuy = (c_t >= zt_cut) or (o1 <= 0.0) or (o1 >= zt_cut) or (o1 == h1 == l1 >= zt_cut)
    return {
        "status": "MISSED_ZT" if unbuy else "FILL",
        "sig_hhmm": int(arr[t, 0]),
        "buy_hhmm": int(arr[t + 1, 0]),
        "buy_px": o1,
    }


def _eval_dip_limit(arr: np.ndarray, open_px: float, zt_cut: float, dip: float, max_t: int) -> dict[str, Any]:
    lim = round(open_px * (1.0 - dip), 2)
    for t in range(max_t + 1):
        op_t, lo_t = float(arr[t, 1]), float(arr[t, 3])
        if op_t >= zt_cut:
            continue
        if lo_t < lim - 0.01:
            px = min(op_t, lim)
            if px > 0.0 and px < zt_cut:
                return {"status": "FILL", "sig_hhmm": int(arr[t, 0]), "buy_hhmm": int(arr[t, 0]), "buy_px": float(px)}
    hit_zt = bool(np.max(arr[:max_t + 1, 2]) >= zt_cut)
    return {"status": "MISSED_ZT" if hit_zt else "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}


def _eval_dip_conf(arr: np.ndarray, open_px: float, zt_cut: float, dip: float, max_t: int) -> dict[str, Any]:
    lim = round(open_px * (1.0 - dip), 2)
    for t in range(min(max_t, 46) + 1):
        if float(arr[t, 3]) <= lim:
            return _causal_fill(arr, t, zt_cut)
    hit_zt = bool(np.max(arr[:min(max_t, 46) + 1, 2]) >= zt_cut)
    return {"status": "MISSED_ZT" if hit_zt else "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}


def eval_all_rules_for_bar(
    arr: np.ndarray, pre_close: float, open_px: float, is_20cm: bool,
    extra_dips: tuple[float, ...] = (), extra_delays: tuple[int, ...] = (),
) -> dict[str, dict[str, Any]]:
    """Evaluate all causal 5m entry rules on a single 48x7 bar array."""
    hi, cl, vol, amt = arr[:, 2], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_vwap = np.where(np.cumsum(vol) > 0.0, np.cumsum(amt) / np.maximum(np.cumsum(vol), 1e-12), cl)
    am_high = float(np.max(hi[:24]))
    zt_cut = calc_zt_px(pre_close, is_20cm) - 0.005
    res: dict[str, dict[str, Any]] = {}

    # 1. Unconditional delays (bar[t] close -> bar[t+1].open)
    res["R1a_Delay_0935"] = _causal_fill(arr, 0, zt_cut)
    res["R1b_Delay_0945"] = _causal_fill(arr, 2, zt_cut)
    res["R1c_Delay_1030"] = _causal_fill(arr, 11, zt_cut)
    for t_ex in extra_delays:
        res[f"R1x_Delay_t{t_ex}"] = _causal_fill(arr, t_ex, zt_cut)

    # 2. Dip limits (LimitFill strict low < lim - 0.01 & Confirm low <= lim -> t+1.open)
    for tag, d in [("R2a_DipLimit_1pct", 0.01), ("R2b_DipLimit_2pct", 0.02), ("R2c_DipLimit_3pct", 0.03)]:
        res[tag] = _eval_dip_limit(arr, open_px, zt_cut, d, 46)
    for tag, d in [("R2a_DipConf_1pct", 0.01), ("R2b_DipConf_2pct", 0.02), ("R2c_DipConf_3pct", 0.03)]:
        res[tag] = _eval_dip_conf(arr, open_px, zt_cut, d, 46)
    for d in extra_dips:
        pct_s = f"{d * 100:.1f}".replace(".", "p")
        res[f"R2x_DipLimit_{pct_s}"] = _eval_dip_limit(arr, open_px, zt_cut, d, 46)
        res[f"R2x_DipConf_{pct_s}"] = _eval_dip_conf(arr, open_px, zt_cut, d, 46)

    d2_lim = _eval_dip_limit(arr, open_px, zt_cut, 0.02, 11)
    res["R2d_Dip2_Fallback1030"] = d2_lim if d2_lim["status"] == "FILL" else _causal_fill(arr, 11, zt_cut)
    d2_cnf = _eval_dip_conf(arr, open_px, zt_cut, 0.02, 11)
    res["R2d_Dip2_Fallback1030_Conf"] = d2_cnf if d2_cnf["status"] == "FILL" else _causal_fill(arr, 11, zt_cut)

    # 3. Confirm rules: Red+VWAP, 10:40, 13:45
    r3a = None
    for t in range(12):
        if float(cl[t]) > pre_close and float(cl[t]) > float(cum_vwap[t]):
            r3a = _causal_fill(arr, t, zt_cut)
            break
    if r3a is None:
        r3a = {"status": "MISSED_ZT" if float(np.max(hi[:12])) >= zt_cut else "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}
    res["R3a_Confirm_RedVWAP"] = r3a

    res["R3b_Uncond_1040"] = _causal_fill(arr, 13, zt_cut)
    if float(cl[13]) > pre_close and float(cl[13]) > float(cum_vwap[13]):
        res["R3b_Confirm_1040"] = _causal_fill(arr, 13, zt_cut)
    else:
        res["R3b_Confirm_1040"] = {"status": "MISSED_ZT" if float(arr[13, 2]) >= zt_cut else "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}

    res["R3c_Uncond_1345"] = _causal_fill(arr, 32, zt_cut)
    if float(cl[32]) > pre_close and float(cl[32]) > float(cum_vwap[32]):
        res["R3c_Confirm_1345"] = _causal_fill(arr, 32, zt_cut)
    else:
        res["R3c_Confirm_1345"] = {"status": "MISSED_ZT" if float(arr[32, 2]) >= zt_cut else "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}

    r3d = None
    for t in range(32, 43):
        if float(cl[t]) > am_high and float(cl[t]) > float(cum_vwap[t]) and float(cl[t]) >= pre_close * 1.03:
            r3d = _causal_fill(arr, t, zt_cut)
            break
    if r3d is None:
        r3d = {"status": "MISSED_ZT" if float(np.max(hi[32:43])) >= zt_cut else "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}
    res["R3d_PM_BreakAM_VWAP"] = r3d

    # 4. Breakout vs 09:25 Open
    res["R4_ToOpen925"] = (
        {"status": "MISSED_ZT", "sig_hhmm": 925, "buy_hhmm": 925, "buy_px": np.nan}
        if open_px >= zt_cut else {"status": "FILL", "sig_hhmm": 925, "buy_hhmm": 925, "buy_px": float(open_px)}
    )
    trig_15 = round(open_px * 1.015, 2)
    r4c = r4l = None
    for t in range(24):
        if r4c is None and float(cl[t]) >= trig_15:
            r4c = _causal_fill(arr, t, zt_cut)
        if r4l is None and float(arr[t, 1]) < zt_cut and float(hi[t]) >= trig_15:
            fp = max(float(arr[t, 1]), trig_15)
            r4l = {"status": "MISSED_ZT" if fp >= zt_cut else "FILL", "sig_hhmm": int(arr[t, 0]), "buy_hhmm": int(arr[t, 0]), "buy_px": fp}
    res["R4a_Brk_Op15_Conf"] = r4c or {"status": "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}
    res["R4a_Brk_Op15_Lim"] = r4l or {"status": "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}

    trig_p65 = round(pre_close * (1.12 if is_20cm else 1.065), 2)
    r4p = None
    for t in range(12):
        if float(cl[t]) >= trig_p65:
            r4p = _causal_fill(arr, t, zt_cut)
            break
    res["R4b_Brk_Pre65_Conf"] = r4p or {"status": "MISSED_NOFILL", "sig_hhmm": 0, "buy_hhmm": 0, "buy_px": np.nan}
    return res
