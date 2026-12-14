#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2c_sim.py — Strict-PIT daily & 5m T+1 simulator + D15 evaluator for Track 2C."""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))
import _w2c_common as w2c  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402


def load_panel_dict() -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(W2C_DIR / "_cache_daily_panel.parquet").sort_values(["code6", "date"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        out[str(c6).zfill(6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
            "zt_px": g["zt_px"].to_numpy(float), "dt_px": g["dt_px"].to_numpy(float),
            "is_zt": g["is_zt_b"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt_b"].fillna(False).to_numpy(bool),
            "open_at_dt": g["open_at_dt"].fillna(False).to_numpy(bool),
            "close_at_dt": g["close_at_dt"].fillna(False).to_numpy(bool),
        }
    return out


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


def sim_trade_daily(
    stk: dict[str, Any], buy_date: str, buy_px: float, exit_mode: str, fee_rt: float = 0.0080,
) -> dict[str, Any]:
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or buy_px <= 0.0 or not np.isfinite(buy_px):
        return {"ok": False}
    qf0 = float(stk["qfs"][b0]) if float(stk["qfs"][b0]) > 0 else 1.0
    buy_adj = buy_px / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    if exit_mode == "E1_ZT":
        if stk["is_zt"][b0]:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 8 and stk["is_zt"][k] and (not stk["close_at_dt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        else:
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
    elif exit_mode == "E1b_ZT_T1O":
        if stk["is_zt"][b0]:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 8 and stk["is_zt"][k] and (not stk["close_at_dt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        else:
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, b0 + 1)
    elif exit_mode == "E4_T3C":
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + 3, n - 1))
    elif exit_mode == "E4_T5C":
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + 5, n - 1))
    else:
        raise ValueError(exit_mode)

    qfe = float(stk["qfs"][ex_k]) if float(stk["qfs"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    nr80 = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(stk["dates"], stk["adj_c"], b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {
        "ok": True, "buy_px": float(buy_px), "sell_px": float(ex_px),
        "exit_date": stk["dates"][ex_k], "exit_hhmm": int(ex_hh), "exit_reason": rsn,
        "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs),
    }


def sim_trade_5m(
    stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray],
    c6: str, buy_date: str, buy_px: float, exit_mode: str, fee_rt: float = 0.0080,
) -> dict[str, Any]:
    """Simulate 5m Youzi exit (E2_Youzi5m / E3_Fast5m) strictly T+1 onwards using next 5m bar open."""
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or buy_px <= 0.0 or not np.isfinite(buy_px):
        return {"ok": False}
    qf0 = float(stk["qfs"][b0]) if float(stk["qfs"][b0]) > 0 else 1.0
    buy_adj = buy_px / qf0

    # First, find k_start = b0+1, skipping pure ZT lock days if T0 locked ZT
    k = b0 + 1
    if stk["is_zt"][b0]:
        while k < n - 1 and (k - b0) < 8 and stk["is_zt"][k] and (not stk["close_at_dt"][k]):
            k += 1
    # Check if day k has 5m bars
    ex_k, ex_px, ex_hh, rsn = None, None, None, None
    bmat = bars_5m.get((c6, stk["dates"][k]))
    if bmat is not None and bmat.shape[0] == 48 and not stk["open_at_dt"][k]:
        # cols: hhmm_int, open, high, low, close, volume, amount
        vol = np.maximum(bmat[:, 5], 0.0)
        c_vol = np.cumsum(vol)
        c_pv = np.cumsum(bmat[:, 4] * vol)
        vwap = np.where(c_vol > 0, c_pv / np.maximum(c_vol, 1e-9), bmat[:, 4])
        zt_k = stk["zt_px"][k]
        dt_k = stk["dt_px"][k]
        pk = float(bmat[0, 2])
        for j in range(1, 47):
            pk = max(pk, float(bmat[j, 2]))
            hh = int(bmat[j, 0])
            px_c = float(bmat[j, 4])
            not_zt = (not np.isfinite(zt_k)) or (px_c < zt_k - 0.011)
            trig = False
            if exit_mode == "E2_Youzi5m":
                # After 10:00 (hh>=1000) not ZT and (below VWAP or pullback >=4% from intraday high)
                if hh >= 1000 and not_zt and (px_c < vwap[j] or px_c <= pk * 0.96):
                    trig = True
                    rsn_t = "5m_BreakVWAP_or_Fade4"
            elif exit_mode == "E3_Fast5m":
                # After 10:00 if below VWAP or (spike >=5% vs buy_px then pullback >=3%) or break T0 low
                spk = (pk / buy_px - 1.0) >= 0.05 and px_c <= pk * 0.97
                brk_t0 = px_c < float(stk["low"][b0])
                if (hh >= 1000 and not_zt and px_c < vwap[j]) or (not_zt and (spk or brk_t0)):
                    trig = True
                    rsn_t = "5m_FastCut"
            if trig:
                nx_op = float(bmat[j + 1, 1])
                nx_hh = int(bmat[j + 1, 0])
                not_dt_bar = (not np.isfinite(dt_k)) or (nx_op > dt_k + 0.011)
                if nx_op > 0 and not_dt_bar:
                    ex_k, ex_px, ex_hh, rsn = k, nx_op, nx_hh, rsn_t
                    break
    if ex_k is None:
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)

    qfe = float(stk["qfs"][ex_k]) if float(stk["qfs"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    nr80 = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(stk["dates"], stk["adj_c"], b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {
        "ok": True, "buy_px": float(buy_px), "sell_px": float(ex_px),
        "exit_date": stk["dates"][ex_k], "exit_hhmm": int(ex_hh), "exit_reason": rsn,
        "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs),
    }
