#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_sim_exits.py — Multi-cycle PIT trade exit simulator (T+1..T+15, MA5/10/20, VolStall, ZT93)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PANEL_PQ = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor/_cache_bigcap_daily_panel.parquet")


def load_panel_dict() -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(PANEL_PQ).sort_values(["code6", "date"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        out[str(c6).zfill(6)] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float),
            "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float),
            "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float),
            "qfq": g["qfq_factor"].to_numpy(float),
            "adj_open": g["adj_open"].to_numpy(float),
            "adj_high": g["adj_high"].to_numpy(float),
            "adj_low": g["adj_low"].to_numpy(float),
            "adj_close": g["adj_close"].to_numpy(float),
            "ret": g["ret"].to_numpy(float),
            "vol_ratio_5d": g["vol_ratio_5d"].to_numpy(float),
            "ma5": g["ma5"].to_numpy(float),
            "ma10": g["ma10"].to_numpy(float),
            "ma20": g["ma20"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "open_at_zt": g["open_at_zt"].fillna(False).to_numpy(bool),
            "open_at_dt": g["open_at_dt"].fillna(False).to_numpy(bool),
            "close_at_dt": g["close_at_dt"].fillna(False).to_numpy(bool),
        }
    return out


def _defer_close(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    k = min(sk, n - 1)
    halt = (stk["open"][k] <= 0) or (stk["close"][k] <= 0)
    if (not stk["close_at_dt"][k]) and (not halt):
        return k, float(stk["close"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["close"][k]), 1500, "Close_Last"
    kd = k + 1
    while kd < n - 1:
        h_d = (stk["open"][kd] <= 0) or (stk["close"][kd] <= 0)
        locked_dt = stk["open_at_dt"][kd] and (stk["high"][kd] <= stk["open"][kd] + 1e-4)
        if (not h_d) and (not locked_dt):
            return kd, float(stk["open"][kd]), 925, "DT_Defer_Open"
        kd += 1
    return kd, float(stk["close"][kd]), 1500, "DT_Defer_Last"


def _build_mtm(
    dates: list[str], adj_c: np.ndarray, start_k: int, ex_k: int,
    buy_adj: float, ex_adj: float, fee_rt: float, entry_close: bool,
) -> list[list[Any]]:
    segs: list[list[Any]] = []
    if entry_close:
        prev = buy_adj
        for j in range(start_k + 1, ex_k):
            m = float(adj_c[j] / prev) if prev > 0 else 1.0
            segs.append([dates[j], m])
            prev = float(adj_c[j])
        m_last = float((ex_adj * (1.0 - fee_rt)) / prev) if prev > 0 else 1.0
        segs.append([dates[ex_k], m_last])
    else:
        m0 = float(adj_c[start_k] / buy_adj) if buy_adj > 0 else 1.0
        segs.append([dates[start_k], m0])
        prev = float(adj_c[start_k])
        for j in range(start_k + 1, ex_k):
            m = float(adj_c[j] / prev) if prev > 0 else 1.0
            segs.append([dates[j], m])
            prev = float(adj_c[j])
        m_last = float((ex_adj * (1.0 - fee_rt)) / prev) if prev > 0 else 1.0
        segs.append([dates[ex_k], m_last])
    return segs


def simulate_trade(
    stk: dict[str, Any], buy_date: str, exit_mode: str,
    entry_mode: str = "open", fee_rt: float = 0.0080,
) -> dict[str, Any]:
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n:
        return {"ok": False}

    entry_close = (entry_mode == "close")
    qf0 = float(stk["qfq"][b0]) if float(stk["qfq"][b0]) > 0 else 1.0
    buy_px = float(stk["close"][b0]) if entry_close else float(stk["open"][b0])
    buy_adj = float(stk["adj_close"][b0]) if entry_close else (buy_px / qf0)
    if buy_px <= 0.0 or buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    ex_k, ex_px, ex_hh, rsn = b0 + 1, float(stk["close"][b0 + 1]), 1500, "Close"
    if exit_mode in ("T1_C", "T3_C", "T5_C", "T10_C", "T15_C"):
        h = int(exit_mode[1:-2])
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + h, n - 1))
        rsn = f"{exit_mode}_{rsn}"
    elif exit_mode in ("MA5_BRK", "MA10_BRK", "MA20_BRK"):
        ma_arr = stk[exit_mode.split("_")[0].lower()]
        max_h = 15 if exit_mode == "MA5_BRK" else (20 if exit_mode == "MA10_BRK" else 25)
        k = b0 + 1
        while k < n - 1 and (k - b0) < max_h:
            if np.isfinite(ma_arr[k]) and float(stk["adj_close"][k]) < float(ma_arr[k]):
                break
            k += 1
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        rsn = f"{exit_mode}_{rsn}"
    elif exit_mode == "VOL_STALL":
        k = b0 + 1
        while k < n - 1 and (k - b0) < 15:
            vr = float(stk["vol_ratio_5d"][k]) if np.isfinite(stk["vol_ratio_5d"][k]) else 1.0
            rt = float(stk["ret"][k])
            if (vr >= 2.0 and rt < 0.02 and (not stk["is_zt"][k])):
                break
            if (k - b0) >= 2 and np.isfinite(stk["ma5"][k]) and float(stk["adj_close"][k]) < float(stk["ma5"][k]):
                break
            k += 1
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        rsn = f"VOL_STALL_{rsn}"
    elif exit_mode == "ZT93":
        if (not entry_close) and (not bool(stk["is_zt"][b0])):
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
            rsn = f"ZT93_D2_{rsn}"
        else:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 15 and bool(stk["is_zt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
            rsn = f"ZT93_{rsn}"
    elif exit_mode == "T5_ZT_EXT":
        k = min(b0 + 5, n - 1)
        while k < n - 1 and (k - b0) < 15 and bool(stk["is_zt"][k]):
            k += 1
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        rsn = f"T5_ZT_EXT_{rsn}"
    elif exit_mode == "SL8_MA10":
        k = b0 + 1
        while k < n - 1 and (k - b0) < 15:
            cl_ret = float(stk["adj_close"][k]) / buy_adj - 1.0
            if cl_ret <= -0.08:
                break
            if (k - b0) >= 2 and np.isfinite(stk["ma10"][k]) and float(stk["adj_close"][k]) < float(stk["ma10"][k]):
                break
            k += 1
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        rsn = f"SL8_MA10_{rsn}"
    else:
        raise ValueError(f"Unknown exit_mode: {exit_mode}")

    qfe = float(stk["qfq"][ex_k]) if float(stk["qfq"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gross_ret = ex_adj / buy_adj - 1.0
    net_ret_080 = (1.0 + gross_ret) * (1.0 - fee_rt) - 1.0
    segs = _build_mtm(stk["dates"], stk["adj_close"], b0, ex_k, buy_adj, ex_adj, fee_rt, entry_close)
    return {
        "ok": True,
        "buy_date": buy_date,
        "buy_hhmm": 1500 if entry_close else 925,
        "buy_px": round(buy_px, 4),
        "buy_adj": round(buy_adj, 6),
        "exit_date": str(stk["dates"][ex_k])[:10],
        "exit_hhmm": ex_hh,
        "sell_px": round(ex_px, 4),
        "sell_adj": round(ex_adj, 6),
        "exit_reason": rsn,
        "hold_days": int(ex_k - b0),
        "gross_ret": float(gross_ret),
        "net_ret_080": float(net_ret_080),
        "mtm_pairs_json": json.dumps(segs),
    }
