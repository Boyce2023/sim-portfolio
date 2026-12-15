#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_sim.py — Strictly causal daily/5m exit simulator & D15 evaluator for 独立卡异动."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402


def build_stk_dict(cand_ohlc: pd.DataFrame, cal: list[str]) -> dict[str, dict[str, Any]]:
    d2i_cal = {d: i for i, d in enumerate(cal)}
    out: dict[str, dict[str, Any]] = {}
    for c6, g in cand_ohlc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        op = g["open"].to_numpy(np.float64)
        hi = g["high"].to_numpy(np.float64)
        lo = g["low"].to_numpy(np.float64)
        cl = g["close"].to_numpy(np.float64)
        ac = g["adj_close"].to_numpy(np.float64)
        qf = np.where(ac > 0, cl / ac, 1.0)
        ao = np.where(cl > 0, ac * (op / np.maximum(cl, 1e-9)), np.nan)
        ahi = np.where(cl > 0, ac * (hi / np.maximum(cl, 1e-9)), np.nan)
        alo = np.where(cl > 0, ac * (lo / np.maximum(cl, 1e-9)), np.nan)
        out[str(c6)] = {
            "dts": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mi": np.array([d2i_cal[d] for d in dts], dtype=np.int32),
            "op": op, "hi": hi, "lo": lo, "cl": cl,
            "pc": g["pre_close"].to_numpy(np.float64),
            "ac": ac, "ao": ao, "ahi": ahi, "alo": alo, "qf": qf,
            "is_st": g["is_st"].fillna(False).to_numpy(bool),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "op_r": g["open_ret"].fillna(0.0).to_numpy(np.float64),
            "ret": g["ret"].fillna(0.0).to_numpy(np.float64),
            "f10": g["f10_idx"].to_numpy(np.int32),
            "f30": g["f30_idx"].to_numpy(np.int32),
            "sp10": g["sp10"].to_numpy(np.float64),
            "sp30": g["sp30"].to_numpy(np.float64),
        }
    return out


def _defer_open(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dts"])
    k = min(sk, n - 1)
    while k < n - 1:
        halt = (stk["op"][k] <= 0.0) or (stk["cl"][k] <= 0.0) or (not np.isfinite(stk["ao"][k]))
        dt_px = lp.dt_px_half_up(float(stk["pc"][k]), "SH10", bool(stk["is_st"][k]))
        locked_dt = (bool(stk["is_yz"][k]) and bool(stk["is_dt"][k])) or (np.isfinite(dt_px) and stk["op"][k] <= dt_px + 1e-6 and stk["hi"][k] <= dt_px + 1e-6)
        if (not halt) and (not locked_dt):
            return k, float(stk["ao"][k]), 925, ("DT_Defer_Open" if k > sk else "Open")
        k += 1
    return k, float(stk["ac"][k]), 1500, "Defer_Last"


def _defer_close(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dts"])
    k = min(sk, n - 1)
    halt = (stk["op"][k] <= 0.0) or (stk["cl"][k] <= 0.0) or (not np.isfinite(stk["ac"][k]))
    if (not halt) and (not bool(stk["is_dt"][k])):
        return k, float(stk["ac"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["ac"][k]), 1500, "Close_Last"
    kd, px, hh, _ = _defer_open(stk, k + 1)
    return kd, px, hh, "DT_Defer_Open"


def sim_trade_daily(
    stk: dict[str, Any], bi: int, entry_close: bool, imap_arr: np.ndarray, cfg: dict[str, Any],
) -> dict[str, Any]:
    """Simulate strict-PIT T+1-compliant daily exit from entry index bi (09:25 or 14:55/15:00)."""
    n = len(stk["dts"])
    if bi + 1 >= n:
        return {"ok": False}
    buy_adj = float(stk["ac"][bi] if entry_close else stk["ao"][bi])
    if not (np.isfinite(buy_adj) and buy_adj > 0.0):
        return {"ok": False}

    hold_cap = int(cfg.get("hold_cap", 2))
    zt_ride = bool(cfg.get("zt_ride", True))
    max_zt_hold = int(cfg.get("max_zt_hold", 8))
    abn_dev = cfg.get("abn_dev", None)       # None or 0.93 / 0.95 / 0.97
    weak_open_cut = cfg.get("weak_open_cut", None)  # e.g. -0.03 on D+1 (bi+1)
    d1_open_sell = bool(cfg.get("d1_open_sell", False))

    ex_k = ex_px = ex_hh = rsn = None
    if d1_open_sell:
        if zt_ride and bool(stk["is_zt"][bi]) and (not entry_close):
            pass
        else:
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, bi + 1)
            rsn = f"D1Open_{rsn}"

    if ex_k is None:
        in_zt = bool(stk["is_zt"][bi]) and (not entry_close)
        k = bi + 1
        while k < n:
            halt = (stk["op"][k] <= 0.0) or (stk["cl"][k] <= 0.0)
            if halt:
                if (k - bi) >= hold_cap or k >= n - 1:
                    ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
                    break
                k += 1
                continue
            dt_px = lp.dt_px_half_up(float(stk["pc"][k]), "SH10", bool(stk["is_st"][k]))
            zt_px = lp.zt_px_half_up(float(stk["pc"][k]), "SH10", bool(stk["is_st"][k]))
            dt_adj = dt_px / max(float(stk["qf"][k]), 1e-9)
            zt_adj = zt_px / max(float(stk["qf"][k]), 1e-9)
            locked_dt = (bool(stk["is_yz"][k]) and bool(stk["is_dt"][k])) or (stk["op"][k] <= dt_px + 1e-6 and stk["hi"][k] <= dt_px + 1e-6)

            if abn_dev is not None and (not locked_dt):
                lim_adj = lp.abn_limit_adj(stk["ac"], stk["mi"], imap_arr, k - 1, int(stk["f10"][k - 1]), int(stk["f30"][k - 1]), float(abn_dev))
                if stk["ao"][k] >= lim_adj and stk["ao"][k] > dt_adj + 1e-6:
                    ex_k, ex_px, ex_hh, rsn = k, float(stk["ao"][k]), 925, f"ABN{int(round(abn_dev*100))}_Open"
                    break
                if stk["ahi"][k] >= lim_adj and lim_adj <= zt_adj + 1e-6 and lim_adj > dt_adj + 1e-6:
                    ex_k, ex_px, ex_hh, rsn = k, float(max(stk["ao"][k], lim_adj)), 1400, f"ABN{int(round(abn_dev*100))}_Intra"
                    break

            if weak_open_cut is not None and k == bi + 1 and (not locked_dt) and stk["op_r"][k] <= float(weak_open_cut):
                ex_k, ex_px, ex_hh, rsn = k, float(stk["ao"][k]), 925, "WeakOpenCut"
                break

            if zt_ride and bool(stk["is_zt"][k]) and (k - bi) < max_zt_hold and k < n - 1:
                in_zt = True
                k += 1
                continue

            if in_zt and (not bool(stk["is_zt"][k])):
                ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
                rsn = f"ZTBreak_{rsn}"
                break

            if (k - bi) >= hold_cap or k >= n - 1:
                ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
                rsn = f"Hold{hold_cap}_{rsn}"
                break
            k += 1
        if ex_k is None:
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, n - 1)
