#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_exit_trees.py — Strict-PIT 6 mechanical exit trees with limit-down deferral & 93% abn TP."""
from __future__ import annotations

import json, math, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
TRANS = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
if str(TRANS) not in sys.path:
    sys.path.insert(0, str(TRANS))
import _common_26h2 as c26  # noqa: E402


def _dt_px(pre_c: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return math.floor(pre_c * mult * 100.0 + 0.5) / 100.0


def _zt_px(pre_c: float, mkt: str) -> float:
    mult = 1.20 if mkt == "20cm" else 1.10
    return math.floor(pre_c * mult * 100.0 + 0.5) / 100.0


def _is_dt_locked_open(opens: np.ndarray, highs: np.ndarray, pcs: np.ndarray, mkt: str, k: int) -> bool:
    dp = _dt_px(float(pcs[k]), mkt)
    return float(opens[k]) <= dp + 0.005 and float(highs[k]) <= dp + 0.005


def _defer_open(opens: np.ndarray, highs: np.ndarray, pcs: np.ndarray, mkt: str, sk: int, n: int) -> tuple[int, float, int]:
    k = min(sk, n - 1)
    while k < n - 1 and _is_dt_locked_open(opens, highs, pcs, mkt, k):
        k += 1
    return k, float(opens[k]), 925


def _defer_close(
    opens: np.ndarray, highs: np.ndarray, pcs: np.ndarray, closes: np.ndarray,
    is_dt: np.ndarray, mkt: str, sk: int, n: int,
) -> tuple[int, float, int, str]:
    k = min(sk, n - 1)
    if (not bool(is_dt[k])) and (not _is_dt_locked_open(opens, highs, pcs, mkt, k)):
        return k, float(closes[k]), 1500, "Close"
    if k >= n - 1:
        return k, float(closes[k]), 1500, "Close_Last"
    kd, px, hh = _defer_open(opens, highs, pcs, mkt, k + 1, n)
    return kd, px, hh, "DT_Defer_Open"


def sim_exit_tree(
    stk: dict[str, Any], b0: int, c6: str, tree_name: str,
    idx_m: dict[str, float], t10: list[str], t30: list[str],
    fee_rt: float = 0.0080, max_hold: int = 8, tp_pct: float = 0.07, sl_pct: float = -0.06,
    entry_close: bool = False,
) -> dict[str, Any]:
    dts, opens, highs, closes = stk["dates"], stk["open"], stk["high"], stk["close"]
    pcs, adj_c, qfs = stk["pre_close"], stk["adj_close"], stk["qfq_factor"]
    is_zt, is_dt, is_yz = stk["is_zt"], stk["is_dt"], stk["is_yz"]
    ma5 = stk["ma5_adj"]
    mkt = stk["mkt"]
    n = len(dts)
    if b0 + 1 >= n:
        return {"ok": False}
    qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
    buy_px = float(closes[b0]) if entry_close else float(opens[b0])
    buy_adj = float(adj_c[b0]) if entry_close else (buy_px / qf0)
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    if tree_name == "E4_ZT_RIDE_93" and (not entry_close):
        return c26.sim_zt_ride_93(dts, opens, highs, closes, adj_c, qfs, is_zt, is_dt, is_yz, b0, c6, idx_m, t10, t30, fee_rt, max_hold)
    if tree_name == "E4_ZT_RIDE_93" and entry_close:
        tree_name = "E6_ZT_RIDE_SL6"
        sl_pct = -0.99

    ex_k, ex_px, ex_hh, rsn = b0 + 1, float(closes[b0 + 1]), 1500, "Close"
    if tree_name == "E1_T1_0925":
        ex_k, ex_px, ex_hh = _defer_open(opens, highs, pcs, mkt, b0 + 1, n)
        rsn = "T1_0925"
    elif tree_name == "E2_T1_1455":
        ex_k, ex_px, ex_hh, rsn = _defer_close(opens, highs, pcs, closes, is_dt, mkt, b0 + 1, n)
    elif tree_name == "E3_MA5_BREAK":
        k = b0 + 1
        while k < n - 1 and (k - b0) < max_hold:
            if np.isfinite(ma5[k]) and float(adj_c[k]) < float(ma5[k]):
                break
            k += 1
        ex_k, ex_px, ex_hh, rsn = _defer_close(opens, highs, pcs, closes, is_dt, mkt, k, n)
        rsn = f"MA5_{rsn}"
    elif tree_name == "E5_SPIKE_TP7_SL6":
        k = b0 + 1
        while k < n:
            qfk = float(qfs[k]) if float(qfs[k]) > 0 else 1.0
            op_ret_b = (float(opens[k]) / qfk) / buy_adj - 1.0
            hi_ret_b = (float(highs[k]) / qfk) / buy_adj - 1.0
            cl_ret_b = (float(adj_c[k]) / buy_adj) - 1.0
            if not _is_dt_locked_open(opens, highs, pcs, mkt, k):
                if op_ret_b >= tp_pct or op_ret_b <= sl_pct:
                    ex_k, ex_px, ex_hh, rsn = k, float(opens[k]), 925, "Open_TPSL"
                    break
                if hi_ret_b >= tp_pct:
                    tp_raw = min(buy_adj * (1.0 + tp_pct) * qfk, _zt_px(float(pcs[k]), mkt))
                    ex_k, ex_px, ex_hh, rsn = k, max(float(opens[k]), tp_raw), 1100, "Intra_TP"
                    break
            if cl_ret_b <= sl_pct or (k - b0) >= min(max_hold, 5) or k >= n - 1:
                ex_k, ex_px, ex_hh, rsn = _defer_close(opens, highs, pcs, closes, is_dt, mkt, k, n)
                rsn = f"SL_or_Max_{rsn}"
                break
            k += 1
    elif tree_name == "E6_ZT_RIDE_SL6":
        k = b0 + 1
        while k < n:
            qfk = float(qfs[k]) if float(qfs[k]) > 0 else 1.0
            op_ret_b = (float(opens[k]) / qfk) / buy_adj - 1.0
            if (not _is_dt_locked_open(opens, highs, pcs, mkt, k)) and op_ret_b <= sl_pct:
                ex_k, ex_px, ex_hh, rsn = k, float(opens[k]), 925, "Open_SL"
                break
            if bool(is_zt[k]) and (k - b0) < max_hold and k < n - 1:
                k += 1
                continue
            ex_k, ex_px, ex_hh, rsn = _defer_close(opens, highs, pcs, closes, is_dt, mkt, k, n)
            rsn = f"ZT_SL_{rsn}"
            break
    else:
        raise ValueError(f"Unknown exit tree: {tree_name}")

    qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(dts, adj_c, b0 + (1 if entry_close else 0), ex_k, buy_adj, ex_adj, fee_rt)
    return {"ok": True, "exit_date": str(dts[ex_k])[:10], "exit_hhmm": ex_hh, "net_ret": float(nr), "mtm": segs, "reason": rsn}

