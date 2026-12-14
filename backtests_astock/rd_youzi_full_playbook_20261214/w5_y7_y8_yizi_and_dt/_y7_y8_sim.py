#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_y7_y8_sim.py — Strict PIT multi-exit simulator for Family Y7 (Yizi Reopen) and Y8 (Limit-Down Reversal)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
W5_DIR = ROOT / "sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w5_y7_y8_yizi_and_dt"
S5_CAL_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"

WINDOWS_Y = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def load_cal_c300() -> tuple[list[str], dict[str, float]]:
    s5 = pd.read_parquet(S5_CAL_PQ, columns=["date", "hs300_ret"])
    cal = s5["date"].astype(str).tolist()
    return cal, dict(zip(cal, s5["hs300_ret"].fillna(0.0).to_numpy(float)))


def load_panel_dict() -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(W5_DIR / "_cache_y7_y8_daily_panel.parquet").sort_values(["code6", "date"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        out[str(c6).zfill(6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "qfq": g["qfq_factor"].to_numpy(float),
            "adj_close": g["adj_close"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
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


def sim_y_exit(stk: dict[str, Any], buy_date: str, exit_mode: str, fee_rt: float = 0.0080) -> dict[str, Any]:
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n:
        return {"ok": False}
    qf0 = float(stk["qfq"][b0]) if float(stk["qfq"][b0]) > 0 else 1.0
    buy_px = float(stk["open"][b0])
    buy_adj = buy_px / qf0
    if buy_px <= 0 or buy_adj <= 0 or not np.isfinite(buy_adj):
        return {"ok": False}

    if exit_mode in ("T1_C", "T3_C", "T5_C"):
        h = int(exit_mode[1:-2])
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + h, n - 1))
        rsn = f"{exit_mode}_{rsn}"
    elif exit_mode == "E1_ZT":
        if not bool(stk["is_zt"][b0]):
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
            rsn = f"E1_D1_{rsn}"
        else:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 15 and bool(stk["is_zt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
            rsn = f"E1_ZT_{rsn}"
    else:
        raise ValueError(exit_mode)

    qfe = float(stk["qfq"][ex_k]) if float(stk["qfq"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    segs = [[stk["dates"][b0], float(stk["adj_close"][b0] / buy_adj)]]
    prev = float(stk["adj_close"][b0])
    for j in range(b0 + 1, ex_k):
        segs.append([stk["dates"][j], float(stk["adj_close"][j] / prev)])
        prev = float(stk["adj_close"][j])
    segs.append([stk["dates"][ex_k], float((ex_adj * (1.0 - fee_rt)) / prev)])
    return {
        "ok": True, "buy_date": buy_date, "buy_hhmm": 925, "buy_px": round(buy_px, 4),
        "exit_date": str(stk["dates"][ex_k])[:10], "exit_hhmm": ex_hh, "sell_px": round(ex_px, 4),
        "exit_reason": rsn, "hold_days": int(ex_k - b0), "gross_ret": float(gr),
        "net_ret_080": float((1.0 + gr) * (1.0 - fee_rt) - 1.0), "mtm_pairs_json": json.dumps(segs),
    }
