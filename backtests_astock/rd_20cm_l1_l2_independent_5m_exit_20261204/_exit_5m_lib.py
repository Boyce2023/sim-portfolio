#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_exit_5m_lib.py — Strictly causal 5m intraday exit simulator for L2_Inst and L1_LowOpen."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def build_5m_map(pq_path: Path) -> dict[tuple[str, str], np.ndarray]:
    """Load 5m bars into {(c6, dt): ndarray[hhmm, open, high, low, close, vol, amt]}."""
    df = pd.read_parquet(pq_path).sort_values(["c6", "dt", "hhmm_int"], kind="mergesort")
    cols = ["hhmm_int", "open", "high", "low", "close", "volume", "amount"]
    arr_all = df[cols].to_numpy(np.float64)
    c6s = df["c6"].astype(str).str.zfill(6).to_numpy()
    dts = df["dt"].astype(str).str[:10].to_numpy()
    mp: dict[tuple[str, str], np.ndarray] = {}
    n = len(df)
    i = 0
    while i < n:
        c, d = c6s[i], dts[i]
        j = i + 1
        while j < n and c6s[j] == c and dts[j] == d:
            j += 1
        mp[(c, d)] = arr_all[i:j]
        i = j
    return mp


def _finish_eod(
    dc: dict[str, Any],
    b0: int,
    sell_k: int,
    buy_adj: float,
    fee: float,
) -> tuple[str, int, float, list[list[Any]]]:
    n = len(dc["dates"])
    kd = min(sell_k, n - 1)
    while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
        kd += 1
    if kd > sell_k and not bool(dc["is_yizi_dt"][kd]):
        s_px, s_hhmm = float(dc["ao"][kd]), 925
    else:
        s_px, s_hhmm = float(dc["ac"][kd]), 1500
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, kd + 1):
        dt_s = dc["dates"][tk]
        if tk < kd:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((s_px * (1.0 - fee)) / prev_adj)])
    nr = (s_px / buy_adj) * (1.0 - fee) - 1.0
    return dc["dates"][kd], int(s_hhmm), float(nr), pairs


def _finish_intraday(
    dc: dict[str, Any],
    b0: int,
    k: int,
    buy_adj: float,
    sell_raw: float,
    sell_hhmm: int,
    fee: float,
) -> tuple[str, int, float, list[list[Any]]]:
    s_adj = float(sell_raw) * float(dc["adjf"][k])
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, k + 1):
        dt_s = dc["dates"][tk]
        if tk < k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((s_adj * (1.0 - fee)) / prev_adj)])
    nr = (s_adj / buy_adj) * (1.0 - fee) - 1.0
    return dc["dates"][k], int(sell_hhmm), float(nr), pairs


def sim_5m_exit_one(
    c6: str,
    dc: dict[str, Any],
    bd: str,
    bars_map: dict[tuple[str, str], np.ndarray],
    spec: dict[str, Any],
    fee: float = 0.0030,
    fill_mode: str = "next_open",  # "next_open" | "bar_close"
) -> dict[str, Any]:
    """Strictly causal 5m intraday exit simulator (bar[t] trigger -> bar[t+1] open or bar[t] close)."""
    if dc is None or bd not in dc["d2i"]:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": np.nan, "mtm": [], "trig_rule": "na"}
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    buy_adj = float(dc["ao"][b0])
    if not np.isfinite(buy_adj) or buy_adj <= 0 or b0 + 1 >= n:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": np.nan, "mtm": [], "trig_rule": "na"}

    d1_zt = bool(dc["is_zt"][b0])
    mode = spec.get("mode", "E0")
    max_hold = int(spec.get("max_hold", 10))

    # Determine holding sequence: if D1 ZT, ride until first non-ZT day (checking 5m on each day); else T+1 only
    for k in range(b0 + 1, min(n, b0 + max_hold + 1)):
        d_k = dc["dates"][k]
        pre_k = float(dc["close"][k - 1])
        d_open = float(dc["open"][k])
        zt_px = np.floor(pre_k * 1.20 * 100.0 + 0.5) / 100.0
        dt_px = np.floor(pre_k * 0.80 * 100.0 + 0.5) / 100.0

        # Intraday 5m rules apply if mode != "E0" and not locked yizi limit-down
        if mode != "E0" and (not bool(dc["is_yizi_dt"][k])) and pre_k > 0:
            arr = bars_map.get((c6, d_k))
            if arr is None:
                arr = spec.get("_fallback_bars_fn", lambda *_: None)(d_k)
            if arr is not None and len(arr) >= 2 and d_open > 0:
                if arr[0, 1] > 0 and abs(arr[0, 1] / d_open - 1.0) > 0.02:
                    sc = d_open / arr[0, 1]
                    arr = arr.copy()
                    arr[:, 1:5] *= sc
                    arr[:, 6] *= sc
                cum_vol = 0.0
                cum_amt = 0.0
                peak_px = 0.0
                morn_high = 0.0
                aft_high = 0.0
                sealed_ever = False
                morn_peak_1030 = -1.0
                sealed_by_1030 = False

                last_b = len(arr) - 1 if fill_mode == "next_open" else len(arr)
                for b in range(len(arr)):
                    hh = int(arr[b, 0])
                    b_hi = float(arr[b, 2])
                    b_cl = float(arr[b, 4])
                    b_vol = float(arr[b, 5])
                    b_amt = float(arr[b, 6])
                    cum_vol += b_vol
                    cum_amt += b_amt
                    vwap_b = (cum_amt / cum_vol) if cum_vol > 0 else b_cl
                    if b_hi > peak_px:
                        peak_px = b_hi
                    if hh <= 1130 and b_hi > morn_high:
                        morn_high = b_hi
                    if hh >= 1300 and b_hi > aft_high:
                        aft_high = b_hi
                    is_bar_zt = b_cl >= (zt_px - 0.011)
                    if is_bar_zt:
                        sealed_ever = True
                    if hh <= int(spec.get("e3_by_hhmm", 1030)):
                        morn_peak_1030 = max(morn_peak_1030, peak_px / pre_k - 1.0)
                        if is_bar_zt:
                            sealed_by_1030 = True

                    if b >= last_b:
                        break
                    cur_vs_pre = b_cl / pre_k - 1.0
                    peak_vs_pre = peak_px / pre_k - 1.0
                    not_cur_zt = not is_bar_zt
                    trig_name = ""

                    # Evaluate E1: TrailProfit_VWAP
                    if spec.get("use_e1", False):
                        e1_hh = int(spec.get("e1_min_hhmm", 1005))
                        e1_pk = float(spec.get("e1_peak_thr", 0.08))
                        e1_dd = float(spec.get("e1_dd_pp", 0.035))
                        e1_vb = float(spec.get("e1_vwap_buf", 0.0))
                        e1_ns = bool(spec.get("e1_never_sealed", False))
                        zt_ok = (not sealed_ever) if e1_ns else not_cur_zt
                        if (hh >= e1_hh) and zt_ok and (peak_vs_pre >= e1_pk) and ((peak_vs_pre - cur_vs_pre) >= e1_dd) and (b_cl < vwap_b * (1.0 - e1_vb)):
                            trig_name = "E1_TrailVWAP"

                    # Evaluate E2: WeakAfternoon_VWAP
                    if (not trig_name) and spec.get("use_e2", False):
                        e2_hh = int(spec.get("e2_min_hhmm", 1330))
                        e2_neg = float(spec.get("e2_neg_thr", 0.0))
                        if (hh >= e2_hh) and not_cur_zt and (cur_vs_pre < e2_neg) and (b_cl < vwap_b) and (morn_high > 0) and (aft_high <= morn_high):
                            trig_name = "E2_WeakAft"

                    # Evaluate E3: MorningSurge_NoSeal
                    if (not trig_name) and spec.get("use_e3", False):
                        e3_by = int(spec.get("e3_by_hhmm", 1030))
                        e3_end = int(spec.get("e3_end_hhmm", 1500))
                        e3_pk = float(spec.get("e3_peak_thr", 0.10))
                        e3_vd = float(spec.get("e3_vwap_drop_pp", 0.04))
                        e3_ns = bool(spec.get("e3_never_sealed", False))
                        e3_mode = spec.get("e3_drop_mode", "below_vwap")
                        zt_ok3 = (not sealed_by_1030 and not_cur_zt) if e3_ns else not_cur_zt
                        in_win = (hh >= e3_by) and (hh <= e3_end)
                        if in_win and zt_ok3 and (morn_peak_1030 >= e3_pk):
                            vwap_drop = (vwap_b - b_cl) / pre_k
                            pk_drop = peak_vs_pre - cur_vs_pre
                            hit_drop = (vwap_drop >= e3_vd) if e3_mode == "below_vwap" else ((pk_drop >= e3_vd) and (b_cl < vwap_b))
                            if hit_drop:
                                trig_name = "E3_MornSurge"

                    if trig_name:
                        if fill_mode == "next_open":
                            nxt_open = float(arr[b + 1, 1])
                            nxt_hi = float(arr[b + 1, 2])
                            nxt_hh = int(arr[b + 1, 0])
                            if nxt_hi > dt_px + 0.011 or nxt_open > dt_px + 0.011:
                                ed, eh, nr, pairs = _finish_intraday(dc, b0, k, buy_adj, nxt_open, nxt_hh, fee)
                                return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs, "trig_rule": trig_name}
                        else:
                            if b_hi > dt_px + 0.011 or b_cl > dt_px + 0.011:
                                ed, eh, nr, pairs = _finish_intraday(dc, b0, k, buy_adj, b_cl, hh, fee)
                                return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs, "trig_rule": trig_name}

        # End of day k: E0 rule -> if D1 ZT and day k is ZT, continue riding; else exit at close
        if d1_zt and bool(dc["is_zt"][k]) and (k - b0) < max_hold and (k + 1) < n:
            continue
        ed, eh, nr, pairs = _finish_eod(dc, b0, k, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs, "trig_rule": "E0_EOD"}

    ed, eh, nr, pairs = _finish_eod(dc, b0, min(n - 1, b0 + max_hold), buy_adj, fee)
    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs, "trig_rule": "E0_MaxHold"}
