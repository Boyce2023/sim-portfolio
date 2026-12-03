#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_pool.py
Candidate extraction & V2 SC_B_20CM baseline scoring for 20cm Catchup 10-Round Marathon.
Time window strictly >= 2020-08-24 (ChiNext 20cm registration era).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from e3r10_exits import simulate_exit


def is_tox_reg_blocked(d: dict[str, Any], ti: int, c6: str, buy_mode: str = "EOD") -> bool:
    """Strictly causal 90d toxic notice and 10d regulatory inquiry shield."""
    dt_s = str(d["dates"][ti])
    cutoff_ts = f"{dt_s} 14:45:00" if buy_mode == "EOD" else f"{dt_s} 09:25:00"
    d90 = f"{d['dates'][max(0, ti - 90)]} 00:00:00"
    d10 = f"{d['dates'][max(0, ti - 10)]} 00:00:00"

    t_arr = d["tox_dt_by_code"].get(c6)
    if t_arr is not None and len(t_arr):
        if int(np.searchsorted(t_arr, cutoff_ts, side="left")) > int(np.searchsorted(t_arr, d90, side="left")):
            return True

    r_arr = d["reg_dt_by_code"].get(c6)
    if r_arr is not None and len(r_arr):
        if int(np.searchsorted(r_arr, cutoff_ts, side="left")) > int(np.searchsorted(r_arr, d10, side="left")):
            return True
    return False


def pick_best_active_theme(d: dict[str, Any], ti: int, j: int, wide: bool = False) -> tuple[int, dict[str, Any]] | None:
    """Find stock j's strongest linked canonical theme strictly PIT (avail < ti)."""
    av = d["theme_avail_ti"][j]
    linked_ks = np.flatnonzero(av < ti)
    if len(linked_ks) == 0:
        return None
    best_k = -1
    best_score = -1e9
    for k in linked_ks:
        rk5 = float(d["th_rk_r5"][ti, k])
        rk3 = float(d["th_rk_r3"][ti, k])
        zt3 = int(d["th_zt_3d"][ti, k])
        drg_s = int(d["th_dragon_streak"][ti, k])
        drg_hr = float(d["th_dragon_min_hr10"][ti, k])
        w2 = bool(d["th_dragon_wave2"][ti, k])
        if wide:
            if not (rk5 >= 0.65 or rk3 >= 0.70 or zt3 >= 2):
                continue
        else:
            if not (rk5 >= 0.70 or rk3 >= 0.75 or zt3 >= 3):
                continue
        sc = rk5 * 2.0 + rk3 * 1.5 + zt3 * 0.25 + drg_s * 0.5 + (1.0 if w2 else 0.0) + (1.0 if drg_hr <= 25.0 else 0.0)
        if sc > best_score:
            best_score = sc
            best_k = int(k)
    if best_k < 0:
        return None

    c6 = str(d["codes"][j])
    th_name = d["themes"][best_k]
    mp = d["mainop_max_pct"].get((c6, th_name))
    mainop_pct = float(mp[1]) if (mp and mp[0] <= ti) else 0.0

    info = {
        "theme": th_name,
        "theme_k": best_k,
        "n_linked_themes": int(len(linked_ks)),
        "src_mask": int(d["theme_src_mask"][j, best_k]),
        "mainop_pct": mainop_pct,
        "th_rk_r1": float(d["th_rk_r1"][ti, best_k]),
        "th_rk_r3": float(d["th_rk_r3"][ti, best_k]),
        "th_rk_r5": float(d["th_rk_r5"][ti, best_k]),
        "th_rk_r10": float(d["th_rk_r10"][ti, best_k]),
        "th_ew_r3": float(d["th_ew_r3"][ti, best_k]) if np.isfinite(d["th_ew_r3"][ti, best_k]) else 0.0,
        "th_ew_r5": float(d["th_ew_r5"][ti, best_k]) if np.isfinite(d["th_ew_r5"][ti, best_k]) else 0.0,
        "th_zt_cnt": int(d["th_zt_cnt"][ti, best_k]),
        "th_zt_3d": int(d["th_zt_3d"][ti, best_k]),
        "th_zt_5d": int(d["th_zt_5d"][ti, best_k]),
        "th_hot_days_5d": int(d["th_hot_days_5d"][ti, best_k]),
        "th_hot_streak": int(d["th_hot_streak"][ti, best_k]),
        "th_dragon_streak": int(d["th_dragon_streak"][ti, best_k]),
        "th_dragon_r10": float(d["th_dragon_r10"][ti, best_k]),
        "th_dragon_r20": float(d["th_dragon_r20"][ti, best_k]),
        "th_dragon_min_hr10": float(d["th_dragon_min_hr10"][ti, best_k]),
        "th_dragon_yizi": bool(d["th_dragon_yizi"][ti, best_k]),
        "th_dragon_wave2": bool(d["th_dragon_wave2"][ti, best_k]),
        "th_dragon_break": bool(d["th_dragon_break"][ti, best_k]),
        "th_bj_peer_up": bool(d["th_bj_peer_up"][ti, best_k]),
        "th_c20_peer_zt": bool(d["th_c20_peer_zt"][ti, best_k]),
        "th_heat_z20": float(d["th_heat_z20"][ti, best_k]),
    }
    return best_k, info


def build_base_row(d: dict[str, Any], ti: int, j: int, th_info: dict[str, Any]) -> dict[str, Any]:
    ac = d["adj_close_ff"]
    r5_prev = float(ac[ti - 1, j] / ac[ti - 6, j] - 1.0) if ti >= 6 and ac[ti - 6, j] > 0 else 0.0
    r10_prev = float(ac[ti - 1, j] / ac[ti - 11, j] - 1.0) if ti >= 11 and ac[ti - 11, j] > 0 else 0.0
    r5_sig = float(d["r5"][ti, j]) if np.isfinite(d["r5"][ti, j]) else 0.0
    r10_sig = float(d["r10"][ti, j]) if np.isfinite(d["r10"][ti, j]) else 0.0
    zt_prev5 = int(np.sum(d["is_zt"][max(0, ti - 5) : ti, j]))

    row = {
        "sig_ti": ti,
        "sig_date": str(d["dates"][ti]),
        "buy_ti": ti,
        "buy_date": str(d["dates"][ti]),
        "buy_mode": "EOD",
        "entry_type": "20CM_CATCHUP_EOD",
        "j": j,
        "code": str(d["codes"][j]),
        "ticker": str(d["tickers"][j]),
        "board_id": int(d["board_id"][j]),
        "float_mv_yi": round(float(d["float_mv"][ti, j]), 2),
        "cand_amt_wan": round(float(d["amt"][ti, j]) / 1e4, 1),
        "amt_ma5_wan": round(float(d["amt_ma5"][ti, j]) / 1e4, 1) if np.isfinite(d["amt_ma5"][ti, j]) else 0.0,
        "turn_pct": round(float(d["turn"][ti, j]) * 100.0, 2) if np.isfinite(d["turn"][ti, j]) else 0.0,
        "ret1_sig": round(float(d["ret1"][ti, j]), 4),
        "open_gap_buy": round(float(d["open_gap"][ti, j]), 4) if np.isfinite(d["open_gap"][ti, j]) else 0.0,
        "r5_prev": round(r5_prev, 4),
        "r10_prev": round(r10_prev, 4),
        "r5_sig": round(r5_sig, 4),
        "r10_sig": round(r10_sig, 4),
        "lag_vs_th5": round(r5_prev - th_info["th_ew_r5"], 4),
        "lag_vs_dragon10": round(r10_prev - th_info["th_dragon_r10"], 4),
        "pos20": round(float(d["pos20"][ti, j]), 3),
        "pos60": round(float(d["pos60"][ti, j]), 3),
        "pos120": round(float(d["pos120"][ti, j]), 3),
        "zt_prev5": zt_prev5,
        "zt_cnt_60d": int(d["zt_cnt_60d"][ti, j]),
        "vol_prev_ratio": round(float(d["vol_prev_ratio"][ti, j]), 2) if np.isfinite(d["vol_prev_ratio"][ti, j]) else 1.0,
        "vol_ma20_ratio": round(float(d["vol_ma20_ratio"][ti, j]), 2) if np.isfinite(d["vol_ma20_ratio"][ti, j]) else 1.0,
        "clv": round(float(d["clv"][ti, j]), 3),
        "upper_shadow": round(float(d["upper_shadow"][ti, j]), 3),
        "mkt_zt_tot": int(d["mkt_zt_tot"][ti]),
        "mkt_dt_tot": int(d["mkt_dt_tot"][ti]),
        "csi300_r5": round(float(d["csi300_r5"][ti]), 4),
        "bj_ew_r5": round(float(d["bj_ew_r5"][ti]), 4),
    }
    row.update(th_info)
    return row


def extract_v2_b2_pool(d: dict[str, Any], lo_date: str = "2020-08-24", hi_date: str = "2026-12-01") -> pd.DataFrame:
    """Exact V2 B2_IGNITE_EOD rules sliced to [lo_date, hi_date]."""
    c20_js = np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3))
    i_lo = int(np.searchsorted(d["dates"], lo_date, side="left"))
    i_hi = min(d["T"] - 1, int(np.searchsorted(d["dates"], hi_date, side="right")))
    rows = []
    for ti in range(i_lo, i_hi):
        is20_row = d["is_20_mat"][ti]
        for j in c20_js:
            if not is20_row[j] or not d["has_trade"][ti, j] or d["is_st"][ti, j] or d["days_listed"][ti, j] < 20:
                continue
            if d["close_raw"][ti, j] < 2.0 or d["is_zt"][ti, j] or d["is_locked_dt"][ti, j]:
                continue
            if float(d["amt"][ti, j]) / 1e4 < 3000.0:
                continue
            fmv = float(d["float_mv"][ti, j])
            if not (np.isfinite(fmv) and 5.0 <= fmv <= 90.0):
                continue
            r1 = float(d["ret1"][ti, j])
            if not (np.isfinite(r1) and 0.04 <= r1 <= 0.14):
                continue
            vm20 = float(d["vol_ma20_ratio"][ti, j]) if np.isfinite(d["vol_ma20_ratio"][ti, j]) else 1.0
            vp = float(d["vol_prev_ratio"][ti, j]) if np.isfinite(d["vol_prev_ratio"][ti, j]) else 1.0
            if not (vm20 >= 1.6 or vp >= 1.6):
                continue
            r5_prev = float(d["adj_close_ff"][ti - 1, j] / d["adj_close_ff"][ti - 6, j] - 1.0)
            zt_p5 = int(np.sum(d["is_zt"][max(0, ti - 5) : ti, j]))
            if r5_prev > 0.15 or zt_p5 > 0:
                continue
            pick = pick_best_active_theme(d, ti, int(j), wide=False)
            if pick is None:
                continue
            _, th_info = pick
            is_lead = (th_info["th_rk_r5"] >= 0.80 or th_info["th_rk_r3"] >= 0.82) and (th_info["th_zt_3d"] >= 3 or th_info["th_hot_days_5d"] >= 2)
            has_drag = (th_info["th_dragon_streak"] >= 3 or th_info["th_dragon_r10"] >= 0.45 or th_info["th_dragon_min_hr10"] <= 25.0 or th_info["th_dragon_wave2"])
            if not (is_lead and has_drag):
                continue
            c6 = str(d["codes"][j])
            if is_tox_reg_blocked(d, ti, c6, "EOD"):
                continue
            rec = build_base_row(d, ti, int(j), th_info)
            rec["v2_lead_drag"] = 1
            g, ex_i, rsn = simulate_exit(d, ti, int(j), "E0_V2_TP15_H5", "EOD")
            rec["g_V2_TP15"] = g
            rec["ex_V2_TP15"] = ex_i
            rec["rsn_V2_TP15"] = rsn
            rows.append(rec)
    return pd.DataFrame(rows)


def extract_wide_20cm_pool(d: dict[str, Any], lo_date: str = "2020-08-24", hi_date: str = "2026-12-01") -> pd.DataFrame:
    """
    Wide physical mother pool for 20cm catchup (minimal non-toxic gates, ZERO premature hard cuts):
    - board_id in {2, 3}, is_20_mat, has_trade, ~is_st, days_listed>=20, close>=2.0, ~is_zt, ~is_locked_dt
    - amt >= 2500w, float_mv in [5, 150] yi
    - prior 5d r5_prev <= 0.25, zt_prev5 == 0
    - ret1 in [-0.02, +0.198]
    - active theme (rk5 >= 0.65 or rk3 >= 0.70 or zt3 >= 2)
    - zero toxic/reg shield
    """
    c20_js = np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3))
    i_lo = int(np.searchsorted(d["dates"], lo_date, side="left"))
    i_hi = min(d["T"] - 1, int(np.searchsorted(d["dates"], hi_date, side="right")))
    rows = []
    for ti in range(i_lo, i_hi):
        is20_row = d["is_20_mat"][ti]
        for j in c20_js:
            if not is20_row[j] or not d["has_trade"][ti, j] or d["is_st"][ti, j] or d["days_listed"][ti, j] < 20:
                continue
            if d["close_raw"][ti, j] < 2.0 or d["is_zt"][ti, j] or d["is_locked_dt"][ti, j]:
                continue
            if float(d["amt"][ti, j]) / 1e4 < 2500.0:
                continue
            fmv = float(d["float_mv"][ti, j])
            if not (np.isfinite(fmv) and 5.0 <= fmv <= 150.0):
                continue
            r1 = float(d["ret1"][ti, j])
            if not (np.isfinite(r1) and -0.02 <= r1 <= 0.198):
                continue
            r5_prev = float(d["adj_close_ff"][ti - 1, j] / d["adj_close_ff"][ti - 6, j] - 1.0)
            zt_p5 = int(np.sum(d["is_zt"][max(0, ti - 5) : ti, j]))
            if r5_prev > 0.25 or zt_p5 > 0:
                continue
            pick = pick_best_active_theme(d, ti, int(j), wide=True)
            if pick is None:
                continue
            _, th_info = pick
            c6 = str(d["codes"][j])
            if is_tox_reg_blocked(d, ti, c6, "EOD"):
                continue
            rec = build_base_row(d, ti, int(j), th_info)
            is_lead = (th_info["th_rk_r5"] >= 0.80 or th_info["th_rk_r3"] >= 0.82) and (th_info["th_zt_3d"] >= 3 or th_info["th_hot_days_5d"] >= 2)
            has_drag = (th_info["th_dragon_streak"] >= 3 or th_info["th_dragon_r10"] >= 0.45 or th_info["th_dragon_min_hr10"] <= 25.0 or th_info["th_dragon_wave2"])
            rec["v2_lead_drag"] = int(is_lead and has_drag)
            rows.append(rec)
    return pd.DataFrame(rows)


def compute_v2_sc_b(df: pd.DataFrame) -> pd.DataFrame:
    """Exact V2 SC_B_20CM scorecard (for Round 1 baseline and Round 2-3 comparisons before Round 5 upgrade)."""
    x = df.copy()
    p1 = (
        np.where(x["d1_th_ew_r1"] >= 0.025, 8, np.where(x["d1_th_ew_r1"] >= 0.015, 5, np.where(x["d1_th_ew_r1"] >= 0.005, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0))))
        + np.where(x["d1_sw2_r1"] >= 0.025, 4, 0)
        + np.where(x["d1_th_hot_streak"] >= 3, 4, np.where(x["d1_th_hot_streak"] >= 2, 2, 0))
    )
    p2 = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 5, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < -0.03, 5, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 5, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
    )
    p4 = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 6, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 3, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    p5 = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d7_th_yz_org_3d"] >= 15000.0), 4, 0)
    )
    p6 = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 3, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 3, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
    )
    raw_int = np.clip(42 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    tie = 0.001 * np.clip(x["d1_th_ew_r1"] * 100.0 + x["d3_clv"], 0.0, 9.0)
    x["v2_sc_int"] = raw_int
    x["v2_score"] = raw_int.astype(float) + tie
    return x
