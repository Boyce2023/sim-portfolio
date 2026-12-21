#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Core statistical, FIFO rotation, MDD, and HS300 excess evaluators."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def summarize_horizon(sub: pd.DataFrame, col: str, base_col: str | None, hs_col: str, slip_pct: float) -> dict[str, Any]:
    if sub.empty:
        return {"n": 0}
    r = sub[col].to_numpy(float) - slip_pct
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    ex_track = float((r - sub[base_col].to_numpy(float)).mean()) if base_col else 0.0
    ex_track_net = float((r - (sub[base_col].to_numpy(float) - slip_pct)).mean()) if base_col else 0.0
    ex_hs = float((r - sub[hs_col].to_numpy(float)).mean()) if hs_col in sub.columns else 0.0
    return {
        "n": int(len(r)), "mean": round(float(r.mean()), 2), "med": round(float(np.median(r)), 2),
        "wr%": round(float((r > 0).mean() * 100.0), 1), "plr": round(plr, 2),
        "ex_track_gross_pp": round(ex_track, 2), "ex_track_samecost_pp": round(ex_track_net, 2),
        "ex_hs300_pp": round(ex_hs, 2),
    }


def summarize_max15_tiers(sub: pd.DataFrame, slip_pct: float) -> dict[str, Any]:
    if sub.empty:
        return {"n": 0}
    r = sub["r_max15"].to_numpy(float) - slip_pct
    d = sub["peak_day15"].to_numpy(float)
    b = sub["base_r_max15"].to_numpy(float)
    n = len(r)
    return {
        "n": int(n), "mean": round(float(r.mean()), 2), "med": round(float(np.median(r)), 2),
        "day_mean": round(float(d.mean()), 1), "day_med": round(float(np.median(d)), 1),
        "ex_track_samecost_pp": round(float((r - (b - slip_pct)).mean()), 2),
        "dd15_mean": round(float(sub["dd15"].mean() - slip_pct), 2),
        "lt5%": round(float((r < 5.0).mean() * 100.0), 1),
        "b5_10%": round(float(((r >= 5.0) & (r < 10.0)).mean() * 100.0), 1),
        "ge10%": round(float((r >= 10.0).mean() * 100.0), 1),
    }


def _fifo_sim(day_df: pd.DataFrame, n_slots: int, ret_col: str, exit_col: str, slip_pct: float) -> pd.DataFrame:
    slots = [""] * n_slots
    picked = []
    for rec in day_df.sort_values("buy_date").to_dict("records"):
        bd, ed = str(rec["buy_date"]), str(rec[exit_col])
        free = [i for i, s_ed in enumerate(slots) if (not s_ed) or (bd > s_ed)]
        if not free:
            continue
        si = min(free, key=lambda i: slots[i])
        slots[si] = ed
        picked.append({**rec, "_slot": si, "_r": float(rec[ret_col]) - slip_pct})
    return pd.DataFrame(picked)


def eval_portfolio_d15(
    sub: pd.DataFrame, cal_w: list[str], hs_nav_map: dict[str, float], ret_col: str, exit_col: str, slip_pct: float
) -> dict[str, Any]:
    if sub.empty or not cal_w:
        return {"dew_n": 0, "s1_n": 0, "s2_n": 0}
    hs_bh = (hs_nav_map[cal_w[-1]] / hs_nav_map[cal_w[0]] - 1.0) * 100.0

    # Aggregate same buy_date signals equally (for all_top3 -> 1 daily basket)
    day_df = sub.groupby(["trade_date", "buy_date"], as_index=False).agg({
        ret_col: "mean", exit_col: "max", "base_r_live": "mean", "base_r_d15": "mean", "base_r_d5": "mean"
    })
    r_dew = day_df[ret_col].to_numpy(float) - slip_pct
    dew_nav = (float(np.prod(1.0 + np.clip(r_dew / 100.0, -0.95, 5.0))) - 1.0) * 100.0

    def _slot_stats(n_slots: int) -> dict[str, Any]:
        p = _fifo_sim(day_df, n_slots, ret_col, exit_col, slip_pct)
        if p.empty:
            return {"n": 0, "nav%": 0.0, "mdd%": 0.0, "net_hs300_pp": round(-hs_bh, 2), "wr%": 0.0, "plr": 0.0}
        # Track slot-wise equity over calendar dates
        eq_slots = [1.0] * n_slots
        d2idx = {d: i for i, d in enumerate(cal_w)}
        slot_ev = {s: {} for s in range(n_slots)}
        for rec in p.to_dict("records"):
            slot_ev[rec["_slot"]][rec[exit_col]] = slot_ev[rec["_slot"]].get(rec[exit_col], 1.0) * max(0.05, 1.0 + rec["_r"] / 100.0)
        curve = np.ones(len(cal_w), dtype=float)
        for i, d in enumerate(cal_w):
            for s in range(n_slots):
                if d in slot_ev[s]:
                    eq_slots[s] *= slot_ev[s][d]
            curve[i] = sum(eq_slots) / n_slots
        pk = np.maximum.accumulate(curve)
        mdd = float(np.min(curve / pk - 1.0) * 100.0)
        nav_pct = (curve[-1] - 1.0) * 100.0
        rs = p["_r"].to_numpy(float)
        w, l = rs[rs > 0], rs[rs <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
        return {
            "n": int(len(p)), "nav%": round(nav_pct, 2), "mdd%": round(mdd, 2),
            "net_hs300_pp": round(nav_pct - hs_bh, 2),
            "wr%": round(float((rs > 0).mean() * 100.0), 1), "plr": round(plr, 2),
        }

    s1, s2 = _slot_stats(1), _slot_stats(2)
    return {
        "hs300_bh%": round(hs_bh, 2), "dew_days": int(len(r_dew)),
        "dew_avg%": round(float(r_dew.mean()), 2), "dew_nav%": round(dew_nav, 2),
        "s1": s1, "s2": s2,
    }
