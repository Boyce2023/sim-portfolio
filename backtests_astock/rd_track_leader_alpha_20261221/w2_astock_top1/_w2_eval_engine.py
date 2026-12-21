#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_eval_engine.py — Exact T+1 open basket forward NAV, 3 exits, 0/120bps, D15 metrics."""
from __future__ import annotations

import statistics
from typing import Any
import numpy as np
import pandas as pd


def eval_basket_forward(ctx: dict[str, Any], ti_sig: int, js: np.ndarray, avail_days: int) -> dict[str, Any] | None:
    """Evaluate T+1 open-buyable basket (stock(s) or sector) over max 15 trading days."""
    if avail_days < 1 or len(js) == 0:
        return None
    bm = ctx["buyable_m"][ti_sig + 1, js]
    b_js = js[bm]
    if len(b_js) == 0:
        return None
    H = min(15, avail_days)
    nav = np.empty((H, len(b_js)), dtype=np.float64)
    nav[0, :] = 1.0 + ctx["intra_m"][ti_sig + 1, b_js]
    for h in range(1, H):
        rs = np.where(np.isfinite(ctx["ret_m"][ti_sig + 1 + h, b_js]), ctx["ret_m"][ti_sig + 1 + h, b_js], 0.0)
        nav[h, :] = nav[h - 1, :] * (1.0 + rs)
    bnav = nav.mean(axis=1)
    live_h = H - 1
    for h in range(5, H):
        if (bnav[h] < np.mean(bnav[h - 4 : h + 1])) and (bnav[h - 1] < np.mean(bnav[h - 5 : h])):
            live_h = h
            break
    hs = ctx["hs300_arr"]
    p0 = hs[ti_sig]
    def _hs_ret(h_idx: int) -> float:
        p1 = hs[ti_sig + 1 + h_idx]
        return float((p1 / p0 - 1.0) * 100.0) if (np.isfinite(p0) and np.isfinite(p1) and p0 > 0) else np.nan

    res: dict[str, Any] = {
        "n_buy": int(len(b_js)),
        "avail": int(avail_days),
        "live_h": int(live_h + 1),
        "live_exit_ti": int(ti_sig + 1 + live_h),
        "live_r0": float((bnav[live_h] - 1.0) * 100.0),
        "live_hs300": _hs_ret(live_h),
        "max15_r0": float((np.max(bnav[:15]) - 1.0) * 100.0) if H >= 15 else np.nan,
        "peak_d15": int(np.argmax(bnav[:15]) + 1) if H >= 15 else np.nan,
        "dd15": float((np.min(bnav[:15]) - 1.0) * 100.0) if H >= 15 else np.nan,
        "max15_hs300": _hs_ret(int(np.argmax(bnav[:15]))) if H >= 15 else np.nan,
    }
    for k in (3, 5, 10, 15):
        res[f"d{k}_r0"] = float((bnav[k - 1] - 1.0) * 100.0) if H >= k else np.nan
        res[f"d{k}_hs300"] = _hs_ret(k - 1) if H >= k else np.nan
        res[f"d{k}_exit_ti"] = int(ti_sig + k) if H >= k else np.nan
    return res


def apply_cost_pct(r0_pct: float, cost_bps: float) -> float:
    if not np.isfinite(r0_pct):
        return np.nan
    return ((1.0 + r0_pct / 100.0) * (1.0 - cost_bps / 10000.0) - 1.0) * 100.0


def simulate_rotation(records: list[dict[str, Any]], ret_col: str, exit_ti_col: str, cost_bps: float, slots: int = 1) -> dict[str, Any]:
    """Single-slot or dual-slot non-overlapping rotation simulation."""
    if not records:
        return {"n": 0, "nav": 1.0, "mdd": 0.0, "hs300_ret": 0.0, "ex_hs300_pp": 0.0}
    ordered = sorted(records, key=lambda x: x["ti_sig"])
    free_ti = [-1] * slots
    slot_nav = [1.0] * slots
    eq_curve = [1.0]
    taken = 0
    for r in ordered:
        r_raw = r[ret_col]
        if not np.isfinite(r_raw):
            continue
        ti_buy = r["ti_sig"] + 1
        elig = [s for s in range(slots) if free_ti[s] < ti_buy]
        if not elig:
            continue
        s = min(elig, key=lambda k: free_ti[k])
        r_net = apply_cost_pct(r_raw, cost_bps) / 100.0
        slot_nav[s] *= (1.0 + r_net)
        free_ti[s] = int(r[exit_ti_col])
        taken += 1
        eq_curve.append(float(np.mean(slot_nav)))
    arr = np.array(eq_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(arr)
    mdd = float(np.min(arr / peaks - 1.0) * 100.0)
    final_nav = float(np.mean(slot_nav))
    hs0 = ordered[0]["hs300_p0"]
    hs1 = ordered[-1]["hs300_p_end"]
    hs_ret = float((hs1 / hs0 - 1.0) * 100.0) if (np.isfinite(hs0) and np.isfinite(hs1) and hs0 > 0) else np.nan
    return {
        "n": taken,
        "nav": round(final_nav, 4),
        "ret_pct": round((final_nav - 1.0) * 100.0, 2),
        "mdd": round(mdd, 2),
        "hs300_ret": round(hs_ret, 2) if np.isfinite(hs_ret) else np.nan,
        "ex_hs300_pp": round((final_nav - 1.0) * 100.0 - hs_ret, 2) if np.isfinite(hs_ret) else np.nan,
    }
