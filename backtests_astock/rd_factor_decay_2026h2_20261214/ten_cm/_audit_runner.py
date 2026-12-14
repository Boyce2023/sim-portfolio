#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_runner.py — Dimension A, Dimension B (LOO + stripTop1 + equal-N) & 4-tier classifier."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

import _decay_common as dc  # noqa: E402


def classify_dim_a_masks(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (good_mask, bad_mask, split_rule) in factor's intended direction."""
    vmin, vmax = float(np.min(v)), float(np.max(v))
    if vmin == 0.0 and vmax == 0.0:
        f = np.zeros(len(v), dtype=bool)
        return f, f, "DEAD_ZERO"
    if vmin >= 0.0 and vmax > 0.0:
        if float(np.mean(v > 0.0)) > 0.90:
            return v >= vmax, v < vmax, f">={vmax:g} vs <{vmax:g}"
        return v > 0.0, v <= 0.0, ">0 vs <=0"
    if vmax <= 0.0 and vmin < 0.0:
        return v >= 0.0, v < 0.0, "==0 vs <0"
    # Bipolar
    if float(np.mean(v > 0.0)) > 0.85:
        if 0.15 <= float(np.mean(v >= vmax)) <= 0.85:
            return v >= vmax, v < vmax, f">={vmax:g} vs <{vmax:g}"
        return v > 0.0, v <= 0.0, ">0 vs <=0"
    if float(np.mean(v > 0.0)) >= 0.15:
        return v > 0.0, v <= 0.0, ">0 vs <=0"
    return v >= 0.0, v < 0.0, ">=0 vs <0"


def run_dim_a_for_strategy(
    strat: str, df_pool: pd.DataFrame, atom_cols: list[str],
    dt_col: str = "dt", ret_col: str = "net_ret_080",
    extra_gates: list[tuple[str, pd.DataFrame, np.ndarray, np.ndarray, str, str]] | None = None,
) -> dict[str, Any]:
    """Compute Dimension A mother-pool stats for all atom factors and optional pre-gate checks."""
    out: dict[str, Any] = {}
    for col in atom_cols:
        v = df_pool[col].fillna(0.0).to_numpy(float)
        gm, bm, rule = classify_dim_a_masks(v)
        stats = dc.dim_a_group_stats(df_pool, gm, bm, dt_col=dt_col, ret_col=ret_col)
        out[col] = {"kind": "atom", "split_rule": rule, "min": round(float(np.min(v)), 2),
                    "max": round(float(np.max(v)), 2), "periods": stats}
    if extra_gates:
        for gname, gdf, gm, bm, rule, gdt in extra_gates:
            stats = dc.dim_a_group_stats(gdf, gm, bm, dt_col=gdt, ret_col=ret_col)
            out[gname] = {"kind": "gate", "split_rule": rule, "min": 0.0, "max": 1.0, "periods": stats}
    return out


def summarize_dim_b_pair(ev_base: dict[str, Any], ev_var: dict[str, Any], ev_eq: dict[str, Any] | None = None,
                         eq_thr_off: float = 0.0) -> dict[str, Any]:
    """Summarize LOO ablation vs baseline across all 7 windows with diff avg, stripTop1 & equal-N."""
    bt, vt = ev_base["_picked"], ev_var["_picked"]
    periods: dict[str, Any] = {}
    for ep, lo, hi in dc.WINDOWS:
        bm, vm = ev_base[ep], ev_var[ep]
        b_sub = bt[(bt["dt"] >= lo) & (bt["dt"] <= hi)] if not bt.empty else bt
        v_sub = vt[(vt["dt"] >= lo) & (vt["dt"] <= hi)] if not vt.empty else vt
        bk = {(str(r.dt), str(r.c6)): float(r.net_ret_080) for r in b_sub.itertuples(index=False)} if not b_sub.empty else {}
        vk = {(str(r.dt), str(r.c6)): float(r.net_ret_080) for r in v_sub.itertuples(index=False)} if not v_sub.empty else {}
        dropped = [bk[k] for k in bk if k not in vk]
        added = [vk[k] for k in vk if k not in bk]

        d_nav_pct = (vm["nav80"] / max(bm["nav80"], 1e-8) - 1.0) * 100.0
        st1_nav_pct = (vm["stripTop1_nav80"] / max(bm["stripTop1_nav80"], 1e-8) - 1.0) * 100.0

        # Check diff stripTop1: strip single best added (if var>base) or best dropped (if var<base)
        if d_nav_pct > 0 and added:
            max_add = max(added)
            v_ex = vm["nav80"] / max(1.0 + max_add, 1e-8) if max_add > 0 else vm["nav80"]
            diff_st1_pct = (v_ex / max(bm["nav80"], 1e-8) - 1.0) * 100.0
        elif d_nav_pct < 0 and dropped:
            max_drp = max(dropped)
            b_ex = bm["nav80"] / max(1.0 + max_drp, 1e-8) if max_drp > 0 else bm["nav80"]
            diff_st1_pct = (vm["nav80"] / max(b_ex, 1e-8) - 1.0) * 100.0
        else:
            diff_st1_pct = d_nav_pct

        row = {
            "base_n": bm["n"], "var_n": vm["n"],
            "d_nav80_pct": round(d_nav_pct, 2),
            "var_nav80": vm["nav80"], "base_nav80": bm["nav80"],
            "d_wr_pp": round(vm["wr80"] - bm["wr80"], 2),
            "d_bl7_pp": round(vm["bl7"] - bm["bl7"], 2),
            "d_dew_pp": round(vm["dew_avg80"] - bm["dew_avg80"], 2),
            "drop_n": len(dropped), "add_n": len(added), "diff_n": len(dropped) + len(added),
            "drop_avg80": round(float(np.mean(dropped) * 100.0), 2) if dropped else None,
            "add_avg80": round(float(np.mean(added) * 100.0), 2) if added else None,
            "st1_d_nav80_pct": round(st1_nav_pct, 2),
            "diff_st1_d_nav80_pct": round(diff_st1_pct, 2),
        }
        if ev_eq is not None and ep in ev_eq:
            em = ev_eq[ep]
            row["eqN_n"] = em["n"]
            row["eqN_nav80"] = em["nav80"]
            row["eqN_d_nav80_pct"] = round((em["nav80"] / max(bm["nav80"], 1e-8) - 1.0) * 100.0, 2)
            row["eqN_d_wr_pp"] = round(em["wr80"] - bm["wr80"], 2)
            row["eqN_d_dew_pp"] = round(em["dew_avg80"] - bm["dew_avg80"], 2)
            row["eqN_thr_off"] = round(eq_thr_off, 2)
        periods[ep] = row
    return periods


def calibrate_equal_n(
    n_base: int, n_var: int, eval_fn: Callable[[float], dict[str, Any]],
    lo: float = -35.0, hi: float = 35.0,
) -> tuple[dict[str, Any] | None, float]:
    """Binary-search thr_off so 5Y triggered N matches n_base as closely as possible."""
    if n_var == n_base:
        return None, 0.0
    # Higher thr -> lower N (monotone decreasing)
    a, b = (lo, 0.0) if n_var < n_base else (0.0, hi)
    best_off, best_ev, best_gap = 0.0, None, abs(n_var - n_base)
    for _ in range(11):
        mid = 0.5 * (a + b)
        ev = eval_fn(mid)
        nm = ev["P0_5Y"]["n"]
        gap = abs(nm - n_base)
        if gap < best_gap or (gap == best_gap and abs(mid) < abs(best_off)):
            best_gap, best_off, best_ev = gap, mid, ev
        if nm == n_base:
            break
        if nm > n_base:
            a = mid
        else:
            b = mid
    return best_ev, best_off
