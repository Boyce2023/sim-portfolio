#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_v3_helpers.py — Truncation check, 50x perturbation, cliff, and V3 summary builder."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from _eval_v3 import eval_window_d15


def check_truncation_drift(
    pool_df: pd.DataFrame,
    panel: dict[str, Any],
    idx_maps: dict[str, dict[str, float]],
    rst_map: dict[str, tuple[list[str], list[str]]],
    sim_runner: Callable[[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]], pd.DataFrame],
    cal: list[str],
    c3: dict[str, float],
    n_slots: int,
) -> float:
    """Physically truncate all inputs <= 2024-12-31 and check settled trades (exit_date<=2024-12-31) diff."""
    t_full = sim_runner(pool_df, panel, idx_maps, rst_map)
    t_full_s = t_full[t_full["exit_date"] <= "2024-12-31"].copy()
    r_full = eval_window_d15(t_full_s, cal, c3, "2021-11-01", "2024-12-31", n_slots=n_slots)

    pool_tr = pool_df[pool_df["date"] <= "2024-12-31"].copy()
    panel_tr: dict[str, Any] = {}
    for c6, stk in panel.items():
        idx = [i for i, d in enumerate(stk["dates"]) if d <= "2024-12-31"]
        if not idx:
            continue
        k = idx[-1] + 1
        panel_tr[c6] = {
            "dates": stk["dates"][:k],
            "d2i": {d: i for i, d in enumerate(stk["dates"][:k])},
            "mkt": stk["mkt"],
            **{f: stk[f][:k] for f in ("open", "high", "low", "close", "pre_close", "qfq", "adj_close", "ret", "zt_px", "dt_px", "is_zt", "open_at_dt", "close_at_dt")},
        }
    t_tr = sim_runner(pool_tr, panel_tr, idx_maps, rst_map)
    t_tr_s = t_tr[t_tr["exit_date"] <= "2024-12-31"].copy()
    r_tr = eval_window_d15(t_tr_s, cal, c3, "2021-11-01", "2024-12-31", n_slots=n_slots)
    return float(abs(r_full["nav120"] - r_tr["nav120"]))


def run_plateau_and_perturbation(
    base_pool: pd.DataFrame,
    raw_oos_ew: float,
    mask_builder: Callable[[pd.DataFrame, dict[str, float]], pd.Series],
    base_params: dict[str, float],
    grid_1d: dict[str, list[float]],
    sim_runner: Callable[[pd.DataFrame], pd.DataFrame],
    cal: list[str],
    c3: dict[str, float],
    n_slots: int,
    oos_lo: str = "2025-01-01",
    oos_hi: str = "2026-12-11",
) -> dict[str, Any]:
    """Compute real 1D parameter cliffs and 50x joint +/-10% perturbation pass rate on OOS."""
    cliffs: list[float] = []
    grid_rows: list[dict[str, Any]] = []
    for pname, vals in grid_1d.items():
        means: list[float] = []
        for v in vals:
            par = {**base_params, pname: v}
            tdf = sim_runner(base_pool[mask_builder(base_pool, par)])
            ev = eval_window_d15(tdf, cal, c3, oos_lo, oos_hi, n_slots=n_slots)
            means.append(ev["dew80%"])
            grid_rows.append({"param": pname, "val": v, "oos_n": ev["pool_n"], "dew80%": ev["dew80%"], "nav120": ev["nav120"], "exTop3_120": ev["exTop3_120"]})
        for i in range(len(means) - 1):
            cliffs.append(abs(means[i + 1] - means[i]))

    rng = np.random.default_rng(20261214)
    pass_cnt = 0
    pert_navs: list[float] = []
    for _ in range(50):
        par = {k: v * float(rng.uniform(0.90, 1.10)) for k, v in base_params.items()}
        tdf = sim_runner(base_pool[mask_builder(base_pool, par)])
        ev = eval_window_d15(tdf, cal, c3, oos_lo, oos_hi, n_slots=n_slots)
        pert_navs.append(ev["nav120"])
        if (ev["ex300_120"] > 1.0) and (ev["dew80%"] > raw_oos_ew) and (ev["avg80%"] > 0.0) and (ev["exTop3_120"] > 1.0):
            pass_cnt += 1

    return {
        "max_threshold_cliff_pp": round(float(max(cliffs) if cliffs else 0.0), 3),
        "perturbation_pass_rate": round(pass_cnt / 50.0, 3),
        "perturbation_median_oos_nav120": round(float(np.median(pert_navs)), 4),
        "grid_rows": grid_rows,
    }
