#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_20cm_audit.py — Frozen candidate builders, LOO ablation, perturbation, cliff, and truncation audit."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _lib_20cm_metrics as met
import step3c_intraday_confirm_and_exit as s3c
from step2_bare_spectrum_scan import build_2to3_physical_primitives


def compute_arch_pools(clean: pd.DataFrame) -> dict[str, Any]:
    """Build deterministic frozen candidate masks & scores without touching future data."""
    f = build_2to3_physical_primitives(clean)
    op = clean["open_ret"].to_numpy(float)
    is_12 = (clean["prev_streak"] == 1).to_numpy()
    is_23 = (clean["prev_streak"] == 2).to_numpy()

    lt16 = f["mkt20_lt16"] == 1
    no_yz = f["no_yz20_0925"] == 1
    sl10 = f["seal_lt10"] == 1
    zt60 = f["zt60d_ge2"] == 1
    shk = f["prev_shake_low"] == 1

    sc_a4 = no_yz.astype(float) + sl10.astype(float) + zt60.astype(float) + shk.astype(float)
    sc_b4 = (f["seal_lt05"] == 1).astype(float) + (f["rturn_ge25"] == 1).astype(float) + no_yz.astype(float) + (f["dist3d30_ge08"] == 1).astype(float)

    amt_prio = clean["prev_amt_yi"].fillna(0.0).to_numpy(float)
    m_a1 = is_12 & (op >= -0.070) & (op < -0.030) & lt16 & no_yz & sl10 & zt60
    m_a3 = is_12 & (op >= -0.070) & (op < -0.030) & lt16 & (sc_a4 >= 3.0)
    m_b1 = is_12 & (op >= 0.070) & (op < 0.120) & lt16 & (sc_b4 >= 2.0)
    m_c1 = is_23 & (op >= 0.030) & (op < 0.080)
    m_c2 = is_23 & (op >= 0.020) & (op < 0.090) & (f["amt_ge3yi"] == 1) & (f["sw2_zt_ge2"] == 1)

    return {
        "f": f, "op": op, "is_12": is_12, "is_23": is_23,
        "sc_a4": sc_a4, "sc_b4": sc_b4, "amt_prio": amt_prio,
        "m_a1": m_a1, "m_a3": m_a3, "m_b1": m_b1, "m_c1": m_c1, "m_c2": m_c2,
        # Priority for disjoint sleeves: Arch A prioritized (100+amt_or_sc) over Arch B
        "prio_a1_b1": np.where(m_a1, 100.0 + np.clip(amt_prio / 100.0, 0.0, 50.0), sc_b4),
        "prio_a3_b1": np.where(m_a3, 100.0 + sc_a4, sc_b4),
    }


def attach_v232_exit(sub_df: pd.DataFrame, daily_by_code: dict, b5m: dict) -> pd.DataFrame:
    """Attach strictly causal 2to3_v232 5m exit returns onto sub_df (09:25 buy)."""
    rows = []
    for r in sub_df.to_dict("records"):
        dc = daily_by_code.get(r["c6"])
        if dc is None or r["dt"] not in dc["d2i"]:
            continue
        x30 = s3c.sim_intraday_variant(r["c6"], r["dt"], dc, b5m, buy_mode="open0925", exit_mode="2to3_v232", fee_rt=0.0030)
        x80 = s3c.sim_intraday_variant(r["c6"], r["dt"], dc, b5m, buy_mode="open0925", exit_mode="2to3_v232", fee_rt=0.0080)
        rows.append({
            **r,
            "v232_ret_030": float(x30["net_ret"]),
            "v232_ret_080": float(x80["net_ret"]),
            "v232_exit_date": str(x30["exit_date"]),
            "v232_exit_hhmm": int(x30["exit_hhmm"]),
            "v232_exit_reason": str(x30["exit_reason"]),
            "v232_mtm_030": json.dumps(x30["mtm"]),
            "v232_mtm_080": json.dumps(x80["mtm"]),
        })
    return pd.DataFrame(rows) if rows else sub_df.iloc[0:0].copy()


def eval_frozen_model(
    name: str,
    clean: pd.DataFrame,
    mask: np.ndarray,
    prio_vec: np.ndarray,
    raw_base: pd.DataFrame,
    cal: list[str],
    c300: np.ndarray,
    tuned_dof: int,
    exit_prefix: str = "simp",
    b5m: dict | None = None,
    daily_by_code: dict | None = None,
) -> dict[str, Any]:
    sub = clean[mask].copy()
    sub["_prio"] = prio_vec[mask]
    if exit_prefix == "v232":
        assert b5m is not None and daily_by_code is not None
        sub = attach_v232_exit(sub, daily_by_code, b5m)
    ec, hc = f"{exit_prefix}_exit_date", f"{exit_prefix}_exit_hhmm"
    r30_c, m30_c = f"{exit_prefix}_ret_030", f"{exit_prefix}_mtm_030"
    r80_c, m80_c = f"{exit_prefix}_ret_080", f"{exit_prefix}_mtm_080"

    sl = met.select_single_slot(sub, "_prio", exit_col=ec, hhmm_col=hc)
    res30 = met.eval_dual_epochs(sub, sl, raw_base, cal, c300, ret_col=r30_c, mtm_col=m30_c, o2t1_col="o2t1c_ret_030")
    res80 = met.eval_dual_epochs(sub, sl, raw_base, cal, c300, ret_col=r80_c, mtm_col=m80_c, o2t1_col="o2t1c_ret_030")
    n_slot = int(len(sl))
    n_pool = int(len(sub))
    return {
        "name": name, "tuned_dof": tuned_dof, "exit_mode": exit_prefix,
        "n_pool": n_pool, "n_slot": n_slot,
        "n_over_dof_slot": round(n_slot / tuned_dof, 2),
        "n_over_dof_pool": round(n_pool / tuned_dof, 2),
        "r30": res30, "r80": res80, "sl_df": sl, "pool_df": sub,
    }


def check_truncation_drift(
    sl_full: pd.DataFrame,
    sl_tr: pd.DataFrame,
    exit_col: str = "simp_exit_date",
    ret_col: str = "simp_ret_030",
    cutoff_exit: str = "2024-12-16",
) -> float:
    a = sl_full[sl_full[exit_col] <= cutoff_exit].sort_values(["dt", "c6"]).reset_index(drop=True)
    b = sl_tr[sl_tr[exit_col] <= cutoff_exit].sort_values(["dt", "c6"]).reset_index(drop=True)
    if len(a) != len(b):
        return 999.0
    if list(zip(a["dt"], a["c6"])) != list(zip(b["dt"], b["c6"])):
        return 999.0
    if len(a) == 0:
        return 0.0
    return round(float(np.max(np.abs(a[ret_col].to_numpy(float) - b[ret_col].to_numpy(float)))), 10)
