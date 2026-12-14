#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_decay_20cm_l2l1.py — L2 and L1 5-seg + turnover verification helper."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _miner_common import eval_dew_spread_5seg
import step1_20cm_prep as prep  # noqa: E402
import step1_audit_20cm_decay as a20  # noqa: E402


def verify_l2_l1(leg: str, items: list[dict[str, Any]], base: dict[str, Any], tbl: Any, amt_map: dict[str, float],
                 pick_fn: Any, db_fn: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if leg == "s_20cm_l2_inst":
        df = prep.prepare_l2(base, tbl)
        bt = pick_fn(df.loc[df["km_base"]].copy())
        sc_pre, km_ns = df["score_pre_s45"].to_numpy(float), df["km_non_sc"].to_numpy(bool)
        c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
        cmap = {
            "L2_B_kpl": df["sc_b"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0,
            "L2_C_micro": df["sc_c_micro"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0,
            "L2_D_old": df["sc_d_old"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0,
            "L2_D_inst": df["sc_d_inst"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0,
            "L2_dP3a_fund4y": df["d_p3a"].fillna(0.0).to_numpy(float),
        }
        for c in items:
            fn = c["factor"]
            if fn == "L2_GATE_C2_fund8":
                gv = df["gate_c2_fund8"].to_numpy(bool)
                da5 = eval_dew_spread_5seg(df, gv, ~gv, amt_map, "buy_date", "net_ret")
                sub = df.loc[sc_pre >= 70.0].copy()
            else:
                cv = cmap[fn]
                gm, bm = a20._polarity_masks(cv)
                da5 = eval_dew_spread_5seg(df, gm, bm, amt_map, "buy_date", "net_ret")
                sp_l = sc_pre - cv
                sc_l = np.where((sp_l >= 70.0) & c2_el, np.maximum(70.01, sp_l - 5.0), sp_l)
                sub = df.loc[km_ns & (sp_l >= 70.0)].copy()
                sub["score"] = sc_l[km_ns & (sp_l >= 70.0)]
            out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": db_fn(bt, pick_fn(sub))})
    elif leg == "s_20cm_l1_lowopen":
        df = prep.prepare_l1(base, tbl)
        bt = pick_fn(df.loc[df["km_base"]].copy())
        km_ns = df["km_non_sc"].to_numpy(bool)
        for c in items:
            fn = c["factor"]
            if fn == "L1_KPL_mon":
                cv = df["k_mon_pts"].fillna(0.0).to_numpy(float)
                gm, bm = a20._polarity_masks(cv, None)
                da5 = eval_dew_spread_5seg(df, gm, bm, amt_map, "buy_date", "net_ret")
                sc_l = a20._l1_score_drop(df, "k_mon_pts")
                sub = df.loc[km_ns & (sc_l >= 70.0)].copy()
                sub["score"] = sc_l[km_ns & (sc_l >= 70.0)]
                out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": db_fn(bt, pick_fn(sub))})
    return out
