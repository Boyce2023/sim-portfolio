#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_step3_hooks.py — Exact S4.5/S5.0 scorecard subtraction hook builders for Step 3."""
from __future__ import annotations

import os, pickle, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = CUR.parents[2]
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
BW = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"
U31 = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
for _p in (W2B, BW, U31):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _buwen_scorer as bs  # noqa: E402
import step1_factor_and_exit_ablation as s2b1  # noqa: E402

SD_L2 = 5.979453827899261


def load_trim_lookups() -> dict[str, Any]:
    d23 = pickle.load(open(W2A / "_cache/w2a_2to3_data.pkl", "rb"))
    lu23 = {}
    for df in (d23["df_h"], d23["df_tf"]):
        for r in df.itertuples(index=False):
            lu23[(str(r.dt)[:10], str(r.c6).zfill(6))] = (float(r.f_P4_3), float(r.f_U5))

    pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    l2 = pack["l2"].copy().reset_index(drop=True)
    sc2_raw = l2["score_l2_orig"].to_numpy(float)
    d_ab = (bs.compute_buwen_scores(l2, drops={"A_bear"})["total"] - sc2_raw) / SD_L2 * 10.0
    d_dc = (bs.compute_buwen_scores(l2, drops={"D_core"})["total"] - sc2_raw) / SD_L2 * 10.0
    d_abdc = (bs.compute_buwen_scores(l2, drops={"A_bear", "D_core"})["total"] - sc2_raw) / SD_L2 * 10.0
    lu_l2 = {
        (str(r.dt)[:10], str(r.c6).zfill(6)): (float(d_ab[i]), float(d_dc[i]), float(d_abdc[i]))
        for i, r in enumerate(l2.itertuples(index=False))
    }

    l1 = pack["l1"].copy().reset_index(drop=True)
    d_spb = s2b1._l1_rescore(l1, "KPL_spb") - l1["old_score_uni"].to_numpy(float)
    lu_l1 = {(str(r.dt)[:10], str(r.c6).zfill(6)): float(d_spb[i]) for i, r in enumerate(l1.itertuples(index=False))}
    return {"lu23": lu23, "lu_l2": lu_l2, "lu_l1": lu_l1}


def build_hooks(lu: dict[str, Any], l4_base_hook: dict, drops_23: tuple[str, ...] = (),
                sh_drops: tuple[str, ...] = (), l2_mode: str = "", l1_drop_spb: bool = False) -> dict[str, Any]:
    hooks = dict(l4_base_hook)
    if drops_23:
        lu23 = lu["lu23"]
        def _s23_hook(df_h, p23h, df_tf, p23t):
            sh = df_h["base_sc"].to_numpy(float).copy()
            st = df_tf["base_sc"].to_numpy(float).copy()
            for idx, r in enumerate(df_h.itertuples(index=False)):
                v = lu23.get((str(r.dt)[:10], str(r.c6).zfill(6)), (0.0, 0.0))
                if "P4_3" in drops_23: sh[idx] -= v[0]
                if "U5" in drops_23: sh[idx] -= v[1]
            for idx, r in enumerate(df_tf.itertuples(index=False)):
                v = lu23.get((str(r.dt)[:10], str(r.c6).zfill(6)), (0.0, 0.0))
                if "P4_3" in drops_23: st[idx] -= v[0]
                if "U5" in drops_23: st[idx] -= v[1]
            return sh, st, None, None
        hooks["s23"] = _s23_hook

    if sh_drops:
        def _sh_hook(hv, psh):
            sub_d = np.zeros(len(hv), dtype=float)
            for col in sh_drops:
                sub_d -= hv[col].to_numpy(float)
            return sub_d, None
        hooks["shigh"] = _sh_hook

    if l2_mode:
        idx_m = {"A_bear": 0, "D_core": 1, "A_bear+D_core": 2}[l2_mode]
        lu_l2 = lu["lu_l2"]
        def _l2_hook(df, psub, is_live, km, sc):
            d_arr = np.array([lu_l2.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), (0.0, 0.0, 0.0))[idx_m] for r in df.itertuples(index=False)], float)
            sc_pre = df["score_pre_c2"].to_numpy(float) + d_arr
            c2_ok = df["l2_c2_ok"].to_numpy(bool) if (not is_live) else (df["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
            km2 = (sc_pre >= 70.0) & c2_ok
            c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
            sc_out = np.where((sc_pre >= 70.0) & c2_el, np.maximum(70.01, sc_pre - 5.0), sc_pre)
            return km2, sc_out
        hooks["l2"] = _l2_hook

    if l1_drop_spb:
        lu_l1 = lu["lu_l1"]
        def _l1_hook(df, psub, is_live, km, sc):
            d_arr = np.array([lu_l1.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), 0.0) for r in df.itertuples(index=False)], float)
            sc2 = sc + d_arr
            km2 = (sc2 >= 70.0) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            if is_live:
                km2 &= ~df["is_ov_veto"].to_numpy(bool)
            return km2, sc2
        hooks["l1"] = _l1_hook

    return hooks
