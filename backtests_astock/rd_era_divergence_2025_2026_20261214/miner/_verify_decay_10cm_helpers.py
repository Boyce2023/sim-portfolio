#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_decay_10cm_helpers.py — Helper functions for 5-seg + turnover regime check on 10cm active factors."""
from __future__ import annotations

import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _miner_common import PERIODS_5, SIM, eval_dew_spread_5seg

DECAY_10_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
if str(DECAY_10_DIR) not in sys.path:
    sys.path.insert(0, str(DECAY_10_DIR))

import _audit_runner as ar  # noqa: E402
import _decay_common as dc  # noqa: E402
import _eval_engines as ee  # noqa: E402


def eval_atom_5(pool_df: pd.DataFrame, col: str, amt_map: dict[str, float], dt_col: str) -> dict[str, Any]:
    v = pool_df[col].fillna(0.0).to_numpy(float)
    gm, bm, rule = ar.classify_dim_a_masks(v)
    res = eval_dew_spread_5seg(pool_df, gm, bm, amt_map, dt_col=dt_col, ret_col="net_ret_080")
    res["_split_rule"] = rule
    return res


def dim_b_5seg(bt: pd.DataFrame, vt: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pnm, lo, hi in PERIODS_5:
        bs = bt[(bt["dt"] >= lo) & (bt["dt"] <= hi)] if not bt.empty else bt
        vs = vt[(vt["dt"] >= lo) & (vt["dt"] <= hi)] if not vt.empty else vt
        nb_p = float(np.prod(1.0 + bs["net_ret_080"].to_numpy(float))) if not bs.empty else 1.0
        nv_p = float(np.prod(1.0 + vs["net_ret_080"].to_numpy(float))) if not vs.empty else 1.0
        bk = {(str(r.dt), str(r.c6)): float(r.net_ret_080) for r in bs.itertuples(index=False)} if not bs.empty else {}
        vk = {(str(r.dt), str(r.c6)): float(r.net_ret_080) for r in vs.itertuples(index=False)} if not vs.empty else {}
        drp = [bk[k] for k in bk if k not in vk]
        add = [vk[k] for k in vk if k not in bk]
        dn_pct = (nv_p / max(nb_p, 1e-8) - 1.0) * 100.0
        st1_pct = dn_pct
        if dn_pct > 0 and add and max(add) > 0:
            st1_pct = ((nv_p / (1.0 + max(add))) / max(nb_p, 1e-8) - 1.0) * 100.0
        elif dn_pct < 0 and drp and max(drp) > 0:
            st1_pct = (nv_p / max(nb_p / (1.0 + max(drp)), 1e-8) - 1.0) * 100.0
        out[pnm] = {
            "b_n": len(bs), "v_n": len(vs), "d_nav_pct": round(dn_pct, 2),
            "st1_d_nav_pct": round(st1_pct, 2), "drop_n": len(drp), "add_n": len(add),
        }
    return out


def verify_other_10cm(strat: str, items: list[dict[str, Any]], cal: list[str], c300: np.ndarray, amt_map: dict[str, float]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if strat == "s_2to3":
        p23 = pickle.load(open(dc.CACHE_DIR / "pool_2to3.pkl", "rb"))
        dh, dt = p23["df_h"], p23["df_tf"]
        mh = dh["open_pct"].between(-0.065, 0.025) & (dh["plate_sz"] < 15) & (~dh["w1_veto_a18"]) & dh["net_ret_080"].notna()
        mt = dt["open_pct"].between(-0.065, 0.025) & (dt["plate_sz"] < 15) & dt["core_gate"].fillna(False) & (~dt["w1_veto_a18"]) & dt["net_ret_080"].notna()
        pool_df = pd.concat([dh.loc[mh], dt.loc[mt]], ignore_index=True)
        sch0, sct0 = dh["base_sc"].to_numpy(float), dt["base_sc"].to_numpy(float)
        ev_b = ee.eval_2to3(p23, cal, c300, sch0, sct0)
        for c in items:
            col = c["factor"].replace("DROP_", "")
            da5 = eval_atom_5(pool_df, col, amt_map, "dt") if col in pool_df.columns else {}
            ev_v = ee.eval_2to3(p23, cal, c300, sch0 - dh[col].to_numpy(float), sct0 - dt[col].to_numpy(float)) if col in dh.columns else ev_b
            out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": dim_b_5seg(ev_b["_picked"], ev_v["_picked"])})
    elif strat == "s_3to4":
        p34 = pickle.load(open(dc.CACHE_DIR / "pool_3to4.pkl", "rb"))
        df34 = p34["df_all"]
        pool_df = df34.loc[df34["can_buy"].to_numpy(bool) & df34["bmask"].to_numpy(bool) & (~df34["w1_veto_a18"].to_numpy(bool))]
        sc0 = df34["sc_s45"].to_numpy(float)
        ev_b = ee.eval_3to4(p34, cal, c300, sc0)
        for c in items:
            col = c["factor"].replace("DROP_", "")
            da5 = eval_atom_5(pool_df, col, amt_map, "dt") if col in pool_df.columns else {}
            ev_v = ee.eval_3to4(p34, cal, c300, sc0 - df34[col].to_numpy(float)) if col in df34.columns else ev_b
            out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": dim_b_5seg(ev_b["_picked"], ev_v["_picked"])})
    elif strat == "s_4to5":
        p45 = pickle.load(open(dc.CACHE_DIR / "pool_4to5.pkl", "rb"))
        df45 = p45["df_all"]
        cb, ibp, nw1 = df45["can_buy"].to_numpy(bool), df45["in_base_pool"].fillna(False).to_numpy(bool), ~df45["w1_veto_a18"].to_numpy(bool)
        sc0 = df45["sc_s45"].to_numpy(float)
        ev_b = ee.eval_4to5(p45, cal, c300, sc0)
        for c in items:
            fn = c["factor"]
            if fn == "GATE_no_base_pool":
                da5 = eval_dew_spread_5seg(df45.loc[cb & nw1], ibp[cb & nw1], ~ibp[cb & nw1], amt_map, "dt", "net_ret_080")
                ev_v = ee.eval_4to5(p45, cal, c300, sc0, use_base_pool=False)
            else:
                col = fn.replace("DROP_", "")
                da5 = eval_atom_5(df45.loc[cb & ibp & nw1], col, amt_map, "dt") if col in df45.columns else {}
                ev_v = ee.eval_4to5(p45, cal, c300, sc0 - df45[col].to_numpy(float)) if col in df45.columns else ev_b
            out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": dim_b_5seg(ev_b["_picked"], ev_v["_picked"])})
    elif strat == "s_high":
        psh = pickle.load(open(dc.CACHE_DIR / "pool_shigh.pkl", "rb"))
        hv = psh["df_all"]
        pool_df = hv.loc[hv["sim_ok"].fillna(False).to_numpy(bool) & (~hv["w1_veto_a18"].to_numpy(bool))]
        sc0 = hv["base_v51"].to_numpy(float)
        ev_b = ee.eval_shigh(psh, cal, c300, sc0)
        for c in items:
            col = c["factor"].replace("DROP_", "")
            da5 = eval_atom_5(pool_df, col, amt_map, "buy_date") if col in pool_df.columns else {}
            ev_v = ee.eval_shigh(psh, cal, c300, sc0 - hv[col].to_numpy(float)) if col in hv.columns else ev_b
            out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": dim_b_5seg(ev_b["_picked"], ev_v["_picked"])})
    return out
