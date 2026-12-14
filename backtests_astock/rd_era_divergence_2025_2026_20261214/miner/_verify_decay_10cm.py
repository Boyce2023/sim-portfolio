#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_decay_10cm.py — 5-period + turnover-regime verification for mined 10cm active decay clues."""
from __future__ import annotations

import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _miner_common import PERIODS_5, SIM, eval_dew_spread_5seg, load_mkt_amt_t1_map
from _verify_decay_10cm_helpers import dim_b_5seg, eval_atom_5, verify_other_10cm

DECAY_10_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
if str(DECAY_10_DIR) not in sys.path:
    sys.path.insert(0, str(DECAY_10_DIR))

import _audit_runner as ar  # noqa: E402
import _decay_common as dc  # noqa: E402
import _eval_engines as ee  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL  # noqa: E402
import step2_audit_1to2 as s2_12  # noqa: E402


def _dim_b_5seg(bt: pd.DataFrame, vt: pd.DataFrame) -> dict[str, Any]:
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


def verify_10cm_clues(clues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    amt_map = load_mkt_amt_t1_map()
    meta = pickle.load(open(dc.CACHE_DIR / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for c in clues:
        by_strat.setdefault(c["strategy"], []).append(c)

    out: list[dict[str, Any]] = []
    for strat, items in by_strat.items():
        if strat == "s_1to2":
            p12 = pickle.load(open(dc.CACHE_DIR / "pool_1to2.pkl", "rb"))
            s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
            pt = pickle.load(open(TRIB_PKL, "rb"))
            pool_df = s2_12.build_1to2_dim_a_df(p12)
            hf, tf = p12["df_h"], p12["df_tf"]
            sch0, sph0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
            nt3h0 = sch0 - hf["f_v18_t3"].to_numpy(float)
            sct0, spt0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
            nt3t0 = sct0 - tf["f_v18_t3"].to_numpy(float)
            ev_b = ee.eval_1to2(p12, s42, pt, cal, c300, sch0, sph0, nt3h0, sct0, spt0, nt3t0)
            for c in items:
                col = c["factor"].replace("DROP_", "")
                da5 = eval_atom_5(pool_df, col, amt_map, "dt") if col in pool_df.columns else {}
                vh, vt = hf[col].to_numpy(float), tf[col].to_numpy(float)
                sch, sct = sch0 - vh, sct0 - vt
                sph = sph0 - (vh if col.startswith("f_sp_") else (0.5 * vh if col == "f_yizi_gran" else 0.0))
                spt = spt0 - (vt if col.startswith("f_sp_") else (0.5 * vt if col == "f_yizi_gran" else 0.0))
                nt3h = sch if col == "f_v18_t3" else (sch - hf["f_v18_t3"].to_numpy(float))
                nt3t = sct if col == "f_v18_t3" else (sct - tf["f_v18_t3"].to_numpy(float))
                ev_v = ee.eval_1to2(p12, s42, pt, cal, c300, sch, sph, nt3h, sct, spt, nt3t)
                out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": dim_b_5seg(ev_b["_picked"], ev_v["_picked"])})
        else:
            out.extend(verify_other_10cm(strat, items, cal, c300, amt_map))
    return out
