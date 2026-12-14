#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_decay_20cm.py — 5-period + turnover-regime verification for mined 20cm active decay clues."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from _miner_common import PERIODS_5, SIM, eval_dew_spread_5seg, load_mkt_amt_t1_map

DECAY_20_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/synth"
for _p in (
    DECAY_20_DIR,
    SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track3_20cm_3legs",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track1_10cm_ladder",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _atomic_joint_engine as aje  # noqa: E402
import _decay_metrics_lib as dml  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402
import step1_20cm_prep as prep  # noqa: E402
import step1_audit_20cm_decay as a20  # noqa: E402
from _verify_decay_20cm_l2l1 import verify_l2_l1


def _dim_b_5seg_20(bt: pd.DataFrame, vt: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pnm, lo, hi in PERIODS_5:
        bs = bt[(bt["buy_date"] >= lo) & (bt["buy_date"] <= hi)] if not bt.empty else bt
        vs = vt[(vt["buy_date"] >= lo) & (vt["buy_date"] <= hi)] if not vt.empty else vt
        nb_p = float(np.prod(1.0 + bs["net_ret"].to_numpy(float))) if not bs.empty else 1.0
        nv_p = float(np.prod(1.0 + vs["net_ret"].to_numpy(float))) if not vs.empty else 1.0
        bk = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in bs.itertuples(index=False)} if not bs.empty else {}
        vk = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in vs.itertuples(index=False)} if not vs.empty else {}
        drp = [bk[k] for k in bk if k not in vk]
        add = [vk[k] for k in vk if k not in bk]
        dn_pct = (nv_p / max(nb_p, 1e-8) - 1.0) * 100.0
        st1_pct = dn_pct
        if dn_pct > 0 and add and max(add) > 0:
            st1_pct = ((nv_p / (1.0 + max(add))) / max(nb_p, 1e-8) - 1.0) * 100.0
        elif dn_pct < 0 and drp and max(drp) > 0:
            st1_pct = (nv_p / max(nb_p / (1.0 + max(drp)), 1e-8) - 1.0) * 100.0
        out[pnm] = {"b_n": len(bs), "v_n": len(vs), "d_nav_pct": round(dn_pct, 2), "st1_d_nav_pct": round(st1_pct, 2), "drop_n": len(drp), "add_n": len(add)}
    return out


def _pick_5seg(sub: pd.DataFrame) -> pd.DataFrame:
    parts = [dml.select_single_slot_trades(sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)]) for _, lo, hi in PERIODS_5[:4]]
    return pd.concat(parts, ignore_index=True) if parts else sub.iloc[0:0]


def verify_20cm_clues(clues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    amt_map = load_mkt_amt_t1_map()
    ctx = aje.init_s45_context()
    base, pit = ctx["base"], ctx["pit"]
    out: list[dict[str, Any]] = []
    by_leg: dict[str, list[dict[str, Any]]] = {}
    for c in clues:
        by_leg.setdefault(c["strategy"], []).append(c)

    for leg, items in by_leg.items():
        if leg == "s_20cm_l4_v11":
            df = prep.prepare_l4(base, pit, tbl)
            bt = _pick_5seg(df.loc[df["km_base"]].copy())
            sc0, km_ns = df["score_s45"].to_numpy(float), df["km_non_sc"].to_numpy(bool)
            cmap = {
                "L4_F02_rfm_le20": (df["f_rfm"].to_numpy(float) / prep.SD_L4 * 10.0, None),
                "L4_B1_250pen": (-df["b1_pen"].fillna(0.0).to_numpy(float), None),
                "L4_GATE_F061_margin": (None, "gate_f061"),
                "L4_GATE_ice3d_lt3": (None, "gate_ice"),
            }
            for c in items:
                fn = c["factor"]
                cvec, gcol = cmap[fn]
                if gcol is None:
                    gm, bm = a20._polarity_masks(cvec)
                    da5 = eval_dew_spread_5seg(df, gm, bm, amt_map, "buy_date", "net_ret")
                    sub = df.loc[km_ns & ((sc0 - cvec) >= 70.0)].copy()
                    sub["score"] = (sc0 - cvec)[km_ns & ((sc0 - cvec) >= 70.0)]
                else:
                    gv = df[gcol].to_numpy(bool)
                    da5 = eval_dew_spread_5seg(df, gv, ~gv, amt_map, "buy_date", "net_ret")
                    og = np.ones(len(df), dtype=bool)
                    for g in ("gate_f061", "gate_sw2", "gate_ice", "gate_ov"):
                        if g != gcol:
                            og &= df[g].to_numpy(bool)
                    sub = df.loc[og & (sc0 >= 70.0)].copy()
                out.append({**c, "dim_a_5seg": da5, "dim_b_5seg": _dim_b_5seg_20(bt, _pick_5seg(sub))})
        else:
            out.extend(verify_l2_l1(leg, items, base, tbl, amt_map, _pick_5seg, _dim_b_5seg_20))
    return out
