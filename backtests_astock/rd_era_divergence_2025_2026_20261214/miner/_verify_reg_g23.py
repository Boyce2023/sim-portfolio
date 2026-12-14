#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_reg_g23.py — 5-period + turnover verification for mined F004..F039 Gate 2+3 clues."""
from __future__ import annotations

import pickle
import sys
from typing import Any

import numpy as np

from _miner_common import SIM
from _verify_auth_g23_helpers import eval_picked_5seg
from _verify_reg_20cm import verify_reg_20cm

W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
for _p in (W2A_DIR, W2B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
from step3_gate23_20cm_and_gate4 import _eval_20cm_leg  # noqa: E402


def verify_reg_g23(clues: list[dict[str, Any]], mods: dict[str, Any], lu: dict, amt_map: dict[str, float]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
    by_s: dict[str, list[dict[str, Any]]] = {}
    for c in clues:
        by_s.setdefault(c["strategy"], []).append(c)

    if "1to2" in by_s:
        import json as _json
        d12 = pickle.load(open(W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
        hf, tf = d12["df_h"], d12["df_tf"]
        audit_tf = _json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
        tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
        tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
        sch0, sph0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
        nt3h0 = sch0 - hf["f_v18_t3"].to_numpy(float)
        sct0, spt0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
        nt3t0 = sct0 - tf["f_v18_t3"].to_numpy(float)
        ev_b = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sch0, sph0, nt3h0, sct0, spt0, nt3t0)
        for c in by_s["1to2"]:
            m = mods[c["fid"]]
            dh = dict(m.make_deltas_10cm("1to2", hf, "d2_dt", lu))[c["variant"]]
            dt_ = dict(m.make_deltas_10cm("1to2", tf, "dt", lu))[c["variant"]]
            ev_v = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sch0 + dh, sph0, nt3h0 + dh, sct0 + dt_, spt0, nt3t0 + dt_)
            out.append({**c, "g23_5seg": eval_picked_5seg(ev_b["_picked"], ev_v["_picked"], amt_map)})

    if "2to3" in by_s:
        d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
        h2, t2 = d23["df_h"], d23["df_tf"]
        s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
        ev_b = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0)
        for c in by_s["2to3"]:
            m = mods[c["fid"]]
            dh = dict(m.make_deltas_10cm("2to3", h2, "dt", lu))[c["variant"]]
            dt_ = dict(m.make_deltas_10cm("2to3", t2, "dt", lu))[c["variant"]]
            ev_v = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + dh, s2t0 + dt_)
            out.append({**c, "g23_5seg": eval_picked_5seg(ev_b["_picked"], ev_v["_picked"], amt_map)})

    if "4to5" in by_s:
        d45 = pickle.load(open(W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
        df45 = d45["df_all"]
        sc45 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
        ev_b = s1.eval_4to5_variant(d45, s42, sc45)
        for c in by_s["4to5"]:
            m = mods[c["fid"]]
            dlt = dict(m.make_deltas_10cm("4to5", df45, "dt", lu))[c["variant"]]
            ev_v = s1.eval_4to5_variant(d45, s42, sc45 + dlt)
            out.append({**c, "g23_5seg": eval_picked_5seg(ev_b["_picked"], ev_v["_picked"], amt_map)})

    out.extend(verify_reg_20cm(by_s, mods, lu, amt_map))
    return out
