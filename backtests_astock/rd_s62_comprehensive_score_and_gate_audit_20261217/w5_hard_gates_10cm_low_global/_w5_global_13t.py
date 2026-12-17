#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_global_13t.py — Global T-1 >= 1.3T turnover regime switch cross-strategy audit."""
from __future__ import annotations

import os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w5_common as w5c  # noqa: E402
import _w5_s61 as s61  # noqa: E402

BUCKETS_13T = [
    ("ALL", -1e9, 1e9),
    ("lt_1.3T", -1e9, 1.3),
    ("ge_1.3T", 1.3, 1e9),
    ("1.3_1.7T", 1.3, 1.7),
    ("1.7_2.0T", 1.7, 2.0),
    ("ge_2.0T", 2.0, 1e9),
]


def run_global_13t_audit(ctx: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    prev_all, amt_map = ctx["prev_all"], ctx["mkt_amt_t"]
    v23 = pd.concat([ctx["v2_p0"], ctx["v3_p0"]], ignore_index=True)
    v23 = v23[~v23["is_untrig"].astype(bool)].copy()
    v23["dt"] = v23["buy_date"].astype(str).str[:10]
    v23["t1_amt"] = [amt_map.get(prev_all.get(d, ""), np.nan) for d in v23["dt"]]

    # Also include t2_abn_all and t2_d4b_26
    abn = ctx["t2_abn"].copy()
    abn["dt"] = abn["buy_date"].astype(str).str[:10]
    abn["t1_amt"] = [amt_map.get(prev_all.get(d, ""), np.nan) for d in abn["dt"]]
    abn["strategy"] = np.where(abn["strategy"].str.contains("S4", na=False), "abn12_S4_Pure", "abn12_C3_A14")

    comb = pd.concat([v23[["strategy", "dt", "net_ret", "t1_amt"]], abn[["strategy", "dt", "net_ret", "t1_amt"]]], ignore_index=True)
    rows = []
    for sname in sorted(comb["strategy"].unique()) + ["ALL_S61_STRATS"]:
        sub = comb[comb["strategy"] != "abn12_S4_Pure"] if sname == "ALL_S61_STRATS" else comb[comb["strategy"] == sname]
        if sname == "ALL_S61_STRATS":
            sub = v23
        for bname, lo_a, hi_a in BUCKETS_13T:
            sb = sub[(sub["t1_amt"] >= lo_a) & (sub["t1_amt"] < hi_a)]
            for wn, lo_d, hi_d in w5c.WINDOWS_5Y:
                w = sb[(sb["dt"] >= lo_d) & (sb["dt"] <= hi_d)]
                st = w5c.summarize_trades(w["net_ret"].to_numpy(float) if not w.empty else np.array([]))
                rows.append({"strategy": sname, "amt_bucket": bname, "window": wn, **st})

    # S6.1 ablations: toggle <1.3T or >=1.3T for each strategy + abn12 switches
    s61_rows = []
    strats_test = ["1to2", "2to3", "3to4", "4to5", "high", "20cm_l4_v11", "20cm_l2_inst", "20cm_l1_lowopen"]
    for bk in ("P0", "F_Joint"):
        v2b = (ctx["v2_p0"] if bk == "P0" else ctx["v2_fj"]).copy()
        v3b = (ctx["v3_p0"] if bk == "P0" else ctx["v3_fj"]).copy()
        veb = (ctx["ve_p0"] if bk == "P0" else ctx["ve_fj"]).copy()
        for df_ in (v2b, v3b, veb):
            df_["_t1_amt"] = [amt_map.get(prev_all.get(str(d)[:10], ""), 0.0) for d in df_["buy_date"]]
        rb, _ = s61.eval_s61_one(ctx, "13T_BASE", bk, v2b, v3b, veb)
        bmap = {r["window"]: (r["nav_120x"], r["casc_120x"]) for r in rb}

        def _rec(tag, v2x, v3x, vex, t2a=None):
            rn, tn = s61.eval_s61_one(ctx, tag, bk, v2x, v3x, vex, t2_abn=t2a)
            tmap = {x["epoch"]: x for x in tn}
            for r in rn:
                bn, bc = bmap[r["window"]]
                ep = "M2" if r["window"] == "M2_IS" else ("Ext26" if r["window"] == "Ext26" else "M3")
                tr = tmap.get(ep, {})
                s61_rows.append({**r, "group": "13t", "d_nav_120x": round(r["nav_120x"] / bn, 4), "d_casc_120x": round(r["casc_120x"] / bc, 4),
                                 "drop_n": tr.get("drop_n", 0), "add_n": tr.get("add_n", 0), "dropped": tr.get("dropped", ""), "added": tr.get("added", "")})

        for st in strats_test:
            _rec(f"13T_DROP_{st}_lt13T", v2b[~((v2b["strategy"] == st) & (v2b["_t1_amt"] < 1.3))],
                 v3b[~((v3b["strategy"] == st) & (v3b["_t1_amt"] < 1.3))],
                 veb[~((veb["strategy"] == st) & (veb["_t1_amt"] < 1.3))])
            _rec(f"13T_DROP_{st}_ge13T", v2b[~((v2b["strategy"] == st) & (v2b["_t1_amt"] >= 1.3))],
                 v3b[~((v3b["strategy"] == st) & (v3b["_t1_amt"] >= 1.3))],
                 veb[~((veb["strategy"] == st) & (veb["_t1_amt"] >= 1.3))])

        # s_abn12 1.3T switch tests
        abn_raw = ctx["t2_abn"].copy()
        abn_raw["_t1_amt"] = [amt_map.get(prev_all.get(str(d)[:10], ""), 0.0) for d in abn_raw["buy_date"]]
        abn_c3_13t = abn_raw[abn_raw["strategy"].str.contains("S4", na=False) | (abn_raw["_t1_amt"] >= 1.3)]
        abn_all_13t = abn_raw[abn_raw["_t1_amt"] >= 1.3]
        _rec("13T_ADD_abn12_all5Y", v2b, v3b, veb, t2a=abn_raw)
        _rec("13T_ADD_abn12_C3_ge13T_only", v2b, v3b, veb, t2a=abn_c3_13t)
        _rec("13T_ADD_abn12_both_ge13T", v2b, v3b, veb, t2a=abn_all_13t)
    return pd.DataFrame(rows), s61_rows
