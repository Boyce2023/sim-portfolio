#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_track_c_lib.py — Downstream Track C evaluators (20cm 2-slot & S4 F2c_KeepZT_L1L2L4_925only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _audit_lib as al  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402


def build_s4_20cm_recs_from_uni(assets: dict[str, Any], u_filtered: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Exact replica of ydl.build_20cm_morning_records on pre-filtered unified candidates."""
    d20 = assets["d20"]
    mkt_risk = assets["mkt_risk_full"]
    stk_inst = assets["stk_inst_full"]
    legs = {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}
    u = u_filtered[u_filtered["leg"].isin(legs)].copy().reset_index(drop=True)
    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in u.itertuples(index=False):
            bd, c6, leg = str(r.dt)[:10], str(r.c6).zfill(6), str(r.leg)
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if leg == "L4_V11_DeepOpen":
                ex = ydl.sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                br, is_b2 = ex["branch"], ex["is_b2"]
            elif leg == "L1_LowOpen":
                prev_c = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
                op_r = float(dc["open"][b0]) / prev_c - 1.0 if prev_c > 0 else 0.0
                if -0.10 <= op_r <= -0.03:
                    ex = ydl.sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                    br, is_b2 = ex["branch"], ex["is_b2"]
                else:
                    ex = ydl.sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    br, is_b2 = "Simple2", False
            else:
                ex = ydl.sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                br, is_b2 = "Simple2", False
            if not np.isfinite(ex["net_ret"]):
                continue
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
                "strategy": "20cm_tail", "tier": leg, "leg": leg, "score": float(r.score),
                "net_ret": float(ex["net_ret"]), "is_untrig": False,
                "mtm_pairs_json": json.dumps(ex["mtm"]),
                "tie_amt_bps": float(r.tie_bps), "v11_branch": br,
                "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
            })
        out[fm] = recs
    return out


def eval_s4_f2c_variant(assets: dict[str, Any], u_filtered: pd.DataFrame, name: str) -> dict[str, Any]:
    rec = build_s4_20cm_recs_from_uni(assets, u_filtered)
    r30 = yse.run_unified_s4_yield_sim(assets, "030", rec["030"], "keep_zt", "925_only", True)
    r80 = yse.run_unified_s4_yield_sim(assets, "080", rec["080"], "keep_zt", "925_only", True)
    ev = yml.eval_sim_dual_epochs(name, r30, r80, None)
    ev["_tdf30"] = r30["tdf"]
    return ev


def compute_s4_refill_diff(base_tdf: pd.DataFrame, var_tdf: pd.DataFrame) -> dict[str, Any]:
    b20 = base_tdf[base_tdf["strategy"] == "20cm_tail"] if not base_tdf.empty else base_tdf
    v20 = var_tdf[var_tdf["strategy"] == "20cm_tail"] if not var_tdf.empty else var_tdf
    bk = set(zip(b20["buy_date"], b20["code6"])) if not b20.empty else set()
    vk = set(zip(v20["buy_date"], v20["code6"])) if not v20.empty else set()
    # Also track any S4 non-20cm trade differences caused by freeing/occupying slot
    bs4 = set(zip(base_tdf["buy_date"], base_tdf["code6"], base_tdf["strategy"])) if not base_tdf.empty else set()
    vs4 = set(zip(var_tdf["buy_date"], var_tdf["code6"], var_tdf["strategy"])) if not var_tdf.empty else set()

    def _ext(df: pd.DataFrame, keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
        res = []
        for r in df.itertuples(index=False):
            if (r.buy_date, r.code6) in keys:
                res.append({
                    "dt": r.buy_date, "c6": r.code6, "name": getattr(r, "name", r.code6),
                    "leg": r.leg, "net_ret_pct": round(float(r.net_ret) * 100.0, 2),
                })
        return res

    return {
        "dropped_20cm": _ext(b20, bk - vk),
        "refilled_20cm": _ext(v20, vk - bk),
        "s4_side_changes_n": len(bs4 ^ vs4),
    }


def pert50_track_c(
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
    assets: dict[str, Any],
    l2_rule: str,
    l4_rule: str,
    base_2sl_dev_cal: float,
    base_2sl_oos_cal: float,
    base_s4_dev_nav: float,
    base_s4_oos_nav: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(20261204)
    c2_dev_beat, c2_oos_beat, s4_dev_beat, s4_oos_beat = 0, 0, 0, 0
    c2_oos_navs, s4_oos_navs = [], []
    for _ in range(50):
        lo_p = float(rng.uniform(54.0, 66.0))
        hi_p = float(rng.uniform(90.0, 110.0))
        u_p = al.build_filtered_unified_cands(d, ns, l2_rule, l4_rule, lo_p, hi_p)
        ev2 = al.eval_standalone_d15(u_p, d, adjc, all_dts, n_slots=2)
        if ev2["dev_2025"]["calmar"] > base_2sl_dev_cal:
            c2_dev_beat += 1
        if ev2["oos_2026"]["calmar"] > base_2sl_oos_cal:
            c2_oos_beat += 1
        c2_oos_navs.append(ev2["oos_2026"]["nav"])
        ev_s4 = eval_s4_f2c_variant(assets, u_p, "pert")
        if ev_s4["DEV_2025"]["slot"]["nav"] > base_s4_dev_nav:
            s4_dev_beat += 1
        if ev_s4["OOS_2026"]["slot"]["nav"] > base_s4_oos_nav:
            s4_oos_beat += 1
        s4_oos_navs.append(ev_s4["OOS_2026"]["slot"]["nav"])
    return {
        "n_runs": 50,
        "2slot_dev_beat_cal_cnt": c2_dev_beat, "2slot_oos_beat_cal_cnt": c2_oos_beat,
        "2slot_oos_nav_med": round(float(np.median(c2_oos_navs)), 4),
        "s4_dev_beat_nav_cnt": s4_dev_beat, "s4_oos_beat_nav_cnt": s4_oos_beat,
        "s4_oos_nav_med": round(float(np.median(s4_oos_navs)), 4),
    }
