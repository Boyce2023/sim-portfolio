#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_sim_helper.py — Exact 20cm causal exit simulation (T+1, Sig_T+3 = D3, Entry_T+3 = D4, Simple2) with dt_defer."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
PB_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
if str(PB_DIR) not in sys.path:
    sys.path.insert(0, str(PB_DIR))
import _sim_eval_lib as sel  # noqa: E402


def sim_one_row_all_horizons(dc: dict[str, Any], bd: str, fee30: float = 0.0030, fee80: float = 0.0080) -> dict[str, Any]:
    """Compute t1_close (b0+1), sig_t3_close (b0+2, 20cm_10题 T+3), d4_close (b0+3), and simple2 returns & mtm."""
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    buy_adj = float(dc["ao"][b0])
    fee_ratio = (1.0 - fee80) / (1.0 - fee30)
    out: dict[str, Any] = {}

    # b0+2 (Sig T+3 = D3 in rd_native / 20cm_10题)
    k_d3 = min(b0 + 2, n - 1) if b0 + 1 < n else b0
    ed3, eh3, nr3_30, mtm3_30 = sel._finish_exit(dc, k_d3, b0, buy_adj, fee30, False)
    nr3_80 = (1.0 + nr3_30) * fee_ratio - 1.0
    mtm3_80 = [[p[0], p[1]] for p in mtm3_30]
    if mtm3_80:
        mtm3_80[-1][1] = mtm3_80[-1][1] * fee_ratio
    import json as _json
    out["d3_exit_date"] = ed3
    out["d3_exit_hhmm"] = eh3
    out["d3_ret_030"] = float(nr3_30)
    out["d3_ret_080"] = float(nr3_80)
    out["d3_mtm_030"] = _json.dumps(mtm3_30)
    out["d3_mtm_080"] = _json.dumps(mtm3_80)

    for key, mode in [("t1", "t1_close"), ("d4", "t3_close"), ("simp", "simple2")]:
        res = sel.sim_20cm_exit(dc, bd, mode=mode, fee=fee30, entry_type="open")
        r30 = float(res["net_ret"])
        r80 = (1.0 + r30) * fee_ratio - 1.0
        m30 = res["mtm"]
        m80 = [[p[0], p[1]] for p in m30]
        if m80:
            m80[-1][1] = m80[-1][1] * fee_ratio
        out[f"{key}_exit_date"] = res["exit_date"]
        out[f"{key}_exit_hhmm"] = int(res["exit_hhmm"])
        out[f"{key}_ret_030"] = r30
        out[f"{key}_ret_080"] = float(r80)
        out[f"{key}_mtm_030"] = _json.dumps(m30)
        out[f"{key}_mtm_080"] = _json.dumps(m80)

    return out


def attach_exit_simulations(df: pd.DataFrame, daily_idx: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Attach exact causal exits onto candidate dataframe."""
    recs = []
    for dt_s, c6 in zip(df["dt"], df["c6"]):
        dc = daily_idx.get(c6)
        if dc is None or dt_s not in dc["d2i"]:
            recs.append({
                "d3_exit_date": dt_s, "d3_exit_hhmm": 1500, "d3_ret_030": np.nan, "d3_ret_080": np.nan, "d3_mtm_030": "[]", "d3_mtm_080": "[]",
                "t1_exit_date": dt_s, "t1_exit_hhmm": 1500, "t1_ret_030": np.nan, "t1_ret_080": np.nan, "t1_mtm_030": "[]", "t1_mtm_080": "[]",
                "d4_exit_date": dt_s, "d4_exit_hhmm": 1500, "d4_ret_030": np.nan, "d4_ret_080": np.nan, "d4_mtm_030": "[]", "d4_mtm_080": "[]",
                "simp_exit_date": dt_s, "simp_exit_hhmm": 1500, "simp_ret_030": np.nan, "simp_ret_080": np.nan, "simp_mtm_030": "[]", "simp_mtm_080": "[]",
            })
        else:
            recs.append(sim_one_row_all_horizons(dc, dt_s))
    ex_df = pd.DataFrame(recs, index=df.index)
    return pd.concat([df, ex_df], axis=1)
