#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_ra_audit.py — RA_Wide 50+ perturbations, LOOCV ablation & PBO calculator."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402
from step3_stage34_oos_and_robustness import _build_trades, _eval_all_windows  # noqa: E402


def run_ra_wide_perturbations_and_ablation(
    pool: pd.DataFrame, stk_map: dict, imaps: dict, cal: list[str], c3_px: dict, c3_ret: dict, d2prev: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    p_rows, a_rows = [], []
    grid: list[tuple[str, tuple[int, ...], int, tuple[int, int], float, float, float | None, int, float, float]] = []
    # (lbl, pre_stk_set, gap_max, (h0,h1), sp_hi, mkt_lo, wc, hc, amt_lo, open_max)
    for sp in (8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0):
        grid.append((f"sp10<={sp:g}", (1,2,3,4,5,6,7), 8, (3, 5), sp, 1.3, -0.05, 2, 0.0, 0.095))
    for mt in (0.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0):
        grid.append((f"Mkt>={mt:.1f}T", (1,2,3,4,5,6,7), 8, (3, 5), 12.0, mt, -0.05, 2, 0.0, 0.095))
    for pst_l, pst in [("PW1", (1,)), ("PW12", (1, 2)), ("PW123", (1, 2, 3)), ("PWAll", (1,2,3,4,5,6,7))]:
        grid.append((f"PreStk_{pst_l}", pst, 8, (3, 5), 12.0, 1.3, -0.05, 2, 0.0, 0.095))
    for gd in (3, 4, 5, 6, 8, 10, 12):
        grid.append((f"gap<={gd}", (1,2,3,4,5,6,7), gd, (3, 5), 12.0, 1.3, -0.05, 2, 0.0, 0.095))
    for hl, h0, h1 in [("3_4B", 3, 4), ("3_5B", 3, 5), ("2_5B", 2, 5), ("4_5B", 4, 5), ("3_6B", 3, 6)]:
        grid.append((f"H{hl}", (1,2,3,4,5,6,7), 8, (h0, h1), 12.0, 1.3, -0.05, 2, 0.0, 0.095))
    for wc in (None, -0.03, -0.04, -0.05, -0.06, -0.07):
        grid.append((f"wc={wc}", (1,2,3,4,5,6,7), 8, (3, 5), 12.0, 1.3, wc, 2, 0.0, 0.095))
    for hc in (1, 2, 3):
        grid.append((f"hold={hc}", (1,2,3,4,5,6,7), 8, (3, 5), 12.0, 1.3, -0.05, hc, 0.0, 0.095))
    for am in (0.0, 3.0, 5.0, 8.0, 10.0):
        grid.append((f"amt>={am:g}", (1,2,3,4,5,6,7), 8, (3, 5), 12.0, 1.3, -0.05, 2, am, 0.095))
    for om in (0.05, 0.06, 0.07, 0.08, 0.095):
        grid.append((f"opMax<={om*100:.1f}%", (1,2,3,4,5,6,7), 8, (3, 5), 12.0, 1.3, -0.05, 2, 0.0, om))

    for lbl, pst, gd, (h0, h1), sp, mt, wc, hc, am, om in grid:
        msk = (
            pool["a14_t_ok"] & (pool["wave_class"] == "PreWave_1_8d") & pool["pre_stk"].isin(list(pst))
            & (pool["gap_days"] <= gd) & pool["streak"].between(h0, h1)
            & (pool["sp10_t"] > 0.0) & (pool["sp10_t"] <= sp)
            & (pool["mkt_t"] >= mt) & (pool["t_amt_yi"] >= am) & (pool["t1_open_ret"] < om)
        )
        tdf = _build_trades(pool, stk_map, imaps, False, {"hold_cap": hc, "zt_ride": False, "weak_open_cut": wc}, msk)
        m21 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2021-02-01", "2025-12-31", 1, 80)
        m25 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2026-12-14", 1, 80)
        m25_120 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2026-12-14", 1, 120)
        m26 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2026-01-01", "2026-12-14", 1, 80)
        p_rows.append({
            "pert_id": lbl, "n_dev21_25": m21["n_raw"], "nav80_dev21_25": m21["nav"], "avg80_dev21_25%": m21["avg%"],
            "n_25_26": m25["n_raw"], "wr_25_26%": m25["wr%"], "avg80_25_26%": m25["avg%"],
            "nav80_25_26": m25["nav"], "nav120_25_26": m25_120["nav"], "ex1_80_25_26": m25["ex1_nav"],
            "n_26": m26["n_raw"], "wr_26%": m26["wr%"], "avg80_26%": m26["avg%"], "nav80_26": m26["nav"],
        })

    a14 = pool["a14_t_ok"] & (pool["sp10_t"] > 0.0) & (pool["sp10_t"] <= 12.0)
    pwall = pool["wave_class"] == "PreWave_1_8d"
    cfg_opt = {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}
    for tag, cfg_u, msk in [
        ("RA_Wide_FULL", cfg_opt, a14 & pwall & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_PreWave(All10cm_3_5B)", cfg_opt, a14 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_PreWave(FlatBase_All)", cfg_opt, a14 & (pool["wave_class"] == "Clean_FlatBase") & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_Streak<=5(>=3B)", cfg_opt, a14 & pwall & (pool["streak"] >= 3) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_Sp10<=12(<=20%)", cfg_opt, pool["a14_t_ok"] & (pool["sp10_t"] > 0) & (pool["sp10_t"] <= 20.0) & pwall & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_Mkt>=1.3T", cfg_opt, a14 & pwall & pool["streak"].between(3, 5)),
        ("ABL_Drop_WC5", {"hold_cap": 2, "zt_ride": False, "weak_open_cut": None}, a14 & pwall & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_H2Fix(Use_H1_ZT)", {"hold_cap": 1, "zt_ride": True, "weak_open_cut": -0.05}, a14 & pwall & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
    ]:
        tdf = _build_trades(pool, stk_map, imaps, False, cfg_u, msk)
        a_rows.extend(_eval_all_windows(tdf, cal, c3_px, c3_ret, d2prev, tag))
    return pd.DataFrame(p_rows), pd.DataFrame(a_rows)
