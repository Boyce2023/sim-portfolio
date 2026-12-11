#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lwy_helper.py — Track 2 Laiwuying data, expanded pools (incl. Top2/Ret99) & 7 exits (incl. T2Close)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

W2B4_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2b4_laiwuying_5m")
if str(W2B4_DIR) not in sys.path:
    sys.path.insert(0, str(W2B4_DIR))

import _w2b4_data as wd  # noqa: E402
import _w2b4_exits_and_eval as we  # noqa: E402
import _w2b4_signals as ws  # noqa: E402

LWY_POOLS = [
    "C0_AllQueue",
    "C1_NonZT_10cm",
    "C1b_NonZT_10cm_All",
    "C2_NonZT_20cm",
    "C3_PriorZT_10cm",
    "C4_LHB_Youzi",
    "C4a_LHB_YouziPos",
    "C5_Strict_Top1",
    "C5a_Strict_Top2",
    "C5b_Strict_Top3",
    "C6_FlatDipOpen",
    "C6b_NonZT_10cm_FlatDip",
    "C7a_Breadth_lt35",
    "C7b_Breadth_ge35",
    "C8_Ret20Rk_99",
]

LWY_EXITS = [
    "X1_T1Open",
    "X2_T1_1030",
    "X3_T1Close",
    "X3b_T2Close",
    "X4_T3Close",
    "X5_Asym_N1OpenCut_T3",
    "X6_MA5_TrendHold",
]


def load_lwy_pkg_with_extra() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]], list[str], dict[str, float]]:
    pkg = pickle.load(open(W2B4_DIR / "step1_cache.pkl", "rb"))
    m: pd.DataFrame = pkg["panel_m"]
    stk: dict[str, dict[str, Any]] = pkg["stk"]
    cal_all: list[str] = pkg["cal_all"]
    hs300_map: dict[str, float] = pkg["hs300_map"]
    fills_df: pd.DataFrame = pkg["fills_df"]
    miss_df: pd.DataFrame = pkg["miss_df"]

    # Attach C5a_Strict_Top2 and C8_Ret20Rk_99 on C0_AllQueue
    c0_m = m["C0_AllQueue"]
    comp = (
        m["t1_ret_20d"].where(c0_m).groupby(m["date"]).rank(pct=True).fillna(0.0)
        + m["t1_amt_ratio_20d"].where(c0_m).groupby(m["date"]).rank(pct=True).fillna(0.0)
    )
    rk = comp.where(c0_m).groupby(m["date"]).rank(ascending=False, method="first")
    m["C5a_Strict_Top2"] = c0_m & (rk <= 2.0)
    m["C8_Ret20Rk_99"] = c0_m & (m["t1_ret20_pct_rk"].fillna(0.0) >= 0.99)
    extra_map = m.loc[c0_m, ["c6", "date", "C5a_Strict_Top2", "C8_Ret20Rk_99"]].set_index(["c6", "date"])
    t2_set = set(extra_map.index[extra_map["C5a_Strict_Top2"]])
    r99_set = set(extra_map.index[extra_map["C8_Ret20Rk_99"]])

    # Convert stk to include qfq / ac compatible with _transient_eval_lib
    for c6, sc in stk.items():
        am = sc["adj_mult"]
        sc["qfq"] = np.where(am > 0, 1.0 / am, 1.0)
        sc["ac"] = sc["adj_close"]

    # Add X3b_T2Close rows by pairing from X3_T1Close (same buy_px, buy_date, node_rule)
    x3 = fills_df[fills_df["exit_rule"] == "X3_T1Close"].copy()
    t2_rows = []
    for r in x3.to_dict("records"):
        c6, bd, bpx = str(r["c6"]), str(r["buy_date"]), float(r["buy_px"])
        sc_c = stk[c6]
        i0 = sc_c["d2i"][bd]
        n = len(sc_c["dates"])
        ed_i, ex_hh, ex_px, dt_car = we._resolve_dt_carry(sc_c, min(i0 + 2, n - 1), want_open=False)
        ex_adj = ex_px * float(sc_c["adj_mult"][ed_i])
        buy_adj = bpx * float(sc_c["adj_mult"][i0])
        r2 = dict(r)
        r2["exit_rule"] = "X3b_T2Close"
        r2["exit_date"] = str(sc_c["dates"][ed_i])
        r2["exit_hhmm"] = int(ex_hh)
        r2["dt_carry"] = bool(dt_car)
        r2["hold_days"] = int(ed_i - i0)
        r2["used_5m_exit"] = False
        r2["net_ret_080"] = float((ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0)
        r2["net_ret_120"] = float((ex_adj / buy_adj) * (1.0 - 0.0120) - 1.0)
        t2_rows.append(r2)

    fills_all = pd.concat([fills_df, pd.DataFrame(t2_rows)], ignore_index=True)
    fills_all["gross_ret"] = (1.0 + fills_all["net_ret_080"]) / (1.0 - 0.0080) - 1.0
    fills_all["fill_px"] = fills_all["buy_px"]
    fills_all["code6"] = fills_all["c6"]
    fills_all["tie_amt"] = fills_all["t1_amt_yi"]
    fills_all["tie_score"] = fills_all["score"]

    ks_f = list(zip(fills_all["c6"], fills_all["buy_date"]))
    fills_all["C5a_Strict_Top2"] = [k in t2_set for k in ks_f]
    fills_all["C8_Ret20Rk_99"] = [k in r99_set for k in ks_f]
    if not miss_df.empty:
        ks_m = list(zip(miss_df["c6"], miss_df["buy_date"]))
        miss_df = miss_df.copy()
        miss_df["C5a_Strict_Top2"] = [k in t2_set for k in ks_m]
        miss_df["C8_Ret20Rk_99"] = [k in r99_set for k in ks_m]
    return fills_all, miss_df, m, stk, cal_all, hs300_map
