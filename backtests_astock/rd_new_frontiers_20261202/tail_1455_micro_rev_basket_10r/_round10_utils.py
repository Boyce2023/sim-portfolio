#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Round 10 Helpers: V23.0 Parallel Fusion, 2024-12-31 Physical Truncation Zero-Drift Check & Trades Export."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux2 import build_aux_panel
from _hub_loader import SIM, build_core_panel
from _scorecard_14f import compute_scorecard_and_regime
from _sim_engine import build_sell_masks, simulate_basket_mtm

V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"


def _calc_5y_stats(dr: np.ndarray) -> dict[str, float]:
    if len(dr) < 2:
        return {"mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}
    r = np.clip(dr, -0.99, 10.0)
    eq = np.cumprod(1.0 + r)
    mult = float(eq[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(-np.min(eq / pk - 1.0))
    yrs = max(len(r) / 242.0, 0.1)
    cagr = float(mult ** (1.0 / yrs) - 1.0) if mult > 0 else -1.0
    sd = float(np.std(r, ddof=1))
    sharpe = float((np.mean(r) / sd) * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else 99.0
    return {"mult": round(mult, 4), "cagr_pct": round(cagr * 100, 2), "mdd_pct": round(mdd * 100, 2), "sharpe": round(sharpe, 3), "calmar": round(calmar, 2)}


def evaluate_v23_synergy(
    dates_full: np.ndarray,
    dr_map: dict[str, np.ndarray],
    trades_map: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    v23_tr = pd.read_parquet(V23_CACHE / "v23_trades.parquet")
    dr_v23 = np.load(V23_CACHE / "dr_v23.npy")
    bench = pd.read_parquet(V23_CACHE / "cal_benchmarks.parquet")
    cal5 = bench["date"].astype(str).str[:10].to_numpy(dtype=str)

    d2i_full = {str(x): i for i, x in enumerate(dates_full)}
    map_idx = np.array([d2i_full[str(dt)] for dt in cal5], dtype=np.int32)
    wins_5y = [
        ("FULL_5Y", cal5 >= "2021-11-16"),
        ("VAL_EX924", (cal5 >= "2024-01-01") & (cal5 <= "2025-06-30") & ((cal5 < "2024-09-24") | (cal5 > "2024-10-10"))),
        ("VAULT_5Y", cal5 >= "2025-07-01"),
    ]
    v23_base = {wn: _calc_5y_stats(dr_v23[m]) for wn, m in wins_5y}
    v23_pairs = {(str(r.code6), str(r.buy_date)) for r in v23_tr.itertuples(index=False)}
    v23_wins = [(str(r.code6), str(r.buy_date), str(r.exit_date)) for r in v23_tr.itertuples(index=False)]
    v23_active = np.zeros(len(cal5), dtype=bool)
    for r in v23_tr.itertuples(index=False):
        v23_active[max(0, int(r.bi)) : min(len(cal5), int(r.ei) + 1)] = True

    variants = {}
    for nm, dr_full in dr_map.items():
        dr_5 = dr_full[map_idx]
        tdf = trades_map[nm]
        tdf_5 = tdf[(tdf["entry_date"] >= cal5[0]) & (tdf["entry_date"] <= cal5[-1])]
        ov_ex, ov_win = 0, 0
        for r in tdf_5.itertuples(index=False):
            if (r.code, r.entry_date) in v23_pairs:
                ov_ex += 1
            for vc, vb, ve in v23_wins:
                if r.code == vc and not (r.exit_date < vb or r.entry_date > ve):
                    ov_win += 1
                    break
        p80_20 = 0.80 * dr_v23 + 0.20 * dr_5
        p70_30 = 0.70 * dr_v23 + 0.30 * dr_5
        # Idle-cash sleeve: keep 100% V23 when V23 active, add TailRev return when V23 is sitting in cash!
        idle_add = np.where(~v23_active, dr_v23 + dr_5, dr_v23)
        idle_60 = np.where(~v23_active, dr_v23 + 0.60 * dr_5, dr_v23)
        corrs = {wn: round(float(np.corrcoef(dr_5[m], dr_v23[m])[0, 1]), 4) for wn, m in wins_5y}
        variants[nm] = {
            "n_trades_5y": int(len(tdf_5)),
            "overlap_exact": int(ov_ex),
            "overlap_window": int(ov_win),
            "daily_corr": corrs,
            "standalone_5y": {wn: _calc_5y_stats(dr_5[m]) for wn, m in wins_5y},
            "parallel_80_20": {wn: _calc_5y_stats(p80_20[m]) for wn, m in wins_5y},
            "parallel_70_30": {wn: _calc_5y_stats(p70_30[m]) for wn, m in wins_5y},
            "v23_idle_cash_100pct_sleeve": {wn: _calc_5y_stats(idle_add[m]) for wn, m in wins_5y},
            "v23_idle_cash_60pct_sleeve": {wn: _calc_5y_stats(idle_60[m]) for wn, m in wins_5y},
        }
    return {"v23_baseline": v23_base, "v23_idle_day_pct": round(float((~v23_active).mean() * 100), 1), "variants": variants}


def run_truncation_check_20241231(
    d_full: dict[str, Any],
    sr_full: dict[str, Any],
    dr_full_25: np.ndarray,
    i0_full: int,
) -> dict[str, Any]:
    d_tr = build_core_panel(max_date="2024-12-31", use_cache=False)
    a_tr = build_aux_panel(d_tr, max_date="2024-12-31", use_cache=False)
    sm_tr = build_sell_masks(d_tr)
    sr_tr = compute_scorecard_and_regime(d_tr, a_tr, max_ti=None, min_amt=5e7)

    dates_tr = d_tr["dates"]
    i0_tr = int(np.searchsorted(dates_tr, "2020-08-24", side="left"))
    i1_tr = int(len(dates_tr) - 1)
    dip_tr = (sr_tr["mkt_ew3"] < -0.012) | (sr_tr["mkt_ew5"] < -0.020)
    r_tr = simulate_basket_mtm(d_tr, sm_tr, sr_tr["score"], sr_tr["elig"], i0_tr, i1_tr, k_per_rebal=10, hold_days=5, rt_bps=25.0, allow_buy=dip_tr, buffer_rank=40, min_hold_buf=3, max_hold_buf=5, mode="buffer", ride_zt=True)

    # Align common tickers and dates <= 2024-12-20 (ensuring no end-of-window truncation exit differences)
    chk_end = int(np.searchsorted(dates_tr, "2024-12-20", side="right") - 1)
    j_map = np.array([d_full["t2j"][t] for t in d_tr["tickers"]], dtype=np.int32)
    sc_diff = np.nanmax(np.abs(sr_tr["score"][i0_tr : chk_end + 1] - sr_full["score"][i0_full : i0_full + (chk_end - i0_tr + 1)][:, j_map]))
    dr_diff = np.max(np.abs(r_tr["dr"][: chk_end - i0_tr + 1] - dr_full_25[: chk_end - i0_tr + 1]))
    return {
        "cutoff_date": "2024-12-31",
        "checked_thru": str(dates_tr[chk_end]),
        "max_abs_diff_scorecard": round(float(sc_diff), 10),
        "max_abs_diff_daily_ret": round(float(dr_diff), 10),
        "zero_drift_pass": bool(sc_diff < 1e-5 and dr_diff < 1e-7),
    }
