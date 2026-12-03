#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_front_sight_exporter_r2.py — Export Complete Single-Strategy Front-Sight-Glass Deliverables
(Daily MTM NAV / Returns / Positions + Trade Ledger + Full Metrics across 30/50/80 bps)
for downstream 10-strategy pairwise PK & Master Portfolio Fusion. Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

R2_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e2_human_r2")
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from _exits_and_cooldown_r2 import simulate_mtm_daily_cd
from run_e2_500vec import calc_nav_mdd_sharpe


def export_front_sight_glass(
    df_cand: pd.DataFrame,
    trades_df: pd.DataFrame,
    d: dict[str, Any],
    v23: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rsn_col: str,
    rank_col: str,
    cooldown_days: int = 20,
    strategy_id: str = "E2_Human_R2",
    out_dir: Path = R2_DIR,
) -> dict[str, Any]:
    """Generate standardized JSON + Daily NAV CSV + Trade Ledger CSV."""
    cal_full = np.array([dt for dt in d["dates"] if dt >= "2020-08-24" and dt <= "2026-12-01"], dtype="<U10")
    cal_v23 = v23["cal_arr"]

    dr0, _ = simulate_mtm_daily_cd(df_cand, d, ret_col, ex_col, rsn_col, rank_col, rt_bps=0.0, cal_dates=cal_full, cooldown_days=cooldown_days)
    dr30, ldg30 = simulate_mtm_daily_cd(df_cand, d, ret_col, ex_col, rsn_col, rank_col, rt_bps=30.0, cal_dates=cal_full, cooldown_days=cooldown_days)
    dr50, _ = simulate_mtm_daily_cd(df_cand, d, ret_col, ex_col, rsn_col, rank_col, rt_bps=50.0, cal_dates=cal_full, cooldown_days=cooldown_days)
    dr80, _ = simulate_mtm_daily_cd(df_cand, d, ret_col, ex_col, rsn_col, rank_col, rt_bps=80.0, cal_dates=cal_full, cooldown_days=cooldown_days)

    # CSI300 daily return on cal_full
    idx_f = np.array([d["d2i"][dt] for dt in cal_full], dtype=np.int32)
    csi_f = d["csi300_c"][idx_f]
    csi_prev = d["csi300_c"][np.maximum(idx_f - 1, 0)]
    csi_ret = np.where(idx_f > 0, csi_f / np.maximum(csi_prev, 1e-12) - 1.0, 0.0)
    csi_ret[0] = 0.0

    # Daily active holding state mapped from ldg30
    hold_code = np.full(len(cal_full), "", dtype=object)
    hold_name = np.full(len(cal_full), "", dtype=object)
    is_invested = np.zeros(len(cal_full), dtype=np.int8)
    dt2pos = {str(dt): k for k, dt in enumerate(cal_full)}
    for r in ldg30.itertuples(index=False):
        i0 = dt2pos.get(str(r.entry_date))
        i1 = dt2pos.get(str(r.exit_date))
        if i0 is not None and i1 is not None:
            hold_code[i0 : i1 + 1] = str(r.code)
            hold_name[i0 : i1 + 1] = str(r.pit_name)
            is_invested[i0 : i1 + 1] = 1

    nav30 = np.cumprod(1.0 + dr30)
    nav50 = np.cumprod(1.0 + dr50)
    nav80 = np.cumprod(1.0 + dr80)
    nav_csi = np.cumprod(1.0 + csi_ret)
    pk30 = np.maximum.accumulate(np.concatenate([[1.0], nav30]))[1:]

    nav_df = pd.DataFrame({
        "date": cal_full,
        "in_v23_5y": np.isin(cal_full, cal_v23).astype(int),
        "is_invested": is_invested,
        "holding_code": hold_code,
        "holding_name": hold_name,
        "ret_gross": np.round(dr0, 6),
        "ret_30bps": np.round(dr30, 6),
        "ret_50bps": np.round(dr50, 6),
        "ret_80bps": np.round(dr80, 6),
        "csi300_ret": np.round(csi_ret, 6),
        "nav_30bps": np.round(nav30, 6),
        "nav_50bps": np.round(nav50, 6),
        "nav_80bps": np.round(nav80, 6),
        "nav_csi300": np.round(nav_csi, 6),
        "dd_30bps_pct": np.round((nav30 / pk30 - 1.0) * 100.0, 3),
    })
    nav_csv = out_dir / "front_sight_daily_nav_r2.csv"
    nav_df.to_csv(nav_csv, index=False, encoding="utf-8-sig")

    tr_fs = trades_df.copy()
    tr_fs["strategy_id"] = strategy_id
    tr_fs["buy_hhmm"] = 1455
    tr_fs["exit_hhmm"] = np.where(tr_fs["exit_rsn"].astype(str).str.startswith("TP"), "INTRADAY_TP", "1500_EOD")
    tr_csv = out_dir / "front_sight_trades_r2.csv"
    tr_fs.to_csv(tr_csv, index=False, encoding="utf-8-sig")

    wins = {
        "FULL_MODERN": cal_full >= "2020-08-24",
        "IS_20_23": cal_full <= "2023-12-31",
        "VAL_EX924": (cal_full >= "2024-01-01") & (cal_full <= "2025-06-30") & ((cal_full < "2024-09-24") | (cal_full > "2024-10-10")),
        "POST_AUDIT_VAULT": cal_full >= "2025-07-01",
        "MOD_24_26_EX924": (cal_full >= "2024-01-01") & ((cal_full < "2024-09-24") | (cal_full > "2024-10-10")),
        "MODERN_5Y": cal_full >= "2021-01-01",
        "V23_FULL_5Y": cal_full >= "2021-11-16",
        "REC_1Y": cal_full >= "2025-12-01",
    }
    w_stats = {}
    for wn, wm in wins.items():
        w_stats[wn] = {
            "30bps": calc_nav_mdd_sharpe(dr30[wm]),
            "50bps": calc_nav_mdd_sharpe(dr50[wm]),
            "80bps": calc_nav_mdd_sharpe(dr80[wm]),
            "csi300": calc_nav_mdd_sharpe(csi_ret[wm]),
        }

    v23_m = np.isin(cal_full, cal_v23)
    corr_v23 = float(np.corrcoef(dr30[v23_m], v23["dr_v23"])[0, 1])

    payload = {
        "strategy_id": strategy_id,
        "calendar_start": str(cal_full[0]),
        "calendar_end": str(cal_full[-1]),
        "n_trading_days": int(len(cal_full)),
        "n_trades_s1": int(len(tr_fs)),
        "exposure_pct": round(float(is_invested.mean() * 100.0), 2),
        "daily_corr_vs_v23_5y": round(corr_v23, 4),
        "window_metrics_mtm": w_stats,
        "daily_nav_csv": str(nav_csv.name),
        "trades_csv": str(tr_csv.name),
        "trades": tr_fs.drop(columns=[c for c in ("buy_ti_hub", "ex_ti_hub", "j_hub") if c in tr_fs.columns]).to_dict(orient="records"),
    }
    json_p = out_dir / "front_sight_e2_human_r2.json"
    json_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Front-Sight-Glass] exported {len(nav_df)} daily rows & {len(tr_fs)} trades -> {json_p.name}")
    return {"window_metrics_mtm": w_stats, "exposure_pct": payload["exposure_pct"], "daily_corr_vs_v23_5y": payload["daily_corr_vs_v23_5y"]}
