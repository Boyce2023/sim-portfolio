#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_zsxq_130_factors.py — Build 130 PIT ZSXQ + Capital-Flow factors & verify 2025-12-31 zero-drift truncation."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
PIT_PANEL_PQ = SIM / "backtests_astock/rd_zsxq_pit_upgrade_20261204/_cache/pit_panel_2025_2026.parquet"
STOCK_CHIP_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PQ = SIM / "data/cold_data/zsxq_media/zsxq_pit_backtest.parquet"

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _zsxq_factor_lib import FACTOR_META, FACTOR_NAMES, compute_130_factors_on_panel  # noqa: E402


def load_base_panel() -> pd.DataFrame:
    df = pd.read_parquet(PIT_PANEL_PQ)
    assert not any(str(c).startswith("fwd_") or c == "fund_cnt_qoq" for c in df.columns), "Forbidden column in pit_panel!"
    sf_extra = pd.read_parquet(
        STOCK_CHIP_PQ,
        columns=["date", "code6", "lhb_youzi_net_yi", "lhb_quant_net_yi", "rzjme_yi", "rz_amt_share"],
        filters=[("date", ">=", "2025-02-01"), ("date", "<=", "2026-12-03")],
    )
    df = df.merge(sf_extra, left_on=["dt", "c6"], right_on=["date", "code6"], how="left", suffixes=("", "_ex"))
    for c in ("date_ex", "code6"):
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    df.sort_values(["c6", "dt"], kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)

    g = df.groupby("c6", sort=False)
    for col in ("lhb_youzi_net_yi", "lhb_quant_net_yi", "rzjme_yi", "rz_amt_share"):
        df[f"prev_{col}"] = g[col].shift(1).fillna(0.0).astype(np.float32)
    df["_lag_streak"] = g["streak"].shift(1)
    df["prev_max_streak_5d"] = (
        df.groupby("c6", sort=False)["_lag_streak"].rolling(5, min_periods=1).max().reset_index(level=0, drop=True).fillna(0.0).astype(np.int16)
    )
    df.drop(columns=["_lag_streak"], inplace=True)
    return df


def main() -> None:
    t0 = time.time()
    print("[Step1] Loading base panel & ZSXQ PIT parquet...", flush=True)
    panel = load_base_panel()
    zsxq = pd.read_parquet(ZSXQ_PQ)

    print(f"[Step1] Computing 130 factors on FULL (max_dt=2026-12-03), panel rows={len(panel)}...", flush=True)
    full_df = compute_130_factors_on_panel(panel, zsxq, "2026-12-03")
    full_w = full_df[full_df["dt"] >= "2025-02-13"].copy()

    # Keep only essential base columns + 130 factors so cache is lean and fast
    base_keep = [
        "dt", "c6", "name", "is_20cm", "is_st", "listed_days", "open", "high", "low", "close",
        "adjf", "adj_open", "adj_c", "pre_c", "ret", "open_ret", "intraday_ret", "amt_yi", "ma5_adj",
        "is_zt", "is_yizi", "is_yizi_open", "is_dt_exact", "is_yizi_dt", "streak", "sw2",
        "prev_is_zt", "prev_is_yizi", "prev_streak", "prev_max_streak_5d", "prev_ret_1d", "prev_ret_3d",
        "prev_ret_5d", "prev_ret_10d", "prev_amt_yi", "prev_amt_20d_mean", "prev_amt_ratio_20d",
        "prev_stk_amt_mkt_bps", "prev_real_free_mcap_yi", "prev_seal_ratio", "prev_first_seal_hhmm",
        "prev_reopen_cnt", "prev_lhb_inst_net_1d_yi", "prev_lhb_lasa_buy_pct", "prev_top50_pm_cnt",
        "prev_intraday_ret", "cnt_risk", "cnt_pos", "burst60_pos", "wburst60_pos",
    ]
    out_cols = [c for c in base_keep if c in full_w.columns] + FACTOR_NAMES
    out_df = full_w[out_cols].copy()

    cache_pq = CACHE_DIR / "panel_130f_2025_2026.parquet"
    out_df.to_parquet(cache_pq, index=False)
    print(f"[Step1] Saved {cache_pq}: rows={len(out_df)}, cols={len(out_df.columns)}, elapsed={time.time()-t0:.1f}s", flush=True)

    # Physical truncation proof at 2025-12-31
    print("[Step1] Running physical truncation test at 2025-12-31...", flush=True)
    panel_tr = panel[panel["dt"] <= "2025-12-31"].copy()
    zsxq_tr = zsxq[zsxq["parsed_time"].astype(str) <= "2025-12-31 09:25"].copy()
    tr_df = compute_130_factors_on_panel(panel_tr, zsxq_tr, "2025-12-31")
    tr_w = tr_df[tr_df["dt"] >= "2025-02-13"].reset_index(drop=True)
    full_25 = out_df[out_df["dt"] <= "2025-12-31"].reset_index(drop=True)
    assert len(tr_w) == len(full_25) and (tr_w["dt"] == full_25["dt"]).all() and (tr_w["c6"] == full_25["c6"]).all()

    max_diff = 0.0
    worst_f = ""
    for f in FACTOR_NAMES:
        d = float(np.max(np.abs(full_25[f].to_numpy(np.float64) - tr_w[f].to_numpy(np.float64))))
        if d > max_diff:
            max_diff, worst_f = d, f
    print(f"[Step1] Truncation drift check (2025-12-31): max_abs_diff={max_diff:.2e} (worst={worst_f})", flush=True)

    (CACHE_DIR / "factor_meta.json").write_text(
        json.dumps([{"name": n, "family": fam, "desc": desc} for n, fam, desc in FACTOR_META], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (CACHE_DIR / "truncation_check.json").write_text(
        json.dumps({"max_abs_diff_20251231": max_diff, "worst_factor": worst_f, "n_factors": len(FACTOR_NAMES)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
