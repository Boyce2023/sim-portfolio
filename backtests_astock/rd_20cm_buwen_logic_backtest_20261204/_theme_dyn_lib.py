#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_theme_dyn_lib.py — Dynamic PIT KPL/SW2 theme correlations (US tech beta, defensive beta, ZSXQ 20d, active days)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W1_IND_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet"
W1_MKT_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"
A2_MACRO_PQ = SIM / "backtests_astock2/zsxq_v2_strategy_fusion_20261204/_cache/macro_daily_20261203.parquet"
A2_STATE_PQ = SIM / "data/feature_store/zsxq_v2_event_state_pit.parquet"
KPL_MERGED = SIM / "data/kpl_plates_2018_2026_merged.jsonl"


def build_plate_history_stats(df20: pd.DataFrame, cal_dates: list[str], csi300_map: dict[str, float], us_df: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Compute strictly <= T-1 plate returns, trailing 60d corr with SMH, 20d corr/spread vs CSI300, and KPL 20d active days."""
    cal_ok = [d for d in cal_dates if d <= max_dt]
    d2i = {d: i for i, d in enumerate(cal_ok)}
    T = len(cal_ok)

    # CSI300 daily returns on cal_ok
    csi_px = np.array([csi300_map.get(d, np.nan) for d in cal_ok], dtype=np.float64)
    csi_ret = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        if np.isfinite(csi_px[i]) and np.isfinite(csi_px[i - 1]) and csi_px[i - 1] > 0:
            csi_ret[i] = csi_px[i] / csi_px[i - 1] - 1.0

    # SMH return aligned to A-share dt (strictly us_dt < dt)
    smh_map = dict(zip(us_df["dt"], us_df["smh_ret1"]))
    smh_ret = np.array([float(smh_map.get(d, 0.0)) for d in cal_ok], dtype=np.float64)

    # KPL plate appearance days from kpl_plates_2018_2026_merged.jsonl
    plate_days_set: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(T, dtype=np.float64))
    with open(KPL_MERGED, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt_s = str(obj.get("date", ""))[:10]
            ti = d2i.get(dt_s)
            if ti is None:
                continue
            for p in obj.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                if pn:
                    plate_days_set[pn][ti] = 1.0

    # Plate daily equal-weight 20cm return from df20 (use primary plate = first comma token of d10_plate/cli_plate)
    sub = df20[["dt", "c6", "ret", "amt_yi", "cli_plate"]].copy()
    sub["p1"] = sub["cli_plate"].fillna("").astype(str).str.split(",").str[0].str.strip()
    sub = sub[sub["p1"] != ""].copy()
    sub["ti"] = sub["dt"].map(d2i)
    sub = sub.dropna(subset=["ti"]).copy()
    sub["ti"] = sub["ti"].astype(int)

    p_grp = sub.groupby(["p1", "ti"], as_index=False)["ret"].mean()
    all_plates = p_grp["p1"].unique().tolist()

    rows = []
    for pn in all_plates:
        pg = p_grp[p_grp["p1"] == pn]
        pr = np.full(T, np.nan, dtype=np.float64)
        pr[pg["ti"].to_numpy(int)] = pg["ret"].to_numpy(float)
        act = plate_days_set.get(pn, np.zeros(T, dtype=np.float64))

        # Strictly causal up to T-1 (evaluated for entry day T = t)
        for t in range(1, T):
            # 20d active days in [t-20..t-1]
            lo20 = max(0, t - 20)
            act20 = float(act[lo20:t].sum())

            # Trailing 60d corr between plate_ret[s] and smh_ret[s] (or smh_ret[s+1]? Wait: smh_ret[s] is US close before s 09:25!
            # So plate_ret[s] responds to smh_ret[s]! Strictly both known by s 15:00 <= t-1!)
            lo60 = max(0, t - 60)
            pr_w = pr[lo60:t]
            smh_w = smh_ret[lo60:t]
            m_ok = np.isfinite(pr_w) & np.isfinite(smh_w)
            us_corr = 0.0
            if m_ok.sum() >= 12 and np.std(pr_w[m_ok]) > 1e-6 and np.std(smh_w[m_ok]) > 1e-6:
                us_corr = float(np.corrcoef(pr_w[m_ok], smh_w[m_ok])[0, 1])

            # Trailing 20d defensive beta: correlation vs CSI300 & up-market vs down-market spread
            pr_20 = pr[lo20:t]
            csi_20 = csi_ret[lo20:t]
            m20 = np.isfinite(pr_20)
            def_corr = 0.0
            if m20.sum() >= 8 and np.std(pr_20[m20]) > 1e-6 and np.std(csi_20[m20]) > 1e-6:
                def_corr = float(np.corrcoef(pr_20[m20], csi_20[m20])[0, 1])

            rows.append((cal_ok[t], pn, act20, us_corr, def_corr))

    return pd.DataFrame(rows, columns=["dt", "p1", "plate_active_days_20d", "theme_us_corr_60d", "theme_csi_corr_20d"])
