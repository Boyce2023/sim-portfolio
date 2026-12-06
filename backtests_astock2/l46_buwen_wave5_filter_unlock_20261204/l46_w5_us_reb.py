#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w5_us_reb.py — Strictly causal US hardware short-covering rebound detector (Module 5B)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from l46_w5_common import US_DB


def load_us_short_cover_series(cal: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Load strictly causal (us_dt <= A_date - 1d, <= cutoff) NVDA & SOXX deep-drawdown reversal flags."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    us = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", ["NVDA", "AVGO", "TSM"]), ("date", ">=", pd.Timestamp("2020-06-01")), ("date", "<=", pd.Timestamp(cutoff))],
    )
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    us = us[us["us_dt"] <= cutoff].sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    g = us.groupby("ticker", sort=False)
    us["r1"] = us["adj_close"] / g["adj_close"].shift(1) - 1.0
    us["r3"] = us["adj_close"] / g["adj_close"].shift(3) - 1.0
    us["r5"] = us["adj_close"] / g["adj_close"].shift(5) - 1.0
    us["dd60_p"] = g["adj_close"].shift(1) / g["adj_close"].transform(lambda x: x.shift(1).rolling(60, min_periods=10).max()) - 1.0

    soxx = pd.read_parquet(US_DB / "sectors/SOXX.parquet").reset_index()
    dc = "date" if "date" in soxx.columns else ("Date" if "Date" in soxx.columns else soxx.columns[0])
    sdt = pd.to_datetime(soxx[dc])
    if isinstance(sdt.dtype, pd.DatetimeTZDtype):
        sdt = sdt.dt.tz_localize(None)
    soxx["us_ts"] = sdt
    soxx = soxx[soxx["us_ts"] <= pd.Timestamp(cutoff)].sort_values("us_ts")
    sac = soxx["adj_close" if "adj_close" in soxx.columns else "close"].astype(float)
    soxx["r1"] = sac / sac.shift(1) - 1.0
    soxx["r3"] = sac / sac.shift(3) - 1.0
    soxx["r5"] = sac / sac.shift(5) - 1.0
    soxx["dd60_p"] = sac.shift(1) / sac.shift(1).rolling(60, min_periods=10).max() - 1.0

    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    nv = us[us["ticker"] == "NVDA"].copy()
    nv["us_ts"] = pd.to_datetime(nv["us_dt"])
    m_nv = pd.merge_asof(cal_df, nv[["us_ts", "r1", "r3", "r5", "dd60_p"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
    m_sx = pd.merge_asof(cal_df, soxx[["us_ts", "r1", "r3", "r5", "dd60_p"]], left_on="us_max_ts", right_on="us_ts", direction="backward")

    return {
        "nv_r1": m_nv["r1"].fillna(0.0).to_numpy(np.float32),
        "nv_r3": m_nv["r3"].fillna(0.0).to_numpy(np.float32),
        "nv_r5": m_nv["r5"].fillna(0.0).to_numpy(np.float32),
        "nv_dd60_p": m_nv["dd60_p"].fillna(0.0).to_numpy(np.float32),
        "sx_r1": m_sx["r1"].fillna(0.0).to_numpy(np.float32),
        "sx_r3": m_sx["r3"].fillna(0.0).to_numpy(np.float32),
        "sx_r5": m_sx["r5"].fillna(0.0).to_numpy(np.float32),
        "sx_dd60_p": m_sx["dd60_p"].fillna(0.0).to_numpy(np.float32),
    }
