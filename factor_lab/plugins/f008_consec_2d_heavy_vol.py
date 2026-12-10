#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f008_consec_2d_heavy_vol.py — Standardized Factor Plugin F008: 2-Day Consecutive Heavy Volume vs Isolated Day-1 Spike (小宝1105)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F008",
    "name": "连续2日爆量承接vs单日首次爆量(小宝1105)",
    "date": "2026-12-10",
    "hypothesis": "单日首次突放巨量(D-1>=2.2倍前10日均且D-2<1.5倍)筹码尚未充分换手承接，次日抛压重；连续2日放量承接(D-2与D-1均>=1.8倍且D-1日内与全天收涨)换手充分，溢价更稳",
    "expected_dir": "POS",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["intraday_ret"],
    "factor_cols": ["vr10_t1", "vr10_t2", "consec_2d_vol_ok", "first_day_vol_spike_only", "vol_2d_net_sig"],
    "ortho_key": "consec_2d_vol_ok",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 computation comparing consecutive 2-day heavy volume vs isolated 1-day spike."""
    sfc = sfc.reset_index(drop=True)
    g = sfc.groupby("code6", sort=False)
    amt_t1 = g["amt_yi"].shift(1).fillna(0.0).to_numpy(float)
    amt_t2 = g["amt_yi"].shift(2).fillna(0.0).to_numpy(float)
    ret_t1 = g["ret"].shift(1).fillna(0.0).to_numpy(float)
    ir_t1 = g["intraday_ret"].shift(1).fillna(0.0).to_numpy(float)
    ma10_pre = g["amt_yi"].transform(lambda s: s.shift(3).rolling(10, min_periods=10).mean()).to_numpy(float)

    valid = np.isfinite(ma10_pre) & (ma10_pre > 0.05) & (amt_t1 > 0.0) & (amt_t2 > 0.0)
    vr1 = np.where(valid, amt_t1 / np.maximum(ma10_pre, 1e-6), np.nan)
    vr2 = np.where(valid, amt_t2 / np.maximum(ma10_pre, 1e-6), np.nan)
    consec = valid & (amt_t2 >= 1.8 * ma10_pre) & (amt_t1 >= 1.8 * ma10_pre) & (ir_t1 >= 0.0) & (ret_t1 > 0.0)
    first1 = valid & (amt_t1 >= 2.2 * ma10_pre) & (amt_t2 < 1.5 * ma10_pre)

    out = sfc.copy()
    out["vr10_t1"] = vr1
    out["vr10_t2"] = vr2
    out["consec_2d_vol_ok"] = consec.astype(float)
    out["first_day_vol_spike_only"] = first1.astype(float)
    out["vol_2d_net_sig"] = consec.astype(float) - first1.astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("连续2日爆量承接(D-2/D-1>=1.8x且收阳)", lambda s: s["consec_2d_vol_ok"] >= 1.0),
    ("连续2日强爆量承接(均>=2.2x且收阳)", lambda s: (s["consec_2d_vol_ok"] >= 1.0) & (s["vr10_t1"] >= 2.2) & (s["vr10_t2"] >= 2.2)),
    ("单日首次孤立爆量(D-1>=2.2x且D-2<1.5x)", lambda s: s["first_day_vol_spike_only"] >= 1.0),
    ("温和正常量能(非上述两类)", lambda s: (s["consec_2d_vol_ok"] < 1.0) & (s["first_day_vol_spike_only"] < 1.0)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    sig = _arr(df, dt_col, lu, "vol_2d_net_sig")
    steps = (10.0, 20.0, 35.0, 50.0) if strat == "1to2" else (5.0, 10.0, 15.0, 25.0)
    return [(f"POS_+{int(w)}", sig * w) for w in steps] + [(f"REV_-{int(w)}", -sig * w) for w in steps]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    sig = _arr(df, "dt", lu, "vol_2d_net_sig")
    steps = (3.0, 5.0, 8.0, 12.0)
    return [(f"POS_+{int(w)}", sig * w) for w in steps] + [(f"REV_-{int(w)}", -sig * w) for w in steps]
