#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_ice_lib.py — Strictly PIT T-1 market sentiment & ice-streak table builder."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
ICE_PQ = OUT_DIR / "mkt_ice_daily_pit.parquet"


def _streak_and_3dmax(flag: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    st, cur = [], 0
    for f in flag.fillna(False).astype(bool):
        cur = cur + 1 if f else 0
        st.append(cur)
    s_arr = np.asarray(st, dtype=np.int16)
    m3 = pd.Series(s_arr, index=flag.index).rolling(3, min_periods=1).max().to_numpy(np.int16)
    return s_arr, m3


def build_or_load_ice_table(force: bool = False) -> pd.DataFrame:
    if ICE_PQ.exists() and not force:
        return pd.read_parquet(ICE_PQ)
    cols = ["date", "code6", "is_st", "listed_days", "high", "pre_close", "ret", "is_zt", "is_dt", "streak"]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df = df.sort_values(["code6", "date"]).reset_index(drop=True)
    lim_raw = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
              np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float) - 1.0) >= (lim_raw - 0.006)
    )
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    same_prev = df["code6"] == df["code6"].shift(1)
    df["prev_streak"] = np.where(same_prev, df["streak"].shift(1).fillna(0), 0)
    df["prev_is_zt"] = np.where(same_prev, df["is_zt"].shift(1).fillna(False), False).astype(bool)
    df["is_lb"] = df["streak"] >= 2
    df["prev_lb"] = df["prev_streak"] >= 2
    df["up_flag"] = df["ret"] > 0

    dm = df.groupby("date").agg(
        mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"),
        mkt_zb=("is_zb", "sum"), mkt_lb=("is_lb", "sum"), mkt_max_streak=("streak", "max"),
        mkt_up=("up_flag", "sum"),
    ).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_zb_rate"] = dm["mkt_zb"] / (dm["mkt_zt"] + dm["mkt_zb"]).clip(lower=1)
    dm["mkt_prev_lb_prem"] = df[df["prev_lb"]].groupby("date")["ret"].mean()
    dm["mkt_prev_zt_promote"] = df[df["prev_is_zt"]].groupby("date")["is_zt"].mean()

    defs = {
        "base": (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.015),
        "tight": (dm["mkt_up_ratio"] < 0.25) | (dm["mkt_dt"] >= dm["mkt_zt"] * 1.2) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.020),
        "loose": (dm["mkt_up_ratio"] < 0.35) | (dm["mkt_dt"] >= dm["mkt_zt"] * 0.8) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.010),
        "prom15": (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= 15) | (dm["mkt_prev_zt_promote"].fillna(1) < 0.15),
        "prom20_dt20": (dm["mkt_up_ratio"] < 0.28) | (dm["mkt_dt"] >= 20) | (dm["mkt_prev_zt_promote"].fillna(1) < 0.20),
        "dt15": (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= 15) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.015),
    }
    for k, flg in defs.items():
        st_a, m3_a = _streak_and_3dmax(flg)
        if k == "base":
            dm["mkt_ice_flag"] = flg.astype(np.int8)
            dm["mkt_ice_streak"] = st_a
            dm["mkt_ice_3d_max"] = m3_a
        else:
            dm[f"ice_3d_{k}"] = m3_a
            dm[f"ice_st_{k}"] = st_a
    dm = dm.reset_index()
    dm.to_parquet(ICE_PQ, index=False)
    return dm


def load_c300_map() -> dict[str, float]:
    raw = json.load(open(IDX_JSON, encoding="utf-8"))["sh000300"]
    return {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in sorted(raw.items())}
