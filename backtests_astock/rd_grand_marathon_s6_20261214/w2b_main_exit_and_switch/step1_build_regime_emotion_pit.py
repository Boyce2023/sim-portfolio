#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_regime_emotion_pit.py — Strict PIT T-1 6-tier liquidity & 6-dim emotion table."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ICE_PQ = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209/mkt_ice_daily_pit.parquet"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"


def tier6_label(v: float) -> str:
    if not np.isfinite(v):
        return "UNKNOWN"
    if v < 1.0:
        return "T1_lt1.0T"
    if v < 1.3:
        return "T2_1.0_1.3T"
    if v < 1.7:
        return "T3_1.3_1.7T"
    if v < 2.0:
        return "T4_1.7_2.0T"
    if v < 2.2:
        return "T5_2.0_2.2T"
    return "T6_ge2.2T"


def tier4_label(v: float) -> str:
    if not np.isfinite(v):
        return "UNKNOWN"
    if v < 1.3:
        return "B1_lt1.3T"
    if v < 1.7:
        return "B2_1.3_1.7T"
    if v < 2.0:
        return "B3_1.7_2.0T"
    return "B4_ge2.0T"


def build_daily_emotion_table() -> pd.DataFrame:
    with open(S5_CACHE, "rb") as f:
        c = pickle.load(f)
    mkt_amt_t = c["mkt_amt_t"]
    ice_3d_cache = c["ice_3d_max"]
    hs300_map = c["hs300_map"]
    prev_all = c["prev_all"]

    cols = ["date", "code6", "mkt", "is_st", "close", "pre_close", "amt_yi", "is_zt", "is_dt", "streak"]
    df = pq.read_table(SFC_PQ, columns=cols).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    same_prev = df["code6"] == df["code6"].shift(1)
    df["prev_is_zt"] = np.where(same_prev, df["is_zt"].shift(1).fillna(False), False).astype(bool)
    df["prev_is_st"] = np.where(same_prev, df["is_st"].shift(1).fillna(False), False).astype(bool)
    df["prev_streak"] = np.where(same_prev, df["streak"].shift(1).fillna(0), 0)

    non_st = ~df["is_st"].astype(bool)
    is_10 = df["mkt"].isin(["SH10", "SZ10"])
    df["zt_all_nost"] = non_st & df["is_zt"].astype(bool)
    df["zt_10_nost"] = non_st & is_10 & df["is_zt"].astype(bool)
    df["dt_all_nost"] = non_st & df["is_dt"].astype(bool)
    df["dt_10_nost"] = non_st & is_10 & df["is_dt"].astype(bool)
    df["up_valid"] = (df["close"] > 0) & (df["pre_close"] > 0) & (df["close"] > df["pre_close"])
    df["valid_px"] = (df["close"] > 0) & (df["pre_close"] > 0)
    df["st10_zt"] = np.where(df["zt_10_nost"], df["streak"].astype(int), 0)
    df["st_all_zt"] = np.where(df["zt_all_nost"], df["streak"].astype(int), 0)

    dm = df.groupby("date", sort=True).agg(
        amt_yi_sum=("amt_yi", "sum"),
        valid_n=("valid_px", "sum"),
        up_n=("up_valid", "sum"),
        zt_cnt=("zt_all_nost", "sum"),
        zt10_cnt=("zt_10_nost", "sum"),
        dt_cnt=("dt_all_nost", "sum"),
        dt10_cnt=("dt_10_nost", "sum"),
        max_streak_10cm=("st10_zt", "max"),
        max_streak_all=("st_all_zt", "max"),
    ).reset_index()
    dm["adv_pct"] = dm["up_n"] / dm["valid_n"].clip(lower=1) * 100.0
    dm["mkt_t_sfc"] = dm["amt_yi_sum"] / 10000.0

    # Strict 10cm non-ST promotion rate: T-2 non-ST 10cm ZT -> T-1 non-ST 10cm ZT
    m_p10 = is_10 & (~df["prev_is_st"]) & df["prev_is_zt"]
    promo = df.loc[m_p10].groupby("date")["zt_10_nost"].agg(["count", "mean"]).reset_index()
    promo.columns = ["date", "prev_zt10_n", "promo_rate"]
    promo["promo_rate"] = promo["promo_rate"] * 100.0

    m_plb = is_10 & (~df["prev_is_st"]) & (df["prev_streak"] >= 2)
    promo_lb = df.loc[m_plb].groupby("date")["zt_10_nost"].mean().mul(100.0).reset_index()
    promo_lb.columns = ["date", "promo_lb_rate"]

    dm = dm.merge(promo, on="date", how="left").merge(promo_lb, on="date", how="left")
    ice_df = pd.read_parquet(ICE_PQ, columns=["date", "mkt_ice_flag", "mkt_ice_streak", "mkt_ice_3d_max", "mkt_prev_lb_prem"])
    dm = dm.merge(ice_df, on="date", how="left")
    dm["ice_3d_cache"] = dm["date"].map(ice_3d_cache)
    dm["mkt_amt_t_cache"] = dm["date"].map(mkt_amt_t)
    dm["mkt_t_use"] = dm["mkt_amt_t_cache"].fillna(dm["mkt_t_sfc"])
    return dm, hs300_map, prev_all


def build_buy_date_pit_table() -> pd.DataFrame:
    dm, hs300_map, prev_all = build_daily_emotion_table()
    dm = dm.sort_values("date").reset_index(drop=True)
    dm["hs300_close"] = dm["date"].map(hs300_map)
    dm["hs300_ret"] = dm["hs300_close"] / dm["hs300_close"].shift(1) - 1.0
    dm["hs300_ret_5d"] = dm["hs300_close"] / dm["hs300_close"].shift(5) - 1.0

    # Shift everything strictly by 1 trading day so buy_date row sees ONLY sig_date (T-1)
    by_dt = dm.set_index("date")
    dts = sorted(by_dt.index.tolist())
    rows = []
    for i, bd in enumerate(dts):
        sd = prev_all.get(bd, dts[i - 1] if i > 0 else "")
        if not sd or sd not in by_dt.index:
            continue
        r = by_dt.loc[sd]
        amt_t1 = float(r["mkt_t_use"])
        ice_3d = r["ice_3d_cache"] if pd.notna(r["ice_3d_cache"]) else r["mkt_ice_3d_max"]
        rows.append({
            "buy_date": bd,
            "sig_date": sd,
            "mkt_amt_t1_T": amt_t1,
            "tier6_t1": tier6_label(amt_t1),
            "tier4_t1": tier4_label(amt_t1),
            "max_streak_10cm_t1": int(r["max_streak_10cm"]),
            "max_streak_all_t1": int(r["max_streak_all"]),
            "zt_cnt_t1": int(r["zt_cnt"]),
            "zt10_cnt_t1": int(r["zt10_cnt"]),
            "dt_cnt_t1": int(r["dt_cnt"]),
            "dt10_cnt_t1": int(r["dt10_cnt"]),
            "prev_zt10_n_t1": int(r["prev_zt10_n"]) if pd.notna(r["prev_zt10_n"]) else 0,
            "promo_rate_t1": float(r["promo_rate"]) if pd.notna(r["promo_rate"]) else np.nan,
            "promo_lb_rate_t1": float(r["promo_lb_rate"]) if pd.notna(r["promo_lb_rate"]) else np.nan,
            "adv_pct_t1": float(r["adv_pct"]),
            "ice_flag_t1": int(r["mkt_ice_flag"]) if pd.notna(r["mkt_ice_flag"]) else 0,
            "ice_streak_t1": int(r["mkt_ice_streak"]) if pd.notna(r["mkt_ice_streak"]) else 0,
            "ice_3d_max_t1": int(ice_3d) if pd.notna(ice_3d) else 0,
            "prev_lb_prem_t1": float(r["mkt_prev_lb_prem"]) * 100.0 if pd.notna(r["mkt_prev_lb_prem"]) else np.nan,
            "hs300_ret_t1": float(r["hs300_ret"]) * 100.0 if pd.notna(r["hs300_ret"]) else np.nan,
            "hs300_ret_5d_t1": float(r["hs300_ret_5d"]) * 100.0 if pd.notna(r["hs300_ret_5d"]) else np.nan,
            "hs300_ret_t0": float(by_dt.loc[bd, "hs300_ret"]) if pd.notna(by_dt.loc[bd, "hs300_ret"]) else 0.0,
        })
    out = pd.DataFrame(rows)
    out.to_parquet(CACHE_DIR / "daily_regime_emotion_pit.parquet", index=False)
    return out


if __name__ == "__main__":
    out = build_buy_date_pit_table()
    print(f"[STEP1 DONE] rows={len(out)}, range={out['buy_date'].min()}..{out['buy_date'].max()}")
    print("Tier6 counts (2021-11-16..2026-12-03):")
    m = (out["buy_date"] >= "2021-11-16") & (out["buy_date"] <= "2026-12-03")
    print(out.loc[m, "tier6_t1"].value_counts().sort_index().to_string())
    print("Nulls in key cols:", out.isna().sum().to_dict())
