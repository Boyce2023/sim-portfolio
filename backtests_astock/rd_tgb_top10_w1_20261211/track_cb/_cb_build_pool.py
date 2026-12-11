#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_build_pool.py — Build unbiased PIT candidate supersets C & B1 + bar lookup."""
from __future__ import annotations

import pickle
import sys
import time

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _cb_common import CACHE_DIR, SFC_PQ


def build_raw_supersets() -> dict:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "ret_20d",
        "dist_ma20", "amt_20d_mean", "is_zt", "is_yizi", "is_dt", "zt_cnt_20d", "lhb_listed",
        "lhb_inst_net_yi", "margin_elig", "reg_letter_10d", "zdjk_active", "tox_90d",
        "fund_cnt_strict_pit", "top50_pm_cnt", "top50_pm_curr_yr_cnt", "dd_from_20d_high",
    ]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["date", "code6"], keep="last").reset_index(drop=True)
    cal = sorted(df["date"].unique().tolist())
    prev_mkt = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    clean_cs = (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0) > 20)
    df["ret20_pct_rk"] = df["ret_20d"].where(clean_cs).groupby(df["date"]).rank(pct=True)
    df["amt_pct_rk"] = df["amt_yi"].where(clean_cs).groupby(df["date"]).rank(pct=True)
    df["amt_ratio_20d"] = np.where(df["amt_20d_mean"] > 0, df["amt_yi"] / df["amt_20d_mean"], np.nan)

    g = df.groupby("code6", sort=False)
    for c in [
        "date", "is_st", "listed_days", "is_zt", "ret", "ret_20d", "ret20_pct_rk", "dist_ma20",
        "amt_yi", "amt_pct_rk", "amt_ratio_20d", "turn_pct", "zt_cnt_20d", "lhb_inst_net_yi",
        "margin_elig", "reg_letter_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit",
        "top50_pm_cnt", "top50_pm_curr_yr_cnt", "dd_from_20d_high",
    ]:
        df[f"t1_{c}"] = g[c].shift(1)
    df["t2_amt_ratio_20d"] = g["amt_ratio_20d"].shift(2)
    df["_lhb_i"] = df["lhb_listed"].fillna(False).astype(np.int32)
    csum = df.groupby("code6", sort=False)["_lhb_i"].cumsum()
    lhb_5 = csum - csum.groupby(df["code6"], sort=False).shift(5).fillna(0)
    df["t1_lhb_5d_cnt"] = lhb_5.groupby(df["code6"], sort=False).shift(1)
    df["t1_is_prev_td"] = df["t1_date"] == df["date"].map(prev_mkt)

    op_lim = np.where(df["mkt"] == "20cm", 0.195, 0.095)
    t0_unbuy = (df["open_ret"] >= op_lim) | (df["is_yizi"].fillna(False) & df["is_zt"].fillna(False))
    base_ok = (
        (~df["is_st"].fillna(False)) & (~df["t1_is_st"].fillna(True))
        & (df["t1_listed_days"].fillna(0) > 20) & (df["open"] > 0) & (df["pre_close"] > 0)
        & (df["close"] > 0) & (~t0_unbuy) & (df["t1_date"].fillna("") < df["date"])
        & (df["date"] >= "2021-02-01")
    )
    m_c = base_ok & (df["t1_ret20_pct_rk"] >= 0.96) & (df["t1_dist_ma20"] > -0.02) & (df["t1_amt_yi"] >= 3.0) & df["open_ret"].between(-0.055, 0.035)
    m_b1 = base_ok & (df["mkt"] == "20cm") & ((df["t1_fund_cnt_strict_pit"] >= 3) | (df["t1_top50_pm_cnt"] >= 1)) & (df["t1_ret20_pct_rk"] >= 0.70) & (df["t1_amt_yi"] >= 3.0) & df["open_ret"].between(-0.035, 0.045)

    keep_cols = ["date", "code6", "name", "mkt", "open_ret", "ret", "t1_date", "t1_is_prev_td", "t1_is_zt", "t1_ret", "t1_ret_20d", "t1_ret20_pct_rk", "t1_dist_ma20", "t1_amt_yi", "t1_amt_pct_rk", "t1_amt_ratio_20d", "t2_amt_ratio_20d", "t1_turn_pct", "t1_zt_cnt_20d", "t1_lhb_5d_cnt", "t1_lhb_inst_net_yi", "t1_margin_elig", "t1_reg_letter_10d", "t1_zdjk_active", "t1_tox_90d", "t1_fund_cnt_strict_pit", "t1_top50_pm_cnt", "t1_top50_pm_curr_yr_cnt", "t1_dd_from_20d_high"]
    sup_c = df.loc[m_c, keep_cols].rename(columns={"date": "buy_date"}).reset_index(drop=True)
    sup_b1 = df.loc[m_b1, keep_cols].rename(columns={"date": "buy_date"}).reset_index(drop=True)
    need_codes = set(sup_c["code6"]).union(set(sup_b1["code6"]))
    bars_df = df[df["code6"].isin(need_codes)][["date", "code6", "mkt", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_yizi", "is_dt"]].copy()
    print(f"[BuildRaw] sup_c={len(sup_c)}, sup_b1={len(sup_b1)}, codes={len(need_codes)}, {time.time()-t0:.1f}s")
    return {"cal": cal, "prev_mkt": prev_mkt, "sup_c": sup_c, "sup_b1": sup_b1, "bars_df": bars_df}


if __name__ == "__main__":
    pkg = build_raw_supersets()
    with open(CACHE_DIR / "_raw_supersets.pkl", "wb") as f:
        pickle.dump(pkg, f, protocol=pickle.HIGHEST_PROTOCOL)
