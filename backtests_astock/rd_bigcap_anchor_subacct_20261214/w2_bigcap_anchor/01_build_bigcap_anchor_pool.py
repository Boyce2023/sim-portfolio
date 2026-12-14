#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_bigcap_anchor_pool.py — Build 5Y strict PIT big-cap youzi anchor pool & daily panel."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lhb_1d import load_pure_1d_lhb  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402
from _pool_aux import merge_aux_sources  # noqa: E402

SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"


def load_sfc_and_merge_lhb() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "is_zt", "is_yizi", "is_dt",
        "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm",
        "reopen_cnt", "zdjk_active", "reg_risk_10d", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols, filters=[("date", ">=", "2021-07-01")])
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"]) & (df["board_type"] != "30cm")].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    lhb_agg, lhb_canon = load_pure_1d_lhb("2021-07-01")
    df = df.merge(lhb_agg, on=["date", "code6"], how="left")
    num_lhb = [c for c in lhb_agg.columns if c.startswith("lhb1d_") and c != "lhb1d_listed"]
    for c in num_lhb:
        df[c] = df[c].fillna(0.0)
    df["lhb1d_listed"] = df["lhb1d_listed"].fillna(False).astype(bool)
    df["lhb1d_lasa_amt_pct"] = np.where(df["amt_yi"] > 0, df["lhb1d_lasa_buy_yi"] / df["amt_yi"] * 100.0, 0.0)
    df["lhb1d_lasa_lhb_pct"] = np.where(df["lhb1d_total_buy_yi"] > 0, df["lhb1d_lasa_buy_yi"] / df["lhb1d_total_buy_yi"] * 100.0, 0.0)

    lim = np.where(df["mkt"] == "20cm", 0.20, 0.10)
    df["zt_px"] = np.round(df["pre_close"] * (1.0 + lim), 2)
    df["dt_px"] = np.round(df["pre_close"] * (1.0 - lim), 2)
    df["open_at_zt"] = df["open"] >= (df["zt_px"] - 1e-4)
    df["open_at_dt"] = df["open"] <= (df["dt_px"] + 1e-4)
    df["close_at_zt"] = df["is_zt"] | (df["close"] >= df["zt_px"] - 1e-4)
    df["close_at_dt"] = df["is_dt"] | (df["close"] <= df["dt_px"] + 1e-4)

    qfq = df["qfq_factor"].replace(0, np.nan)
    df["adj_open"] = df["open"] / qfq
    df["adj_high"] = df["high"] / qfq
    df["adj_low"] = df["low"] / qfq
    df["adj_avg"] = (df["adj_open"] + df["adj_high"] + df["adj_low"] + df["adj_close"]) / 4.0

    # Filter to stocks that EVER had amt_20d_max >= 15 and any meaningful LHB big flow
    g0 = df.groupby("code6", sort=False)
    df["amt_20d_max"] = g0["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).max())
    cand_mask = (df["amt_20d_max"] >= 15.0) & (
        (df["lhb1d_yz_max_net_yi"] >= 0.30) | (df["lhb1d_yz_pos_net_yi"] >= 0.50)
        | (df["lhb1d_quant_max_net_yi"] >= 0.50) | (df["lhb1d_north_net_yi"] >= 0.50)
        | (df["lhb1d_inst_net_yi"] >= 0.50)
    )
    cand_codes = set(df.loc[cand_mask, "code6"].unique())
    df = df[df["code6"].isin(cand_codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    return df, lhb_canon[lhb_canon["code6"].isin(cand_codes)].copy()


from _anchor_state import add_technicals, compute_rolling_anchors  # noqa: E402


def build_and_save() -> None:
    t0 = time.time()
    df, lhb_canon = load_sfc_and_merge_lhb()
    df = add_technicals(df)
    df = compute_rolling_anchors(df, lhb_canon)

    # Cross-sectional rank on day t (strictly EOD <= t, will shift to t1_!)
    m20 = (df["amt_20d_max"] >= 20.0) & (df["yz_cum_pos_net_20d"] > 0)
    df["mkt_yz_20d_rank"] = np.where(m20, df[m20].groupby("date")["yz_cum_pos_net_20d"].rank(ascending=False, method="min").reindex(df.index), 9999.0)
    m30 = (df["amt_20d_max"] >= 30.0) & (df["yz_cum_pos_net_20d"] > 0)
    df["mkt_yz_20d_rank_30y"] = np.where(m30, df[m30].groupby("date")["yz_cum_pos_net_20d"].rank(ascending=False, method="min").reindex(df.index), 9999.0)

    # Save daily price+MA panel for multi-day exit simulation
    panel_cols = [
        "date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "qfq_factor",
        "adj_open", "adj_high", "adj_low", "adj_close", "ret", "amt_yi", "vol_ratio_5d",
        "ma5", "ma10", "ma20", "is_zt", "open_at_zt", "open_at_dt", "close_at_zt", "close_at_dt",
    ]
    df[df["date"] >= "2021-10-15"][panel_cols].to_parquet(OUT_DIR / "_cache_bigcap_daily_panel.parquet", index=False, compression="zstd")

    # Shift EOD columns to t1_ (strictly known before T 09:25)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("code6", sort=False)
    eod_cols = [
        "open", "high", "low", "close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_turn",
        "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "dist_ma5", "dist_ma10", "dist_ma20", "dist_ma60",
        "vol_ratio_5d", "amt_20d_max", "amt_30d_max", "amt_20d_mean", "dd_from_10d_high", "dd_from_20d_high",
        "is_zt", "is_dt", "streak", "max_streak_25d", "zt_cnt_20d", "days_since_zt", "is_yang", "cross_ma5", "yang_engulf",
        "zdjk_active", "reg_risk_10d", "reg_letter_10d", "halt_10d", "tox_90d",
        "lhb1d_listed", "lhb1d_yz_max_net_yi", "lhb1d_yz_pos_net_yi", "lhb1d_yz_net_yi", "lhb1d_yz_max_sell_yi",
        "lhb1d_quant_net_yi", "lhb1d_north_net_yi", "lhb1d_inst_net_yi", "lhb1d_lasa_amt_pct", "lhb1d_lasa_lhb_pct",
        "lhb1d_famous_net_yi", "lhb1d_zyd_net_yi",
        "anchor_50m_date", "anchor_80m_date", "days_since_anchor_50m", "days_since_anchor_80m", "days_since_anchor_1y",
        "days_since_yz_sell", "anchor_50m_close", "anchor_50m_avg", "anchor_80m_close", "anchor_80m_avg",
        "anchor_50m_yz_net", "anchor_50m_yz_max_net", "pnl_vs_anchor50_close", "pnl_vs_anchor50_avg",
        "pnl_vs_anchor80_close", "dd_from_anchor_peak", "amt_peak_since_anchor", "min_since_anchor",
        "min_low_since_yz_sell", "start_yang_low_25d", "anchor_cnt_20d", "anchor_cnt_30d", "qni_anchor_cnt_30d",
        "yz_cum_pos_net_20d", "yz_cum_net_20d", "quant_cum_net_20d", "north_cum_net_20d", "inst_cum_net_20d",
        "yz_distinct_seats_20d", "yz_repeat_seats_25d", "lasa_amt_pct_mean5", "mkt_yz_20d_rank", "mkt_yz_20d_rank_30y",
    ]
    for c in eod_cols:
        df[f"t1_{c}"] = g[c].shift(1)
    df["t1_date"] = g["date"].shift(1)

    # Filter to >= 2021-11-01, non-ST, listed > 20d, and in big-cap anchor pool on T-1
    pool_m = (
        (df["date"] >= "2021-11-01") & (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0) > 20)
        & (df["t1_amt_20d_max"] >= 15.0)
        & ((df["t1_days_since_anchor_50m"] <= 30) | (df["t1_qni_anchor_cnt_30d"] >= 1))
    )
    p = df[pool_m].copy()
    p = p.rename(columns={
        "open": "t0_open", "pre_close": "t0_pre_close", "open_ret": "t0_open_ret",
        "zt_px": "t0_zt_px", "dt_px": "t0_dt_px", "close": "t0_eod_close", "adj_close": "t0_eod_adj_close",
        "ret": "t0_eod_ret", "amt_yi": "t0_eod_amt_yi", "vol_ratio_5d": "t0_eod_vol_ratio_5d",
        "dist_ma5": "t0_eod_dist_ma5", "dist_ma10": "t0_eod_dist_ma10", "dist_ma20": "t0_eod_dist_ma20",
        "is_yang": "t0_eod_is_yang", "cross_ma5": "t0_eod_cross_ma5", "yang_engulf": "t0_eod_yang_engulf",
        "dd_from_anchor_peak": "t0_eod_dd_from_anchor_peak", "pnl_vs_anchor50_close": "t0_eod_pnl_vs_anchor50_close",
    })
    p["t0_buyable_open"] = (~p["open_at_zt"]) & (p["t0_open"] > 0) & (p["t0_eod_close"] > 0)
    p["t0_buyable_close"] = (~p["close_at_zt"]) & (~p["close_at_dt"]) & (p["t0_eod_close"] > 0)

    keep_cols = [c for c in p.columns if c.startswith(("t0_", "t1_")) or c in ("date", "code6", "name", "mkt")]
    p = p[keep_cols].copy()

    # Exact PIT A1..A4 & Aux sources
    pairs = set(zip(p["code6"], p["t1_date"].astype(str)))
    abn_map = compute_abn_space_map(p["code6"].unique().tolist(), pairs)
    sp_t = [abn_map.get((c, str(d)), (100.0, 200.0, 100.0)) for c, d in zip(p["code6"], p["t1_date"])]
    p["t1_space_10d100"] = [x[0] for x in sp_t]
    p["t1_space_30d200"] = [x[1] for x in sp_t]
    p["t1_min_abn_space"] = [x[2] for x in sp_t]
    p["t1_veto_a3"] = p["t1_space_10d100"] <= 0.0
    p["t1_veto_a4"] = p["t1_space_30d200"] <= 18.0
    p["a13_pass"] = (
        (~p["t1_zdjk_active"].fillna(False)) & (p["t1_reg_letter_10d"].fillna(0) == 0)
        & (p["t1_halt_10d"].fillna(0) == 0) & (~p["t1_tox_90d"].fillna(False)) & (~p["t1_veto_a3"])
    )
    p["a14_pass"] = p["a13_pass"] & (~p["t1_veto_a4"])

    p = merge_aux_sources(p)
    out_pq = OUT_DIR / "bigcap_youzi_anchor_pit.parquet"
    p.to_parquet(out_pq, index=False, compression="zstd")
    print(f"Built {out_pq}: rows={len(p)}, stocks={p['code6'].nunique()}, cols={p.shape[1]}, time={time.time()-t0:.1f}s")
    print("  anchor_50m(<=20d & amt20>=25):", int(((p["t1_days_since_anchor_50m"] <= 20) & (p["t1_amt_20d_max"] >= 25.0)).sum()))
    print("  2026 top anchor stocks:", p[p["date"] >= "2026-01-01"].groupby("code6")["date"].nunique().sort_values(ascending=False).head(8).to_dict())


if __name__ == "__main__":
    build_and_save()
