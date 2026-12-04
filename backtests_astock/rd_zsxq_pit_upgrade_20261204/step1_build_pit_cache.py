#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_pit_cache.py — Strict PIT ZSXQ + merged price + chip + SW2 mainline cache builder."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_zsxq_pit_upgrade_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_CHIP_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
MAINLINE_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
ZSXQ_PQ = DATA_DIR / "cold_data/zsxq_media/zsxq_pit_backtest.parquet"

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
    "fund_cnt_qoq",
})


def assert_no_forbidden(df: pd.DataFrame, tag: str) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"[{tag}] FORBIDDEN columns leaked: {bad}"


def load_prices(min_dt: str = "2024-09-01", max_dt: str = "2026-12-03") -> pd.DataFrame:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    flt = (ds.field("date") >= pd.Timestamp(min_dt)) & (ds.field("date") <= pd.Timestamp(max_dt))
    d1 = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d1["from_delisted"] = False
    d2["from_delisted"] = True
    df = pd.concat([d1, d2], ignore_index=True)
    del d1, d2

    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["c6"] = df["ticker"].astype(str).str.slice(0, 6)
    tk = df["ticker"].astype(str)
    is_shsz = tk.str.endswith((".SH", ".SZ"))
    c3 = df["c6"].str.slice(0, 3)
    c2 = df["c6"].str.slice(0, 2)
    is_20 = is_shsz & c3.isin(["300", "301", "302", "688", "689"])
    is_10 = is_shsz & c2.isin(["00", "60"])
    df = df[(is_20 | is_10) & (df["amount"] > 0) & (df["close"] > 0)].copy()
    df["is_20cm"] = df["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])

    df.sort_values(["ticker", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["ticker", "dt"], keep="first", inplace=True)
    df.sort_values(["c6", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["c6", "dt"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    qf = pd.to_numeric(df["qfq_factor"], errors="coerce").to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    acl = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    adjf = np.where((qf > 0) & np.isfinite(qf), 1.0 / qf, np.where((cl > 0) & (acl > 0), acl / cl, 1.0))
    df["adjf"] = adjf
    df["adj_open"] = df["open"].to_numpy(np.float64) * adjf
    df["adj_high"] = df["high"].to_numpy(np.float64) * adjf
    df["adj_low"] = df["low"].to_numpy(np.float64) * adjf
    df["adj_c"] = cl * adjf

    g = df.groupby("c6", sort=False)
    prev_adj_c = g["adj_c"].shift(1).to_numpy(np.float64)
    df["pre_c"] = prev_adj_c / adjf
    df["ret"] = df["adj_c"] / prev_adj_c - 1.0
    df["open_ret"] = df["adj_open"] / prev_adj_c - 1.0
    df["amt_yi"] = df["amount"].to_numpy(np.float64) / 1e8
    df["turn_pct"] = df["turn"].to_numpy(np.float64) * 100.0
    return df


def attach_chip_sw2_and_limits(df: pd.DataFrame, max_dt: str = "2026-12-03") -> pd.DataFrame:
    sf_cols = [
        "date", "code6", "name", "is_st", "listed_days", "real_free_mcap_yi",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_inst_net_1d_yi",
        "lhb_lasa_buy_pct", "zdjk_active", "tox_90d", "reg_risk_10d",
        "reg_letter_10d", "halt_10d", "fund_cnt", "top50_pm_cnt",
    ]
    sf = pd.read_parquet(STOCK_CHIP_PQ, columns=sf_cols, filters=[("date", ">=", "2024-09-01"), ("date", "<=", max_dt)])
    assert_no_forbidden(sf, "stock_flow_chip_pit")
    df = df.merge(sf, left_on=["dt", "c6"], right_on=["date", "code6"], how="left", suffixes=("", "_sf"))
    del sf
    for c in ("date_sf", "code6"):
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    df["is_st"] = df["is_st"].eq(True).to_numpy(dtype=bool)
    bar_ord = df.groupby("c6", sort=False).cumcount() + 1
    df["listed_days"] = df["listed_days"].fillna(bar_ord).astype(np.int32)

    pre_c = df["pre_c"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(bool)
    is_st = df["is_st"].to_numpy(bool)
    lim_up = np.where(is_st, 1.05, np.where(is20, 1.20, 1.10))
    lim_dn = np.where(is_st, 0.95, np.where(is20, 0.80, 0.90))
    zt_px = np.floor(pre_c * lim_up * 100.0 + 0.5) / 100.0
    dt_px = np.floor(pre_c * lim_dn * 100.0 + 0.5) / 100.0

    post_ipo = df["listed_days"].to_numpy() > 5
    valid = (~is_st) & post_ipo & (df["close"].to_numpy() > 0) & (pre_c > 0) & np.isfinite(pre_c)
    op, hi, lo, cl, rt = [df[x].to_numpy(np.float64) for x in ("open", "high", "low", "close", "ret")]
    df["is_zt"] = valid & (cl >= zt_px - 0.011) & (rt >= np.where(is20, 0.190, 0.095))
    df["is_yizi"] = df["is_zt"].to_numpy() & (op >= zt_px - 0.011) & (lo >= zt_px - 0.011)
    df["is_yizi_open"] = valid & (op >= zt_px - 0.011)
    df["is_dt_exact"] = valid & (cl <= dt_px + 0.011) & (rt <= np.where(is20, -0.185, -0.095))
    df["is_yizi_dt"] = valid & (op <= dt_px + 0.011) & (hi <= dt_px + 0.011)

    c6_arr, zt_arr = df["c6"].to_numpy(), df["is_zt"].to_numpy()
    streaks = np.zeros(len(df), dtype=np.int16)
    cur_c, cur_s = None, 0
    for i in range(len(df)):
        if c6_arr[i] != cur_c:
            cur_c, cur_s = c6_arr[i], 0
        cur_s = cur_s + 1 if zt_arr[i] else 0
        streaks[i] = cur_s
    df["streak"] = streaks

    # Causal rolling price & volume features (all shifted by 1 for T 09:25 consumption later)
    df["amp_1d"] = np.where(pre_c > 0, (hi - lo) / pre_c, np.nan)
    g = df.groupby("c6", sort=False)
    df["ret_1d"] = df["ret"]
    df["ret_3d"] = df["adj_c"] / g["adj_c"].shift(3) - 1.0
    df["ret_5d"] = df["adj_c"] / g["adj_c"].shift(5) - 1.0
    df["ret_10d"] = df["adj_c"] / g["adj_c"].shift(10) - 1.0
    df["ma5_adj"] = g["adj_c"].rolling(5, min_periods=5).mean().reset_index(level=0, drop=True)
    df["amt_20d_mean"] = g["amt_yi"].rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    df["amt_ratio_20d"] = df["amt_yi"] / np.maximum(df["amt_20d_mean"], 0.05)
    df["amp_20d"] = g["amp_1d"].rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    df["intraday_ret"] = np.where(df["adj_open"] > 0, df["adj_c"] / df["adj_open"] - 1.0, np.nan)

    # Market daily totals for 100% relative normalization (D8/Ch.2.3)
    mkt_amt = df.groupby("dt")["amt_yi"].transform("sum")
    mkt_rfmv = df.groupby("dt")["real_free_mcap_yi"].transform("sum")
    df["stk_amt_mkt_bps"] = (df["amt_yi"] / np.maximum(mkt_amt, 100.0)) * 10000.0
    df["stk_rfmv_mkt_pct"] = (df["real_free_mcap_yi"] / np.maximum(mkt_rfmv, 1000.0)) * 100.0

    # Lagged (T-1) columns for strict 09:25 decision-making on T
    g = df.groupby("c6", sort=False)
    lag_cols = [
        "is_zt", "is_yizi", "streak", "ret_1d", "ret_3d", "ret_5d", "ret_10d",
        "amt_yi", "amt_20d_mean", "amt_ratio_20d", "amp_20d", "stk_amt_mkt_bps",
        "stk_rfmv_mkt_pct", "real_free_mcap_yi", "seal_ratio", "first_seal_hhmm",
        "reopen_cnt", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct", "fund_cnt", "top50_pm_cnt",
        "intraday_ret", "zdjk_active", "tox_90d", "reg_risk_10d", "reg_letter_10d", "halt_10d",
    ]
    for c in lag_cols:
        df[f"prev_{c}"] = g[c].shift(1)
    return df


def attach_sw2_mainline(df: pd.DataFrame, max_dt: str = "2026-12-03") -> pd.DataFrame:
    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[sw["is_sw2021"].eq(True)].copy()
    sw["c6"] = sw["code"].astype(str).str.slice(0, 6).str.zfill(6)
    sw["s_dt"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw["e_dt"] = sw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    # Most stocks have 1 active SW2 record; match causally (start_date <= dt <= end_date)
    sw = sw[sw["s_dt"] <= max_dt].copy()
    df = df.merge(sw[["c6", "sw2", "s_dt", "e_dt"]], on="c6", how="left")
    in_rng = (df["dt"] >= df["s_dt"]) & (df["dt"] <= df["e_dt"])
    df["_sw_ok"] = in_rng.astype(np.int8)
    df.sort_values(["c6", "dt", "_sw_ok", "s_dt"], ascending=[True, True, False, False], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["c6", "dt"], keep="first", inplace=True)
    df.loc[df["_sw_ok"] == 0, "sw2"] = None
    df.drop(columns=["s_dt", "e_dt", "_sw_ok"], inplace=True)

    mr_cols = [
        "trade_date", "theme_layer", "theme_name", "F_amt_share_2d_chg",
        "F_up_dn_spread_ratio_2d", "F_catalyst_waves_10d", "F_spiral_break_alert",
        "F_news_to_flow_spiral", "F_rel_strength_2d",
    ]
    mr = pd.read_parquet(MAINLINE_PQ, columns=mr_cols, filters=[("trade_date", ">=", "2024-09-01"), ("trade_date", "<=", max_dt)])
    assert_no_forbidden(mr, "mainline_reflexivity_pit")
    mr = mr[mr["theme_layer"] == "SW2"].copy()
    mr.sort_values(["theme_name", "trade_date"], inplace=True)
    lag_mr_cols = [
        "F_amt_share_2d_chg", "F_up_dn_spread_ratio_2d", "F_catalyst_waves_10d",
        "F_spiral_break_alert", "F_news_to_flow_spiral", "F_rel_strength_2d",
    ]
    for c in lag_mr_cols:
        mr[f"sw2_prev_{c}"] = mr.groupby("theme_name", sort=False)[c].shift(1)
    keep_mr = ["trade_date", "theme_name"] + [f"sw2_prev_{c}" for c in lag_mr_cols]
    df = df.merge(mr[keep_mr], left_on=["dt", "sw2"], right_on=["trade_date", "theme_name"], how="left")
    df.drop(columns=["trade_date", "theme_name"], inplace=True)
    return df


def build_zsxq_features(df: pd.DataFrame, max_dt: str = "2026-12-03") -> pd.DataFrame:
    z = pd.read_parquet(
        ZSXQ_PQ,
        columns=["date", "parsed_time", "session_bucket", "next_open_trade_date", "category", "sentiment", "tickers"],
    )
    ov = z[
        z["session_bucket"].isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])
        & (z["next_open_trade_date"] <= max_dt)
        & (z["parsed_time"] < (z["next_open_trade_date"] + " 09:25"))
        & (z["tickers"].fillna("").str.len() > 0)
    ].copy()
    ov["n_tk"] = ov["tickers"].str.count(",") + 1
    ov["wt"] = 1.0 / np.sqrt(np.maximum(ov["n_tk"].to_numpy(np.float64), 1.0))

    ov["is_order"] = (ov["category"] == "订单催化").astype(np.float64)
    ov["is_price"] = (ov["category"] == "涨价缺货").astype(np.float64)
    ov["is_report"] = (ov["category"] == "研报纪要").astype(np.float64)
    ov["is_policy"] = (ov["category"] == "政策宏观").astype(np.float64)
    ov["is_risk"] = ((ov["category"] == "避雷风险") | ov["sentiment"].isin(["bearish", "risk_alert"])).astype(np.float64)
    ov["is_bull"] = (ov["sentiment"] == "bullish").astype(np.float64)
    ov["is_pos"] = ((ov["is_order"] + ov["is_price"] + ov["is_report"]) > 0).astype(np.float64)

    for ch in ("order", "price", "report", "policy", "pos"):
        ov[f"w_{ch}"] = ov[f"is_{ch}"] * ov["wt"]

    ov["c6_list"] = ov["tickers"].str.split(",")
    exp = ov.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(00|60|300|301|302|688|689)\d+$")].copy()
    exp["dt"] = exp["next_open_trade_date"]

    agg_cols = [
        "is_order", "is_price", "is_report", "is_policy", "is_risk", "is_bull", "is_pos",
        "w_order", "w_price", "w_report", "w_policy", "w_pos",
    ]
    zday = exp.groupby(["dt", "c6"], as_index=False)[agg_cols].sum()
    zday.rename(columns={
        "is_order": "cnt_order", "is_price": "cnt_price", "is_report": "cnt_report",
        "is_policy": "cnt_policy", "is_risk": "cnt_risk", "is_bull": "cnt_bull", "is_pos": "cnt_pos",
    }, inplace=True)

    df = df.merge(zday, on=["dt", "c6"], how="left")
    z_cols = ["cnt_order", "cnt_price", "cnt_report", "cnt_policy", "cnt_risk", "cnt_bull", "cnt_pos",
              "w_order", "w_price", "w_report", "w_policy", "w_pos"]
    for c in z_cols:
        df[c] = df[c].fillna(0.0).astype(np.float64)

    # Daily cross-sectional share (bps of day's ZSXQ mentions -> immune to monthly volume growth)
    for ch in ("pos", "order", "price", "report", "policy"):
        tot = df.groupby("dt")[f"cnt_{ch}"].transform("sum")
        df[f"share_{ch}"] = np.where(tot > 0, df[f"cnt_{ch}"] / tot * 10000.0, 0.0)
    tot_w = df.groupby("dt")["w_pos"].transform("sum")
    df["wshare_pos"] = np.where(tot_w > 0, df["w_pos"] / tot_w * 10000.0, 0.0)

    # Strictly PIT 60d trailing baseline (<= T-1) & burst multiple
    g = df.groupby("c6", sort=False)
    for col, out_b in [
        ("share_pos", "burst60_pos"),
        ("wshare_pos", "wburst60_pos"),
        ("share_order", "burst60_order"),
        ("share_price", "burst60_price"),
        ("share_report", "burst60_report"),
        ("share_policy", "burst60_policy"),
    ]:
        b60 = g[col].shift(1).rolling(60, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0.0)
        # Floor at 1.0 bps (1/10000 of market daily mentions) so silent stocks burst cleanly
        df[out_b] = df[col] / np.maximum(b60, 1.0)

    df["share_pos_3d"] = g["share_pos"].rolling(3, min_periods=1).sum().reset_index(level=0, drop=True)
    df["cnt_pos_3d_lag"] = g["cnt_pos"].shift(1).rolling(3, min_periods=1).sum().reset_index(level=0, drop=True).fillna(0.0)

    # Days since last positive mention strictly <= T-1
    dt_idx = df.groupby("c6", sort=False).cumcount().to_numpy(np.int32)
    pos_arr = (df["cnt_pos"].to_numpy() > 0)
    c6_arr = df["c6"].to_numpy()
    dslp = np.full(len(df), 99, dtype=np.int16)
    cur_c, last_i = None, -999
    for i in range(len(df)):
        if c6_arr[i] != cur_c:
            cur_c, last_i = c6_arr[i], -999
        if last_i >= 0:
            dslp[i] = min(99, int(dt_idx[i] - last_i))
        if pos_arr[i]:
            last_i = int(dt_idx[i])
    df["days_since_last_pos"] = dslp

    # Law 2: Multi-wave confirmed catalyst days in [T-10..T-1] and [T-5..T-1]
    wave_day = (((df["cnt_pos"] + df["cnt_policy"]) > 0) & (df["amt_ratio_20d"] >= 1.15) & (df["ret_1d"] > 0.0)).astype(np.float32)
    df["_wave_day"] = wave_day
    g = df.groupby("c6", sort=False)
    df["waves_10d_prev"] = g["_wave_day"].shift(1).rolling(10, min_periods=1).sum().reset_index(level=0, drop=True).fillna(0.0)
    df["waves_5d_prev"] = g["_wave_day"].shift(1).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).fillna(0.0)
    df.drop(columns=["_wave_day"], inplace=True)
    return df


def main() -> None:
    df = load_prices("2024-09-01", "2026-12-03")
    df = attach_chip_sw2_and_limits(df, "2026-12-03")
    df = attach_sw2_mainline(df, "2026-12-03")
    df = build_zsxq_features(df, "2026-12-03")
    # Save from 2025-01-01 onwards (keep Jan 2025 as extra buffer; ZSXQ starts 2025-02-13)
    out = df[df["dt"] >= "2025-02-01"].copy()
    assert_no_forbidden(out, "final_cache")
    cache_pq = CACHE_DIR / "pit_panel_2025_2026.parquet"
    out.to_parquet(cache_pq, index=False)
    print(f"Saved {cache_pq}: rows={len(out)}, dates={out['dt'].nunique()}, cols={len(out.columns)}")


if __name__ == "__main__":
    main()
