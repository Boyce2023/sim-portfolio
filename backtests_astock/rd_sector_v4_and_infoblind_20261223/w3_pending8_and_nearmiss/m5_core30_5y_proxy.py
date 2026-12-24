#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m5_core30_5y_proxy.py — Full-horizon (2021-2024) DAILY-OHLC PROXY check for s_core30_ma5_watch
(Because verified 5m core30_ma5_trades.parquet covers 2025-01-02..2026-12-10 only.)
Strictly tagged as DAILY_PROXY (非5m精确撮合). Zero yfinance, zero valuation multiples.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock/rd_sector_v4_and_infoblind_20261223/w3_pending8_and_nearmiss"

sys.path.insert(0, str(OUT_DIR))
from m4_run_audit import _load_hs300, eval_d15  # noqa: E402


def main() -> None:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "low", "close", "pre_close", "adj_close", "ret", "amt_yi",
        "ret_20d", "dist_ma20", "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    df = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=cols,
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2020-12-01"), ("date", "<=", "2026-12-15")],
    )
    df["date"] = df["date"].astype(str).str[:10]
    df["c6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last")

    # Daily market breadth adv_pct strictly on T-1
    valid_b = df[(df["close"] > 0) & (df["pre_close"] > 0)]
    adv_map = ((valid_b["close"] > valid_b["pre_close"]).groupby(valid_b["date"]).mean() * 100.0).to_dict()

    # PIT MA5 on adj_close
    g = df.groupby("c6", sort=False)
    df["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["next_date"] = g["date"].shift(-1)
    df["next_open"] = g["open"].shift(-1)
    df["next_pre_close"] = g["pre_close"].shift(-1)
    df["next_low"] = g["low"].shift(-1)
    df["next_close"] = g["close"].shift(-1)
    df["next_adj"] = g["adj_close"].shift(-1)
    df["next_qfq"] = df["next_adj"] / df["next_close"].replace(0, np.nan)
    # T+1 (buy day D0+1) open, T+3 close
    df["d1_date"] = g["date"].shift(-2)
    df["d1_open_adj"] = g["open"].shift(-2) * g["adj_close"].shift(-2) / g["close"].shift(-2).replace(0, np.nan)
    df["d3_date"] = g["date"].shift(-4)
    df["d3_close_adj"] = g["adj_close"].shift(-4)
    df["d1_close_adj"] = g["adj_close"].shift(-2)

    # Cross-sectional ret20_rk on sig_date
    clean_cs = (~df["is_st"].fillna(True)) & (df["listed_days"].fillna(0) >= 20)
    df["ret20_rk"] = df["ret_20d"].where(clean_cs).groupby(df["date"]).rank(pct=True)
    df["adv_pct"] = df["date"].map(adv_map)

    mask = (
        (df["date"] >= "2021-01-04")
        & (df["adv_pct"] < 35.0)
        & (~df["is_st"].fillna(True))
        & (df["listed_days"].fillna(0) >= 30)
        & (~df["zdjk_active"].fillna(False))
        & (df["reg_letter_10d"].fillna(0) == 0)
        & (~df["tox_90d"].fillna(False))
        & (df["close"] > 0)
        & (df["amt_yi"].fillna(0.0) >= 30.0)
        & (df["ret20_rk"].fillna(0.0) >= 0.95)
        & (df["dist_ma20"].fillna(-1.0) > 0.0)
        & df["ma5_adj"].notna()
        & (df["adj_close"] >= df["ma5_adj"] * 0.995)
    )
    cand = df.loc[mask].copy()
    cand = cand.dropna(subset=["next_open", "next_low", "next_pre_close", "next_adj", "d1_open_adj", "d3_close_adj"])
    # Adjust MA5 into next_date raw price terms
    adj_mult = cand["adj_close"] / cand["close"]
    ma5_raw = cand["ma5_adj"] / adj_mult
    touch_px = ma5_raw * 1.003
    open_ret = cand["next_open"] / cand["next_pre_close"] - 1.0
    lim = np.where(cand["mkt"] == "20cm", 1.20, 1.10)
    dt_cut = cand["next_pre_close"] * (2.0 - lim) + 0.005
    zt_cut = cand["next_pre_close"] * lim - 0.005
    low_open_ok = open_ret <= -0.005
    touched = (cand["next_low"] <= touch_px) | (cand["next_open"] <= touch_px)
    trig = cand[low_open_ok & touched & (cand["next_open"] > dt_cut) & (cand["next_open"] < zt_cut)].copy()

    # Proxy buy price: min(next_open, touch_px) converted to adj scale
    buy_raw = np.minimum(trig["next_open"], touch_px[low_open_ok & touched & (cand["next_open"] > dt_cut) & (cand["next_open"] < zt_cut)])
    buy_adj = buy_raw * trig["next_qfq"]
    # X9_Asym_T1Cut_T3 proxy: if D1 open < -2% vs buy? Actually vs D0 close: d1_open_adj / next_adj - 1 < -0.02
    d1_op_gap = trig["d1_open_adj"] / trig["next_adj"] - 1.0
    cut_mask = d1_op_gap < -0.02
    sell_adj = np.where(cut_mask, trig["d1_open_adj"], trig["d3_close_adj"])
    trig["exit_date"] = np.where(cut_mask, trig["d1_date"], trig["d3_date"])
    trig["buy_date"] = trig["next_date"]
    trig["gross_ret"] = sell_adj / buy_adj - 1.0
    trig["net_ret_080"] = (1.0 + trig["gross_ret"]) * (1.0 - 0.008) - 1.0
    trig["net_ret_120"] = (1.0 + trig["gross_ret"]) * (1.0 - 0.012) - 1.0
    trig["score"] = trig["amt_yi"]

    # Join v4 & print 5Y proxy stats
    v4 = pd.read_parquet(OUT_DIR / "sector_v4_master_map.parquet")[["code6", "v4_bucket", "v4_is_core"]]
    trig = trig.drop(columns=["code6"], errors="ignore").merge(v4, left_on="c6", right_on="code6", how="left")
    trig["code6"] = trig["c6"]
    trig["v4_bucket"] = trig["v4_bucket"].fillna("NOT_IN_V4")

    hmap, hkeys = _load_hs300()
    rows = []
    for wnm, lo, hi in [
        ("ALL_21_26", "2021-01-01", "2026-12-31"),
        ("2021_2024", "2021-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026_OOS", "2026-01-01", "2026-12-31"),
        ("2026_11_PLUS", "2026-11-01", "2026-12-31"),
    ]:
        sub = trig[(trig["buy_date"] >= lo) & (trig["buy_date"] <= hi)]
        if sub.empty:
            continue
        m = eval_d15(sub, hmap, hkeys, "net_ret_120", lo, hi)
        rows.append({"window": wnm, "filter": "BASE", **m})
        sc = sub[sub["v4_bucket"].isin(["CORE_SINGLE", "CORE_DUAL"])]
        if not sc.empty:
            mc = eval_d15(sc, hmap, hkeys, "net_ret_120", lo, hi)
            rows.append({"window": wnm, "filter": "V4_CORE_ONLY", **mc})
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "core30_5y_daily_proxy_check.csv", index=False)
    print("=== CORE30 5Y DAILY-OHLC PROXY (120bps, NON-5m) ===")
    print(out_df[["window", "filter", "n", "wr%", "mean%", "med%", "s1_x", "s1_mdd%", "s2_x", "hs300_x", "s1_ex300_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
