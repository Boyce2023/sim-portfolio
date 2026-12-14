#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_washout_panel.py — Build 5Y strict-PIT active dragon washout panel & daily price cache."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))

import _w2c_common as w2c  # noqa: E402
import _w2c_lhb_abn as wla  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _jw_assembler as jwa  # noqa: E402


def main() -> None:
    t0 = time.time()
    cal, idx_maps, _ = w2c.load_cal_and_idx()
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]
    ov_sets = w2c.load_overlap_sets()

    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "ret_20d",
        "is_zt", "is_yizi", "is_dt", "streak", "reopen_cnt",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    df = pq.read_table(w2c.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-08-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    # Identify active dragon codes (ever >=3 streak 10cm, >=2 streak 20cm, or ret_20d >= 0.35 non-ST)
    non_st = (~df["is_st"].fillna(True)) & (df["listed_days"].fillna(0) >= 20)
    qual_day = non_st & (
        ((df["mkt"] != "20cm") & (df["streak"].fillna(0) >= 3))
        | ((df["mkt"] == "20cm") & (df["streak"].fillna(0) >= 2))
        | (df["ret_20d"].fillna(-9) >= 0.35)
    )
    cand_codes = set(df.loc[qual_day, "code6"].unique())
    df = df[df["code6"].isin(cand_codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    print(f"Filtered to {len(cand_codes)} active dragon codes, {len(df)} rows in {time.time()-t0:.1f}s")

    # Compute rolling T-day features, then shift(1) to T-1 strictly
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    df["high_ret"] = np.where(df["pre_close"] > 0, df["high"] / df["pre_close"] - 1.0, 0.0)
    df["low_ret"] = np.where(df["pre_close"] > 0, df["low"] / df["pre_close"] - 1.0, 0.0)
    df["is_zt_b"] = df["is_zt"].fillna(False).astype(bool)
    df["is_dt_b"] = df["is_dt"].fillna(False).astype(bool)

    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    chg = (df["code6"] != df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    lz = np.maximum.accumulate(np.where(df["is_zt_b"].values, idx, -1))
    df["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)

    g = df.groupby("code6", sort=False)
    df["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma10_adj"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    df["ma20_adj"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["amt_5d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["max_stk_45d"] = g["streak"].transform(lambda s: s.rolling(45, min_periods=1).max())
    df["max_ret20_45d"] = g["ret_20d"].transform(lambda s: s.rolling(45, min_periods=1).max())
    df["ret_2d"] = g["adj_close"].pct_change(2)
    df["is_down"] = (df["ret"].fillna(0.0) < 0.0).astype(int)
    df["consec_down"] = df["is_down"].groupby((df["is_down"] == 0).cumsum()).cumsum() * df["is_down"]

    # Attach 1-day LHB features (strictly T-1)
    lhb = wla.build_1d_lhb_features(cand_codes, cal)
    df = df.merge(lhb, on=["date", "code6"], how="left")
    df["lhb_1d_lasa_pct"] = df["lhb_1d_lasa_pct"].fillna(0.0)
    df["lhb_1d_yz_net_yi"] = df["lhb_1d_yz_net_yi"].fillna(0.0)
    df["is_yz_anchor_30m"] = df["is_yz_anchor_30m"].fillna(False)
    df["yz_anchor_15d"] = df.groupby("code6", sort=False)["is_yz_anchor_30m"].transform(lambda s: s.rolling(15, min_periods=1).sum() > 0)

    # Abnormality space (causal at T)
    sp_map, _ = c26.compute_abn_series_for_codes(df, cal, idx_maps)
    sp_vals = [sp_map.get((d, c), (100.0, 200.0)) for d, c in zip(df["date"], df["code6"])]
    df["sp10"] = [v[0] for v in sp_vals]
    df["sp30"] = [v[1] for v in sp_vals]
    df["min_abn_space"] = np.minimum(df["sp10"], df["sp30"])

    # Compute T-0 limit prices & save _cache_daily_panel.parquet
    df["zt_px"] = [w2c.calc_zt_px(pc, m) for pc, m in zip(df["pre_close"], df["mkt"])]
    df["dt_px"] = [w2c.round_half_up_2(pc * (0.80 if m == "20cm" else 0.90)) if (np.isfinite(pc) and pc > 0) else np.nan for pc, m in zip(df["pre_close"], df["mkt"])]
    df["open_at_dt"] = df["open"].notna() & df["dt_px"].notna() & (df["open"] <= df["dt_px"] + 0.011)
    df["close_at_dt"] = df["close"].notna() & df["dt_px"].notna() & (df["close"] <= df["dt_px"] + 0.011)
    df["buyable_open"] = (~df["is_st"].fillna(True)) & df["open"].notna() & (df["open"] > 0) & df["zt_px"].notna() & (df["open"] < df["zt_px"] - 1e-6)

    # Shift T-1 features cleanly per stock
    g = df.groupby("code6", sort=False)
    shift_cols = [
        "date", "is_st", "listed_days", "open", "high", "low", "close", "adj_close", "ret", "open_ret",
        "high_ret", "low_ret", "ret_2d", "amt_yi", "amt_5d_mean", "real_turn", "is_zt_b", "reopen_cnt",
        "ds_zt", "ma5_adj", "ma10_adj", "ma20_adj", "max_stk_45d", "max_ret20_45d", "consec_down",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "lhb_1d_lasa_pct", "lhb_1d_yz_net_yi", "yz_anchor_15d", "sp10", "sp30", "min_abn_space",
    ]
    for c in shift_cols:
        df[f"t1_{c}"] = g[c].shift(1)

    # Market context (T-1)
    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    sfc_m = pq.read_table(w2c.SFC_PQ, columns=["date", "mkt", "amt_yi"], filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-08-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    mt = sfc_m.groupby("date")["amt_yi"].sum().div(10000.0).sort_index()
    mt_t1 = mt.shift(1).rename("t1_mkt_t").reset_index()
    df = df.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt"]], on="date", how="left").merge(mt_t1, on="date", how="left")

    # Save daily cache for simulation
    panel_cols = ["date", "code6", "name", "mkt", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "zt_px", "dt_px", "is_zt_b", "is_dt_b", "open_at_dt", "close_at_dt"]
    df[panel_cols].to_parquet(w2c.W2C_DIR / "_cache_daily_panel.parquet", index=False)

    # Filter to candidate washout days (2021-11-01..2026-12-11)
    next_ok = df["t1_date"].isin(set(cal)) & (df["date"] > df["t1_date"])
    # Require consecutive trading days (prev calendar day == t1_date)
    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    consec_cal = df["date"].map(prev_cal) == df["t1_date"]
    dragon_ok = (
        (df["date"] >= "2021-11-01") & (df["date"] <= "2026-12-11") & consec_cal
        & (~df["is_st"].fillna(True)) & (~df["t1_is_st"].fillna(True)) & (df["t1_listed_days"].fillna(0) >= 20)
        & (
            ((df["mkt"] != "20cm") & (df["t1_max_stk_45d"].fillna(0) >= 3))
            | ((df["mkt"] == "20cm") & (df["t1_max_stk_45d"].fillna(0) >= 2))
            | (df["t1_max_ret20_45d"].fillna(-9) >= 0.35)
        )
        & df["t1_ds_zt"].between(1, 45)
        & (df["t1_amt_yi"].fillna(0) >= 3.0)
    )
    wash_ok = (
        (df["t1_ret"].fillna(0) <= -0.025)
        | ((df["t1_high_ret"].fillna(0) - df["t1_ret"].fillna(0) >= 0.05) & (df["t1_ret"].fillna(0) < 0.0))
        | ((df["t1_consec_down"].fillna(0) >= 2) & (df["t1_ret_2d"].fillna(0) <= -0.04))
    )
    cand = df[dragon_ok & wash_ok].copy().reset_index(drop=True)

    # A1..A4 + external zdjk + overlap tags + 5m availability
    cand["zdjk_ext"] = [zdjk_fn(r.t1_date, r.date, r.code6) for r in cand.itertuples(index=False)]
    cand["a14_pass"] = (
        (cand["t1_sp10"] > 0.0) & (cand["t1_sp30"] > 18.0)
        & (cand["t1_reg_letter_10d"].fillna(0) == 0) & (cand["t1_halt_10d"].fillna(0) == 0)
        & (~cand["t1_zdjk_active"].fillna(False)) & (~cand["t1_tox_90d"].fillna(False))
        & (~cand["zdjk_ext"])
    )
    cand["above_ma20"] = cand["t1_adj_close"] >= cand["t1_ma20_adj"]
    cand["above_ma10"] = cand["t1_adj_close"] >= cand["t1_ma10_adj"]
    cand["amt_vs_ma5"] = cand["t1_amt_yi"] / cand["t1_amt_5d_mean"].replace(0, np.nan)

    pairs = list(zip(cand["date"], cand["code6"]))
    cand["ov_s5_trig"] = [p in ov_sets["s5_trig"] for p in pairs]
    cand["ov_s5_shigh"] = [p in ov_sets["s5_shigh"] for p in pairs]
    cand["ov_univ_shigh_exact"] = [p in ov_sets["univ_shigh_exact"] for p in pairs]
    cand["ov_univ_shigh_d1"] = [p in ov_sets["univ_shigh_d1"] for p in pairs]
    cand["ov_abn12"] = [p in ov_sets["abn12"] for p in pairs]
    cand["ov_c3_a14"] = [p in ov_sets["c3_a14"] for p in pairs]
    cand["ov_m5b_a14"] = [p in ov_sets["m5b_a14"] for p in pairs]

    # Check 5m availability (only on cand pairs!)
    op_map = {(r.code6, r.date): float(r.open) for r in cand.itertuples(index=False) if np.isfinite(r.open)}
    cl_map = {(r.code6, r.date): float(r.close) for r in cand.itertuples(index=False) if np.isfinite(r.close)}
    need_5m = {(r.code6, r.date) for r in cand.itertuples(index=False)}
    bars_5m = w2c.load_verified_5m_bars(need_5m, op_map, cl_map)
    cand["has_5m"] = [(r.code6, r.date) in bars_5m for r in cand.itertuples(index=False)]

    cand.to_parquet(w2c.W2C_DIR / "washout_panel_pit.parquet", index=False)
    print(f"[01_build_washout_panel DONE in {time.time()-t0:.1f}s] cand={len(cand)}, buyable_open={int(cand['buyable_open'].sum())}, a14={int(cand['a14_pass'].sum())}, has_5m={int(cand['has_5m'].sum())} ({cand['has_5m'].mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
