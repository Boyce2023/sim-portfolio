#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_y5_y6_panels.py — Build T-1 market ecology, Y5 (C4_ds2_5 refine) & Y6 (Zhongjun trend washout) PIT panels."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np, pandas as pd, pyarrow.parquet as pq

W3R_DIR = Path(__file__).resolve().parent
if str(W3R_DIR) not in sys.path:
    sys.path.insert(0, str(W3R_DIR))
import _y_common as yc
import _w2c_common as w2c
import _w2c_lhb_abn as wla
import _common_26h2 as c26
import _jw_assembler as jwa


def build_mkt_ecology(cal: list[str]) -> pd.DataFrame:
    df = pq.read_table(
        w2c.SFC_PQ,
        columns=["date", "code6", "mkt", "is_st", "ret", "amt_yi", "is_zt", "is_dt", "streak"],
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-08-01")],
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[~df["is_st"].fillna(True)].sort_values(["code6", "date"], kind="mergesort")
    g = df.groupby("code6", sort=False)
    df["prev_stk"] = g["streak"].shift(1).fillna(0)
    df["prev_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["is_zt_b"] = df["is_zt"].fillna(False).astype(bool)
    df["is_dt_b"] = df["is_dt"].fillna(False).astype(bool)

    d_10 = df[df["mkt"] != "20cm"]
    max_lb = d_10.groupby("date")["streak"].max().fillna(0).rename("mkt_max_lb")
    lb2 = df[df["prev_stk"] >= 2]
    lb_prem = lb2.groupby("date")["ret"].mean().mul(100.0).rename("lb_prem")
    lb_promo = lb2.groupby("date")["is_zt_b"].mean().mul(100.0).rename("lb_promo")
    zt1 = df[df["prev_zt"]]
    zt1_prem = zt1.groupby("date")["ret"].mean().mul(100.0).rename("zt1_prem")
    zt1_promo = zt1.groupby("date")["is_zt_b"].mean().mul(100.0).rename("zt1_promo")
    mkt_t = df.groupby("date")["amt_yi"].sum().div(10000.0).rename("mkt_t")

    eco = pd.DataFrame({"date": sorted(df["date"].unique())}).set_index("date")
    eco = eco.join([max_lb, lb_prem, lb_promo, zt1_prem, zt1_promo, mkt_t]).sort_index()
    eco_t1 = eco.shift(1).rename(columns={c: f"t1_{c}" for c in eco.columns}).reset_index()

    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    eco_t1 = eco_t1.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], on="date", how="left")
    eco_t1.to_parquet(W3R_DIR / "_cache_mkt_eco_pit.parquet", index=False)
    return eco_t1


def build_y5_panel(eco: pd.DataFrame, ov: dict[str, set[tuple[str, str]]]) -> pd.DataFrame:
    w2c_pq = pd.read_parquet(yc.W2C_DIR / "washout_panel_pit.parquet")
    w2c_pq["w_un"] = (w2c_pq["t1_ret"] <= -0.03) | ((w2c_pq["t1_high_ret"] - w2c_pq["t1_ret"] >= 0.06) & (w2c_pq["t1_ret"] < 0.0))
    y5 = w2c_pq[
        w2c_pq["buyable_open"] & w2c_pq["a14_pass"] & (w2c_pq["mkt"] != "20cm")
        & (w2c_pq["t1_max_stk_45d"].fillna(0) >= 4) & w2c_pq["w_un"]
        & (w2c_pq["t1_amt_yi"] >= 10.0) & (w2c_pq["t1_real_turn"] >= 15.0)
        & w2c_pq["t1_ds_zt"].between(1, 5) & w2c_pq["open_ret"].between(-0.005, 0.055)
    ].copy()
    drop_dup = [c for c in ("t1_mkt_t", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt") if c in y5.columns]
    y5 = y5.drop(columns=drop_dup).merge(eco, on="date", how="left")
    pairs = list(zip(y5["date"], y5["code6"]))
    for k in ("S5.0", "Core30_full", "duli20cm_full", "L5.2", "abn12", "c3_a14", "m5b_a14"):
        y5[f"ov_{k.replace('.', '_')}"] = [p in ov[k] for p in pairs]
    y5.to_parquet(W3R_DIR / "_cache_y5_panel.parquet", index=False)
    return y5


def build_y6_panel(cal: list[str], idx_maps: dict[str, dict[str, float]], eco: pd.DataFrame, ov: dict[str, set[tuple[str, str]]]) -> pd.DataFrame:
    zdjk_fn = jwa.load_joint_base()["zdjk_fn"]
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close", "pre_close",
        "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "ret_20d",
        "amt_20d_mean", "zt_cnt_20d", "is_zt", "is_dt", "streak", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    df = pq.read_table(w2c.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-08-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)
    qual = (~df["is_st"].fillna(True)) & (df["listed_days"].fillna(0) >= 20) & (df["amt_20d_mean"].fillna(0) >= 8.0) & ((df["zt_cnt_20d"].fillna(0) >= 1) | (df["ret_20d"].fillna(-9) >= 0.20))
    codes = set(df.loc[qual, "code6"].unique())
    df = df[df["code6"].isin(codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    df["is_zt_b"] = df["is_zt"].fillna(False).astype(bool)
    df["is_dt_b"] = df["is_dt"].fillna(False).astype(bool)
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    df["adj_low"] = np.where(df["qfq_factor"] > 0, df["low"] / df["qfq_factor"], np.nan)
    g = df.groupby("code6", sort=False)
    df["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma10_adj"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    df["ma20_adj"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["amt_5d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["max_stk_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())

    lhb = wla.build_1d_lhb_features(codes, cal)
    df = df.merge(lhb, on=["date", "code6"], how="left")
    df["lhb_1d_lasa_pct"] = df["lhb_1d_lasa_pct"].fillna(0.0)
    df["yz_anchor_15d"] = df.groupby("code6", sort=False)["is_yz_anchor_30m"].transform(lambda s: s.fillna(False).rolling(15, min_periods=1).sum() > 0)
    sp_map, _ = c26.compute_abn_series_for_codes(df, cal, idx_maps)
    sp_v = [sp_map.get((d, c), (100.0, 200.0)) for d, c in zip(df["date"], df["code6"])]
    df["sp10"], df["sp30"] = [v[0] for v in sp_v], [v[1] for v in sp_v]
    df["min_abn_space"] = np.minimum(df["sp10"], df["sp30"])

    df["zt_px"] = [yc.calc_zt_px(pc, m) for pc, m in zip(df["pre_close"], df["mkt"])]
    df["dt_px"] = [yc.calc_dt_px(pc, m) for pc, m in zip(df["pre_close"], df["mkt"])]
    df["open_at_dt"] = df["open"].notna() & df["dt_px"].notna() & (df["open"] <= df["dt_px"] + 0.011)
    df["close_at_dt"] = df["close"].notna() & df["dt_px"].notna() & (df["close"] <= df["dt_px"] + 0.011)
    df["buyable_open"] = (~df["is_st"].fillna(True)) & df["open"].notna() & (df["open"] > 0) & df["zt_px"].notna() & (df["open"] < df["zt_px"] - 1e-6)

    g = df.groupby("code6", sort=False)
    for c in ["date", "is_st", "listed_days", "open", "high", "low", "close", "adj_close", "adj_low", "ret", "amt_yi", "amt_5d_mean", "amt_20d_mean", "real_turn", "ret_20d", "zt_cnt_20d", "max_stk_20d", "ma5_adj", "ma10_adj", "ma20_adj", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "lhb_1d_lasa_pct", "yz_anchor_15d", "sp10", "sp30", "min_abn_space"]:
        df[f"t1_{c}"] = g[c].shift(1)

    pcols = ["date", "code6", "name", "mkt", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ma5_adj", "zt_px", "dt_px", "is_zt_b", "is_dt_b", "open_at_dt", "close_at_dt"]
    df[pcols].to_parquet(W3R_DIR / "_cache_y6_daily_panel.parquet", index=False)

    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    m_y6 = (
        df["date"].between("2021-11-01", "2026-12-11") & (df["date"].map(prev_cal) == df["t1_date"])
        & (~df["is_st"].fillna(True)) & (~df["t1_is_st"].fillna(True)) & (df["t1_listed_days"].fillna(0) >= 20)
        & (df["t1_amt_20d_mean"].fillna(0) >= 10.0) & (df["t1_ma5_adj"] > df["t1_ma10_adj"]) & (df["t1_ma10_adj"] > df["t1_ma20_adj"])
        & ((df["t1_zt_cnt_20d"].fillna(0) >= 1) | (df["t1_ret_20d"].fillna(-9) >= 0.20))
        & (df["t1_ret"].fillna(0) <= -0.025) & (df["t1_adj_close"] >= df["t1_ma20_adj"] * 0.98)
        & df["open_ret"].between(-0.07 - 1e-9, 0.06 + 1e-9)
    )
    y6 = df[m_y6].copy().reset_index(drop=True).merge(eco, on="date", how="left")
    y6["zdjk_ext"] = [zdjk_fn(r.t1_date, r.date, r.code6) for r in y6.itertuples(index=False)]
    y6["a14_pass"] = (y6["t1_sp10"] > 0) & (y6["t1_sp30"] > 18) & (y6["t1_reg_letter_10d"].fillna(0) == 0) & (y6["t1_halt_10d"].fillna(0) == 0) & (~y6["t1_zdjk_active"].fillna(False)) & (~y6["t1_tox_90d"].fillna(False)) & (~y6["zdjk_ext"])
    pairs = list(zip(y6["date"], y6["code6"]))
    for k in ("S5.0", "Core30_full", "duli20cm_full", "L5.2", "abn12", "c3_a14", "m5b_a14"):
        y6[f"ov_{k.replace('.', '_')}"] = [p in ov[k] for p in pairs]
    opm = {(r.code6, r.date): float(r.open) for r in y6.itertuples(index=False) if np.isfinite(r.open)}
    clm = {(r.code6, r.date): float(r.close) for r in y6.itertuples(index=False) if np.isfinite(r.close)}
    bars_5m = w2c.load_verified_5m_bars({(r.code6, r.date) for r in y6.itertuples(index=False)}, opm, clm)
    y6["has_5m"] = [(r.code6, r.date) in bars_5m for r in y6.itertuples(index=False)]
    y6.to_parquet(W3R_DIR / "_cache_y6_panel.parquet", index=False)
    return y6


def main() -> None:
    t0 = time.time()
    cal, idx_maps, _ = w2c.load_cal_and_idx()
    ov = yc.load_full_overlaps()
    eco = build_mkt_ecology(cal)
    y5 = build_y5_panel(eco, ov)
    y6 = build_y6_panel(cal, idx_maps, eco, ov)
    print(f"[01_build_y5_y6_panels DONE in {time.time()-t0:.1f}s] y5={len(y5)}, y6={len(y6)} (buyable={int(y6['buyable_open'].sum())}, 10cm={int((y6['mkt']!='20cm').sum())}, 20cm={int((y6['mkt']=='20cm').sum())}, has_5m={int(y6['has_5m'].sum())})")

if __name__ == "__main__":
    main()
