#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_pools.py — Build strict-PIT Y4a & Y5 pools, daily panel, abn resets, and 5m cache."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TRACK_DIR = Path(__file__).resolve().parent
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from _data_pit import CACHE_DIR, ROOT, SFC_PQ, load_cal_and_idx, load_overlap_sets, load_zdjk_fn, round_half_up_2
from _data_5m_kpl import load_5m_pit_only, load_kpl_plate_heat, load_lhb_1d_full, load_mkt_ecology

W2_DIR = str(ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
TR_DIR = str(ROOT / "sim-portfolio/backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2")
for _p in (W2_DIR, TR_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from _abn_pit import compute_abn_space_map  # noqa: E402
from _common_26h2 import compute_abn_series_for_codes  # noqa: E402


def build_base_df() -> tuple[pd.DataFrame, list[str], dict[str, dict[str, float]], pd.DataFrame]:
    cal, idx_maps, _ = load_cal_and_idx()
    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt",
        "streak", "reopen_cnt", "first_seal_hhmm", "seal_ratio",
        "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", "2021-07-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"]) & (df["board_type"] != "30cm")].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    eco = load_mkt_ecology(df)
    kpl = load_kpl_plate_heat(df)
    lhb = load_lhb_1d_full("2021-07-01")
    df = df.merge(lhb, on=["date", "code6"], how="left").merge(kpl, on=["date", "code6"], how="left")
    for c in ("lhb1d_yz_pos_net_yi", "lhb1d_yz_net_yi", "lhb1d_yz_max_net_yi", "lhb1d_inst_net_yi", "lhb1d_quant_net_yi", "lhb1d_lasa_pct", "lhb1d_famous_net_yi"):
        df[c] = df[c].fillna(0.0)
    df["lhb1d_listed"] = df["lhb1d_listed"].fillna(False)
    df["plate_zt_cnt"] = df["plate_zt_cnt"].fillna(0).astype(np.int32)
    df["plate_avg_ret"] = df["plate_avg_ret"].fillna(0.0)

    lim = np.where(df["mkt"] == "20cm", 0.20, 0.10)
    df["zt_px"] = round_half_up_2(df["pre_close"].to_numpy(float) * (1.0 + lim))
    df["dt_px"] = round_half_up_2(df["pre_close"].to_numpy(float) * (1.0 - lim))
    df["open_at_zt"] = df["open"] >= (df["zt_px"] - 1e-4)
    df["open_at_dt"] = df["open"] <= (df["dt_px"] + 1e-4)
    df["close_at_dt"] = df["is_dt"].fillna(False) | (df["close"] <= df["dt_px"] + 1e-4)
    df["hit_zt_intra"] = df["high"] >= (df["zt_px"] - 1e-4)
    pc_s = df["pre_close"].replace(0, np.nan)
    df["high_ret"] = df["high"] / pc_s - 1.0
    df["low_ret"] = df["low"] / pc_s - 1.0
    df["amp"] = (df["high"] - df["low"]) / pc_s
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    return df, cal, idx_maps, eco


def add_features_and_extract() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df, cal, idx_maps, eco = build_base_df()

    n = len(df)
    idx_a = np.arange(n, dtype=np.int32)
    chg = (df["code6"] != df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx_a, 0))
    lz = np.maximum.accumulate(np.where(df["is_zt"].fillna(False).values, idx_a, -1))
    df["ds_zt"] = np.where(lz >= gs, idx_a - lz, 999).astype(np.int32)

    g = df.groupby("code6", sort=False)
    df["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma10_adj"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    df["ma20_adj"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["amt_5d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["amt_5d_prev"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    df["vol_ratio_5d"] = np.where(df["amt_5d_prev"] > 0, df["amt_yi"] / df["amt_5d_prev"], np.nan)
    df["amt_vs_ma5"] = np.where(df["amt_5d_mean"] > 0, df["amt_yi"] / df["amt_5d_mean"], np.nan)
    df["max_stk_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["max_stk_45d"] = g["streak"].transform(lambda s: s.rolling(45, min_periods=1).max())
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["is_down"] = (df["ret"].fillna(0.0) < 0.0).astype(int)
    df["consec_down"] = df["is_down"].groupby((df["is_down"] == 0).cumsum()).cumsum() * df["is_down"]

    sh_cols = [
        "date", "is_st", "listed_days", "open", "high", "low", "close", "adj_close", "ret",
        "high_ret", "low_ret", "amp", "amt_yi", "real_turn", "vol_ratio_5d", "amt_vs_ma5",
        "ma5_adj", "ma10_adj", "ma20_adj", "real_free_mcap_yi", "is_zt", "is_dt",
        "hit_zt_intra", "streak", "prev_streak", "max_stk_20d", "max_stk_45d", "ds_zt",
        "consec_down", "reopen_cnt", "first_seal_hhmm", "seal_ratio",
        "lhb1d_listed", "lhb1d_yz_pos_net_yi", "lhb1d_yz_net_yi", "lhb1d_yz_max_net_yi",
        "lhb1d_inst_net_yi", "lhb1d_quant_net_yi", "lhb1d_lasa_pct", "lhb1d_famous_net_yi",
        "plate_zt_cnt", "plate_avg_ret", "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    for c in sh_cols:
        df[f"t1_{c}"] = g[c].shift(1)

    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    consec = df["date"].map(prev_cal) == df["t1_date"]
    hyg = (
        df["date"].between("2021-11-01", "2026-12-11") & consec
        & (~df["is_st"].fillna(True)) & (~df["t1_is_st"].fillna(True))
        & (df["listed_days"].fillna(0) > 20) & (df["t1_listed_days"].fillna(0) > 5)
        & (~df["open_at_zt"].fillna(True)) & (df["open"] > 0) & (df["close"] > 0)
    )
    cand_y4a = hyg & df["t1_hit_zt_intra"].fillna(False) & (~df["t1_is_zt"].fillna(False)) & (df["t1_amt_yi"].fillna(0) >= 3.0)
    cand_y5 = hyg & (df["mkt"] != "20cm") & (df["t1_max_stk_45d"].fillna(0) >= 3) & df["t1_ds_zt"].between(1, 6) & (df["t1_amt_yi"].fillna(0) >= 5.0) & (df["t1_ret"].fillna(1) <= 0.0)
    sub = df[cand_y4a | cand_y5].copy().reset_index(drop=True)
    sub["is_pool_y4a"] = cand_y4a[cand_y4a | cand_y5].to_numpy()
    sub["is_pool_y5"] = cand_y5[cand_y4a | cand_y5].to_numpy()
    sub = sub.rename(columns={"open": "t0_open", "pre_close": "t0_pre_close", "open_ret": "t0_open_ret", "zt_px": "t0_zt_px", "dt_px": "t0_dt_px"})
    _finish_save(df, sub, cal, idx_maps, eco, t0)


def _finish_save(
    df: pd.DataFrame, sub: pd.DataFrame, cal: list[str],
    idx_maps: dict[str, dict[str, float]], eco: pd.DataFrame, t0: float,
) -> None:
    need_codes = sorted(sub["code6"].unique().tolist())
    pcols = ["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "qfq_factor", "adj_close", "ret", "zt_px", "dt_px", "is_zt", "open_at_dt", "close_at_dt"]
    pnl = df[df["code6"].isin(need_codes)][pcols].copy()
    pnl.to_parquet(CACHE_DIR / "_daily_panel.parquet", index=False, compression="zstd")

    _, rst_map = compute_abn_series_for_codes(pnl[["date", "code6", "adj_close"]].assign(listed_days=100.0), cal, idx_maps)
    with open(CACHE_DIR / "_abn_resets.pkl", "wb") as f:
        pickle.dump(rst_map, f)

    pairs = set(zip(sub["code6"], sub["t1_date"].astype(str)))
    abn_map = compute_abn_space_map(need_codes, pairs)
    sp = [abn_map.get((c, str(d)), (100.0, 200.0, 100.0)) for c, d in zip(sub["code6"], sub["t1_date"])]
    sub["t1_sp10"], sub["t1_sp30"], sub["t1_min_abn"] = [x[0] for x in sp], [x[1] for x in sp], [x[2] for x in sp]
    zdjk_fn = load_zdjk_fn()
    sub["zdjk_ext"] = [zdjk_fn(str(r.t1_date), str(r.date), str(r.code6)) for r in sub.itertuples(index=False)]
    sub["a14_pass"] = (
        (~sub["t1_zdjk_active"].fillna(False)) & (~sub["zdjk_ext"])
        & (sub["t1_reg_letter_10d"].fillna(0) == 0) & (sub["t1_halt_10d"].fillna(0) == 0)
        & (~sub["t1_tox_90d"].fillna(False)) & (sub["t1_sp10"] > 0.0) & (sub["t1_sp30"] > 18.0)
    )
    sub = sub.merge(eco, on="date", how="left")
    ov_sets = load_overlap_sets()
    ps_sub = list(zip(sub["date"].astype(str), sub["code6"].astype(str)))
    for k, sset in ov_sets.items():
        sub[k] = [p in sset for p in ps_sub]
    sub["any_act"] = sub["ov_s5_all"] | sub["ov_sabn12"] | sub["ov_c3"] | sub["ov_m5b"]

    # Check 5m coverage from all_strategies_5m_complete_pit.parquet strictly for D1 (and T0)
    next_cal = {cal[i - 1]: cal[i] for i in range(1, len(cal))}
    sub["d1_date"] = sub["date"].map(next_cal).fillna("")
    op_m = {(c, d): float(o) for c, d, o in zip(pnl["code6"], pnl["date"], pnl["open"])}
    cl_m = {(c, d): float(cl) for c, d, cl in zip(pnl["code6"], pnl["date"], pnl["close"])}
    need_5m = {(str(r.code6), str(r.d1_date)) for r in sub.itertuples(index=False) if r.d1_date}
    bars = load_5m_pit_only(need_5m, op_m, cl_m)
    sub["has_5m_d1"] = [(str(r.code6), str(r.d1_date)) in bars for r in sub.itertuples(index=False)]

    sub[sub["is_pool_y4a"]].to_parquet(CACHE_DIR / "y4a_pool.parquet", index=False, compression="zstd")
    sub[sub["is_pool_y5"]].to_parquet(CACHE_DIR / "y5_pool.parquet", index=False, compression="zstd")
    y4a_n, y5_n = int(sub["is_pool_y4a"].sum()), int(sub["is_pool_y5"].sum())
    print(f"Pools built in {time.time()-t0:.1f}s: Y4a_pool={y4a_n} (5m_d1={int(sub.loc[sub['is_pool_y4a'],'has_5m_d1'].sum())}), Y5_pool={y5_n} (5m_d1={int(sub.loc[sub['is_pool_y5'],'has_5m_d1'].sum())})")


if __name__ == "__main__":
    add_features_and_extract()
