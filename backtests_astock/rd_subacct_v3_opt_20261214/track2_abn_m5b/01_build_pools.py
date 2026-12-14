#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_pools.py — Build unified strict-PIT mother pools & daily OHLC/5m caches for abn_combo & m5b."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _v3_common as vc  # noqa: E402
import _common_26h2 as c26  # noqa: E402
from _lhb_1d import load_pure_1d_lhb  # noqa: E402


def build_abn_combo_pool(ctx: dict, lhb_agg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build mother pools for S4_Pure (wide 10cm ds 1..3, turn>25) & C3 (wide 10cm+20cm ds 2..20, vol<=1.05)."""
    # 1. Wide S4 pool from stock_flow_chip_pit.parquet
    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "is_dt", "streak",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    sfc = pq.read_table(
        c26.SFC_PQ, columns=cols,
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-01-04")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["board_type"] != "30cm"].sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    cand_s4_codes = set(sfc.loc[(sfc["streak"] >= 3) & (~sfc["is_st"].fillna(True)) & (sfc["mkt"].isin(["SH10", "SZ10"])), "code6"].unique())
    s4_df = sfc[sfc["code6"].isin(cand_s4_codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    n = len(s4_df)
    idx = np.arange(n, dtype=np.int32)
    chg = (s4_df["code6"] != s4_df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    lz = np.maximum.accumulate(np.where(s4_df["is_zt"].astype(bool).values, idx, -1))
    s4_df["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)
    s4_df["max_stk20"] = s4_df.groupby("code6", sort=False)["streak"].rolling(20, min_periods=1).max().to_numpy(np.int32)
    s4_df["real_turn"] = np.where(
        s4_df["real_free_mcap_yi"].fillna(0.0) > 0.0,
        s4_df["amt_yi"].astype(float) / s4_df["real_free_mcap_yi"].astype(float) * 100.0,
        s4_df["turn_pct"].astype(float),
    )
    sp_map, rst_map = c26.compute_abn_series_for_codes(s4_df, ctx["cal"], ctx["idx_maps"])

    s4_df = s4_df.merge(
        lhb_agg[["date", "code6", "lhb1d_listed", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi", "lhb1d_yz_pos_net_yi", "lhb1d_inst_net_yi"]],
        on=["date", "code6"], how="left",
    )
    for c in ("lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi", "lhb1d_yz_pos_net_yi", "lhb1d_inst_net_yi"):
        s4_df[c] = s4_df[c].fillna(0.0)
    s4_df["lhb1d_lasa_lhb_pct"] = np.where(s4_df["lhb1d_total_buy_yi"] > 0, s4_df["lhb1d_lasa_buy_yi"] / s4_df["lhb1d_total_buy_yi"] * 100.0, 0.0)
    s4_df["lhb1d_lasa_amt_pct"] = np.where(s4_df["amt_yi"] > 0, s4_df["lhb1d_lasa_buy_yi"] / s4_df["amt_yi"] * 100.0, 0.0)

    # Shift T-1 columns for S4 candidate days (buy_date = date, sig_date = t1_date)
    g = s4_df.groupby("code6", sort=False)
    for c in ("date", "is_st", "listed_days", "ds_zt", "max_stk20", "amt_yi", "real_turn",
              "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
              "lhb1d_lasa_lhb_pct", "lhb1d_lasa_amt_pct", "lhb1d_yz_pos_net_yi", "lhb1d_inst_net_yi"):
        s4_df[f"t1_{c}"] = g[c].shift(1)

    prev_ok = s4_df["t1_date"] == s4_df["date"].map(ctx["prev_map"])
    m_s4 = (
        (s4_df["date"] >= "2021-11-01") & prev_ok
        & (~s4_df["is_st"].fillna(True)) & (~s4_df["t1_is_st"].fillna(True))
        & (~s4_df["is_yizi"].fillna(True)) & (s4_df["open"] > 0.0) & (s4_df["t1_listed_days"].fillna(0) > 20)
        & (s4_df["t1_max_stk20"] >= 3) & s4_df["t1_ds_zt"].between(1, 3)
        & (s4_df["t1_amt_yi"] >= 5.0) & (s4_df["t1_real_turn"] >= 25.0)
        & (s4_df["t1_reg_letter_10d"].fillna(0) == 0) & (s4_df["t1_halt_10d"].fillna(0) == 0)
        & (~s4_df["t1_zdjk_active"].fillna(False))
        & s4_df["open_ret"].between(-0.06, 0.06)
    )
    s4_pool = s4_df[m_s4].copy()
    sp_pairs = [sp_map.get((sd, c6), (100.0, 200.0)) for sd, c6 in zip(s4_pool["t1_date"], s4_pool["code6"])]
    s4_pool["t1_space_10d"] = [x[0] for x in sp_pairs]
    s4_pool["t1_space_30d"] = [x[1] for x in sp_pairs]
    s4_pool["t1_min_abn_space"] = np.minimum(s4_pool["t1_space_10d"], s4_pool["t1_space_30d"])
    s4_pool = s4_pool[(s4_pool["t1_min_abn_space"] > 0.0) & (s4_pool["t1_min_abn_space"] <= 15.0)].copy()
    s4_pool["t1_mkt_t"] = s4_pool["t1_date"].map(ctx["mkt_t_map"])
    s4_pool["leg"] = "S4_Pure"
    return s4_pool, sfc


def build_c3_pool(ctx: dict, lhb_agg: pd.DataFrame) -> pd.DataFrame:
    """Build wide C3 mother pool from univ_full_pit + lhb1d + wave_elo + zdjk_ext."""
    u = pd.read_parquet(vc.RD1_W2 / "_cache/univ_full_pit.parquet")
    u["date"] = u["date"].astype(str).str[:10]
    u["t1_date"] = u["t1_date"].astype(str).str[:10]
    u["code6"] = u["code6"].astype(str).str.zfill(6)
    m_c3 = (
        (u["date"] >= "2021-11-01") & u["is_species1"] & (~u["is_shigh_d1"]) & u["buyable_open"]
        & (~u["t1_zdjk_active"].fillna(False)) & (u["t1_reg_letter_10d"].fillna(0) == 0)
        & (u["t1_halt_10d"].fillna(0) == 0) & (~u["t1_tox_90d"].fillna(False))
        & (u["t1_space_10d"] > 0.0) & u["t1_ds_zt"].between(2, 20)
        & (u["t1_min_abn_space"] > 0.0) & (u["t1_min_abn_space"] <= 15.0)
        & (u["t1_amt_vs_ma5"] <= 1.05) & u["open_ret"].between(-0.06, 0.05)
    )
    c3 = u[m_c3].copy()
    c3 = c3.merge(
        lhb_agg[["date", "code6", "lhb1d_listed", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi", "lhb1d_yz_pos_net_yi", "lhb1d_inst_net_yi"]],
        left_on=["t1_date", "code6"], right_on=["date", "code6"], how="left", suffixes=("", "_lhb"),
    )
    if "date_lhb" in c3.columns:
        c3.drop(columns=["date_lhb"], inplace=True)
    for c in ("lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi", "lhb1d_yz_pos_net_yi", "lhb1d_inst_net_yi"):
        c3[f"t1_{c}"] = c3[c].fillna(0.0)
    c3["t1_lhb1d_lasa_lhb_pct"] = np.where(c3["t1_lhb1d_total_buy_yi"] > 0, c3["t1_lhb1d_lasa_buy_yi"] / c3["t1_lhb1d_total_buy_yi"] * 100.0, 0.0)
    c3["t1_lhb1d_lasa_amt_pct"] = np.where(c3["t1_amt_yi"] > 0, c3["t1_lhb1d_lasa_buy_yi"] / c3["t1_amt_yi"] * 100.0, 0.0)
    c3["t1_mkt_t"] = c3["t1_date"].map(ctx["mkt_t_map"])
    c3["leg"] = "C3_AbnCtrl"
    return c3


def attach_wave_and_zdjk(df: pd.DataFrame, date_col: str = "date", t1_col: str = "t1_date") -> pd.DataFrame:
    import _jw_assembler as jwa  # noqa: E402
    zdjk_fn = jwa.load_joint_base()["zdjk_fn"]
    df = df.copy()
    df["zdjk_ext"] = [zdjk_fn(str(sd), str(bd), str(c6)) for sd, bd, c6 in zip(df[t1_col], df[date_col], df["code6"])]
    we = pd.read_parquet(
        vc.SIM / "backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "code6", "miss_streak", "wave_elo_score"],
    ).sort_values(["as_of_date", "code6"]).drop_duplicates(["as_of_date", "code6"], keep="last")
    we["as_of_dt"] = pd.to_datetime(we["as_of_date"])
    df["_t1_dt"] = pd.to_datetime(df[t1_col])
    df = pd.merge_asof(
        df.sort_values("_t1_dt"),
        we.sort_values("as_of_dt").rename(columns={"miss_streak": "t1_wave_miss_streak", "wave_elo_score": "t1_wave_elo_score"}),
        left_on="_t1_dt", right_on="as_of_dt", by="code6", direction="backward",
    ).drop(columns=["_t1_dt", "as_of_dt", "as_of_date"])
    return df


def build_m5b_pool(ctx: dict) -> pd.DataFrame:
    p = pd.read_parquet(vc.W2_BIGCAP / "bigcap_youzi_anchor_pit.parquet")
    p["date"] = p["date"].astype(str).str[:10]
    p["t1_date"] = p["t1_date"].astype(str).str[:10]
    p["code6"] = p["code6"].astype(str).str.zfill(6)
    is_s4 = p["t1_days_since_zt"].isin([1, 2]) & (p["t1_real_turn"] > 35.0) & p["t1_min_abn_space"].between(0.01, 12.0)
    m_wide = (
        (p["date"] >= "2021-11-01") & p["t0_buyable_open"].fillna(False) & p["a13_pass"].fillna(False)
        & (~is_s4) & (p["t1_amt_20d_max"] >= 15.0) & p["t1_days_since_anchor_50m"].between(1, 30)
        & p["t1_min_abn_space"].between(0.01, 18.0) & (p["t1_vol_ratio_5d"] >= 1.05)
        & p["t0_open_ret"].between(-0.045, 0.045)
    )
    m5b = p[m_wide].copy()
    import _jw_assembler as jwa  # noqa: E402
    zdjk_fn = jwa.load_joint_base()["zdjk_fn"]
    m5b["zdjk_ext"] = [zdjk_fn(str(sd), str(bd), str(c6)) for sd, bd, c6 in zip(m5b["t1_date"], m5b["date"], m5b["code6"])]
    m5b["t1_mkt_t"] = m5b["t1_mkt_amt_yi"].fillna(0.0) / 10000.0
    return m5b


def main() -> None:
    t0 = time.time()
    vc.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ctx = c26.load_market_context()
    lhb_agg, _ = load_pure_1d_lhb("2021-07-01")
    s4_pool, sfc = build_abn_combo_pool(ctx, lhb_agg)
    s4_pool = attach_wave_and_zdjk(s4_pool)
    c3_pool = build_c3_pool(ctx, lhb_agg)
    c3_pool = attach_wave_and_zdjk(c3_pool)
    m5b_pool = build_m5b_pool(ctx)

    s4_pool.to_parquet(vc.CACHE_DIR / "s4_mother_pool.parquet", index=False)
    c3_pool.to_parquet(vc.CACHE_DIR / "c3_mother_pool.parquet", index=False)
    m5b_pool.to_parquet(vc.CACHE_DIR / "m5b_mother_pool.parquet", index=False)

    all_codes = sorted(set(s4_pool["code6"]) | set(c3_pool["code6"]) | set(m5b_pool["code6"]))
    ohlc = sfc[sfc["code6"].isin(all_codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    ohlc.to_parquet(vc.CACHE_DIR / "ohlc_all_candidates.parquet", index=False)
    print(f"[01_build_pools DONE in {time.time()-t0:.1f}s] s4={len(s4_pool)}, c3={len(c3_pool)}, m5b={len(m5b_pool)}, codes={len(all_codes)}, ohlc={len(ohlc)}")


if __name__ == "__main__":
    main()
