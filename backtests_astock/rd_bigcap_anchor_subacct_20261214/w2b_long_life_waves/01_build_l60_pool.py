#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_l60_pool.py — Build 5Y strict PIT L60 long-life active dragon pool (D5..D60)."""
from __future__ import annotations

import os, sys, time, sqlite3
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
W2_DIR = ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
W2B_DIR = ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves"
for d in (str(W2_DIR), str(W2B_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from _lhb_1d import load_pure_1d_lhb  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402

SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
S5_CAL_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"
FC_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/final_candidates_ledger.parquet"
M5B_TR_PQ = W2_DIR / "bigcap_anchor_trades.parquet"
PARQ_5M = [
    ROOT / "sim-portfolio/data/all_strategies_5m_complete_pit.parquet",
    ROOT / "sim-portfolio/data/cand_5m_bars_v15_complete.parquet",
    ROOT / "sim-portfolio/data/wave2_s45_lowopen_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_laiwuying_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_paofu_20cm_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_core30_dip_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_intraday_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_astock2_5m_pit.parquet",
]
FB_5M_DB = Path("/Users/huaichuaibeimeng/buwen-data/cold/firstboard_5m_5y_pit.db")


def load_5m_pair_index() -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for fp in PARQ_5M:
        if not fp.exists():
            continue
        d5 = pd.read_parquet(fp, columns=["c6", "date"])
        pairs |= set(zip(d5["c6"].astype(str).str.zfill(6), d5["date"].astype(str).str[:10]))
    if FB_5M_DB.exists():
        conn = sqlite3.connect(f"file:{FB_5M_DB}?mode=ro", uri=True)
        fb = pd.read_sql("SELECT DISTINCT substr(sec_code,1,6) AS c6, trade_date AS dt FROM firstboard_5m_kline", conn)
        conn.close()
        pairs |= set(zip(fb["c6"].astype(str).str.zfill(6), fb["dt"].astype(str).str[:10]))
    return pairs


def compute_core_panel() -> pd.DataFrame:
    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "ret_5d",
        "is_zt", "is_yizi", "is_dt", "streak", "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols, filters=[("date", ">=", "2021-01-01")])
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"]) & (df["board_type"] != "30cm")].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    lhb_agg, _ = load_pure_1d_lhb("2021-01-01")
    df = df.merge(lhb_agg[["date", "code6", "lhb1d_yz_max_net_yi", "lhb1d_yz_pos_net_yi", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi"]], on=["date", "code6"], how="left")
    for c in ("lhb1d_yz_max_net_yi", "lhb1d_yz_pos_net_yi", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi"):
        df[c] = df[c].fillna(0.0)
    df["yz_50m_ev"] = ((df["lhb1d_yz_max_net_yi"] >= 0.50) | (df["lhb1d_yz_pos_net_yi"] >= 0.50)).astype(np.int16)

    lim = np.where(df["mkt"] == "20cm", 0.20, 0.10)
    df["zt_px"] = np.round(df["pre_close"] * (1.0 + lim), 2)
    df["dt_px"] = np.round(df["pre_close"] * (1.0 - lim), 2)
    df["open_at_zt"] = df["open"] >= (df["zt_px"] - 1e-4)
    df["open_at_dt"] = df["open"] <= (df["dt_px"] + 1e-4)
    df["close_at_dt"] = df["is_dt"] | (df["close"] <= df["dt_px"] + 1e-4)
    qfq = df["qfq_factor"].replace(0, np.nan)
    df["adj_open"] = df["open"] / qfq
    df["adj_high"] = df["high"] / qfq
    df["adj_low"] = df["low"] / qfq
    return df


def build_l60_and_save() -> None:
    t0 = time.time()
    df = compute_core_panel()
    g = df.groupby("code6", sort=False)
    for w in (5, 10, 20):
        df[f"ma{w}"] = g["adj_close"].transform(lambda s: s.rolling(w, min_periods=w).mean())
        df[f"dist_ma{w}"] = df["adj_close"] / df[f"ma{w}"] - 1.0
    df["amt_5d_mean_prev"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    df["vol_ratio_5d"] = np.where(df["amt_5d_mean_prev"] > 0, df["amt_yi"] / df["amt_5d_mean_prev"], np.nan)
    df["amt_20d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).mean())
    df["amt_20d_max"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["high_5d_prev"] = g["adj_high"].transform(lambda s: s.rolling(5, min_periods=3).max().shift(1))
    df["high_10d_prev"] = g["adj_high"].transform(lambda s: s.rolling(10, min_periods=5).max().shift(1))
    df["high_15d_prev"] = g["adj_high"].transform(lambda s: s.rolling(15, min_periods=5).max().shift(1))
    df["high_20d_prev"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=5).max().shift(1))
    df["high_20d"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["dd_from_20d_high"] = df["adj_close"] / df["high_20d"] - 1.0
    df["max_streak_60d"] = g["streak"].transform(lambda s: s.rolling(60, min_periods=1).max())
    gain10 = df["adj_close"] / g["adj_close"].shift(10) - 1.0
    df["max_10d_gain_60d"] = gain10.groupby(df["code6"], sort=False).transform(lambda s: s.rolling(60, min_periods=1).max())
    df["yz_50m_cnt_60d"] = g["yz_50m_ev"].transform(lambda s: s.rolling(60, min_periods=1).sum())
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    df["is_yang"] = (df["close"] > df["open"]) & (df["ret"] > 0)

    # Causal days_since_zt and wave_cnt_60d
    codes = df["code6"].to_numpy()
    izt = df["is_zt"].fillna(False).to_numpy(bool)
    dsz = np.full(len(df), 999, dtype=np.int32)
    new_wv = np.zeros(len(df), dtype=np.int16)
    cur_d, prev_c = 999, ""
    for i in range(len(df)):
        if codes[i] != prev_c:
            cur_d, prev_c = 999, codes[i]
        if izt[i]:
            if cur_d >= 4:
                new_wv[i] = 1
            cur_d = 0
        elif cur_d < 999:
            cur_d += 1
        dsz[i] = cur_d
    df["days_since_zt"] = dsz
    df["new_wave"] = new_wv
    df["wave_cnt_60d"] = df.groupby("code6", sort=False)["new_wave"].transform(lambda s: s.rolling(60, min_periods=1).sum())

    # Shift EOD cols to t1_ / t2_
    sh_cols = [
        "date", "open", "high", "low", "close", "adj_close", "adj_high", "adj_low", "ret", "ret_5d",
        "amt_yi", "vol_ratio_5d", "amt_20d_mean", "amt_20d_max", "dist_ma5", "dist_ma10", "dist_ma20",
        "high_20d_prev", "dd_from_20d_high", "is_zt", "streak", "max_streak_60d", "max_10d_gain_60d",
        "yz_50m_cnt_60d", "days_since_zt", "wave_cnt_60d", "real_turn", "is_yang",
        "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    g2 = df.groupby("code6", sort=False)
    for c in sh_cols:
        df[f"t1_{c}"] = g2[c].shift(1)
    df["t2_days_since_zt"] = g2["days_since_zt"].shift(2).fillna(999).astype(np.int32)

    pool_a = (df["t1_max_streak_60d"] >= 3) | ((df["mkt"] == "20cm") & (df["t1_max_streak_60d"] >= 2)) | (df["t1_max_10d_gain_60d"] >= 0.45)
    pool_b = (df["t1_amt_20d_mean"] >= 15.0) & (df["t1_yz_50m_cnt_60d"] >= 2)
    df["in_pool_A"] = pool_a.fillna(False)
    df["in_pool_B"] = pool_b.fillna(False)
    df["in_pool_AB"] = df["in_pool_A"] | df["in_pool_B"]
    df["t0_buyable_open"] = (~df["open_at_zt"].fillna(True)) & (df["open"] > 0) & (df["close"] > 0)

    l60 = df[(df["date"] >= "2021-04-01") & (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0) > 20) & df["in_pool_AB"]].copy()
    l60_codes = set(l60["code6"].unique())
    p_cols = ["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "qfq_factor", "adj_open", "adj_high", "adj_low", "adj_close", "ret", "amt_yi", "vol_ratio_5d", "ma5", "ma10", "ma20", "is_zt", "open_at_zt", "open_at_dt", "close_at_dt"]
    df[df["code6"].isin(l60_codes)][p_cols].to_parquet(W2B_DIR / "_cache_l60_daily_panel.parquet", index=False, compression="zstd")

    keep = [c for c in l60.columns if c.startswith(("t1_", "t2_", "in_pool_")) or c in ("date", "code6", "name", "mkt", "open", "pre_close", "open_ret", "high", "low", "close", "qfq_factor", "adj_close", "ret", "amt_yi", "zt_px", "dt_px", "t0_buyable_open", "high_5d_prev", "high_10d_prev", "high_15d_prev", "high_20d_prev", "ma10", "ma20", "is_zt")]
    l60 = l60[keep].rename(columns={"open": "t0_open", "pre_close": "t0_pre_close", "open_ret": "t0_open_ret", "high": "t0_eod_high", "low": "t0_eod_low", "close": "t0_eod_close", "ret": "t0_eod_ret", "amt_yi": "t0_eod_amt_yi", "is_zt": "t0_eod_is_zt", "zt_px": "t0_zt_px", "dt_px": "t0_dt_px"})

    pairs = set(zip(l60["code6"], l60["t1_date"].astype(str)))
    abn_map = compute_abn_space_map(l60["code6"].unique().tolist(), pairs)
    sp_t = [abn_map.get((c, str(d)), (100.0, 200.0, 100.0)) for c, d in zip(l60["code6"], l60["t1_date"])]
    l60["t1_space_10d100"] = [x[0] for x in sp_t]
    l60["t1_space_30d200"] = [x[1] for x in sp_t]
    l60["t1_min_abn_space"] = [x[2] for x in sp_t]
    l60["a13_pass"] = (~l60["t1_zdjk_active"].fillna(False)) & (l60["t1_reg_letter_10d"].fillna(0) == 0) & (l60["t1_halt_10d"].fillna(0) == 0) & (~l60["t1_tox_90d"].fillna(False)) & (l60["t1_space_10d100"] > 0.0)
    l60["a14_pass"] = l60["a13_pass"] & (l60["t1_space_30d200"] > 18.0)

    p5_set = load_5m_pair_index()
    l60["has_5m"] = [((c, d) in p5_set) for c, d in zip(l60["code6"], l60["date"])]

    s5c = pd.read_parquet(S5_CAL_PQ, columns=["date", "s5_code6", "sub_abn12_code6"])
    for col, fl in [("s5_code6", "ov_s5"), ("sub_abn12_code6", "ov_sabn12")]:
        ps = set(zip(s5c["date"].astype(str), s5c[col].astype(str).str.zfill(6))) - set((d, "000000") for d in s5c["date"])
        l60[fl] = [((d, c) in ps) for d, c in zip(l60["date"], l60["code6"])]
    fc = pd.read_parquet(FC_PQ, columns=["pattern_id", "buy_date", "code6"])
    c3p = set(zip(fc.loc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C", "buy_date"].astype(str), fc.loc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C", "code6"].astype(str).str.zfill(6)))
    l60["ov_c3"] = [((d, c) in c3p) for d, c in zip(l60["date"], l60["code6"])]
    m5b = pd.read_parquet(M5B_TR_PQ, columns=["strategy_id", "buy_date", "code6", "slot_1_picked"])
    m5p = set(zip(m5b.loc[m5b["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1", "buy_date"].astype(str), m5b.loc[m5b["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1", "code6"].astype(str).str.zfill(6)))
    l60["ov_m5b"] = [((d, c) in m5p) for d, c in zip(l60["date"], l60["code6"])]

    l60.to_parquet(W2B_DIR / "l60_long_life_pit.parquet", index=False, compression="zstd")
    print(f"Saved l60_long_life_pit.parquet: rows={len(l60)}, stocks={l60['code6'].nunique()}, has_5m={l60['has_5m'].mean()*100:.1f}%, time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    build_l60_and_save()
