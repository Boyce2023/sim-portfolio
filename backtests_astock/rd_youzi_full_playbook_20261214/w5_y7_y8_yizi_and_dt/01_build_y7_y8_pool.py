#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_y7_y8_pool.py — Build strict 5Y PIT Y7 (Yizi First-Reopen) & Y8 (Limit-Down Reversal) pool."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
W2_DIR = ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
W5_DIR = ROOT / "sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w5_y7_y8_yizi_and_dt"
for d in (str(W2_DIR), str(W5_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from _lhb_1d import load_pure_1d_lhb  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402

SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
MB_PQ = ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet"
S5_PKL = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
S5_CAL_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"
FC_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/final_candidates_ledger.parquet"
M5B_PQ = W2_DIR / "bigcap_anchor_trades.parquet"
Y4_PQ = ROOT / "sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban/y3_y4_trades.parquet"
Y5_PQ = ROOT / "sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w3_c4_refine_and_zhongjun/y5_y6_trades.parquet"


def round_half_up_2(arr: np.ndarray) -> np.ndarray:
    return np.floor(arr * 100.0 + 0.5000001) / 100.0


def build_y7_y8_pool() -> None:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt",
        "streak", "reopen_cnt", "first_seal_hhmm", "seal_ratio",
        "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols, filters=[("date", ">=", "2021-07-01")])
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"]) & (df["board_type"] != "30cm")].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    lim = np.where(df["mkt"] == "20cm", 0.20, 0.10)
    df["zt_px"] = round_half_up_2(df["pre_close"].to_numpy(float) * (1.0 + lim))
    df["dt_px"] = round_half_up_2(df["pre_close"].to_numpy(float) * (1.0 - lim))
    df["open_at_zt"] = df["open"] >= (df["zt_px"] - 1e-4)
    df["open_at_dt"] = df["open"] <= (df["dt_px"] + 1e-4)
    df["close_at_dt"] = df["is_dt"] | (df["close"] <= df["dt_px"] + 1e-4)
    df["hit_zt_intra"] = df["high"] >= (df["zt_px"] - 1e-4)
    df["hit_dt_intra"] = df["low"] <= (df["dt_px"] + 1e-4)
    df["is_yizi"] = df["is_zt"].fillna(False) & df["open_at_zt"] & (df["low"] >= (df["zt_px"] - 1e-4))
    pc_safe = df["pre_close"].replace(0, np.nan)
    df["low_ret"] = df["low"] / pc_safe - 1.0
    df["high_ret"] = df["high"] / pc_safe - 1.0
    df["amp"] = (df["high"] - df["low"]) / pc_safe
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])

    yz_arr, c6_arr = df["is_yizi"].to_numpy(bool), df["code6"].to_numpy()
    ys = np.zeros(len(df), dtype=np.int32)
    cnt, prev_c = 0, None
    for i in range(len(df)):
        if c6_arr[i] != prev_c:
            cnt, prev_c = 0, c6_arr[i]
        cnt = (cnt + 1) if yz_arr[i] else 0
        ys[i] = cnt
    df["yizi_streak"] = ys

    lhb_agg, _ = load_pure_1d_lhb("2021-07-01")
    df = df.merge(lhb_agg[["date", "code6", "lhb1d_yz_pos_net_yi", "lhb1d_yz_max_net_yi", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi"]], on=["date", "code6"], how="left")
    for c in ("lhb1d_yz_pos_net_yi", "lhb1d_yz_max_net_yi", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi"):
        df[c] = df[c].fillna(0.0)
    df["lhb1d_lasa_pct"] = np.where(df["lhb1d_total_buy_yi"] > 0, df["lhb1d_lasa_buy_yi"] / df["lhb1d_total_buy_yi"] * 100.0, 0.0)

    g = df.groupby("code6", sort=False)
    df["ma20"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
    df["amt_5d_mean_prev"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    df["vol_ratio_5d"] = np.where(df["amt_5d_mean_prev"] > 0, df["amt_yi"] / df["amt_5d_mean_prev"], np.nan)
    df["max_streak_10d"] = g["streak"].transform(lambda s: s.rolling(10, min_periods=1).max())
    df["max_streak_20d"] = g["streak"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["t2_yizi_streak"] = g["yizi_streak"].shift(2).fillna(0)
    df["t2_amt_yi"] = g["amt_yi"].shift(2).fillna(0.0)

    sh_cols = [
        "date", "open", "high", "low", "close", "adj_close", "ret", "low_ret", "high_ret", "amp",
        "amt_yi", "real_turn", "vol_ratio_5d", "dist_ma20", "is_zt", "is_dt", "is_yizi", "open_at_zt",
        "close_at_dt", "hit_zt_intra", "hit_dt_intra", "zt_px", "dt_px", "streak", "prev_streak",
        "max_streak_10d", "max_streak_20d", "reopen_cnt", "first_seal_hhmm", "seal_ratio",
        "lhb1d_yz_pos_net_yi", "lhb1d_yz_max_net_yi", "lhb1d_lasa_pct", "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    for c in sh_cols:
        df[f"t1_{c}"] = g[c].shift(1)
    df["t0_buyable_open"] = (~df["open_at_zt"].fillna(True)) & (df["open"] > 0) & (df["close"] > 0)
    df["cand_y7"] = ((df["t2_yizi_streak"] >= 2) & (~df["t1_is_yizi"].fillna(False))
                     & (df["t1_is_zt"].fillna(False) | df["t1_hit_zt_intra"].fillna(False) | df["t1_open_at_zt"].fillna(False))).fillna(False)
    df["cand_y8"] = ((~df["t1_hit_zt_intra"].fillna(False))
                     & (df["t1_close_at_dt"].fillna(False) | df["t1_hit_dt_intra"].fillna(False) | (df["t1_ret"] <= -0.07))).fillna(False)

    sub = df[(df["date"] >= "2021-11-01") & (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0) > 20)
             & df["t0_buyable_open"] & (df["cand_y7"] | df["cand_y8"])].copy()
    need_c = set(sub["code6"].unique())
    pcols = ["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "qfq_factor", "adj_close", "is_zt", "open_at_dt", "close_at_dt"]
    df[df["code6"].isin(need_c)][pcols].to_parquet(W5_DIR / "_cache_y7_y8_daily_panel.parquet", index=False, compression="zstd")

    keep = [c for c in sub.columns if c.startswith(("t1_", "t2_", "cand_")) or c in ("date", "code6", "name", "mkt", "open", "pre_close", "open_ret", "zt_px", "dt_px", "t0_buyable_open")]
    sub = sub[keep].rename(columns={"open": "t0_open", "pre_close": "t0_pre_close", "open_ret": "t0_open_ret", "zt_px": "t0_zt_px", "dt_px": "t0_dt_px"})

    abn_map = compute_abn_space_map(sub["code6"].unique().tolist(), set(zip(sub["code6"], sub["t1_date"].astype(str))))
    sp_t = [abn_map.get((c, str(d)), (100.0, 200.0, 100.0)) for c, d in zip(sub["code6"], sub["t1_date"])]
    sub["t1_space_10d100"] = [x[0] for x in sp_t]
    sub["t1_space_30d200"] = [x[1] for x in sp_t]
    sub["t1_min_abn_space"] = [x[2] for x in sp_t]
    sub["a13_pass"] = (~sub["t1_zdjk_active"].fillna(False)) & (sub["t1_reg_letter_10d"].fillna(0) == 0) & (sub["t1_halt_10d"].fillna(0) == 0) & (~sub["t1_tox_90d"].fillna(False)) & (sub["t1_space_10d100"] > 0.0)
    sub["a14_pass"] = sub["a13_pass"] & (sub["t1_space_30d200"] > 18.0)

    mb = pd.read_parquet(MB_PQ, columns=["date", "adv_pct", "mkt_amt_yi", "zt_cnt", "dt_cnt"]).rename(
        columns={"date": "t1_date", "adv_pct": "t1_mkt_adv_pct", "mkt_amt_yi": "t1_mkt_amt_yi", "zt_cnt": "t1_mkt_zt_cnt", "dt_cnt": "t1_mkt_dt_cnt"})
    sub = sub.merge(mb, on="t1_date", how="left")

    s5p = pickle.load(open(S5_PKL, "rb"))
    v_all = pd.concat([s5p["v2_p13"], s5p["v3_clean"]], ignore_index=True)
    for sid_lbl, sids in [("ov_s5_all", set(v_all["sid"].unique())), ("ov_s1to2", {"s_1to2"}), ("ov_s2to3", {"s_2to3"}), ("ov_s3to4", {"s_3to4"}), ("ov_s4to5", {"s_4to5"}), ("ov_shigh", {"s_high"}), ("ov_s20cm", {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"})]:
        vsub = v_all[v_all["sid"].isin(sids)]
        ps = set(zip(vsub["buy_date"].astype(str).str[:10], vsub["code6"].astype(str).str.zfill(6)))
        sub[sid_lbl] = [((d, c) in ps) for d, c in zip(sub["date"], sub["code6"])]
    s5c = pd.read_parquet(S5_CAL_PQ, columns=["date", "sub_abn12_code6", "sub_duli4b_code6", "sub_duli20cm_code6", "sub_core30_code6"])
    for col, fl in [("sub_abn12_code6", "ov_sabn12"), ("sub_duli4b_code6", "ov_duli4b"), ("sub_duli20cm_code6", "ov_duli20cm"), ("sub_core30_code6", "ov_core30")]:
        ps = set(zip(s5c["date"].astype(str), s5c[col].astype(str).str.zfill(6))) - set((d, "000000") for d in s5c["date"])
        sub[fl] = [((d, c) in ps) for d, c in zip(sub["date"], sub["code6"])]
    fc = pd.read_parquet(FC_PQ, columns=["pattern_id", "buy_date", "code6"])
    c3p = set(zip(fc.loc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C", "buy_date"].astype(str), fc.loc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C", "code6"].astype(str).str.zfill(6)))
    sub["ov_c3"] = [((d, c) in c3p) for d, c in zip(sub["date"], sub["code6"])]
    m5b = pd.read_parquet(M5B_PQ, columns=["strategy_id", "buy_date", "code6"])
    m5p = set(zip(m5b.loc[m5b["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1", "buy_date"].astype(str), m5b.loc[m5b["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1", "code6"].astype(str).str.zfill(6)))
    sub["ov_m5b"] = [((d, c) in m5p) for d, c in zip(sub["date"], sub["code6"])]
    l5_1 = pd.read_csv(ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/trades_5y_dual_slot_v3.csv", usecols=["entry_date", "code"])
    l5_2 = pd.read_csv(ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/trades_5y_maintrend_v3.csv", usecols=["entry_date", "code"])
    l5p = set(zip(pd.concat([l5_1, l5_2])["entry_date"].astype(str).str[:10], pd.concat([l5_1, l5_2])["code"].astype(str).str.zfill(6)))
    sub["ov_l52"] = [((d, c) in l5p) for d, c in zip(sub["date"], sub["code6"])]
    y4 = pd.read_parquet(Y4_PQ, columns=["strategy_id", "buy_date", "code6"])
    y4p = set(zip(y4.loc[y4["strategy_id"] == "Y4a_GZB_10_O10_60", "buy_date"].astype(str), y4.loc[y4["strategy_id"] == "Y4a_GZB_10_O10_60", "code6"].astype(str).str.zfill(6)))
    sub["ov_y4a"] = [((d, c) in y4p) for d, c in zip(sub["date"], sub["code6"])]
    y5 = pd.read_parquet(Y5_PQ, columns=["family", "buy_date", "code6"])
    y5p = set(zip(y5.loc[y5["family"] == "Y5", "buy_date"].astype(str), y5.loc[y5["family"] == "Y5", "code6"].astype(str).str.zfill(6)))
    sub["ov_y5"] = [((d, c) in y5p) for d, c in zip(sub["date"], sub["code6"])]

    sub.to_parquet(W5_DIR / "y7_y8_pit_pool.parquet", index=False, compression="zstd")
    print(f"Built y7_y8_pit_pool.parquet: rows={len(sub)}, y7={int(sub['cand_y7'].sum())}, y8={int(sub['cand_y8'].sum())}, time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    build_y7_y8_pool()
