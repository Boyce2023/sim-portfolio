#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pool_aux.py — Merge strictly PIT auxiliary sources (Wave Elo, L1 breadth, Anti-Whitehorse, Breadth, TGB, Overlaps)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
WAVE_ELO_PQ = "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet"
AW_PQ = "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/anti_whitehorse_score_pit_5y.parquet"
MKT_BREADTH_PQ = "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet"
TGB_VIEWS_PQ = "sim-portfolio/data/tgb_kol_structured_views.parquet"
S5_CAL_PQ = "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"
FC_PQ = "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/final_candidates_ledger.parquet"


def merge_aux_sources(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1. Wave Elo PIT (strictly as_of_date <= t1_date)
    we = pd.read_parquet(
        WAVE_ELO_PQ,
        columns=["as_of_date", "code6", "l1_name", "l2_name", "lead_cnt", "miss_streak", "fatigue_stage", "defected_flag", "wave_elo_score"],
    ).sort_values(["as_of_date", "code6"]).drop_duplicates(["as_of_date", "code6"], keep="last")
    we["as_of_dt"] = pd.to_datetime(we["as_of_date"])
    df["t1_dt"] = pd.to_datetime(df["t1_date"])
    df = pd.merge_asof(
        df.sort_values("t1_dt"),
        we.sort_values("as_of_dt").rename(columns={
            "l1_name": "t1_l1_name", "l2_name": "t1_l2_name", "lead_cnt": "t1_wave_lead_cnt",
            "miss_streak": "t1_wave_miss_streak", "fatigue_stage": "t1_wave_fatigue_stage",
            "defected_flag": "t1_wave_defected_flag", "wave_elo_score": "t1_wave_elo_score",
        }),
        left_on="t1_dt", right_on="as_of_dt", by="code6", direction="backward",
    ).drop(columns=["t1_dt", "as_of_dt", "as_of_date"])

    # L1 industry daily ZT breadth on T-1 (latest PIT l1_name per stock)
    l1_map = we.drop_duplicates("code6", keep="last").set_index("code6")["l1_name"].to_dict()
    sfc_zt = pd.read_parquet(SFC_PQ, columns=["date", "code6", "is_zt", "amt_yi"], filters=[("date", ">=", "2021-10-15")])
    sfc_zt["l1"] = sfc_zt["code6"].map(l1_map)
    sfc_zt = sfc_zt[sfc_zt["l1"].notna()]
    l1_d = sfc_zt.groupby(["date", "l1"], as_index=False).agg(t1_l1_zt_cnt=("is_zt", "sum"), t1_l1_amt_yi=("amt_yi", "sum"))
    l1_d = l1_d.rename(columns={"date": "t1_date", "l1": "t1_l1_name"})
    df = df.merge(l1_d, on=["t1_date", "t1_l1_name"], how="left")

    # 2. Anti-Whitehorse PIT (strictly date == t1_date)
    aw = pd.read_parquet(
        AW_PQ,
        columns=["date", "code6", "real_turn_20d", "dd120", "pos60", "lhb_lasa_5d", "youzi_net_5d", "anti_whitehorse_youzi_score"],
    ).rename(columns={
        "date": "t1_date", "real_turn_20d": "t1_real_turn_20d", "dd120": "t1_aw_dd120",
        "pos60": "t1_aw_pos60", "lhb_lasa_5d": "t1_aw_lhb_lasa_5d",
        "youzi_net_5d": "t1_aw_youzi_net_5d", "anti_whitehorse_youzi_score": "t1_aw_youzi_score",
    })
    df = df.merge(aw, on=["t1_date", "code6"], how="left")

    # 3. Market breadth PIT (strictly date == t1_date)
    mb = pd.read_parquet(MKT_BREADTH_PQ, columns=["date", "mkt_amt_yi", "adv_pct", "zt_cnt", "dt_cnt", "mkt_amt_ratio_20d"]).rename(columns={
        "date": "t1_date", "mkt_amt_yi": "t1_mkt_amt_yi", "adv_pct": "t1_mkt_adv_pct",
        "zt_cnt": "t1_mkt_zt_cnt", "dt_cnt": "t1_mkt_dt_cnt", "mkt_amt_ratio_20d": "t1_mkt_amt_ratio_20d",
    })
    df = df.merge(mb, on="t1_date", how="left")

    # 4. TGB structured views (strictly pub_dt <= date 09:25 & tradable_at_open)
    tv = pd.read_parquet(TGB_VIEWS_PQ)
    tv = tv[(tv["tradable_at_open"] == True) & (tv["pub_dt"].astype(str) <= tv["target_buy_date"].astype(str) + " 09:25:00")].copy()
    tv["code6"] = tv["code6"].astype(str).str.zfill(6)
    tv["is_core"] = (tv["conviction"] == "core").astype(int)
    tv["is_bull"] = (tv["stance"] == "bullish_buy").astype(int)
    tv["is_bear"] = tv["stance"].isin(["bearish_avoid", "sold_exit"]).astype(int)
    tgb_g = tv.groupby(["target_buy_date", "code6"], as_index=False).agg(
        t0_tgb_kol_cnt=("kol", "nunique"), t0_tgb_core_cnt=("is_core", "sum"),
        t0_tgb_bull_cnt=("is_bull", "sum"), t0_tgb_bear_cnt=("is_bear", "sum"),
    ).rename(columns={"target_buy_date": "date"})
    df = df.merge(tgb_g, on=["date", "code6"], how="left")
    m_tgb = df["date"] >= "2025-02-12"
    for c in ("t0_tgb_kol_cnt", "t0_tgb_core_cnt", "t0_tgb_bull_cnt", "t0_tgb_bear_cnt"):
        df[c] = np.where(m_tgb, df[c].fillna(0.0), np.nan)

    # 5. Active strategy overlap flags (S5, sub_abn12, sub_duli4b, sub_core30, C3_A14)
    s5c = pd.read_parquet(S5_CAL_PQ, columns=["date", "s5_code6", "sub_abn12_code6", "sub_duli4b_code6", "sub_core30_code6", "sub_duli20cm_code6"])
    for col, flag in [("s5_code6", "occ_s5"), ("sub_abn12_code6", "occ_sabn12"), ("sub_duli4b_code6", "occ_duli4b"), ("sub_core30_code6", "occ_core30"), ("sub_duli20cm_code6", "occ_duli20cm")]:
        pairs = set(zip(s5c["date"].astype(str), s5c[col].astype(str).str.zfill(6))) - set((d, "000000") for d in s5c["date"])
        df[flag] = [((d, c) in pairs) for d, c in zip(df["date"], df["code6"])]
    fc = pd.read_parquet(FC_PQ, columns=["pattern_id", "buy_date", "code6"])
    c3p = set(zip(fc.loc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C", "buy_date"].astype(str), fc.loc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C", "code6"].astype(str).str.zfill(6)))
    df["occ_c3"] = [((d, c) in c3p) for d, c in zip(df["date"], df["code6"])]
    return df.sort_values(["date", "code6"]).reset_index(drop=True)
