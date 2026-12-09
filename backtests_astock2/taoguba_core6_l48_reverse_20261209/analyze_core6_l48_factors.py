#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Reverse-engineer Taoguba Core6 (+九凤盘龙) vs Anti5 alpha factors via L4.8/L5.0 PIT warehouse."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
TGB_DIR = ROOT / "sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/taoguba_core6_l48_reverse_20261209"
RES_CACHE = ROOT / "sim-portfolio/backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
L47_US_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_us_chain_split_20261207"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")
RECAP_PIDS = {
    "2wkY0Pn6msF": "month_end_recap",
    "2vDJMn55Lw3": "admin_retrospective",
    "2wJNrG8UXUc": "weekly_recap",
}


def load_signals(tdates: list[str]) -> pd.DataFrame:
    """Load primary 461 core6_vs_anti5 signals + 九凤盘龙 59 signals with strict PIT date."""
    td_prev = {tdates[i]: tdates[i - 1] for i in range(1, len(tdates))}
    df = pd.read_parquet(TGB_DIR / "core6_vs_anti5_pit_features.parquet")
    df["dataset_src"] = "core6_vs_anti5"
    df["c6"] = df["c6"].astype(str).str.zfill(6)

    t3 = pd.read_parquet(TGB_DIR / "tgb_kol_signals_clean_v3.parquet")
    jf = t3[t3["kol"] == "九凤盘龙"].copy()
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "name", "primary_theme", "secondary_themes"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    jf["c6"] = jf["c6"].astype(str).str.zfill(6)
    jf = jf.merge(tm[["c6", "name", "primary_theme", "secondary_themes"]].drop_duplicates("c6"), on="c6", how="left")
    jf = jf.rename(columns={"name": "stock_name"})
    jf["group"] = "jiufeng"
    jf["dataset_src"] = "jiufeng_extra"
    jf["date_str"] = jf["buy_d"].astype(str)
    jf["is_20cm"] = jf["c6"].str.startswith(("300", "301", "688", "689"))

    both = pd.concat([df, jf], ignore_index=True, sort=False)
    both["pit_d"] = both["buy_d"].astype(str).str[:10].map(td_prev)
    both["pub_d"] = both["pub_dt"].astype(str).str[:10]
    both["pub_hm"] = both["pub_dt"].astype(str).str[11:16]
    both["is_recap_post"] = both["pid"].isin(RECAP_PIDS)
    both["recap_reason"] = both["pid"].map(RECAP_PIDS).fillna("")
    pub_dow = pd.to_datetime(both["pub_d"]).dt.dayofweek
    both["is_intraday_pub"] = (both["pub_d"] == both["pit_d"]) & (pub_dow < 5) & (both["pub_hm"] >= "09:15") & (both["pub_hm"] < "15:00")
    return both


def load_sf_and_market(req_c6: set[str], min_d: str = "2025-12-01") -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load stock_flow_chip_pit (zero forbidden cols) for market regime + target stock history."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "adj_close", "ret",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "amt_yi", "turn_pct", "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
        "lhb_lasa_buy_pct", "lhb_north_net_yi", "margin_elig", "rz_amt_share", "reg_risk_10d", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d", "fund_cnt", "fund_cnt_strict_pit", "fund_hold_pct_float", "top50_pm_curr_yr_cnt",
    ]
    assert not any(any(k in c.lower() for k in FORBIDDEN_COLS) for c in cols)
    sf = pd.read_parquet(FS_DIR / "stock_flow_chip_pit.parquet", columns=cols, filters=[("date", ">=", min_d)])
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf_valid = sf[(~sf["is_st"].fillna(True)) & sf["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()

    # Daily market aggregates for ABPS, cross-sectional ranks, and sentiment cycle
    mkt = sf_valid.groupby("date", as_index=False).agg(
        mkt_amt_yi=("amt_yi", "sum"),
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_zt20_cnt=("is_zt", lambda s: int((s & (sf_valid.loc[s.index, "mkt"] == "20cm")).sum())),
        mkt_dt_cnt=("is_dt", "sum"),
        mkt_yizi_cnt=("is_yizi", "sum"),
        mkt_up_ratio=("ret", lambda s: float((s > 0).mean())),
        mkt_ew_r1=("ret", "mean"),
        mkt_max_streak=("streak", "max"),
    ).sort_values("date").reset_index(drop=True)
    mkt["mkt_amt_ma20"] = mkt["mkt_amt_yi"].rolling(20, min_periods=1).mean()
    mkt["mkt_amt_ratio"] = mkt["mkt_amt_yi"] / np.maximum(mkt["mkt_amt_ma20"], 100.0)
    mkt["mkt_5d_avg_zt_cnt"] = mkt["mkt_zt_cnt"].rolling(5, min_periods=1).mean()
    mkt["mkt_zt_vs_5d"] = mkt["mkt_zt_cnt"] - mkt["mkt_5d_avg_zt_cnt"]
    mkt["mkt_ew_r5"] = (1.0 + mkt["mkt_ew_r1"]).rolling(5, min_periods=1).apply(np.prod, raw=True) - 1.0
    mkt["mkt_ew_r10"] = (1.0 + mkt["mkt_ew_r1"]).rolling(10, min_periods=1).apply(np.prod, raw=True) - 1.0
    mkt["mkt_ew_r30"] = (1.0 + mkt["mkt_ew_r1"]).rolling(30, min_periods=1).apply(np.prod, raw=True) - 1.0
    is_ice = (mkt["mkt_zt_cnt"] <= 45) | (mkt["mkt_dt_cnt"] >= 15) | (mkt["mkt_max_streak"] <= 4)
    ice_streak = np.zeros(len(mkt), dtype=np.int16)
    for i in range(1, len(mkt)):
        ice_streak[i] = (ice_streak[i - 1] + 1) if is_ice.iloc[i - 1] else 0
    mkt["mkt_prev_ice_days"] = ice_streak

    # Ranks for target dates >= 2026-08-25
    sf_recent = sf_valid[sf_valid["date"] >= "2026-08-25"].merge(mkt[["date", "mkt_amt_yi"]], on="date", how="left")
    sf_recent["abps_calc"] = sf_recent["amt_yi"] / np.maximum(sf_recent["mkt_amt_yi"], 100.0) * 1e4
    sf_recent["mkt_rk_r1_sf"] = sf_recent.groupby("date")["ret"].rank(pct=True)
    sf_recent["mkt_rk_r20_sf"] = sf_recent.groupby("date")["ret_20d"].rank(pct=True)
    sf_recent["mkt_rk_abps_calc"] = sf_recent.groupby("date")["abps_calc"].rank(pct=True)

    # Target stock history for rolling 10d/30d/60d/120d/180d & rolling LHB
    stk = sf[sf["code6"].isin(req_c6)].sort_values(["code6", "date"]).copy()
    stk = stk.merge(mkt[["date", "mkt_amt_yi", "mkt_ew_r10", "mkt_ew_r30"]], on="date", how="left")
    g = stk.groupby("code6", sort=False)
    stk["abps_calc"] = stk["amt_yi"] / np.maximum(stk["mkt_amt_yi"], 100.0) * 1e4
    lock_p = np.clip(stk["lock_top10_pct"].fillna(0.0), 0.0, 92.0)
    stk["real_turn_sf"] = stk["turn_pct"].fillna(0.0) / np.maximum(0.08, 1.0 - lock_p / 100.0)
    stk["real_turn_20d_sf"] = stk["turn_20d_mean"].fillna(0.0) / np.maximum(0.08, 1.0 - lock_p / 100.0)
    stk["real_turn_ratio_sf"] = stk["real_turn_sf"] / np.maximum(stk["real_turn_20d_sf"], 0.5)
    stk["ret_30d_sf"] = g["adj_close"].pct_change(30)
    stk["excess_10d_sf"] = stk["ret_10d"] - stk["mkt_ew_r10"]
    stk["excess_30d_sf"] = stk["ret_30d_sf"] - stk["mkt_ew_r30"]
    stk["prox_10d_100pct"] = 1.0 - stk["excess_10d_sf"]
    stk["is_near_yidi_10d"] = (stk["excess_10d_sf"] >= 0.70).astype(np.int8)
    hi60 = g["adj_close"].transform(lambda s: s.rolling(60, min_periods=1).max())
    lo60 = g["adj_close"].transform(lambda s: s.rolling(60, min_periods=1).min())
    stk["pos60_sf"] = np.where(hi60 > lo60, (stk["adj_close"] - lo60) / (hi60 - lo60), 0.5)
    hi180_prev = g["adj_close"].transform(lambda s: s.shift(1).rolling(180, min_periods=20).max())
    stk["brk_180d_sf"] = np.where(hi180_prev > 0, stk["adj_close"] / hi180_prev - 1.0, np.nan)
    stk["lhb_inst_1d_sf"] = stk["lhb_inst_net_yi"].fillna(0.0) / np.maximum(stk["amt_yi"].fillna(0.0), 0.05)
    lhb10 = g["lhb_inst_net_yi"].transform(lambda s: s.fillna(0.0).rolling(10, min_periods=1).sum())
    stk["lhb_inst_10d_sf"] = lhb10 / np.maximum(stk["amt_20d_mean"].fillna(0.0), 0.05)
    stk["lhb_inst_cnt60_sf"] = g["lhb_inst_net_yi"].transform(lambda s: (s.fillna(0.0) != 0).rolling(60, min_periods=1).sum())
    stk["lhb_lasa_5d_sf"] = g["lhb_lasa_buy_pct"].transform(lambda s: s.fillna(0.0).rolling(5, min_periods=1).max())

    rk_cols = ["date", "code6", "mkt_rk_r1_sf", "mkt_rk_r20_sf", "mkt_rk_abps_calc"]
    stk = stk.merge(sf_recent[rk_cols].drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
    tdates = sorted(mkt["date"].unique().tolist())
    return stk, mkt, tdates


def attach_l50_and_inst_pit(df: pd.DataFrame, stk: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    """Attach L5.0 master panel + full PIT backfill for institutional/research/community features."""
    l50_cols = [
        "date", "code6", "sw1", "sw2", "sw2_r5", "sw2_r20", "sw2_pct_r20",
        "intra_sw2_rk_r1", "intra_sw2_rk_r20", "mkt_rk_r1", "mkt_rk_r20", "mkt_rk_abps",
        "t2_dual_t4", "t2_bsub_sp2", "t2_bsub_ext_zt_sh", "t2_any_brk", "fine_sub_buw", "b2_bad", "sis_r3",
        "pos60", "dd20", "dd60", "dd120", "brk_180d", "real_turn", "real_turn_20d", "real_turn_ratio",
        "lhb_inst_1d", "lhb_inst_10d", "lhb_inst_cnt60", "lhb_lasa_1d", "lhb_lasa_5d", "youzi_famous_5d",
        "fund_cnt", "fund_full_cnt", "fund_yoy_log", "pm_nh", "pm1_cnt", "hn_clean",
        "inst_survey_60d", "inst_survey_org_60d", "margin_net_buy_5d_to_amt", "bt_inst_30d_cnt",
        "brok_cnt_90d", "brok_orgs_90d", "brok_gap", "ind_rep_30d",
        "zsxq_cnt30", "zsxq_gap", "zsxq_risk_5d", "zsxq_90", "flash_ir_heat_sw2",
        "pol_macro_shock", "pol_dom_5d", "reg_dual", "us_cid", "us_r1", "us_r20",
        "us_scissor_20d", "us_scissor_60d", "is_overseas", "buyable_t1o", "t1_open_gap_pct",
        "tox_90d_t1_0925", "sc_l48", "br_l48", "tie_l48", "rot_cons_veto_l48", "abps",
    ]
    assert not any(any(k in c.lower() for k in FORBIDDEN_COLS) for c in l50_cols)
    l50_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet", columns=l50_cols, filters=[("date", ">=", "2026-08-25")])
    l50_s = pd.read_parquet(L50_DIR / "l50_sanity_20261208.parquet", columns=l50_cols)
    l50 = pd.concat([l50_m, l50_s], ignore_index=True).drop_duplicates(["date", "code6"])
    l50["in_l50_panel"] = 1
    l50 = l50.rename(columns={c: f"l50_{c}" for c in l50.columns if c not in ("date", "code6", "in_l50_panel")})
    out = df.merge(l50, left_on=["pit_d", "c6"], right_on=["date", "code6"], how="left").drop(columns=["date", "code6"], errors="ignore")
    out["in_l50_panel"] = out["in_l50_panel"].fillna(0).astype(np.int8)

    # Merge 100%-coverage stock_flow_chip_pit & market regime
    stk_keep = [
        "date", "code6", "listed_days", "amt_yi", "abps_calc", "float_mv_yi", "real_free_mcap_yi",
        "lock_top10_pct", "turn_pct", "real_turn_sf", "real_turn_20d_sf", "real_turn_ratio_sf",
        "ret", "ret_5d", "ret_10d", "ret_20d", "ret_30d_sf", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "pos60_sf", "brk_180d_sf", "excess_10d_sf",
        "prox_10d_100pct", "is_near_yidi_10d", "is_zt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_listed", "lhb_inst_1d_sf", "lhb_inst_10d_sf",
        "lhb_inst_cnt60_sf", "lhb_lasa_buy_pct", "lhb_lasa_5d_sf", "lhb_youzi_net_yi", "lhb_quant_net_yi",
        "lhb_north_net_yi", "margin_elig", "rz_amt_share", "reg_risk_10d", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d", "fund_cnt", "fund_cnt_strict_pit",
        "fund_hold_pct_float", "top50_pm_curr_yr_cnt", "mkt_rk_r1_sf", "mkt_rk_r20_sf", "mkt_rk_abps_calc",
    ]
    out = out.merge(stk[stk_keep].drop_duplicates(["date", "code6"]), left_on=["pit_d", "c6"], right_on=["date", "code6"], how="left").drop(columns=["date", "code6"], errors="ignore")
    out = out.merge(mkt[["date", "mkt_amt_yi", "mkt_amt_ratio", "mkt_zt_cnt", "mkt_zt20_cnt", "mkt_dt_cnt",
                         "mkt_yizi_cnt", "mkt_up_ratio", "mkt_max_streak", "mkt_5d_avg_zt_cnt", "mkt_zt_vs_5d", "mkt_prev_ice_days"]],
                    left_on="pit_d", right_on="date", how="left").drop(columns=["date"], errors="ignore")
    out["abps"] = out["l50_abps"].fillna(out["abps_calc"])
    out["real_turn"] = out["l50_real_turn"].fillna(out["real_turn_sf"])
    out["real_turn_20d"] = out["l50_real_turn_20d"].fillna(out["real_turn_20d_sf"])
    out["real_turn_ratio"] = out["l50_real_turn_ratio"].fillna(out["real_turn_ratio_sf"])
    out["pos60"] = out["l50_pos60"].fillna(out["pos60_sf"])
    out["dd20"] = out["l50_dd20"].fillna(out["dd_from_20d_high"])
    out["brk_180d"] = out["l50_brk_180d"].fillna(out["brk_180d_sf"])
    out["lhb_inst_1d"] = out["l50_lhb_inst_1d"].fillna(out["lhb_inst_1d_sf"])
    out["lhb_inst_10d"] = out["l50_lhb_inst_10d"].fillna(out["lhb_inst_10d_sf"])
    out["lhb_inst_cnt60"] = out["l50_lhb_inst_cnt60"].fillna(out["lhb_inst_cnt60_sf"])
    out["lhb_lasa_1d"] = out["l50_lasa_1d" if "l50_lasa_1d" in out.columns else "l50_lhb_lasa_1d"].fillna(out["lhb_lasa_buy_pct"].fillna(0.0))
    out["lhb_lasa_5d"] = out["l50_lhb_lasa_5d"].fillna(out["lhb_lasa_5d_sf"])
    out["mkt_rk_r1"] = out["l50_mkt_rk_r1"].fillna(out["mkt_rk_r1_sf"])
    out["mkt_rk_r20"] = out["l50_mkt_rk_r20"].fillna(out["mkt_rk_r20_sf"])
    out["mkt_rk_abps"] = out["l50_mkt_rk_abps"].fillna(out["mkt_rk_abps_calc"])
    return out


def _to_days(vals: pd.Series) -> np.ndarray:
    s = pd.to_datetime(vals.astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def attach_inst_and_broker_backfill(out: pd.DataFrame, req_c6: set[str], stk: pd.DataFrame) -> pd.DataFrame:
    """Backfill exact PIT institutional, survey, block trade, holder num, broker & margin features for 100% rows."""
    sd_str = out["pit_d"].astype(str).to_numpy()
    c6s = out["c6"].astype(str).to_numpy()
    sd_ord = _to_days(out["pit_d"])
    M = len(out)

    # 1. Fund full cnt + yoy (strictly pit_avail_date <= pit_d; ZERO qoq)
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
                         columns=["code", "report_date", "pit_avail_date", "fund_cnt", "prev_yoy_fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh = fh[fh["c6"].isin(req_c6)].copy()
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    ff_cnt, fc_cnt, py_cnt = np.zeros(M, dtype=np.float32), np.zeros(M, dtype=np.float32), np.zeros(M, dtype=np.float32)
    for c, g in fh.sort_values(["av", "rd"]).groupby("c6"):
        idx = np.flatnonzero(c6s == c)
        avs = g["av"].to_numpy()
        p = np.searchsorted(avs, sd_str[idx], side="right") - 1
        ok = p >= 0
        fc_cnt[idx[ok]] = g["fund_cnt"].fillna(0).to_numpy(np.float32)[p[ok]]
        py_cnt[idx[ok]] = g["prev_yoy_fund_cnt"].fillna(0).to_numpy(np.float32)[p[ok]]
        gs = g[g["rd"].str[5:7].isin(["06", "12"])]
        if not gs.empty:
            ps = np.searchsorted(gs["av"].to_numpy(), sd_str[idx], side="right") - 1
            oks = ps >= 0
            ff_cnt[idx[oks]] = gs["fund_cnt"].fillna(0).to_numpy(np.float32)[ps[oks]]
    out["fund_full_cnt"] = out["l50_fund_full_cnt"].fillna(pd.Series(ff_cnt, index=out.index))
    out["fund_cnt"] = out["l50_fund_cnt"].fillna(out["fund_cnt"]).fillna(pd.Series(fc_cnt, index=out.index))
    fyoy = (np.log1p(np.maximum(fc_cnt, 0.0)) - np.log1p(np.maximum(py_cnt, 0.0))).astype(np.float32)
    out["fund_yoy_log"] = out["l50_fund_yoy_log"].fillna(pd.Series(fyoy, index=out.index))

    # 2. Top50 PM consensus
    pm = pd.read_parquet(DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet",
                         columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add"])
    pm["c6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & pm["c6"].isin(req_c6)].copy()
    pm["av"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm_nh_v, pm1_v = np.zeros(M, dtype=np.float32), np.zeros(M, dtype=np.float32)
    for c, g in pm.sort_values(["av", "quarter"]).groupby("c6"):
        idx = np.flatnonzero(c6s == c)
        p = np.searchsorted(g["av"].to_numpy(), sd_str[idx], side="right") - 1
        ok = p >= 0
        pm1_v[idx[ok]] = g["n_top_pm_hold"].fillna(0).to_numpy(np.float32)[p[ok]]
        pm_nh_v[idx[ok]] = g["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)[p[ok]]
    out["pm_nh"] = out["l50_pm_nh"].fillna(pd.Series(pm_nh_v, index=out.index))
    out["pm1_cnt"] = out["l50_pm1_cnt"].fillna(pd.Series(pm1_v, index=out.index))

    # 3. Holder num clean
    hn = pd.read_parquet(DATA_DIR / "attention_pit/holder_num_pit_2021_2026.parquet",
                         columns=["code6", "pit_avail_date", "end_date", "pre_holder_num", "holder_num_chg_pct"])
    hn["c6"] = hn["code6"].astype(str).str[:6].str.zfill(6)
    hn = hn[hn["c6"].isin(req_c6)].sort_values(["c6", "pit_avail_date", "end_date"]).copy()
    hn_v = np.full(M, np.nan, dtype=np.float32)
    ld_arr = out["listed_days"].fillna(0).to_numpy(np.float32)
    for c, g in hn.groupby("c6"):
        idx = np.flatnonzero(c6s == c)
        av_d, ed_d = _to_days(g["pit_avail_date"]), _to_days(g["end_date"])
        chg = pd.to_numeric(g["holder_num_chg_pct"], errors="coerce").to_numpy(np.float32)
        pre = pd.to_numeric(g["pre_holder_num"], errors="coerce").to_numpy(np.float32)
        best = np.zeros(len(av_d), dtype=np.int32)
        mx, bp = -9999999, 0
        for pi in range(len(av_d)):
            if ed_d[pi] >= mx:
                mx, bp = int(ed_d[pi]), pi
            best[pi] = bp
        k = np.searchsorted(av_d, sd_ord[idx], side="right") - 1
        ok = k >= 0
        if ok.any():
            pos = best[k[ok]]
            ok2 = (pre[pos] >= 100.0) & (ld_arr[idx[ok]] >= 120.0) & np.isfinite(chg[pos])
            hn_v[idx[ok][ok2]] = chg[pos][ok2]
    out["hn_clean"] = out["l50_hn_clean"].fillna(pd.Series(hn_v, index=out.index))

    # 4. Inst survey 60d & block trade 30d
    sv = pd.read_parquet(DATA_DIR / "attention_pit/inst_survey_pit_2021_2026.parquet",
                         columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
    sv["c6"] = sv["code6"].astype(str).str[:6].str.zfill(6)
    sv = sv[sv["c6"].isin(req_c6)].sort_values(["c6", "pit_avail_date"]).copy()
    sv_cnt, sv_org = np.zeros(M, dtype=np.int16), np.zeros(M, dtype=np.int32)
    for c, g in sv.groupby("c6"):
        av_d, s_d = _to_days(g["pit_avail_date"]), _to_days(g["survey_date"])
        org = pd.to_numeric(g["org_cnt"], errors="coerce").fillna(0).to_numpy(np.int32)
        for ri in np.flatnonzero(c6s == c):
            m = (av_d <= sd_ord[ri]) & (s_d >= sd_ord[ri] - 59)
            sv_cnt[ri], sv_org[ri] = int(m.sum()), int(org[m].sum())
    out["inst_survey_60d"] = out["l50_inst_survey_60d"].fillna(pd.Series(sv_cnt, index=out.index))
    out["inst_survey_org_60d"] = out["l50_inst_survey_org_60d"].fillna(pd.Series(sv_org, index=out.index))

    bt = pd.read_parquet(DATA_DIR / "attention_pit/block_trade_pit_2021_2026.parquet",
                         columns=["trade_date", "pit_avail_date", "code6", "is_inst_buyer"])
    bt["c6"] = bt["code6"].astype(str).str[:6].str.zfill(6)
    bt = bt[bt["c6"].isin(req_c6) & bt["is_inst_buyer"].fillna(False)].copy()
    bt_cnt = np.zeros(M, dtype=np.int16)
    for c, g in bt.groupby("c6"):
        av_d, t_d = _to_days(g["pit_avail_date"]), _to_days(g["trade_date"])
        for ri in np.flatnonzero(c6s == c):
            bt_cnt[ri] = int(((av_d <= sd_ord[ri]) & (t_d >= sd_ord[ri] - 29)).sum())
    out["bt_inst_30d_cnt"] = out["l50_bt_inst_30d_cnt"].fillna(pd.Series(bt_cnt, index=out.index))
    return out


def attach_research_margin_zsxq(out: pd.DataFrame, req_c6: set[str], stk: pd.DataFrame) -> pd.DataFrame:
    """Backfill broker/industry reports, margin 5d, and ZSXQ stock + rolling features."""
    sd_str = out["pit_d"].astype(str).to_numpy()
    sd_ord = _to_days(out["pit_d"])
    c6s = out["c6"].astype(str).to_numpy()
    M = len(out)

    # 1. Broker reports 90d
    br_parts = [pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name", "info_code"])]
    em_p = PROD_DIR / "_live_cache/em_reports_delta.parquet"
    if em_p.exists():
        br_parts.append(pd.read_parquet(em_p, columns=["publish_date", "code", "org_name", "info_code"]))
    br = pd.concat(br_parts, ignore_index=True)
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    br = br[br["c6"].isin(req_c6)].copy()
    br["ds"] = br["publish_date"].astype(str).str[:10]
    br = br[br["ds"].str.match(r"^\d{4}-\d{2}-\d{2}$")].drop_duplicates(["ds", "c6", "org_name"])
    br["do"] = _to_days(br["ds"])
    bc90, bo90, bgap = np.zeros(M, dtype=np.int16), np.zeros(M, dtype=np.int16), np.full(M, 9999, dtype=np.int16)
    for c, g in br.sort_values("do").groupby("c6"):
        dos, orgs = g["do"].to_numpy(np.int32), g["org_name"].fillna("").astype(str).tolist()
        for ri in np.flatnonzero(c6s == c):
            ix = int(np.searchsorted(dos, sd_ord[ri], side="right"))
            i90 = int(np.searchsorted(dos, sd_ord[ri] - 90, side="left"))
            bc90[ri] = ix - i90
            if ix > 0:
                bgap[ri] = min(9999, int(sd_ord[ri] - dos[ix - 1]))
            if ix > i90:
                bo90[ri] = len({o for o in orgs[i90:ix] if o})
    out["brok_cnt_90d"] = out["l50_brok_cnt_90d"].fillna(pd.Series(bc90, index=out.index))
    out["brok_orgs_90d"] = out["l50_brok_orgs_90d"].fillna(pd.Series(bo90, index=out.index))
    out["brok_gap"] = out["l50_brok_gap"].fillna(pd.Series(bgap, index=out.index))

    # 2. Margin net buy 5d/amt (strictly pit_avail_date <= pit_d)
    mg = pd.read_parquet(DATA_DIR / "a_margin_pit_2015_2026.parquet",
                         columns=["pit_avail_date", "code", "rzjme"],
                         filters=[("pit_avail_date", ">=", "2026-07-01")])
    mg["c6"] = mg["code"].astype(str).str[:6].str.zfill(6)
    mg = mg[mg["c6"].isin(req_c6)].copy()
    mg["av"] = mg["pit_avail_date"].astype(str).str[:10]
    mg_max = str(mg["av"].max()) if not mg.empty else ""
    mg_agg = mg.groupby(["av", "c6"], as_index=False)["rzjme"].sum()
    amt_map = stk.set_index(["date", "code6"])["amt_yi"].to_dict()
    m_nb = np.full(M, np.nan, dtype=np.float32)
    for c, g in mg_agg.sort_values("av").groupby("c6"):
        avs, rzs = g["av"].to_numpy(), g["rzjme"].to_numpy(np.float64) / 1e8
        for ri in np.flatnonzero(c6s == c):
            if sd_str[ri] > mg_max:
                continue
            hi = int(np.searchsorted(avs, sd_str[ri], side="right"))
            lo = max(0, hi - 5)
            if hi > lo:
                rz5 = float(np.nansum(rzs[lo:hi]))
                am5 = sum(float(amt_map.get((d, c), 0.0) or 0.0) for d in avs[lo:hi])
                if am5 >= 0.05:
                    m_nb[ri] = rz5 / max(am5, 0.25)
    out["margin_net_buy_5d_to_amt"] = out["l50_margin_net_buy_5d_to_amt"].fillna(pd.Series(m_nb, index=out.index))

    # 3. ZSXQ stock level & rolling 30d/90d
    zsp = pd.read_parquet(FS_DIR / "zsxq_stock_pit_features.parquet",
                          filters=[("trade_date", ">=", "2026-08-25")])
    zsp["date"] = zsp["trade_date"].astype(str).str[:10]
    zsp["code6"] = zsp["code6"].astype(str).str.zfill(6)
    zsp = zsp[(zsp["eod_avail_flag"] == 1) & zsp["code6"].isin(req_c6)].drop_duplicates(["date", "code6"])
    z_keep = {
        "eod_indep_cnt": "zsxq_stk_indep_1d", "eod_all_z60": "zsxq_stk_z60",
        "eod_price_hike_cnt": "zsxq_stk_price_hike_cnt", "eod_minutes_cnt": "zsxq_stk_minutes_cnt",
        "eod_broker_cnt": "zsxq_stk_broker_cnt", "eod_order_cat_cnt": "zsxq_stk_order_cat_cnt",
        "eod_indep_waves_10d": "zsxq_stk_waves_10d", "risk_alert_5d_cnt": "zsxq_risk_5d_raw",
    }
    zsp = zsp[["date", "code6"] + list(z_keep.keys())].rename(columns=z_keep)
    out = out.merge(zsp, left_on=["pit_d", "c6"], right_on=["date", "code6"], how="left").drop(columns=["date", "code6"], errors="ignore")
    out["zsxq_risk_5d"] = out["l50_zsxq_risk_5d"].fillna(out["zsxq_risk_5d_raw"]).fillna(0)

    z_cl = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet",
                           columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad"])
    z_cl = z_cl[(~z_cl["is_empty_or_ad"].fillna(False)) & z_cl["eod_trade_date"].notna() & (z_cl["n_pit_tickers"] >= 1)]
    z_map = {}
    for eod, tks in zip(z_cl["eod_trade_date"].astype(str).str[:10], z_cl["pit_listed_tickers"].astype(str)):
        for tk in tks.split(","):
            cs = tk.strip().zfill(6)
            if cs in req_c6:
                z_map.setdefault(cs, []).append(eod)
    zc30, zgap = np.zeros(M, dtype=np.float32), np.full(M, 9999.0, dtype=np.float32)
    for c, ds_list in z_map.items():
        arr = np.sort(_to_days(pd.Series(ds_list)))
        for ri in np.flatnonzero(c6s == c):
            ix = int(np.searchsorted(arr, sd_ord[ri], side="right"))
            zc30[ri] = ix - int(np.searchsorted(arr, sd_ord[ri] - 30, side="left"))
            if ix > 0:
                zgap[ri] = min(9999.0, float(sd_ord[ri] - arr[ix - 1]))
    out["zsxq_cnt30"] = out["l50_zsxq_cnt30"].fillna(pd.Series(zc30, index=out.index))
    out["zsxq_gap"] = out["l50_zsxq_gap"].fillna(pd.Series(zgap, index=out.index))
    out["zsxq_90"] = out["l50_zsxq_90"].fillna(0.0)
    return out


def attach_theme_lifecycle_and_community(out: pd.DataFrame, req_c6: set[str]) -> pd.DataFrame:
    """Attach strictly PIT SW2, SUB_THEME reflexivity, ZSXQ v2 lifecycle, US scissor, and Guba community heat."""
    sd_str = out["pit_d"].astype(str).to_numpy()
    sd_ord = _to_days(out["pit_d"])
    c6s = out["c6"].astype(str).to_numpy()
    M = len(out)

    # Backfill zsxq_90 accurately from structured events
    ev_p = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
    ze = pd.read_parquet(ev_p, columns=["date", "tickers", "pit_ok"], filters=[("date", ">=", "2026-05-01")])
    ze = ze[ze["pit_ok"].fillna(False)]
    ze_map = {}
    for d_v, tks in zip(ze["date"].astype(str).str[:10], ze["tickers"].astype(str)):
        for tk in tks.split(","):
            tk = tk.strip()[:6]
            if tk in req_c6:
                ze_map.setdefault(tk, []).append(d_v)
    z90_v = np.zeros(M, dtype=np.float32)
    for c, ds_list in ze_map.items():
        arr = np.sort(_to_days(pd.Series(ds_list)))
        for ri in np.flatnonzero(c6s == c):
            z90_v[ri] = float(np.searchsorted(arr, sd_ord[ri], side="right") - np.searchsorted(arr, sd_ord[ri] - 90, side="right"))
    out["zsxq_90"] = out["l50_zsxq_90"].fillna(pd.Series(z90_v, index=out.index))

    # Theme master + PIT stock_theme_pit_20261202.npz
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1", "sw2", "chain", "role"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    tm = tm.drop_duplicates("c6")
    out = out.merge(tm[["c6", "sw1", "sw2", "chain", "role"]].rename(columns={"sw1": "tm_sw1", "sw2": "tm_sw2"}), on="c6", how="left")
    out["sw1"] = out["l50_sw1"].fillna(out["tm_sw1"]).fillna("未知")
    out["sw2"] = out["l50_sw2"].fillna(out["tm_sw2"]).fillna("未知")
    out["is_overseas"] = out["l50_is_overseas"].fillna((out["chain"] == "海外链").astype(np.int8))

    # US scissor 20d backfill
    if str(L47_US_DIR) not in sys.path:
        sys.path.insert(0, str(L47_US_DIR))
    import us_chain_split_lib as ulib
    cal_u = sorted(out["pit_d"].dropna().unique().tolist())
    us_ctx = ulib.load_us_chain_ctx_pit(np.array(cal_u), "2026-12-08", ulib.V1_CHAINS)
    u_d2i = {d: i for i, d in enumerate(cal_u)}
    ucid = out["sw2"].map(lambda s: int(ulib.map_v1(str(s)))).to_numpy(np.int8)
    ti_u = out["pit_d"].map(u_d2i).fillna(-1).to_numpy(np.int32)
    v_u = (ucid >= 0) & (ti_u >= 0)
    us_r20_v = np.where(v_u, us_ctx["r20"][np.maximum(ti_u, 0), np.maximum(ucid, 0)], 0.0)
    out["us_cid"] = out["l50_us_cid"].fillna(pd.Series(ucid, index=out.index))
    out["us_r20"] = out["l50_us_r20"].fillna(pd.Series(np.nan_to_num(us_r20_v), index=out.index))
    out["us_scissor_20d"] = out["l50_us_scissor_20d"].fillna(pd.Series(np.where(v_u, out["us_r20"] - out["ret_20d"].fillna(0.0), 0.0), index=out.index))

    # PIT SUB_THEME selection + mainline_reflexivity + zsxq_v2_event_state + zsxq_theme
    npz_t = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
    cal_t, codes_t = [str(x) for x in npz_t["cal"]], [str(x) for x in npz_t["codes"]]
    sub_ids = [str(x) for x in npz_t["sub_ids"]]
    d2i_t, c2j_t = {d: i for i, d in enumerate(cal_t)}, {c: i for i, c in enumerate(codes_t)}
    sub_mask_t = npz_t["sub_mask"]
    npz_t.close()

    mr = pd.read_parquet(FS_DIR / "mainline_reflexivity_pit.parquet", filters=[("trade_date", ">=", "2026-08-25")])
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr_sub = mr[mr["theme_layer"] == "SUB_THEME"].drop_duplicates(["trade_date", "theme_id"]).set_index(["trade_date", "theme_id"])
    mr_sw2 = mr[mr["theme_layer"] == "SW2"].drop_duplicates(["trade_date", "theme_name"]).set_index(["trade_date", "theme_name"])

    zv = pd.read_parquet(FS_DIR / "zsxq_v2_event_state_pit.parquet", filters=[("trade_date", ">=", "2026-08-25")])
    zv["trade_date"] = zv["trade_date"].astype(str).str[:10]
    zv_sub = zv[zv["theme_layer"] == "SUB_THEME"].drop_duplicates(["trade_date", "theme_id"]).set_index(["trade_date", "theme_id"])
    zv_sw2 = zv[zv["theme_layer"] == "SW2"].drop_duplicates(["trade_date", "theme_name"]).set_index(["trade_date", "theme_name"])

    zt = pd.read_parquet(FS_DIR / "zsxq_theme_pit_features.parquet", filters=[("trade_date", ">=", "2026-08-25")])
    zt["trade_date"] = zt["trade_date"].astype(str).str[:10]
    zt_sub = zt[zt["theme_layer"] == "SUB_THEME"].drop_duplicates(["trade_date", "theme_id"]).set_index(["trade_date", "theme_id"])
    zt_sw2 = zt[zt["theme_layer"] == "SW2"].drop_duplicates(["trade_date", "theme_name"]).set_index(["trade_date", "theme_name"])

    best_subs, recs = [], []
    for ri in range(M):
        d, c, s2 = sd_str[ri], c6s[ri], str(out["sw2"].iloc[ri])
        d_t = d if d in d2i_t else cal_t[-1]
        ti, ji = d2i_t[d_t], c2j_t.get(c, -1)
        cand_subs = []
        if ji >= 0:
            mask_val = int(sub_mask_t[ti, ji])
            cand_subs = [sub_ids[k] for k in range(len(sub_ids)) if (mask_val >> k) & 1]
        bsub, bscore = None, -1e9
        for sid in cand_subs:
            if (d, sid) in mr_sub.index:
                row_m = mr_sub.loc[(d, sid)]
                sc = float(row_m["score_track4_reflex"]) + 1e-4 * float(row_m["score_track2_money"])
                if float(row_m["n_const"]) >= 5:
                    sc += 1000.0
                if sc > bscore:
                    bscore, bsub = sc, sid
        best_subs.append(bsub or "")
        m_row = mr_sub.loc[(d, bsub)] if (bsub and (d, bsub) in mr_sub.index) else (mr_sw2.loc[(d, s2)] if (d, s2) in mr_sw2.index else None)
        v_row = zv_sub.loc[(d, bsub)] if (bsub and (d, bsub) in zv_sub.index) else (zv_sw2.loc[(d, s2)] if (d, s2) in zv_sw2.index else None)
        t_row = zt_sub.loc[(d, bsub)] if (bsub and (d, bsub) in zt_sub.index) else (zt_sw2.loc[(d, s2)] if (d, s2) in zt_sw2.index else None)
        recs.append({
            "pit_best_sub": bsub or "",
            "mr_t1_info": float(m_row["score_track1_info"]) if m_row is not None else np.nan,
            "mr_t2_money": float(m_row["score_track2_money"]) if m_row is not None else np.nan,
            "mr_t4_reflex": float(m_row["score_track4_reflex"]) if m_row is not None else np.nan,
            "mr_amt_share": float(m_row["amt_share"]) if m_row is not None else np.nan,
            "mr_amt_surge_20d": float(m_row["amt_surge_20d"]) if m_row is not None else np.nan,
            "mr_zt_1d": float(m_row["F_zt_1d"]) if m_row is not None else np.nan,
            "mr_consec_zt_2d": float(m_row["F_consec_zt_2d"]) if m_row is not None else np.nan,
            "mr_ext_zt_amt_share": float(m_row["ext_zt_amt_share"]) if m_row is not None else np.nan,
            "mr_sp2": float(m_row["F_up_dn_spread_ratio_2d"]) if m_row is not None else np.nan,
            "mr_diff_new_5d": float(m_row["F_diffusion_new_5d"]) if m_row is not None else np.nan,
            "mr_diff_relay_5d": float(m_row["F_diffusion_relay_5d"]) if m_row is not None else np.nan,
            "mr_ex_5d_prior": float(m_row["ex_5d_prior"]) if m_row is not None else np.nan,
            "mr_ex_10d_prior": float(m_row["ex_10d_prior"]) if m_row is not None else np.nan,
            "mr_theme_rel_5d": float(m_row["theme_rel_5d"]) if m_row is not None else np.nan,
            "mr_theme_rel_10d": float(m_row["theme_rel_10d"]) if m_row is not None else np.nan,
            "mr_spiral_break": float(m_row["F_spiral_break_alert"]) if m_row is not None else np.nan,
            "zv_lifecycle_code": float(v_row["sm_lifecycle_code"]) if v_row is not None else np.nan,
            "zv_lifecycle_state": str(v_row["lifecycle_state"]) if v_row is not None else "",
            "zv_sm_S_3d": float(v_row["sm_S_3d"]) if v_row is not None else np.nan,
            "zv_sm_S_10d": float(v_row["sm_S_10d"]) if v_row is not None else np.nan,
            "zv_sm_S_30d": float(v_row["sm_S_30d"]) if v_row is not None else np.nan,
            "zv_days_since_burst": float(v_row["sm_days_since_burst"]) if v_row is not None else np.nan,
            "zv_active_streak": float(v_row["sm_active_streak"]) if v_row is not None else np.nan,
            "zv_confirm_10d": float(v_row["sm_S_confirm_10d"]) if v_row is not None else np.nan,
            "zv_negdiv_5d": float(v_row["sm_S_negdiv_5d"]) if v_row is not None else np.nan,
            "zv_alpha_v2": float(v_row["F8_22_composite_v2_alpha_score"]) if v_row is not None else np.nan,
            "zt_price_hike_z60": float(t_row["eod_price_hike_z60"]) if t_row is not None else np.nan,
            "zt_minutes_z60": float(t_row["eod_minutes_z60"]) if t_row is not None else np.nan,
            "zt_order_cat_z60": float(t_row["eod_order_cat_z60"]) if t_row is not None else np.nan,
            "zt_quadrant": str(t_row["zsxq_quadrant"]) if t_row is not None else "",
        })
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    out["t2_dual_t4"] = out["l50_t2_dual_t4"].fillna(out["mr_t4_reflex"])
    out["t2_bsub_sp2"] = out["l50_t2_bsub_sp2"].fillna(out["mr_sp2"])
    out["t2_bsub_ext_zt_sh"] = out["l50_t2_bsub_ext_zt_sh"].fillna(out["mr_ext_zt_amt_share"])
    out["fine_sub_buw"] = out["l50_fine_sub_buw"]
    out["sc_l48"] = out["l50_sc_l48"].fillna(-1e9)
    out["br_l48"] = out["l50_br_l48"].fillna("NONE")
    out["l48_pass95"] = (out["sc_l48"] >= 95.0).astype(np.int8)
    out["l48_has_branch"] = (out["sc_l48"] > -1e8).astype(np.int8)
    return out


def attach_community_and_text_flags(out: pd.DataFrame, req_c6: set[str], tdates: list[str]) -> pd.DataFrame:
    """Attach strictly PIT Guba/community post surge (<= pit_d 15:00) and author style groups."""
    con = sqlite3.connect(f"file:{DATA_DIR / 'astock_community_5y_pit.db'}?mode=ro", uri=True)
    ph = ",".join("?" for _ in req_c6)
    q = f"SELECT symbol, substr(pub_datetime_cst, 1, 10) AS pdate, substr(pub_datetime_cst, 12, 5) AS phm FROM community_posts WHERE symbol IN ({ph}) AND pub_datetime_cst >= '2026-07-01'"
    cm = pd.read_sql_query(q, con, params=tuple(sorted(req_c6)))
    con.close()
    # Map post after 15:00 to next trading date so <= pit_d 15:00 is strictly respected
    td_arr = np.array(tdates)
    eff_d = np.where(cm["phm"] <= "15:00", cm["pdate"], pd.to_datetime(cm["pdate"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    cm["eff_d"] = eff_d
    cm_cnt = cm.groupby(["symbol", "eff_d"]).size().reset_index(name="cnt")
    cm_map = {(r["symbol"], r["eff_d"]): int(r["cnt"]) for _, r in cm_cnt.iterrows()}

    c1, c5, c20, csurge = [], [], [], []
    td_pos = {d: i for i, d in enumerate(tdates)}
    for _, r in out.iterrows():
        c, pdt = r["c6"], r["pit_d"]
        pi = td_pos.get(pdt, -1)
        if pi < 0:
            c1.append(np.nan); c5.append(np.nan); c20.append(np.nan); csurge.append(np.nan)
            continue
        v1 = cm_map.get((c, pdt), 0)
        w5 = [cm_map.get((c, tdates[k]), 0) for k in range(max(0, pi - 4), pi + 1)]
        w20 = [cm_map.get((c, tdates[k]), 0) for k in range(max(0, pi - 20), pi)]
        avg20 = float(np.mean(w20)) if w20 else 0.0
        c1.append(v1)
        c5.append(sum(w5))
        c20.append(avg20)
        csurge.append(v1 / max(avg20, 0.5))
    out["comm_posts_1d"] = c1
    out["comm_posts_5d"] = c5
    out["comm_posts_20d_avg"] = c20
    out["comm_surge_ratio"] = csurge

    # Role classification
    swing_5d = {"风一样的胖刺猬", "翔宇研股"}
    mid_trans = {"偶特慢慢"}
    relay_2d = {"玫瑰抓龙头", "朱雀路作手", "作手阿意"}
    def _tier(row):
        if row["group"] == "anti5":
            return "anti5"
        if row["kol"] in swing_5d:
            return "core_5d_swing"
        if row["kol"] in mid_trans:
            return "core_mid_trans"
        if row["kol"] in relay_2d:
            return "core_2d_relay"
        return "jiufeng_extra"
    out["style_bucket"] = out.apply(_tier, axis=1)
    out["d5_minus_d2"] = out["d5_oc"] - out["d2_oc"]
    return out


def compute_author_profiles(df_all: pd.DataFrame) -> pd.DataFrame:
    """Compute per-author profile table keeping small samples intact & showing raw vs ex-recap."""
    specs = []
    for kol in ["风一样的胖刺猬", "翔宇研股", "九凤盘龙", "偶特慢慢", "玫瑰抓龙头", "作手阿意", "朱雀路作手",
                "延边刺客", "七板吃饭", "南山游龙", "牧成雪", "米开朗基瑞"]:
        sub_all = df_all[df_all["kol"] == kol]
        if sub_all.empty:
            continue
        specs.append((kol, "all_signals", sub_all))
        sub_exy = sub_all[~sub_all["is_yizi"].fillna(False)]
        specs.append((kol, "ex_yizi", sub_exy))
        if kol == "风一样的胖刺猬":
            specs.append((kol, "ex_month_recap_ex_yizi", sub_exy[sub_exy["pid"] != "2wkY0Pn6msF"]))
            specs.append((kol, "ex_all_recap_ex_yizi", sub_exy[~sub_exy["is_recap_post"]]))
        elif kol == "朱雀路作手":
            specs.append((kol, "ex_weekly_recap_ex_yizi", sub_exy[~sub_exy["is_recap_post"]]))

    rows = []
    for kol, slice_tag, g in specs:
        dg = g.groupby("buy_d")[["d1_oc", "d2_oc", "d5_oc"]].mean()
        rows.append({
            "kol": kol,
            "group": g["group"].iloc[0],
            "style_bucket": g["style_bucket"].iloc[0],
            "slice": slice_tag,
            "n_days": int(g["buy_d"].nunique()),
            "n_trades": int(len(g)),
            "yizi_pct": round(float(df_all[df_all["kol"] == kol]["is_yizi"].mean() * 100), 1),
            "d1_day_mean_pct": round(float(dg["d1_oc"].mean() * 100), 2),
            "d2_day_mean_pct": round(float(dg["d2_oc"].mean() * 100), 2),
            "d5_day_mean_pct": round(float(dg["d5_oc"].dropna().mean() * 100), 2) if dg["d5_oc"].notna().any() else np.nan,
            "d2_trade_mean_pct": round(float(g["d2_oc"].mean() * 100), 2),
            "d5_trade_mean_pct": round(float(g["d5_oc"].dropna().mean() * 100), 2) if g["d5_oc"].notna().any() else np.nan,
            "l50_cov_pct": round(float(g["in_l50_panel"].mean() * 100), 1),
            "l48_pass95_pct": round(float(g["l48_pass95"].mean() * 100), 1),
            "amt_yi_med": round(float(g["amt_yi"].median()), 2),
            "abps_med": round(float(g["abps"].median()), 2),
            "abps_mean": round(float(g["abps"].mean()), 2),
            "float_mv_yi_med": round(float(g["float_mv_yi"].median()), 1),
            "real_turn_20d_med": round(float(g["real_turn_20d"].median()), 2),
            "fund_full_cnt_mean": round(float(g["fund_full_cnt"].mean()), 1),
            "fund_full_gt0_pct": round(float((g["fund_full_cnt"] > 0).mean() * 100), 1),
            "pm_nh_gt0_pct": round(float((g["pm_nh"] > 0).mean() * 100), 1),
            "brok_90d_gt0_pct": round(float((g["brok_cnt_90d"] > 0).mean() * 100), 1),
            "zsxq_cnt30_mean": round(float(g["zsxq_cnt30"].mean()), 2),
            "zsxq_stk_indep_mean": round(float(g["zsxq_stk_indep_1d"].fillna(0).mean()), 2),
            "t2_dual_t4_med": round(float(g["t2_dual_t4"].median()), 1),
            "zv_lifecycle_med": round(float(g["zv_lifecycle_code"].median()), 1),
            "is_overseas_pct": round(float(g["is_overseas"].mean() * 100), 1),
            "us_scissor_20d_mean": round(float(g["us_scissor_20d"].mean()), 3),
            "pos60_med": round(float(g["pos60"].median()), 3),
            "ret_10d_med_pct": round(float(g["ret_10d"].median() * 100), 1),
            "streak_mean": round(float(g["streak"].mean()), 2),
            "is_zt_pct": round(float(g["is_zt"].mean() * 100), 1),
            "lhb_inst_1d_mean_pct": round(float(g["lhb_inst_1d"].mean() * 100), 2),
            "lhb_lasa_1d_mean_pct": round(float(g["lhb_lasa_1d"].mean()), 2),
            "comm_surge_med": round(float(g["comm_surge_ratio"].median()), 2),
            "mkt_prev_ice_mean": round(float(g["mkt_prev_ice_days"].mean()), 2),
        })
    return pd.DataFrame(rows)


def _mw_pval(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import mannwhitneyu
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def compute_factor_diffs(df_all: pd.DataFrame) -> pd.DataFrame:
    """Compare Core6 vs Anti5 AND 5d_Swing vs 2d_Relay across all L4.8/L5.0 PIT features."""
    pri = df_all[df_all["dataset_src"] == "core6_vs_anti5"].copy()
    pri_ex = pri[~pri["is_yizi"].fillna(False)].copy()
    feat_cols = [
        "in_l50_panel", "l48_pass95", "l48_has_branch", "rot_cons_veto_l48", "l50_b2_bad", "l50_tox_90d_t1_0925",
        "amt_yi", "abps", "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct", "turn_pct", "real_turn",
        "real_turn_20d", "real_turn_ratio", "mkt_rk_abps", "mkt_rk_r1", "mkt_rk_r20",
        "ret", "ret_5d", "ret_10d", "ret_20d", "ret_30d_sf", "ret_60d", "dd20", "pos60", "brk_180d",
        "dist_ma5", "dist_ma20", "dist_ma60", "is_20cm", "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "excess_10d_sf", "prox_10d_100pct", "is_near_yidi_10d", "zdjk_active", "reg_risk_10d", "reg_letter_10d",
        "fund_cnt", "fund_full_cnt", "fund_cnt_strict_pit", "fund_hold_pct_float", "fund_yoy_log",
        "pm_nh", "pm1_cnt", "top50_pm_curr_yr_cnt", "hn_clean", "inst_survey_60d", "inst_survey_org_60d", "bt_inst_30d_cnt",
        "margin_elig", "margin_net_buy_5d_to_amt", "rz_amt_share",
        "lhb_listed", "lhb_inst_1d", "lhb_inst_10d", "lhb_inst_cnt60", "lhb_lasa_1d", "lhb_lasa_5d",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_north_net_yi",
        "brok_cnt_90d", "brok_orgs_90d", "brok_gap", "zsxq_cnt30", "zsxq_gap", "zsxq_90", "zsxq_risk_5d",
        "zsxq_stk_indep_1d", "zsxq_stk_z60", "zsxq_stk_price_hike_cnt", "zsxq_stk_minutes_cnt",
        "zsxq_stk_broker_cnt", "zsxq_stk_order_cat_cnt", "zsxq_stk_waves_10d",
        "comm_posts_1d", "comm_posts_5d", "comm_posts_20d_avg", "comm_surge_ratio",
        "t2_dual_t4", "t2_bsub_sp2", "t2_bsub_ext_zt_sh", "fine_sub_buw", "l50_sw2_r5", "l50_sw2_r20",
        "mr_t1_info", "mr_t2_money", "mr_t4_reflex", "mr_amt_share", "mr_amt_surge_20d",
        "mr_zt_1d", "mr_consec_zt_2d", "mr_diff_new_5d", "mr_diff_relay_5d", "mr_theme_rel_5d", "mr_theme_rel_10d",
        "zv_lifecycle_code", "zv_sm_S_3d", "zv_sm_S_10d", "zv_sm_S_30d", "zv_days_since_burst",
        "zv_active_streak", "zv_confirm_10d", "zv_negdiv_5d", "zv_alpha_v2",
        "zt_price_hike_z60", "zt_minutes_z60", "zt_order_cat_z60",
        "is_overseas", "us_scissor_20d", "us_r20", "l50_pol_macro_shock",
        "mkt_amt_yi", "mkt_amt_ratio", "mkt_zt_cnt", "mkt_dt_cnt", "mkt_up_ratio",
        "mkt_max_streak", "mkt_zt_vs_5d", "mkt_prev_ice_days",
    ]
    c6 = pri[pri["group"] == "core6"]
    a5 = pri[pri["group"] == "anti5"]
    s5 = pri_ex[pri_ex["style_bucket"] == "core_5d_swing"]
    s5_exr = s5[~s5["is_recap_post"]]
    r2 = pri_ex[pri_ex["style_bucket"] == "core_2d_relay"]
    jf = df_all[(df_all["kol"] == "九凤盘龙") & (~df_all["is_yizi"].fillna(False))]
    om = pri_ex[pri_ex["kol"] == "偶特慢慢"]

    rows = []
    for col in feat_cols:
        if col not in pri.columns:
            continue
        vc6 = pd.to_numeric(c6[col], errors="coerce").to_numpy(np.float64)
        va5 = pd.to_numeric(a5[col], errors="coerce").to_numpy(np.float64)
        vs5 = pd.to_numeric(s5[col], errors="coerce").to_numpy(np.float64)
        vs5e = pd.to_numeric(s5_exr[col], errors="coerce").to_numpy(np.float64)
        vr2 = pd.to_numeric(r2[col], errors="coerce").to_numpy(np.float64)
        vjf = pd.to_numeric(jf[col], errors="coerce").to_numpy(np.float64)
        vom = pd.to_numeric(om[col], errors="coerce").to_numpy(np.float64)
        rows.append({
            "feature": col,
            "cov_pri_pct": round(float(pd.to_numeric(pri[col], errors="coerce").notna().mean() * 100), 1),
            "core6_mean": np.nanmean(vc6) if np.isfinite(vc6).any() else np.nan,
            "core6_med": np.nanmedian(vc6) if np.isfinite(vc6).any() else np.nan,
            "anti5_mean": np.nanmean(va5) if np.isfinite(va5).any() else np.nan,
            "anti5_med": np.nanmedian(va5) if np.isfinite(va5).any() else np.nan,
            "p_core6_vs_anti5": _mw_pval(vc6, va5),
            "s5d_mean": np.nanmean(vs5) if np.isfinite(vs5).any() else np.nan,
            "s5d_med": np.nanmedian(vs5) if np.isfinite(vs5).any() else np.nan,
            "s5d_exrecap_mean": np.nanmean(vs5e) if np.isfinite(vs5e).any() else np.nan,
            "r2d_mean": np.nanmean(vr2) if np.isfinite(vr2).any() else np.nan,
            "r2d_med": np.nanmedian(vr2) if np.isfinite(vr2).any() else np.nan,
            "p_5d_vs_2d": _mw_pval(vs5, vr2),
            "p_5dex_vs_2d": _mw_pval(vs5e, vr2),
            "om_mean": np.nanmean(vom) if np.isfinite(vom).any() else np.nan,
            "jf_mean": np.nanmean(vjf) if np.isfinite(vjf).any() else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_sig0 = pd.read_parquet(TGB_DIR / "core6_vs_anti5_pit_features.parquet", columns=["c6"])
    t3_jf = pd.read_parquet(TGB_DIR / "tgb_kol_signals_clean_v3.parquet", columns=["kol", "c6"])
    req_c6 = set(df_sig0["c6"].astype(str).str.zfill(6)) | set(t3_jf.loc[t3_jf["kol"] == "九凤盘龙", "c6"].astype(str).str.zfill(6))

    stk, mkt, tdates = load_sf_and_market(req_c6)
    sigs = load_signals(tdates)
    out = attach_l50_and_inst_pit(sigs, stk, mkt)
    out = attach_inst_and_broker_backfill(out, req_c6, stk)
    out = attach_research_margin_zsxq(out, req_c6, stk)
    out = attach_theme_lifecycle_and_community(out, req_c6)
    out = attach_community_and_text_flags(out, req_c6, tdates)

    bad = [c for c in out.columns if any(k in c.lower() for k in FORBIDDEN_COLS) and "abps" not in c.lower()]
    assert not bad, f"FORBIDDEN COLUMNS DETECTED: {bad}"
    assert "yfinance" not in sys.modules

    out.to_parquet(OUT_DIR / "core6_l48_aligned_features.parquet", index=False)
    prof = compute_author_profiles(out)
    prof.to_csv(OUT_DIR / "core6_author_profiles.csv", index=False)
    diff = compute_factor_diffs(out)
    diff.to_csv(OUT_DIR / "core6_5d_vs_2d_diff.csv", index=False)

    print(f"DONE: rows={len(out)} (pri={(out['dataset_src']=='core6_vs_anti5').sum()}, jf={(out['dataset_src']=='jiufeng_extra').sum()})")
    print("L50 panel coverage (pri):", round(float(out.loc[out["dataset_src"] == "core6_vs_anti5", "in_l50_panel"].mean() * 100), 1), "%")
    print("Top Core6 vs Anti5 separating features (p < 0.01):")
    print(diff[diff["p_core6_vs_anti5"] < 0.01].sort_values("p_core6_vs_anti5")[["feature", "core6_mean", "anti5_mean", "p_core6_vs_anti5"]].head(25).to_string(index=False))
    print("\nTop 5d_Swing vs 2d_Relay separating features (p < 0.05):")
    print(diff[diff["p_5d_vs_2d"] < 0.05].sort_values("p_5d_vs_2d")[["feature", "s5d_mean", "s5d_exrecap_mean", "r2d_mean", "p_5d_vs_2d"]].head(25).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
