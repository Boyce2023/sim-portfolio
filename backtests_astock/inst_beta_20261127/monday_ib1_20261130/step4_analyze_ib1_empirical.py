#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 4: Comprehensive Empirical Verification of IB1 (T0 Surge -> T+1 Open Buy)
Across Group A (14 policy-bottom days) and Group B (61 independent surge days, split 2015-2026 vs 2021-2026).
Solves Problems 1, 2, 3, and 4 and saves ib1_historical_audit.json.
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130")


def agg_stats(df: pd.DataFrame, ret_col: str, ex300_col: str, excyb_col: str, mdd_col: str | None = None, days_col: str | None = None) -> dict:
    """Compute both date-equal-weighted (primary D15) and pooled trade stats."""
    sub = df[df[ret_col].notna()].copy()
    if sub.empty:
        return {"n_dates": 0, "n_trades": 0}

    # Date-equal-weighted (each T0 date has equal weight, avoiding concentration illusion)
    grp_cols = [ret_col, ex300_col, excyb_col]
    if mdd_col and mdd_col in sub.columns:
        grp_cols.append(mdd_col)
    if days_col and days_col in sub.columns:
        grp_cols.append(days_col)

    sub["_win"] = (sub[ret_col] > 0).astype(np.float32)
    sub["_w300"] = (sub[ex300_col] > 0).astype(np.float32)
    sub["_wcyb"] = (sub[excyb_col] > 0).astype(np.float32)
    by_dt = sub.groupby("t0_date", as_index=False).agg(
        ret=(ret_col, "mean"),
        ex300=(ex300_col, "mean"),
        excyb=(excyb_col, "mean"),
        win=("_win", "mean"),
        w300=("_w300", "mean"),
        wcyb=("_wcyb", "mean"),
        mdd=(mdd_col, "mean") if (mdd_col and mdd_col in sub.columns) else (ret_col, "min"),
        days=(days_col, "mean") if (days_col and days_col in sub.columns) else (ret_col, "count"),
        n_stk=(ret_col, "count"),
    )
    r_arr = sub[ret_col].to_numpy(dtype=np.float64)
    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr <= 0]
    payoff = float(wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-6) else np.nan
    mdd_arr = sub[mdd_col].dropna().to_numpy(dtype=np.float64) if (mdd_col and mdd_col in sub.columns) else np.array([0.0])

    out = {
        "n_dates": int(len(by_dt)),
        "n_trades": int(len(sub)),
        "ew_ret_pct": round(float(by_dt["ret"].mean() * 100.0), 2),
        "ew_med_ret_pct": round(float(by_dt["ret"].median() * 100.0), 2),
        "ew_ex300_pct": round(float(by_dt["ex300"].mean() * 100.0), 2),
        "ew_excyb_pct": round(float(by_dt["excyb"].mean() * 100.0), 2),
        "ew_win_pct": round(float(by_dt["win"].mean() * 100.0), 1),
        "ew_ex300_win_pct": round(float(by_dt["w300"].mean() * 100.0), 1),
        "ew_excyb_win_pct": round(float(by_dt["wcyb"].mean() * 100.0), 1),
        "pool_ret_pct": round(float(r_arr.mean() * 100.0), 2),
        "pool_win_pct": round(float((r_arr > 0).mean() * 100.0), 1),
        "payoff_ratio": round(payoff, 2) if np.isfinite(payoff) else None,
        "mean_mdd_pct": round(float(mdd_arr.mean() * 100.0), 2) if len(mdd_arr) else None,
        "p95_worst_mdd_pct": round(float(np.quantile(mdd_arr, 0.05) * 100.0), 2) if len(mdd_arr) else None,
    }
    if days_col and days_col in sub.columns:
        out["avg_hold_days"] = round(float(by_dt["days"].mean()), 1)
    return out


def multi_horizon_stats(df: pd.DataFrame) -> dict:
    res = {}
    for h in (5, 10, 20, 40, 60):
        res[f"{h}d"] = agg_stats(df, f"ret_{h}d", f"ex300_{h}d", f"excyb_{h}d", f"mdd_{h}d")
    res["dyn_ma10_2d"] = agg_stats(df, "dyn_ma10_2d_ret", "dyn_ma10_2d_ex300", "dyn_ma10_2d_excyb", "dyn_ma10_2d_mdd", "dyn_ma10_2d_days")
    res["dyn_trail_12"] = agg_stats(df, "dyn_trail_12_ret", "dyn_trail_12_ex300", "dyn_trail_12_excyb", "dyn_trail_12_mdd", "dyn_trail_12_days")
    return res


def bucket_table(df: pd.DataFrame, col: str, order: list[str] | None = None) -> dict:
    vals = order if order else sorted(df[col].dropna().unique().tolist())
    out = {}
    for v in vals:
        sub = df[df[col] == v]
        out[str(v)] = multi_horizon_stats(sub)
    return out


def build_buckets(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Problem 1: T0 return bucket (board-aware)
    # 10cm: <1%, 1~4%, 4~8.5%, 8.5~9.8% unsealed, ZT sealed
    # 20cm: <1%, 1~6%, 6~15%, 15~19.8% unsealed, ZT sealed
    # 30cm: <1%, 1~8%, 8~22%, 22~29.8% unsealed, ZT sealed
    r = d["ret_t0"]
    is_20 = d["is_20cm"] == 1
    is_30 = d["is_bj"] == 1
    mid_lo = np.where(is_30, 0.08, np.where(is_20, 0.06, 0.04))
    mid_hi = np.where(is_30, 0.22, np.where(is_20, 0.15, 0.085))
    d["bkt_t0_ret"] = np.where(
        d["is_zt_t0"] == 1, "1_ZT_Sealed",
        np.where(r > mid_hi, "2_Near_ZT_Unsealed",
                 np.where(r >= mid_lo, "3_BigYang_Sweet(4-8.5/6-15%)",
                          np.where(r >= 0.01, "4_Mild_Lag(1-4/1-6%)", "5_Flat_Down(<1%)")))
    )

    # Problem 2: T+1 open gap bucket
    g = d["open_gap_t1"]
    d["bkt_t1_gap"] = np.where(
        g < -0.03, "1_Gap_lt_-3%",
        np.where(g < 0.0, "2_Gap_-3_0%",
                 np.where(g < 0.02, "3_Gap_0_+2%",
                          np.where(g < 0.04, "4_Gap_+2_+4%",
                                   np.where(g < 0.06, "5_Gap_+4_+6%",
                                            np.where(g < 0.08, "6_Gap_+6_+8%", "7_Gap_gt_+8%")))))
    )
    d["bkt_t1_gap_3band"] = np.where(
        g < -0.03, "A_Gap_lt_-3%",
        np.where(g <= 0.02, "B_Sweet_-3_to_+2%",
                 np.where(g <= 0.04, "C_Mod_+2_to_+4%",
                          np.where(g <= 0.06, "D_High_+4_to_+6%", "E_Nuclear_gt_+6%")))
    )

    # Problem 3 buckets
    mc = d["mcap_yi_t0"]
    d["bkt_mcap"] = np.where(
        mc < 100, "1_<100亿",
        np.where(mc < 200, "2_100-200亿",
                 np.where(mc < 500, "3_200-500亿",
                          np.where(mc < 1000, "4_500-1000亿", "5_1000亿+")))
    )
    d["bkt_board"] = np.where(
        d["is_bj"] == 1, "4_30cm_BSE",
        np.where(d["is_cyb"] == 1, "2_20cm_ChiNext",
                 np.where(d["is_kcb"] == 1, "3_20cm_STAR", "1_10cm_Main"))
    )
    amt = d["amt_t0_yi"]
    d["bkt_amt"] = np.where(amt < 3, "1_<3亿", np.where(amt < 10, "2_3-10亿", np.where(amt < 30, "3_10-30亿", "4_30亿+")))
    spk = d["vol_spike_t0"]
    d["bkt_spike"] = np.where(
        spk.isna(), "NA",
        np.where(spk < 1.2, "1_<1.2x", np.where(spk < 1.8, "2_1.2-1.8x", np.where(spk < 2.5, "3_1.8-2.5x", "4_2.5x+")))
    )
    r20 = d["ret_20d_pre"]
    d["bkt_ret20_pre"] = np.where(
        r20.isna(), "NA",
        np.where(r20 < -0.10, "1_Oversold_<-10%",
                 np.where(r20 < 0.0, "2_-10%_0%",
                          np.where(r20 < 0.10, "3_0%_+10%",
                                   np.where(r20 < 0.25, "4_+10%_+25%", "5_Extended_>25%"))))
    )
    # Relative strength rank pre-T0 within each T0 date
    d["rs20_pre_pct"] = d.groupby("t0_date")["ret_20d_pre"].rank(pct=True, ascending=True).astype(np.float32)
    d["bkt_rs20_pct"] = np.where(
        d["rs20_pre_pct"].isna(), "NA",
        np.where(d["rs20_pre_pct"] < 0.2, "Q1_Weakest20%",
                 np.where(d["rs20_pre_pct"] < 0.5, "Q2_20-50%",
                          np.where(d["rs20_pre_pct"] < 0.8, "Q3_50-80%", "Q4_Strongest20%")))
    )

    # Fundamentals
    rev = d["rev_yoy"]
    d["bkt_rev_yoy"] = np.where(rev.isna(), "NA", np.where(rev < 0, "1_<0%", np.where(rev < 20, "2_0-20%", "3_20%+")))
    g_np = np.where(d["deduct_np_yoy"].notna(), d["deduct_np_yoy"], d["np_yoy"])
    d["g_np_use"] = g_np
    d["bkt_np_yoy"] = np.where(~np.isfinite(g_np), "NA", np.where(g_np < 0, "1_<0%", np.where(g_np < 20, "2_0-20%", np.where(g_np < 50, "3_20-50%", "4_50%+"))))
    gm = d["gross_margin"]
    d["bkt_gm"] = np.where(gm.isna(), "NA", np.where(gm < 20, "1_<20%", np.where(gm < 35, "2_20-35%", "3_35%+")))
    roe = d["roe"]
    d["bkt_roe"] = np.where(roe.isna(), "NA", np.where(roe < 5, "1_<5%", np.where(roe < 12, "2_5-12%", "3_12%+")))
    peg = d["peg_t0"]
    d["bkt_peg"] = np.where(peg.isna(), "4_Neg/NA", np.where(peg <= 1.0, "1_PEG<=1.0", np.where(peg <= 2.0, "2_PEG_1-2", "3_PEG>2.0")))

    # Preannouncement
    d["bkt_preann"] = np.where(d["pos_preann_90d"] == 1, "1_PosPreann_90d", "0_None")

    # Fund holdings
    fc = d["fund_cnt"]
    d["bkt_fund_cnt"] = np.where(fc <= 0, "1_0", np.where(fc < 10, "2_1-9", np.where(fc < 50, "3_10-49", np.where(fc < 200, "4_50-199", "5_200+"))))
    hp = d["hold_pct_float"]
    d["bkt_hold_pct"] = np.where(hp <= 0.1, "1_<0.1%", np.where(hp < 2.0, "2_0.1-2%", np.where(hp < 8.0, "3_2-8%", "4_8%+")))
    d["bkt_fund_add_scope"] = np.where(
        d["fund_cnt_scope_chg"].isna(), "NA",
        np.where((d["fund_cnt_scope_chg"] > 0) & (d["hold_pct_scope_chg"] > 0), "1_Scope_Add_Both",
                 np.where(d["fund_cnt_scope_chg"] > 0, "2_Cnt_Add_Only", "3_Flat_Or_Cut"))
    )
    d["bkt_fund_add_yoy"] = np.where(
        d["fund_cnt_yoy"].isna(), "NA",
        np.where((d["fund_cnt_yoy"] > 0) & (d["hold_pct_yoy"] > 0), "1_YoY_Add_Both",
                 np.where(d["fund_cnt_yoy"] > 0, "2_YoY_Cnt_Add", "3_YoY_Cut"))
    )

    # SW3 Sector rank & Intra-sector rank
    sr = d["sw3_ret_rank_pct"]
    d["bkt_sw3_rank"] = np.where(sr.isna(), "NA", np.where(sr >= 0.80, "1_Top20%_SW3", np.where(sr >= 0.50, "2_Mid_50-80%", "3_Bottom50%")))
    isr = d["in_sw3_rank_pct"]
    d["bkt_in_sw3_rank"] = np.where(
        (sr < 0.80) | isr.isna(), "Not_Top20%_SW3",
        np.where(isr >= 0.85, "1_TopSW3_Leader(>=85%)",
                 np.where(isr >= 0.50, "2_TopSW3_MidCore(50-85%)", "3_TopSW3_Laggard(<50%)"))
    )

    # LHB 60d inst net buy (2021-2026)
    lhb = d["lhb_inst_net_60d_yi"]
    d["bkt_lhb_inst"] = np.where(lhb.isna(), "NA", np.where(lhb >= 0.5, "1_NetBuy>=0.5亿", np.where(lhb > 0, "2_NetBuy_0-0.5亿", np.where(lhb == 0, "3_NoLHB", "4_NetSell<0"))))

    # IR QA 60d (2021-2026)
    ir = d["ir_cnt_60d"]
    d["bkt_ir60"] = np.where(ir.isna(), "NA", np.where(ir >= 2, "1_IR>=2", np.where(ir >= 1, "2_IR=1", "3_IR=0")))

    # Flash News 60d (2021-2026 <= 2026-11-11)
    fn = d["flash_news_60d"]
    d["bkt_fn60"] = np.where(fn.isna(), "NA", np.where(fn >= 3, "1_News>=3", np.where(fn >= 1, "2_News_1-2", "3_News=0")))

    return d


def score_ib1_candidates(df: pd.DataFrame) -> pd.Series:
    """
    Transparent, strictly causal institutional composite score (0-100) built ONLY from structural institutional pillars:
    1. Institutional Anchor & Liquidity (20 pts): float_mv 100-1500亿 (sweet spot 200-800亿), amt_t0 >= 5亿, fund_cnt >= 10
    2. Fundamental Quality & PEG / Preannounce (25 pts): rev_yoy > 0, deduct/np_yoy >= 15%, gross_margin >= 20%, ROE >= 8%, PEG <= 1.5 or pos_preann_90d
    3. Institutional Momentum & Addition (20 pts): fund_cnt_scope_chg > 0 or hold_pct_scope_chg > 0, fund_cnt_yoy > 0, lhb_inst_net_60d > 0, ir_cnt_60d >= 1
    4. T0 Main-Line Sector & Technical Structure (25 pts): sw3_ret_rank_pct >= 0.75, in_sw3_rank_pct >= 0.50, 20cm bonus, BigYang/NearZT (not over-exhausted), vol_spike >= 1.5x, pre-T0 RS >= 50th pct
    5. T+1 Auction Entry Discipline (10 pts): open_gap_t1 in [-2%, +4%] gets full bonus; +4%..+6% neutral; >+6% heavy penalty!
    """
    s = np.zeros(len(df), dtype=np.float32)

    mc = df["mcap_yi_t0"].fillna(0).to_numpy()
    amt = df["amt_t0_yi"].fillna(0).to_numpy()
    fc = df["fund_cnt"].fillna(0).to_numpy()

    # 1. Size & Liquidity (20)
    s += np.where((mc >= 200) & (mc <= 1000), 8.0, np.where((mc >= 100) & (mc <= 1500), 5.0, np.where(mc >= 50, 2.0, 0.0)))
    s += np.where(amt >= 15, 7.0, np.where(amt >= 5, 5.0, np.where(amt >= 2, 2.0, 0.0)))
    s += np.where(fc >= 50, 5.0, np.where(fc >= 10, 3.5, np.where(fc >= 1, 1.5, 0.0)))

    # 2. Fundamentals & Valuation (25)
    rev = df["rev_yoy"].fillna(-999).to_numpy()
    np_g = df["g_np_use"].fillna(-999).to_numpy()
    gm = df["gross_margin"].fillna(-999).to_numpy()
    roe = df["roe"].fillna(-999).to_numpy()
    peg = df["peg_t0"].fillna(999).to_numpy()
    pre = df["pos_preann_90d"].fillna(0).to_numpy()

    s += np.where(rev >= 20, 5.0, np.where(rev >= 5, 3.0, 0.0))
    s += np.where(np_g >= 30, 6.0, np.where(np_g >= 15, 4.0, np.where(np_g >= 0, 1.5, 0.0)))
    s += np.where(gm >= 30, 4.0, np.where(gm >= 20, 2.5, 0.0))
    s += np.where(roe >= 12, 4.0, np.where(roe >= 6, 2.5, 0.0))
    s += np.where(peg <= 1.0, 4.0, np.where(peg <= 1.8, 2.5, 0.0))
    s += np.where(pre == 1, 4.0, 0.0)

    # 3. Institutional Flow & Research (20)
    fc_sc = df["fund_cnt_scope_chg"].fillna(0).to_numpy()
    hp_sc = df["hold_pct_scope_chg"].fillna(0).to_numpy()
    fc_yy = df["fund_cnt_yoy"].fillna(0).to_numpy()
    hp_yy = df["hold_pct_yoy"].fillna(0).to_numpy()
    lhb = df["lhb_inst_net_60d_yi"].fillna(0).to_numpy()
    ir = df["ir_cnt_60d"].fillna(0).to_numpy()

    s += np.where((fc_sc > 0) & (hp_sc > 0), 6.0, np.where((fc_sc > 0) | (hp_sc > 0), 3.0, 0.0))
    s += np.where((fc_yy > 0) & (hp_yy > 0), 5.0, np.where(fc_yy > 0, 2.5, 0.0))
    s += np.where(lhb >= 0.5, 5.0, np.where(lhb > 0, 3.0, 0.0))
    s += np.where(ir >= 2, 4.0, np.where(ir >= 1, 2.0, 0.0))

    # 4. Sector Mainline, Board Elasticity & T0 Structure (25)
    sw3_r = df["sw3_ret_rank_pct"].fillna(0).to_numpy()
    in_r = df["in_sw3_rank_pct"].fillna(0).to_numpy()
    spk = df["vol_spike_t0"].fillna(0).to_numpy()
    rs20 = df["rs20_pre_pct"].fillna(0.5).to_numpy()
    is_20 = df["is_20cm"].to_numpy() == 1
    r0 = df["ret_t0"].fillna(0).to_numpy()

    s += np.where(sw3_r >= 0.85, 8.0, np.where(sw3_r >= 0.70, 5.0, np.where(sw3_r >= 0.50, 2.0, 0.0)))
    s += np.where(in_r >= 0.75, 4.0, np.where(in_r >= 0.45, 2.5, 0.0))
    s += np.where(is_20, 4.0, 0.0)
    s += np.where(spk >= 1.8, 4.0, np.where(spk >= 1.3, 2.5, 0.0))
    # Sweet-spot T0 move (Big Yang / strong follow-through, avoiding dead laggards <2%)
    sweet_t0 = np.where(is_20, (r0 >= 0.06) & (r0 <= 0.16), (r0 >= 0.04) & (r0 <= 0.09))
    s += np.where(sweet_t0, 3.0, np.where(r0 >= 0.03, 1.5, 0.0))
    s += np.where((rs20 >= 0.45) & (rs20 <= 0.90), 2.0, np.where(rs20 >= 0.25, 1.0, 0.0))

    # 5. T+1 Auction Entry Discipline (10)
    gap = df["open_gap_t1"].fillna(0).to_numpy()
    s += np.where((gap >= -0.02) & (gap <= 0.025), 10.0,
                  np.where((gap > 0.025) & (gap <= 0.045), 6.0,
                           np.where((gap >= -0.04) & (gap < -0.02), 5.0,
                                    np.where((gap > 0.045) & (gap <= 0.06), 1.0, -10.0))))

    return pd.Series(s, index=df.index, dtype=np.float32)


def eval_portfolio_exits(df_trd: pd.DataFrame, pool_mask: np.ndarray, top_k_list=(1, 3, 5)) -> dict:
    """Evaluate Top-K institutional selection across all fixed + dynamic exit rules."""
    sub = df_trd[pool_mask].copy()
    if sub.empty:
        return {}
    sub["ib1_score"] = score_ib1_candidates(sub)

    # Sort within each t0_date by ib1_score desc, tie-break by amt_t0_yi desc
    sub = sub.sort_values(["t0_date", "ib1_score", "amt_t0_yi"], ascending=[True, False, False])

    exit_specs = [
        ("fixed_5d", "ret_5d", "ex300_5d", "excyb_5d", "mdd_5d", None),
        ("fixed_10d", "ret_10d", "ex300_10d", "excyb_10d", "mdd_10d", None),
        ("fixed_20d", "ret_20d", "ex300_20d", "excyb_20d", "mdd_20d", None),
        ("fixed_40d", "ret_40d", "ex300_40d", "excyb_40d", "mdd_40d", None),
        ("fixed_60d", "ret_60d", "ex300_60d", "excyb_60d", "mdd_60d", None),
    ]
    for rule in ("ma10_1d", "ma10_2d", "ma20_1d", "ma20_2d", "trail_8", "trail_10", "trail_12", "trail_15",
                 "climax_ma10", "climax_trail10", "stop8_trail12_ma20", "prof20_trail10_ma10"):
        exit_specs.append((f"dyn_{rule}", f"dyn_{rule}_ret", f"dyn_{rule}_ex300", f"dyn_{rule}_excyb", f"dyn_{rule}_mdd", f"dyn_{rule}_days"))

    res = {}
    for k in top_k_list:
        topk_df = sub.groupby("t0_date", sort=False).head(k).copy()
        res[f"top{k}"] = {}
        for name, rc, x3, xc, mc, dc in exit_specs:
            res[f"top{k}"][name] = agg_stats(topk_df, rc, x3, xc, mc, dc)
    return res


def main():
    t0 = time.time()
    df = pd.read_parquet(OUT_DIR / "historical_surge_events_pit.parquet")
    df = build_buckets(df)

    # D15 Audit: raw vs T+1 open limit-up unbuyable vs tradable
    audit_sets = {
        "GroupA_All_2015_2026": df["is_group_a"] == 1,
        "GroupA_5Y_2021_2026": (df["is_group_a"] == 1) & (df["is_2021_2026"] == 1),
        "GroupB_All_2015_2026": df["is_group_b"] == 1,
        "GroupB_5Y_2021_2026": (df["is_group_b"] == 1) & (df["is_2021_2026"] == 1),
    }

    report = {"d15_audit": {}, "problem1_t0_ret": {}, "problem2_t1_gap": {}, "problem3_factors": {}, "problem4_exits_and_ib1": {}, "group_a_per_date": []}

    # Tradable base = exclude T+1 open limit-up (is_open_zt_t1 == 0)
    trd_mask = (df["is_open_zt_t1"] == 0)
    # Institutional liquid base = mcap >= 100亿 & amt >= 3亿 (or mcap >= 80亿 & amt >= 2亿)
    inst_mask = trd_mask & (df["mcap_yi_t0"] >= 100.0) & (df["amt_t0_yi"] >= 3.0)

    for sname, smask in audit_sets.items():
        raw_sub = df[smask]
        zt_open_cnt = int((raw_sub["is_open_zt_t1"] == 1).sum())
        ow_zt_cnt = int((raw_sub["is_one_word_zt_t1"] == 1).sum())
        trd_sub = raw_sub[raw_sub["is_open_zt_t1"] == 0]
        inst_sub = raw_sub[(raw_sub["is_open_zt_t1"] == 0) & (raw_sub["mcap_yi_t0"] >= 100.0) & (raw_sub["amt_t0_yi"] >= 3.0)]
        report["d15_audit"][sname] = {
            "n_dates": int(raw_sub["t0_date"].nunique()),
            "n_raw_stocks": int(len(raw_sub)),
            "n_excl_open_zt_t1": zt_open_cnt,
            "n_excl_one_word_zt_t1": ow_zt_cnt,
            "n_tradable_all": int(len(trd_sub)),
            "n_tradable_inst_100y": int(len(inst_sub)),
            "baseline_tradable_all": multi_horizon_stats(trd_sub),
            "baseline_inst_100y": multi_horizon_stats(inst_sub),
        }

        # Problem 1 (both all tradable & inst_100y)
        p1_orders = ["1_ZT_Sealed", "2_Near_ZT_Unsealed", "3_BigYang_Sweet(4-8.5/6-15%)", "4_Mild_Lag(1-4/1-6%)", "5_Flat_Down(<1%)"]
        report["problem1_t0_ret"][sname] = {
            "all_tradable": bucket_table(trd_sub, "bkt_t0_ret", p1_orders),
            "inst_100y": bucket_table(inst_sub, "bkt_t0_ret", p1_orders),
        }

        # Problem 2 (T+1 gap)
        p2_orders = ["1_Gap_lt_-3%", "2_Gap_-3_0%", "3_Gap_0_+2%", "4_Gap_+2_+4%", "5_Gap_+4_+6%", "6_Gap_+6_+8%", "7_Gap_gt_+8%"]
        p2_3b = ["A_Gap_lt_-3%", "B_Sweet_-3_to_+2%", "C_Mod_+2_to_+4%", "D_High_+4_to_+6%", "E_Nuclear_gt_+6%"]
        # Cross-tab T0_Ret x T1_Gap_3band (20d & 10d)
        xtab = {}
        for t0_b in p1_orders:
            xtab[t0_b] = {}
            for gp_b in p2_3b:
                sub_x = inst_sub[(inst_sub["bkt_t0_ret"] == t0_b) & (inst_sub["bkt_t1_gap_3band"] == gp_b)]
                xtab[t0_b][gp_b] = {
                    "10d": agg_stats(sub_x, "ret_10d", "ex300_10d", "excyb_10d", "mdd_10d"),
                    "20d": agg_stats(sub_x, "ret_20d", "ex300_20d", "excyb_20d", "mdd_20d"),
                }

        report["problem2_t1_gap"][sname] = {
            "all_tradable_7band": bucket_table(trd_sub, "bkt_t1_gap", p2_orders),
            "inst_100y_7band": bucket_table(inst_sub, "bkt_t1_gap", p2_orders),
            "inst_100y_3band": bucket_table(inst_sub, "bkt_t1_gap_3band", p2_3b),
            "inst_20cm_only_7band": bucket_table(inst_sub[inst_sub["is_20cm"] == 1], "bkt_t1_gap", p2_orders),
            "inst_10cm_only_7band": bucket_table(inst_sub[inst_sub["is_20cm"] == 0], "bkt_t1_gap", p2_orders),
            "crosstab_t0_x_gap_inst": xtab,
        }

        # Problem 3 (All factor slices on tradable market + inst_100y)
        report["problem3_factors"][sname] = {
            "mcap_all_trd": bucket_table(trd_sub, "bkt_mcap", ["1_<100亿", "2_100-200亿", "3_200-500亿", "4_500-1000亿", "5_1000亿+"]),
            "board_all_trd": bucket_table(trd_sub, "bkt_board", ["1_10cm_Main", "2_20cm_ChiNext", "3_20cm_STAR", "4_30cm_BSE"]),
            "board_inst_100y": bucket_table(inst_sub, "bkt_board", ["1_10cm_Main", "2_20cm_ChiNext", "3_20cm_STAR", "4_30cm_BSE"]),
            "amt_t0_all_trd": bucket_table(trd_sub, "bkt_amt", ["1_<3亿", "2_3-10亿", "3_10-30亿", "4_30亿+"]),
            "vol_spike_inst": bucket_table(inst_sub, "bkt_spike", ["1_<1.2x", "2_1.2-1.8x", "3_1.8-2.5x", "4_2.5x+"]),
            "ret20_pre_inst": bucket_table(inst_sub, "bkt_ret20_pre", ["1_Oversold_<-10%", "2_-10%_0%", "3_0%_+10%", "4_+10%_+25%", "5_Extended_>25%"]),
            "rs20_pre_pct_inst": bucket_table(inst_sub, "bkt_rs20_pct", ["Q1_Weakest20%", "Q2_20-50%", "Q3_50-80%", "Q4_Strongest20%"]),
            "rev_yoy_inst": bucket_table(inst_sub, "bkt_rev_yoy", ["1_<0%", "2_0-20%", "3_20%+"]),
            "np_yoy_inst": bucket_table(inst_sub, "bkt_np_yoy", ["1_<0%", "2_0-20%", "3_20-50%", "4_50%+"]),
            "gross_margin_inst": bucket_table(inst_sub, "bkt_gm", ["1_<20%", "2_20-35%", "3_35%+"]),
            "roe_inst": bucket_table(inst_sub, "bkt_roe", ["1_<5%", "2_5-12%", "3_12%+"]),
            "peg_inst": bucket_table(inst_sub, "bkt_peg", ["1_PEG<=1.0", "2_PEG_1-2", "3_PEG>2.0", "4_Neg/NA"]),
            "preann_90d_inst": bucket_table(inst_sub, "bkt_preann", ["1_PosPreann_90d", "0_None"]),
            "fund_cnt_all_trd": bucket_table(trd_sub, "bkt_fund_cnt", ["1_0", "2_1-9", "3_10-49", "4_50-199", "5_200+"]),
            "fund_cnt_inst": bucket_table(inst_sub, "bkt_fund_cnt", ["1_0", "2_1-9", "3_10-49", "4_50-199", "5_200+"]),
            "hold_pct_inst": bucket_table(inst_sub, "bkt_hold_pct", ["1_<0.1%", "2_0.1-2%", "3_2-8%", "4_8%+"]),
            "fund_add_scope_inst": bucket_table(inst_sub, "bkt_fund_add_scope", ["1_Scope_Add_Both", "2_Cnt_Add_Only", "3_Flat_Or_Cut"]),
            "fund_add_yoy_inst": bucket_table(inst_sub, "bkt_fund_add_yoy", ["1_YoY_Add_Both", "2_YoY_Cnt_Add", "3_YoY_Cut"]),
            "sw3_rank_inst": bucket_table(inst_sub, "bkt_sw3_rank", ["1_Top20%_SW3", "2_Mid_50-80%", "3_Bottom50%"]),
            "in_sw3_rank_inst": bucket_table(inst_sub, "bkt_in_sw3_rank", ["1_TopSW3_Leader(>=85%)", "2_TopSW3_MidCore(50-85%)", "3_TopSW3_Laggard(<50%)"]),
            "lhb_inst_60d": bucket_table(inst_sub, "bkt_lhb_inst", ["1_NetBuy>=0.5亿", "2_NetBuy_0-0.5亿", "3_NoLHB", "4_NetSell<0"]),
            "ir_qa_60d": bucket_table(inst_sub, "bkt_ir60", ["1_IR>=2", "2_IR=1", "3_IR=0"]),
            "flash_news_60d": bucket_table(inst_sub, "bkt_fn60", ["1_News>=3", "2_News_1-2", "3_News=0"]),
        }

        # Problem 4: Single-stock & Top-K IB1 selection across all exit strategies
        # Pool = tradable non-BJ (10cm/20cm main IB1 engine, mcap >= 100亿, amt >= 3亿, open_gap <= +6%)
        ib1_pool_mask = smask & inst_mask & (df["is_bj"] == 0) & (df["open_gap_t1"] <= 0.06)
        ib1_allgap_mask = smask & inst_mask & (df["is_bj"] == 0)
        report["problem4_exits_and_ib1"][sname] = {
            "ib1_pool_gap_le6pct": eval_portfolio_exits(df, ib1_pool_mask, top_k_list=(1, 3, 5)),
            "ib1_pool_no_gap_cap": eval_portfolio_exits(df, ib1_allgap_mask, top_k_list=(1, 3, 5)),
        }

    # Per-date Group A breakdown (showing IB1 Top-3 & market baseline per episode!)
    ga_df = df[(df["is_group_a"] == 1) & inst_mask & (df["is_bj"] == 0)].copy()
    ga_df["ib1_score"] = score_ib1_candidates(ga_df)
    for dt, g in ga_df.groupby("t0_date"):
        g_sweet = g[g["open_gap_t1"] <= 0.06].sort_values(["ib1_score", "amt_t0_yi"], ascending=False)
        top3 = g_sweet.head(3)
        report["group_a_per_date"].append({
            "t0_date": dt,
            "t1_date": str(g["t1_date"].iloc[0]),
            "n_inst_tradable": int(len(g)),
            "n_open_zt_excl": int(((df["t0_date"] == dt) & (df["is_open_zt_t1"] == 1)).sum()),
            "inst_mean_10d": round(float(g["ret_10d"].mean() * 100), 2) if g["ret_10d"].notna().any() else None,
            "inst_mean_20d": round(float(g["ret_20d"].mean() * 100), 2) if g["ret_20d"].notna().any() else None,
            "top3_ib1_10d": round(float(top3["ret_10d"].mean() * 100), 2) if top3["ret_10d"].notna().any() else None,
            "top3_ib1_20d": round(float(top3["ret_20d"].mean() * 100), 2) if top3["ret_20d"].notna().any() else None,
            "top3_ib1_ex300_20d": round(float(top3["ex300_20d"].mean() * 100), 2) if top3["ex300_20d"].notna().any() else None,
            "top3_ib1_trail12": round(float(top3["dyn_trail_12_ret"].mean() * 100), 2) if top3["dyn_trail_12_ret"].notna().any() else None,
            "top3_names": [f"{r.c6}({r.pit_name or ''},gap={r.open_gap_t1*100:+.1f}%,r20={r.ret_20d*100 if pd.notna(r.ret_20d) else 0:+.1f}%)" for r in top3.itertuples()],
        })

    audit_path = OUT_DIR / "ib1_historical_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[STEP4] Saved {audit_path} in {time.time()-t0:.1f}s\n")
    # Print compact executive summary tables (< 3KB)
    for sname in ("GroupA_All_2015_2026", "GroupA_5Y_2021_2026", "GroupB_All_2015_2026", "GroupB_5Y_2021_2026"):
        au = report["d15_audit"][sname]
        b20 = au["baseline_inst_100y"]["20d"]
        print(f"=== {sname} | dates={au['n_dates']} | raw={au['n_raw_stocks']} | excl_open_zt={au['n_excl_open_zt_t1']} | inst_100y={au['n_tradable_inst_100y']} | inst_20d={b20.get('ew_ret_pct')}% (ex300={b20.get('ew_ex300_pct')}%, win={b20.get('ew_win_pct')}%) ===")
        p1 = report["problem1_t0_ret"][sname]["inst_100y"]
        print("  [P1 T0_Ret 20d]", {k: (v["20d"].get("ew_ret_pct"), v["20d"].get("ew_ex300_pct"), v["20d"].get("ew_win_pct"), v["20d"].get("n_trades")) for k, v in p1.items()})
        p2 = report["problem2_t1_gap"][sname]["inst_100y_7band"]
        print("  [P2 T1_Gap 20d]", {k: (v["20d"].get("ew_ret_pct"), v["20d"].get("ew_ex300_pct"), v["20d"].get("ew_win_pct"), v["20d"].get("n_trades")) for k, v in p2.items()})
        p4_1 = report["problem4_exits_and_ib1"][sname]["ib1_pool_gap_le6pct"].get("top1", {})
        print("  [P4 Top1 Exits]", {k: (v.get("ew_ret_pct"), v.get("ew_ex300_pct"), v.get("ew_excyb_pct"), v.get("ew_win_pct"), v.get("mean_mdd_pct")) for k, v in p4_1.items() if k in ("fixed_5d", "fixed_10d", "fixed_20d", "fixed_40d", "fixed_60d", "dyn_ma10_2d", "dyn_ma20_2d", "dyn_trail_10", "dyn_trail_12", "dyn_climax_ma10", "dyn_prof20_trail10_ma10")})


if __name__ == "__main__":
    main()
