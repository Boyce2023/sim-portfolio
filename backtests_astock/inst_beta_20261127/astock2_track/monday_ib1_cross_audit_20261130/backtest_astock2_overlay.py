#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Independent Red-Team Empirical Validation (2015-2026 & 2021-2026):
Test adding astock2 1C (fundamentals/US chain/fund crowding) & 2B (CNINFO notices/IR/LHB) factors
onto policy-bottom & broad surge T+1 institutional pools, under gap gates [-2%, +4%], [-3%, +5%], and >+6%.
Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
BASE_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127"
IB1_DIR = BASE_DIR / "monday_ib1_20261130"
TRK_DIR = BASE_DIR / "astock2_track"
OUT_DIR = TRK_DIR / "monday_ib1_cross_audit_20261130"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def score_ib1_v2(df: pd.DataFrame) -> np.ndarray:
    s = np.zeros(len(df), dtype=np.float32)
    rev = df["rev_yoy"].fillna(-999.0).to_numpy()
    np_g = np.where(df["deduct_np_yoy"].notna(), df["deduct_np_yoy"], df["np_yoy"])
    np_g = pd.Series(np_g).fillna(-999.0).to_numpy()
    pre = df["pos_preann_90d"].fillna(0).to_numpy()
    peg = df["peg_t0"].fillna(999.0).to_numpy()

    s += np.where(rev >= 20.0, 10.0, np.where(rev >= 10.0, 6.0, np.where(rev >= 0.0, 2.0, -3.0)))
    s += np.where(np_g >= 30.0, 10.0, np.where(np_g >= 15.0, 6.0, np.where(np_g >= 0.0, 2.0, -5.0)))
    s += np.where(pre == 1, 5.0, 0.0)
    s += np.where((peg > 0.0) & (peg <= 1.2), 5.0, np.where((peg > 0.0) & (peg <= 2.0), 3.0, 0.0))

    sw3_r = df["sw3_ret_rank_pct"].fillna(0.0).to_numpy()
    in_r = df["in_sw3_rank_pct"].fillna(0.0).to_numpy()
    is_20 = df["is_20cm"].to_numpy() == 1
    s += np.where(sw3_r >= 0.90, 12.0, np.where(sw3_r >= 0.80, 9.0, np.where(sw3_r >= 0.65, 5.0, 0.0)))
    s += np.where(in_r >= 0.80, 6.0, np.where(in_r >= 0.50, 4.0, np.where(in_r >= 0.30, 1.5, 0.0)))
    s += np.where(is_20, 4.0, 0.0)

    mc = df["mcap_yi_t0"].fillna(0.0).to_numpy()
    fc = df["fund_cnt"].fillna(0).to_numpy()
    lhb = df["lhb_inst_net_60d_yi"].fillna(0.0).to_numpy()
    s += np.where((mc >= 100.0) & (mc <= 600.0), 8.0, np.where((mc > 600.0) & (mc <= 1200.0), 5.0, 1.0))
    s += np.where((fc >= 10) & (fc <= 200), 5.0, np.where((fc > 200) & (fc <= 400), 3.0, np.where(fc > 400, 1.5, 1.0)))
    s += np.where(lhb >= 0.5, 5.0, np.where(lhb > 0.0, 3.0, np.where(lhb <= -1.0, -5.0, 0.0)))

    cma60 = df["c_ma60_t0"].fillna(0.0).to_numpy()
    r20_pre = df["ret_20d_pre"].fillna(0.0).to_numpy()
    spk = df["vol_spike_t0"].fillna(1.3).to_numpy()
    r0 = df["ret_t0"].fillna(0.0).to_numpy()
    zt0 = df["is_zt_t0"].to_numpy() == 1

    s += np.where(cma60 <= -0.08, 10.0, np.where(cma60 <= 0.0, 6.0, np.where(cma60 <= 0.12, 2.0, -4.0)))
    s += np.where(r20_pre < -0.05, 8.0, np.where(r20_pre <= 0.05, 5.0, np.where(r20_pre <= 0.20, 1.0, -10.0)))
    candle_pts = np.where(
        is_20,
        np.where((~zt0) & (r0 >= 0.10) & (r0 <= 0.198), 7.0, np.where(zt0, 6.0, np.where(r0 >= 0.06, 4.0, 1.0))),
        np.where((~zt0) & (r0 >= 0.05) & (r0 <= 0.098), 6.0, np.where(zt0, 5.0, np.where(r0 >= 0.035, 3.0, 1.0))),
    )
    s += candle_pts
    s += np.where((spk >= 1.10) & (spk <= 1.85), 5.0, np.where((spk > 1.85) & (spk < 2.30), 2.5, np.where(spk >= 0.85, 2.5, 0.0)))
    return s


def score_astock2_surge_v1(df: pd.DataFrame) -> np.ndarray:
    """
    Calibrated astock2 T0-close Institutional Surge Alpha (0-100 scale, strictly causal <= T1 09:20).
    Combines IB1 mainline/pullback momentum with 1C/2B surgical edges (valuation scissor, US lag,
    OCF/GM integrity, anti-overcrowding) while avoiding truncating policy-bottom high-PS tech rebounds.
    """
    s = np.zeros(len(df), dtype=np.float32)
    rev = df["rev_yoy"].fillna(-999.0).to_numpy()
    np_g = df["g_np_use"].fillna(-999.0).to_numpy()
    pre = df["pos_preann_90d"].fillna(0).to_numpy()
    peg = df["peg_t0"].fillna(999.0).to_numpy()
    sciss = df["f3_rev_vs_ps_scissor_a03"].fillna(0.5).to_numpy()
    rev_acc = df["f1_rev_yoy_chg_ytd"].fillna(0.0).to_numpy()
    np_qoq = df["f1_np_qoq"].fillna(0.0).to_numpy()
    ocf_np = df["f2_ocf_ttm_to_np_ttm"].fillna(0.5).to_numpy()
    gm_qoq = df["f2_gm_q_chg_qoq"].fillna(0.0).to_numpy()
    gm_trap = df["f2_trap_gm_collapse_h09"].fillna(0.0).to_numpy()
    cash_trap = df["f2_trap_cash_diverge_h04"].fillna(0.0).to_numpy()

    s += np.where(rev >= 20.0, 7.0, np.where(rev >= 10.0, 4.0, np.where(rev >= 0.0, 1.5, -3.0)))
    s += np.where(np_g >= 30.0, 7.0, np.where(np_g >= 15.0, 4.5, np.where(np_g >= 0.0, 1.5, -4.0)))
    s += np.where(pre == 1, 4.0, 0.0)
    s += np.where((peg > 0.0) & (peg <= 1.2), 4.0, np.where((peg > 0.0) & (peg <= 2.0), 2.0, 0.0))
    s += np.where(sciss >= 0.70, 6.0, np.where(sciss >= 0.50, 3.0, 0.0))
    s += np.where(rev_acc >= 5.0, 2.0, 0.0)
    s += np.where(np_qoq <= -35.0, -3.0, 0.0)

    s += np.where(ocf_np >= 0.50, 4.0, np.where(ocf_np < 0.0, -3.0, 1.0))
    s += np.where(cash_trap >= 1.0, -3.0, 2.0)
    s += np.where(gm_trap >= 1.0, -5.0, np.where(gm_qoq >= 1.0, 3.0, 0.0))

    sw3_r = df["sw3_ret_rank_pct"].fillna(0.0).to_numpy()
    in_r = df["in_sw3_rank_pct"].fillna(0.0).to_numpy()
    is_20 = df["is_20cm"].to_numpy() == 1
    us_lag = df["f5_us_lag_scissor_20d"].fillna(0.0).to_numpy()
    mc = df["mcap_yi_t0"].fillna(0.0).to_numpy()
    fc = df["fund_cnt"].fillna(0).to_numpy()
    hp = df["hold_pct_float"].fillna(0.0).to_numpy()
    lhb = df["lhb_inst_net_60d_yi"].fillna(0.0).to_numpy()

    s += np.where(sw3_r >= 0.90, 11.0, np.where(sw3_r >= 0.80, 8.0, np.where(sw3_r >= 0.65, 4.0, 0.0)))
    s += np.where(in_r >= 0.80, 4.5, np.where(in_r >= 0.50, 2.5, 0.0))
    s += np.where(is_20, 4.0, 0.0)
    s += np.where(us_lag >= 0.03, 4.5, np.where(us_lag > 0.0, 2.5, 0.0))
    s += np.where((mc >= 100.0) & (mc <= 600.0), 6.5, np.where(mc <= 1200.0, 4.0, 1.0))
    s += np.where(
        (fc >= 10) & (fc <= 200) & (hp <= 15.0),
        5.5,
        np.where((hp >= 25.0) | (fc > 450), -7.0, np.where(fc >= 10, 2.5, 0.5)),
    )
    s += np.where(lhb >= 0.5, 4.0, np.where(lhb > 0.0, 2.0, np.where(lhb <= -1.0, -4.0, 0.0)))

    cma60 = df["c_ma60_t0"].fillna(0.0).to_numpy()
    r20_pre = df["ret_20d_pre"].fillna(0.0).to_numpy()
    spk = df["vol_spike_t0"].fillna(1.3).to_numpy()
    r0 = df["ret_t0"].fillna(0.0).to_numpy()
    zt0 = df["is_zt_t0"].to_numpy() == 1
    ldays = df["list_days_t0"].fillna(0).to_numpy()

    s += np.where(cma60 <= -0.08, 9.0, np.where(cma60 <= 0.0, 5.5, np.where(cma60 <= 0.12, 2.0, -4.0)))
    s += np.where(r20_pre < -0.05, 7.0, np.where(r20_pre <= 0.05, 4.5, np.where(r20_pre <= 0.20, 1.0, -9.0)))
    s += np.where(
        is_20,
        np.where((~zt0) & (r0 >= 0.10) & (r0 <= 0.198), 6.0, np.where(zt0, 5.0, np.where(r0 >= 0.06, 3.5, 1.0))),
        np.where((~zt0) & (r0 >= 0.05) & (r0 <= 0.098), 5.0, np.where(zt0, 4.0, np.where(r0 >= 0.035, 2.5, 1.0))),
    )
    s += np.where((spk >= 1.10) & (spk <= 1.85), 4.5, np.where((spk > 1.85) & (spk < 2.30), 2.0, np.where(spk >= 0.85, 2.0, 0.0)))
    s += np.where(ldays < 120, -12.0, 0.0)
    if "f2_reg_investigate_120d" in df.columns:
        real_tox = (
            df["f2_reg_investigate_120d"].fillna(0)
            + df["f2_reg_warning_120d"].fillna(0)
            + df["f2_reg_delist_warn_120d"].fillna(0)
        ) > 0
        s += np.where(real_tox, -15.0, 0.0)
        s += np.where(df["f2_not_reduce_60d"].fillna(0) > 0, -4.0, 0.0)
        s += np.where(df["f2_not_unlock_20d"].fillna(0) > 0, -5.0, 0.0)
    return s


def score_ib1_quality_overlay(df: pd.DataFrame) -> np.ndarray:
    """Additive 1C/2B overlay on IB1_V2 (rewards scissor, US lag, OCF, sweet sponsorship; penalizes crowding/GM trap/subnew)."""
    sciss = df["f3_rev_vs_ps_scissor_a03"].fillna(0.5).to_numpy()
    us_lag = df["f5_us_lag_scissor_20d"].fillna(0.0).to_numpy()
    ocf_np = df["f2_ocf_ttm_to_np_ttm"].fillna(0.5).to_numpy()
    fc = df["fund_cnt"].fillna(0).to_numpy()
    hp = df["hold_pct_float"].fillna(0.0).to_numpy()
    return (
        df["ib1_v2_score"].to_numpy()
        + np.where(sciss >= 0.70, 6.0, np.where(sciss < 0.35, -3.0, 0.0))
        + np.where(us_lag > 0.03, 4.0, np.where(us_lag > 0.0, 2.0, 0.0))
        + np.where(ocf_np >= 0.50, 3.0, np.where(ocf_np < 0.0, -3.0, 0.0))
        + np.where((fc >= 10) & (fc <= 200) & (hp < 15.0), 4.0, np.where(hp > 25.0, -4.0, 0.0))
        + np.where(df["f2_trap_gm_collapse_h09"].fillna(0) >= 1.0, -5.0, 0.0)
        + np.where(df["list_days_t0"] < 120, -6.0, 0.0)
    )


def summarize(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {"n_dates": 0, "n_trades": 0}
    out = {}
    for label, rc, xc, mc, dc in [
        ("5d", "ret_5d", "ex300_5d", "mdd_5d", None),
        ("20d", "ret_20d", "ex300_20d", "mdd_20d", None),
        ("60d", "ret_60d", "ex300_60d", "mdd_60d", None),
        ("dyn_ma20_1d", "dyn_ma20_1d_ret", "dyn_ma20_1d_ex300", "dyn_ma20_1d_mdd", "dyn_ma20_1d_days"),
    ]:
        s = sub[sub[rc].notna()].copy()
        if s.empty:
            out[label] = {"n_dates": 0, "n_trades": 0}
            continue
        s["_w"] = (s[rc] > 0).astype(float)
        by_d = s.groupby("t0_date", as_index=False).agg(
            ret=(rc, "mean"), ex300=(xc, "mean"), win=("_w", "mean"), mdd=(mc, "mean")
        )
        r = s[rc].to_numpy(dtype=np.float64)
        w, l = r[r > 0], r[r <= 0]
        payoff = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-6 else None
        out[label] = {
            "n_dates": int(len(by_d)),
            "n_trades": int(len(s)),
            "ew_ret_pct": round(float(by_d["ret"].mean() * 100), 2),
            "ew_ex300_pct": round(float(by_d["ex300"].mean() * 100), 2),
            "ew_win_pct": round(float(by_d["win"].mean() * 100), 1),
            "mean_mdd_pct": round(float(by_d["mdd"].mean() * 100), 2),
            "payoff": round(payoff, 2) if payoff else None,
        }
        if dc:
            out[label]["avg_days"] = round(float(s[dc].mean()), 1)
    return out


def eval_ranked_gap(df_ranked: pd.DataFrame, gap_lo: float, gap_hi: float, k: int = 3, scan_limit: int = 25) -> dict:
    top_scan = df_ranked.groupby("t0_date", sort=False).head(scan_limit)
    g = top_scan["open_gap_t1"].to_numpy()
    is20 = top_scan["is_20cm"].to_numpy() == 1
    eff_lo = np.where(is20, np.maximum(gap_lo, -0.03), gap_lo)
    sub = top_scan[(top_scan["is_open_zt_t1"] == 0) & (g >= eff_lo) & (g <= gap_hi)].copy()
    tk = sub.groupby("t0_date", sort=False).head(k)
    return summarize(tk)


def main():
    t0 = time.time()
    print("[BACKTEST] Loading historical_surge_events_pit.parquet ...")
    hist = pd.read_parquet(IB1_DIR / "historical_surge_events_pit.parquet")
    hist["g_np_use"] = np.where(hist["deduct_np_yoy"].notna(), hist["deduct_np_yoy"], hist["np_yoy"]).astype(np.float32)

    t1_dates = sorted(hist["t1_date"].unique().tolist())
    t1_dates_21 = [d for d in t1_dates if d >= "2021-01-04"]

    # Load 1C factors strictly for t1_dates (T0-close + overnight US known before T1 09:25)
    cols_1c = [
        "dt", "c6", "mcap_yi_t1",
        "f1_rev_yoy_chg_ytd", "f1_np_qoq", "f1_rev_q_vs_ttm_accel",
        "f2_ocf_ttm_to_np_ttm", "f2_trap_cash_diverge_h04", "f2_trap_gm_collapse_h09", "f2_gm_q_chg_qoq", "f2_deduct_ratio",
        "f3_ep_ttm", "f3_ps_pct_3y", "f3_pb_pct_3y", "f3_rev_vs_ps_scissor_a03",
        "f5_us_lag_scissor_20d", "f5_us_chain_52w_dist",
        "f6_fund_overcrowded_exit", "f6_fund_hold_pct_qoq_chg",
    ]
    print(f"[BACKTEST] Loading 1C factors for {len(t1_dates)} T1 dates ...")
    f1c = pd.read_parquet(TRK_DIR / "inst_fund_us_factors_2015_2026_pit.parquet", columns=cols_1c, filters=[("dt", "in", t1_dates)])
    f1c = f1c.rename(columns={"dt": "t1_date"})
    hist = hist.merge(f1c, on=["t1_date", "c6"], how="left")
    del f1c
    gc.collect()

    # Check alignment checksum: mcap_yi_t1 (from 1C at dt=t1_date) vs mcap_yi_t0
    chk = hist[["mcap_yi_t0", "mcap_yi_t1"]].dropna()
    rel_diff = ((chk["mcap_yi_t0"] - chk["mcap_yi_t1"]).abs() / chk["mcap_yi_t0"].replace(0, np.nan)).median()
    print(f"[PIT-CHECKSUM] mcap_yi_t0 vs 1C[t1_date].mcap_yi_t1 median rel diff = {rel_diff:.6f} (n={len(chk)})")

    # Load 2B alt factors strictly for 2021-2026 T1 dates
    cols_2b = [
        "dt", "c6", "f1_ir_cnt_60d", "f2_reg_tox_120d",
        "f2_reg_investigate_120d", "f2_reg_warning_120d", "f2_reg_delist_warn_120d",
        "f2_not_reduce_60d", "f2_not_unlock_20d", "f2_not_pledge_60d",
        "f3_lhb_lhasa_net_20d_yi", "f7_is_subnew_1y",
    ]
    print(f"[BACKTEST] Loading 2B alt factors for {len(t1_dates_21)} T1 dates (2021-2026) ...")
    f2b = pd.read_parquet(TRK_DIR / "inst_alt_factors_500_pit.parquet", columns=cols_2b, filters=[("dt", "in", t1_dates_21)])
    f2b = f2b.rename(columns={"dt": "t1_date"})
    hist = hist.merge(f2b, on=["t1_date", "c6"], how="left")
    del f2b
    gc.collect()
    print(f"[BACKTEST] Merged hist shape={hist.shape}, RSS={rss_mb()} MB")

    # Base institutional surge pool (tradable at T1 open, non-BJ, list>=60, float>=100, amt>=5, ret_t0>=2%, spike<2.5)
    base = hist[
        (hist["is_bj"] == 0)
        & (hist["is_open_zt_t1"] == 0)
        & (hist["list_days_t0"] >= 60)
        & (hist["mcap_yi_t0"] >= 100.0)
        & (hist["amt_t0_yi"] >= 5.0)
        & (hist["ret_t0"] >= 0.02)
        & (hist["vol_spike_t0"].fillna(1.5) < 2.50)
    ].copy()
    base["ib1_v2_score"] = score_ib1_v2(base)
    base["a2_surge_v1_score"] = score_astock2_surge_v1(base)
    base["ib1_overlay_score"] = score_ib1_quality_overlay(base)
    base["res_50_50_score"] = 0.5 * base["ib1_v2_score"] + 0.5 * base["a2_surge_v1_score"]

    report = {
        "pit_checksum_median_rel_diff": float(rel_diff),
        "single_factor_slicing": {},
        "ib1_single_filter_ablation": {},
        "strategy_comparison": {},
        "trap_gap_gt6_audit": {},
    }

    # 1. Single-factor empirical slicing on Institutional Pool in Sweet Gap [-2%, +4%] (GroupB_5Y & GroupA_5Y & GroupB_All)
    sweet_m = (base["open_gap_t1"] >= -0.02) & (base["open_gap_t1"] <= 0.04)
    for gname, gmask in [
        ("GroupA_5Y_2021_2026", (base["is_group_a"] == 1) & (base["is_2021_2026"] == 1)),
        ("GroupB_5Y_2021_2026", (base["is_group_b"] == 1) & (base["is_2021_2026"] == 1)),
        ("GroupB_All_2015_2026", base["is_group_b"] == 1),
    ]:
        sub = base[gmask & sweet_m]
        factors_test = {
            "base_sweet_all": np.ones(len(sub), dtype=bool),
            "subnew_60_119d": (sub["list_days_t0"] >= 60) & (sub["list_days_t0"] < 120),
            "mature_ge120d": sub["list_days_t0"] >= 120,
            "scissor_top_ge07": sub["f3_rev_vs_ps_scissor_a03"] >= 0.70,
            "scissor_bot_lt04": sub["f3_rev_vs_ps_scissor_a03"] < 0.40,
            "rev_accel_pos": sub["f1_rev_yoy_chg_ytd"] > 0.0,
            "np_qoq_cliff_lt_n30": sub["f1_np_qoq"] <= -30.0,
            "ocf_good_ge05": sub["f2_ocf_ttm_to_np_ttm"] >= 0.50,
            "cash_diverge_trap": sub["f2_trap_cash_diverge_h04"] == 1.0,
            "gm_collapse_trap": sub["f2_trap_gm_collapse_h09"] == 1.0,
            "fund_overcrowded_gt20pct": sub["hold_pct_float"] >= 20.0,
            "fund_sweet_10_200_lt15pct": (sub["fund_cnt"] >= 10) & (sub["fund_cnt"] <= 200) & (sub["hold_pct_float"] < 15.0),
            "us_lag_scissor_pos": sub["f5_us_lag_scissor_20d"] > 0.0,
        }
        if "5Y" in gname:
            factors_test["reg_tox_120d_hit"] = sub["f2_reg_tox_120d"] >= 1.0
            factors_test["reduce_60d_hit"] = sub["f2_not_reduce_60d"] >= 1.0
            factors_test["unlock_20d_hit"] = sub["f2_not_unlock_20d"] >= 1.0
            factors_test["clean_no_tox_red_ulk"] = (sub["f2_reg_tox_120d"].fillna(0) == 0) & (sub["f2_not_reduce_60d"].fillna(0) == 0) & (sub["f2_not_unlock_20d"].fillna(0) == 0) & (sub["list_days_t0"] >= 120)
            factors_test["ir_active_60d"] = sub["f1_ir_cnt_60d"].fillna(0) >= 1.0

        res_g = {}
        for fn, fm in factors_test.items():
            res_g[fn] = summarize(sub[fm])
        report["single_factor_slicing"][gname] = res_g

    # 1B. Single-filter ablation on IB1_V2 Top 3 Sweet [-2%, +4%]
    abl_filters = {
        "0_IB1_V2_Raw": np.ones(len(base), dtype=bool),
        "1_list_ge120d": base["list_days_t0"] >= 120,
        "2_no_gm_collapse": base["f2_trap_gm_collapse_h09"].fillna(0) == 0,
        "3_no_cash_diverge": base["f2_trap_cash_diverge_h04"].fillna(0) == 0,
        "4_no_reduce_60d": base["f2_not_reduce_60d"].fillna(0) == 0,
        "5_no_unlock_20d": base["f2_not_unlock_20d"].fillna(0) == 0,
        "6_no_real_reg_tox": (base["f2_reg_investigate_120d"].fillna(0) + base["f2_reg_warning_120d"].fillna(0) + base["f2_reg_delist_warn_120d"].fillna(0)) == 0,
        "7_no_overcrowd_hp25": base["hold_pct_float"].fillna(0) < 25.0,
        "8_sciss_ge03": base["f3_rev_vs_ps_scissor_a03"].fillna(0.5) >= 0.30,
    }
    for sp_name, sp_m in [
        ("GroupA_5Y_2021_2026", (base["is_group_a"] == 1) & (base["is_2021_2026"] == 1)),
        ("GroupB_5Y_2021_2026", (base["is_group_b"] == 1) & (base["is_2021_2026"] == 1)),
    ]:
        abl_res = {}
        for fn, fm in abl_filters.items():
            d_f = base[sp_m & fm].sort_values(["t0_date", "ib1_v2_score", "amt_t0_yi"], ascending=[True, False, False])
            abl_res[fn] = eval_ranked_gap(d_f, -0.02, 0.04, k=3)
        report["ib1_single_filter_ablation"][sp_name] = abl_res

    # 2. Head-to-head Top-K Comparison across Regimes & Gap Gates
    splits = {
        "GroupA_All_2015_2026": base["is_group_a"] == 1,
        "GroupA_5Y_2021_2026": (base["is_group_a"] == 1) & (base["is_2021_2026"] == 1),
        "GroupB_All_2015_2026": base["is_group_b"] == 1,
        "GroupB_5Y_2021_2026": (base["is_group_b"] == 1) & (base["is_2021_2026"] == 1),
        "GroupB_2024_2026": (base["is_group_b"] == 1) & (base["t0_date"] >= "2024-01-01"),
    }

    for sp_name, sp_mask in splits.items():
        d_sp = base[sp_mask]
        models = {
            "IB1_V2_Raw": d_sp.sort_values(["t0_date", "ib1_v2_score", "amt_t0_yi"], ascending=[True, False, False]),
            "IB1_V2_Plus_QualityOverlay": d_sp.sort_values(["t0_date", "ib1_overlay_score", "amt_t0_yi"], ascending=[True, False, False]),
            "Astock2_Surge_V1": d_sp.sort_values(["t0_date", "a2_surge_v1_score", "amt_t0_yi"], ascending=[True, False, False]),
            "Resonance_50_50": d_sp.sort_values(["t0_date", "res_50_50_score", "amt_t0_yi"], ascending=[True, False, False]),
        }
        sp_out = {}
        for mname, mdf in models.items():
            sp_out[mname] = {
                "Sweet_n2_p4_Top1": eval_ranked_gap(mdf, -0.02, 0.04, k=1),
                "Sweet_n2_p4_Top3": eval_ranked_gap(mdf, -0.02, 0.04, k=3),
                "Sweet_n2_p4_Top5": eval_ranked_gap(mdf, -0.02, 0.04, k=5),
                "Gate_n3_p5_Top3": eval_ranked_gap(mdf, -0.03, 0.05, k=3),
                "Trap_gt_p6_Top3": eval_ranked_gap(mdf, 0.06, 0.25, k=3),
            }
        report["strategy_comparison"][sp_name] = sp_out

    # 3. Trap Gap >+6% across all non-limit-up T0 surge stocks vs ZT_T0 stocks (2021-2026)
    d21 = base[base["is_2021_2026"] == 1]
    report["trap_gap_gt6_audit"] = {
        "NonZT_T0_Gap_gt6_GroupB5Y": summarize(d21[(d21["is_group_b"] == 1) & (d21["is_zt_t0"] == 0) & (d21["open_gap_t1"] > 0.06)]),
        "NonZT_T0_Gap_n2_p4_GroupB5Y": summarize(d21[(d21["is_group_b"] == 1) & (d21["is_zt_t0"] == 0) & (d21["open_gap_t1"] >= -0.02) & (d21["open_gap_t1"] <= 0.04)]),
        "NonZT_T0_Gap_gt6_GroupA5Y": summarize(d21[(d21["is_group_a"] == 1) & (d21["is_zt_t0"] == 0) & (d21["open_gap_t1"] > 0.06)]),
        "NonZT_T0_Gap_n2_p4_GroupA5Y": summarize(d21[(d21["is_group_a"] == 1) & (d21["is_zt_t0"] == 0) & (d21["open_gap_t1"] >= -0.02) & (d21["open_gap_t1"] <= 0.04)]),
    }

    with open(OUT_DIR / "historical_incremental_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved historical_incremental_audit.json in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    print("\n=== 1. SINGLE FACTOR SLICING ON SWEET GAP [-2%, +4%] (GroupB_5Y vs GroupA_5Y) ===")
    for gn in ("GroupB_5Y_2021_2026", "GroupA_5Y_2021_2026"):
        print(f"\n[{gn}]")
        for fn, v in report["single_factor_slicing"][gn].items():
            v5, v20, v60, vm = v["5d"], v["20d"], v["60d"], v["dyn_ma20_1d"]
            print(f"  {fn:28s}: N={v20['n_trades']:4d}(d={v20['n_dates']:2d}) | 5d={v5.get('ew_ret_pct')}% | 20d={v20.get('ew_ret_pct')}% (ex300={v20.get('ew_ex300_pct')}%, win={v20.get('ew_win_pct')}%) | 60d={v60.get('ew_ret_pct')}% | MA20={vm.get('ew_ret_pct')}% (mdd={vm.get('mean_mdd_pct')}%)")

    print("\n=== 2. HEAD-TO-HEAD MODEL COMPARISON (Top 3, Sweet [-2%, +4%]) ===")
    for sp in ("GroupA_5Y_2021_2026", "GroupB_5Y_2021_2026", "GroupB_2024_2026", "GroupB_All_2015_2026"):
        print(f"\n[{sp}]")
        for mn, mv in report["strategy_comparison"][sp].items():
            t3 = mv["Sweet_n2_p4_Top3"]
            t1 = mv["Sweet_n2_p4_Top1"]
            print(f"  {mn:30s} | Top1: 20d={t1['20d'].get('ew_ret_pct')}% (ex300={t1['20d'].get('ew_ex300_pct')}%, win={t1['20d'].get('ew_win_pct')}%) MA20={t1['dyn_ma20_1d'].get('ew_ret_pct')}% | Top3: 5d={t3['5d'].get('ew_ret_pct')}% 20d={t3['20d'].get('ew_ret_pct')}% (ex300={t3['20d'].get('ew_ex300_pct')}%, win={t3['20d'].get('ew_win_pct')}%, mdd={t3['20d'].get('mean_mdd_pct')}%) 60d={t3['60d'].get('ew_ret_pct')}% MA20={t3['dyn_ma20_1d'].get('ew_ret_pct')}% (mdd={t3['dyn_ma20_1d'].get('mean_mdd_pct')}%)")


if __name__ == "__main__":
    main()
