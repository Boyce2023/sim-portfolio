#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage2_paradigms.py — 7 Conflicting Ground-Up Paradigms vs L4.8_BASE (Strict 2026 Blind OOS)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l50_ground_up_20261209")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def _clip01(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((np.nan_to_num(x, nan=lo) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _safe_base_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        (df["tox_90d_t1_0925"].to_numpy() == 0)
        & (df["reg_risk_10d"].to_numpy() == 0)
        & (df["is_yizi"].to_numpy() == 0)
        & (df["climax_mine"].to_numpy() == 0)
        & (df["is_zt"].to_numpy() == 0)
    )


def fit_train_priors(df_tr: pd.DataFrame) -> dict[str, Any]:
    """Fit P3 Inverted-U interior centers and P5 z-score params STRICTLY on TRAIN (2021-2023)."""
    safe_tr = _safe_base_mask(df_tr)
    buy_tr = (
        (df_tr["buyable_t1o"].to_numpy() == 1)
        & (df_tr["t1_open_gap_pct"].to_numpy() >= -2.0)
        & (df_tr["t1_open_gap_pct"].to_numpy() <= 4.5)
    )
    g3_tr = safe_tr & (df_tr["ret1"].to_numpy() >= 0.02) & (df_tr["clv"].to_numpy() >= 0.55) & (df_tr["lhb_lasa_1d"].to_numpy() <= 18.0) & buy_tr

    p3_cols = ["amp20", "real_turn", "real_turn_20d", "abps", "ret20", "pos60", "float_mv_yi", "fund_cnt"]
    p3_mus: dict[str, float] = {}
    y10 = df_tr["fwd_l41exit_10d_net30"].to_numpy(np.float64)
    for col in p3_cols:
        rk = df_tr.groupby("date")[col].rank(pct=True).to_numpy(np.float64)
        m_sub = g3_tr & np.isfinite(y10)
        bins = np.clip((rk[m_sub] * 10).astype(int), 0, 9)
        dm = pd.DataFrame({"b": bins, "y": y10[m_sub]}).groupby("b")["y"].mean().reindex(range(10)).fillna(-1.0)
        sm3 = dm.rolling(3, center=True, min_periods=2).mean()
        best_b = int(sm3.loc[2:7].idxmax())
        p3_mus[col] = round((best_b + 0.5) / 10.0, 2)

    g5_a = (
        (df_tr["is_zt"].to_numpy() == 0) & (df_tr["is_yizi"].to_numpy() == 0) & (df_tr["climax_mine"].to_numpy() == 0)
        & (df_tr["ma_bull"].to_numpy() == 1) & (df_tr["brk_180d"].to_numpy() >= 0.90)
        & (df_tr["ret1"].to_numpy() >= 0.04) & (df_tr["ret1"].to_numpy() <= 0.16)
        & (df_tr["clv"].to_numpy() >= 0.70) & (np.nan_to_num(df_tr["sis_r3"].to_numpy(), nan=-1.0) > 0.0)
        & (df_tr["amt_vs_ma20"].to_numpy() >= 1.1) & (df_tr["amt_vs_ma20"].to_numpy() <= 2.8)
    )
    g5_b = (
        (df_tr["is_zt"].to_numpy() == 0) & (df_tr["is_yizi"].to_numpy() == 0) & (df_tr["climax_mine"].to_numpy() == 0)
        & (df_tr["ma20_gt_ma60"].to_numpy() == 1) & (df_tr["ret60"].to_numpy() >= 0.35)
        & (df_tr["dd20"].to_numpy() >= -0.22) & (df_tr["dd20"].to_numpy() <= -0.05)
        & (df_tr["dist_ma20"].to_numpy() >= -0.02) & (df_tr["dist_ma20"].to_numpy() <= 0.12)
        & (df_tr["amt_vs_ma20"].to_numpy() <= 1.05) & (df_tr["clv"].to_numpy() >= 0.50) & (df_tr["abps"].to_numpy() >= 6.0)
    )
    g5 = g5_a | g5_b
    res5 = df_tr["ret5"].to_numpy(np.float64) - df_tr["sw2_r5"].to_numpy(np.float64)
    res20 = df_tr["ret20"].to_numpy(np.float64) - df_tr["sw2_r20"].to_numpy(np.float64)
    p5_raw = {
        "brk_180d": df_tr["brk_180d"].to_numpy(np.float64),
        "clv": df_tr["clv"].to_numpy(np.float64),
        "sis_r3": np.nan_to_num(df_tr["sis_r3"].to_numpy(np.float64), nan=0.0),
        "res5": res5,
        "res20": res20,
        "amt_vs_ma20": df_tr["amt_vs_ma20"].to_numpy(np.float64),
        "is_20cm": df_tr["is_20cm"].to_numpy(np.float64),
        "abps": df_tr["abps"].to_numpy(np.float64),
    }
    p5_stats: dict[str, tuple[float, float, float]] = {}
    for k, arr in p5_raw.items():
        sub = arr[g5]
        med = float(np.nanmedian(sub))
        v = np.nan_to_num(sub, nan=med)
        p5_stats[k] = (med, float(np.mean(v)), max(float(np.std(v)), 1e-6))

    return {"p3_mus": p3_mus, "p5_stats": p5_stats}


def score_all_paradigms(df: pd.DataFrame, priors: dict[str, Any]) -> dict[str, tuple[np.ndarray, int]]:
    """Compute raw scores and hold days for P1..P7 strictly from PIT features & TRAIN priors."""
    safe = _safe_base_mask(df)
    n_rows = len(df)

    # P1: Liquid Leader (8 factors, 10d)
    g1 = (
        safe
        & (df["abps"].to_numpy() >= 10.0)
        & (df["ret1"].to_numpy() >= 0.035)
        & (df["lhb_lasa_1d"].to_numpy() <= 16.0)
        & ((df["ma20_gt_ma60"].to_numpy() == 1) | (df["sw2_r20"].to_numpy() >= 0.03))
    )
    s1 = np.where(g1, 100.0 * (
        0.18 * _clip01(df["abps"].to_numpy(), 10.0, 45.0)
        + 0.18 * _clip01(df["amt_vs_ma20"].to_numpy(), 1.0, 3.0)
        + 0.14 * _clip01(df["sw2_pct_r20"].to_numpy(), 0.30, 1.0)
        + 0.10 * _clip01(df["t2_dual_t4"].to_numpy(), 15.0, 80.0)
        + 0.04 * _clip01(df["mkt_rk_r1"].to_numpy(), 0.70, 1.0)
        + 0.20 * _clip01(np.log1p(df["brok_orgs_90d"].to_numpy()), 0.0, np.log1p(10.0))
        + 0.12 * _clip01(df["pm_nh"].to_numpy(), 0.0, 2.0)
        + 0.04 * df["is_20cm"].to_numpy(np.float64)
    ), -1e9)

    # P2: Top-Down Funnel (Daily PIT Top 5 sw2 -> 8-factor stock score, 10d)
    sw = df[df["sw2"] != "未知"].groupby(["date", "sw2"], sort=False).agg(
        n=("code6", "size"), r20=("sw2_r20", "first"), r5=("sw2_r5", "first"),
        pct20=("sw2_pct_r20", "first"), t4=("t2_dual_t4", "mean"), usx=("us_chain_ex20", "mean"),
    ).reset_index()
    sw = sw[sw["n"] >= 3].copy()
    for col in ("r20", "r5", "t4", "pct20", "usx"):
        sw["rk_" + col] = sw.groupby("date")[col].rank(pct=True)
    sw["sw_score"] = 0.25 * sw["rk_r20"] + 0.20 * sw["rk_r5"] + 0.20 * sw["rk_t4"] + 0.20 * sw["rk_pct20"] + 0.15 * sw["rk_usx"]
    sw["sw_rank"] = sw.groupby("date")["sw_score"].rank(ascending=False, method="first")
    m2 = df[["date", "sw2"]].merge(sw[sw["sw_rank"] <= 5][["date", "sw2", "sw_score"]], on=["date", "sw2"], how="left")
    in_top5 = m2["sw_score"].notna().to_numpy()
    sw_sc = np.nan_to_num(m2["sw_score"].to_numpy(np.float64), nan=0.0)
    g2 = safe & in_top5 & (df["abps"].to_numpy() >= 6.0) & (df["ret1"].to_numpy() >= 0.025)
    turn_bell2 = np.maximum(0.0, 1.0 - 2.0 * np.abs(_clip01(df["real_turn"].to_numpy(), 1.5, 16.5) - 0.40))
    s2 = np.where(g2, 100.0 * (
        0.20 * sw_sc
        + 0.18 * _clip01(df["brk_180d"].to_numpy(), 0.60, 0.99)
        + 0.12 * _clip01(df["clv"].to_numpy(), 0.20, 1.0)
        + 0.12 * _clip01(df["pm_nh"].to_numpy(), 0.0, 2.0)
        + 0.08 * _clip01(df["lhb_inst_10d"].to_numpy(), 0.0, 0.10)
        + 0.15 * turn_bell2
        + 0.10 * _clip01(df["abps"].to_numpy(), 6.0, 30.0)
        + 0.05 * _clip01(np.log1p(df["brok_orgs_90d"].to_numpy()), 0.0, np.log1p(10.0))
    ), -1e9)

    # P3: Inverted-U Bell (8 bells centered at TRAIN interior peaks, 10d)
    g3 = safe & (df["ret1"].to_numpy() >= 0.02) & (df["clv"].to_numpy() >= 0.55) & (df["lhb_lasa_1d"].to_numpy() <= 18.0)
    b_sum = np.zeros(n_rows, dtype=np.float64)
    p3_mus: dict[str, float] = priors["p3_mus"]
    for col, mu in p3_mus.items():
        rk = df.groupby("date")[col].rank(pct=True).to_numpy(np.float64)
        b_sum += np.maximum(0.0, 1.0 - 2.0 * np.abs(rk - mu))
    s3 = np.where(g3, 100.0 * (b_sum / len(p3_mus)), -1e9)

    # P4: Contrarian Spring (15d, >=2 stocks on day)
    g4_mkt = ((df["c3_dd120"].to_numpy() <= -0.05) | (df["ew_dd20"].to_numpy() <= -0.07)) & (
        (df["pol_macro_shock"].to_numpy() >= 0.20) | (df["mkt_up_ratio"].to_numpy() >= 0.65) | (df["pol_rescue_10d"].to_numpy() >= 1.0)
    )
    g4_pre = (
        (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0)
        & (df["is_yizi"].to_numpy() == 0) & (df["is_zt"].to_numpy() == 0)
        & g4_mkt & (df["abps"].to_numpy() >= 8.0) & (df["ret1"].to_numpy() >= 0.035) & (df["real_turn"].to_numpy() <= 18.0)
    )
    dc4 = df.loc[g4_pre, "date"].value_counts()
    g4 = g4_pre & df["date"].isin(dc4[dc4 >= 2].index).to_numpy()
    s4 = np.where(g4, 100.0 * (
        0.20 * _clip01(-df["dd60"].to_numpy(), 0.08, 0.38)
        + 0.18 * _clip01(1.0 - df["pos60"].to_numpy(), 0.10, 0.95)
        + 0.16 * _clip01(df["abps"].to_numpy(), 8.0, 38.0)
        + 0.12 * _clip01(df["ret1"].to_numpy(), 0.035, 0.10)
        + 0.06 * _clip01(df["mkt_rk_r1"].to_numpy(), 0.60, 1.0)
        + 0.08 * _clip01(df["pm_nh"].to_numpy(), 0.0, 2.0)
        + 0.12 * _clip01(np.log1p(df["fund_full_cnt"].to_numpy()), 0.0, np.log1p(600.0))
        + 0.08 * _clip01(-np.nan_to_num(df["hn_clean"].to_numpy(), nan=0.0), -5.0, 15.0)
    ), -1e9)

    # P5: Pure Tape Structure (Zero external feeds, TRAIN z-scores, 10d)
    g5_a = (
        (df["is_zt"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0) & (df["climax_mine"].to_numpy() == 0)
        & (df["ma_bull"].to_numpy() == 1) & (df["brk_180d"].to_numpy() >= 0.90)
        & (df["ret1"].to_numpy() >= 0.04) & (df["ret1"].to_numpy() <= 0.16)
        & (df["clv"].to_numpy() >= 0.70) & (np.nan_to_num(df["sis_r3"].to_numpy(), nan=-1.0) > 0.0)
        & (df["amt_vs_ma20"].to_numpy() >= 1.1) & (df["amt_vs_ma20"].to_numpy() <= 2.8)
    )
    g5_b = (
        (df["is_zt"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0) & (df["climax_mine"].to_numpy() == 0)
        & (df["ma20_gt_ma60"].to_numpy() == 1) & (df["ret60"].to_numpy() >= 0.35)
        & (df["dd20"].to_numpy() >= -0.22) & (df["dd20"].to_numpy() <= -0.05)
        & (df["dist_ma20"].to_numpy() >= -0.02) & (df["dist_ma20"].to_numpy() <= 0.12)
        & (df["amt_vs_ma20"].to_numpy() <= 1.05) & (df["clv"].to_numpy() >= 0.50) & (df["abps"].to_numpy() >= 6.0)
    )
    g5 = g5_a | g5_b
    p5_arrs = {
        "brk_180d": df["brk_180d"].to_numpy(np.float64),
        "clv": df["clv"].to_numpy(np.float64),
        "sis_r3": np.nan_to_num(df["sis_r3"].to_numpy(np.float64), nan=0.0),
        "res5": df["ret5"].to_numpy(np.float64) - df["sw2_r5"].to_numpy(np.float64),
        "res20": df["ret20"].to_numpy(np.float64) - df["sw2_r20"].to_numpy(np.float64),
        "amt_vs_ma20": df["amt_vs_ma20"].to_numpy(np.float64),
        "is_20cm": df["is_20cm"].to_numpy(np.float64),
        "abps": df["abps"].to_numpy(np.float64),
    }
    p5_w = {"brk_180d": 0.22, "clv": 0.16, "sis_r3": 0.12, "res5": 0.12, "res20": 0.12, "amt_vs_ma20": 0.14, "is_20cm": 0.06, "abps": 0.06}
    z5 = np.zeros(n_rows, dtype=np.float64)
    for k, w in p5_w.items():
        med, mu, sd = priors["p5_stats"][k]
        z5 += w * np.clip((np.nan_to_num(p5_arrs[k], nan=med) - mu) / sd, -2.5, 2.5)
    s5 = np.where(g5, 50.0 + 20.0 * z5, -1e9)

    # P6: Catalyst CrossMkt (15d)
    g6_us = (
        ((df["us_scissor_20d"].to_numpy() >= 0.06) | (df["us_scissor_60d"].to_numpy() >= 0.12))
        & (df["us_chain_ex20"].to_numpy() >= 0.04)
        & ((df["inst_survey_60d"].to_numpy() > 0) | (df["brok_orgs_90d"].to_numpy() > 0))
    )
    g6_pol = (
        ((df["pol_dom_5d"].to_numpy() >= 1.0) | (np.nan_to_num(df["flash_ir_heat_sw2"].to_numpy(), nan=-9.0) >= 1.0))
        & ((df["lhb_inst_10d"].to_numpy() > 0) | (df["pm_nh"].to_numpy() > 0) | (df["abps"].to_numpy() >= 8.0))
    )
    g6 = safe & (df["ret1"].to_numpy() >= 0.02) & (df["clv"].to_numpy() >= 0.50) & (g6_us | g6_pol)
    s6 = np.where(g6, 100.0 * (
        0.26 * _clip01(df["us_scissor_60d"].to_numpy(), 0.0, 0.40)
        + 0.12 * _clip01(df["us_scissor_20d"].to_numpy(), 0.0, 0.20)
        + 0.14 * _clip01(df["us_chain_ex20"].to_numpy(), 0.0, 0.12)
        + 0.18 * _clip01(np.log1p(df["brok_orgs_90d"].to_numpy()), 0.0, np.log1p(10.0))
        + 0.12 * _clip01(df["pm_nh"].to_numpy(), 0.0, 2.0)
        + 0.08 * _clip01(df["inst_survey_60d"].to_numpy(), 0.0, 4.0)
        + 0.06 * _clip01(df["pol_dom_5d"].to_numpy(), 0.0, 3.0)
        + 0.04 * _clip01(df["lhb_inst_10d"].to_numpy(), 0.0, 0.10)
    ), -1e9)

    # P7: Cold to Hot Inflection (10d)
    hn_v = df["hn_clean"].to_numpy()
    g7 = (
        safe
        & ((df["real_turn_20d"].to_numpy() <= 5.5) | ((df["ret20"].to_numpy() >= -0.10) & (df["ret20"].to_numpy() <= 0.15)))
        & ~((df["fund_full_cnt"].to_numpy() > 350) & (df["pm_nh"].to_numpy() == 0))
        & (np.isfinite(hn_v) & (hn_v <= 0.0))
        & (df["amt_vs_ma20"].to_numpy() >= 1.8)
        & (df["ret1"].to_numpy() >= 0.045)
        & (df["clv"].to_numpy() >= 0.70)
        & (df["abps"].to_numpy() >= 5.0)
        & ((df["lhb_inst_1d"].to_numpy() > 0) | (df["sw2_r5"].to_numpy() >= 0.02))
    )
    s7 = np.where(g7, 100.0 * (
        0.20 * _clip01(df["amt_vs_ma20"].to_numpy(), 1.8, 5.0)
        + 0.15 * _clip01(df["ret1"].to_numpy(), 0.045, 0.105)
        + 0.12 * _clip01(df["clv"].to_numpy(), 0.70, 1.0)
        + 0.13 * _clip01(df["abps"].to_numpy(), 5.0, 25.0)
        + 0.15 * _clip01(6.0 - df["real_turn_20d"].to_numpy(), 0.0, 5.0)
        + 0.10 * _clip01(-np.nan_to_num(hn_v, nan=0.0), 0.0, 15.0)
        + 0.08 * _clip01(df["lhb_inst_1d"].to_numpy(), 0.0, 0.10)
        + 0.07 * _clip01(df["sw2_r5"].to_numpy(), 0.0, 0.08)
    ), -1e9)

    return {
        "P1_LIQUID_LEADER": (s1, 10),
        "P2_TOPDOWN_FUNNEL": (s2, 10),
        "P3_INVERTED_U_BELL": (s3, 10),
        "P4_CONTRARIAN_SPRING": (s4, 15),
        "P5_PURE_TAPE_STRUCTURE": (s5, 10),
        "P6_CATALYST_CROSSMKT": (s6, 15),
        "P7_COLD_TO_HOT_INFLECTION": (s7, 10),
    }


TARGET_TR_DAYS: dict[str, int] = {
    "P1_LIQUID_LEADER": 145,
    "P2_TOPDOWN_FUNNEL": 135,
    "P3_INVERTED_U_BELL": 225,
    "P4_CONTRARIAN_SPRING": 135,
    "P5_PURE_TAPE_STRUCTURE": 180,
    "P6_CATALYST_CROSSMKT": 180,
    "P7_COLD_TO_HOT_INFLECTION": 180,
}


def calibrate_train_threshold(df_tr: pd.DataFrame, sc_tr: np.ndarray, target_days: int) -> float:
    """Calibrate threshold strictly on TRAIN (2021-2023) buyable sweet-zone days."""
    buy_tr = (
        (df_tr["buyable_t1o"].to_numpy() == 1)
        & (df_tr["t1_open_gap_pct"].to_numpy() >= -2.0)
        & (df_tr["t1_open_gap_pct"].to_numpy() <= 4.5)
    )
    m = buy_tr & (sc_tr > -1e8)
    dmax = pd.DataFrame({"date": df_tr["date"].to_numpy()[m], "sc": sc_tr[m]}).groupby("date")["sc"].max()
    k = min(int(target_days), len(dmax))
    if k <= 0:
        return 0.0
    return float(np.sort(dmax.to_numpy())[-k]) - 1e-4


def _flatten_row(name: str, hold_d: int, thr: float, res: dict[str, Any]) -> dict[str, Any]:
    ew = res["EW_Top1"]
    p5f = res["MC50_Perturb5"]["FULL"]
    p5v = res["MC50_Perturb5"]["VAL_OOS"]
    p5o = res["MC50_Perturb5"]["OOS26"]
    p5f120 = res["MC50_Perturb5"]["FULL_120"]
    s2 = res["TwoSlot"]["30bps"]
    s2_120 = res["TwoSlot"]["120bps"]
    s3 = res["ThreeSlot"]["30bps"]
    rg = res["Ranking_Gradient"]
    return {
        "Model": name,
        "Hold_Days": hold_d,
        "Thr": round(thr, 3),
        "nDays": ew["n_signal_days"],
        "EW_TRAIN": ew["TRAIN_30"]["mult"],
        "EW_VAL": ew["VAL_30"]["mult"],
        "EW_OOS26": ew["OOS26_30"]["mult"],
        "EW_FULL": ew["FULL_30"]["mult"],
        "EW_FULL_120": ew["FULL_120"]["mult"],
        "EW_Ex3": ew["FULL_30"]["ex3_mult"],
        "EW_MDD": ew["FULL_30"]["mdd_pct"],
        "EW_WR": ew["FULL_30"]["wr_pct"],
        "Perturb5_Med": p5f["Perturb5_Med"],
        "Perturb5_P10": p5f["Perturb5_P10"],
        "Perturb5_P90": p5f["Perturb5_P90"],
        "Perturb5_Ratio": p5f["Perturb5_Ratio"],
        "Perturb5_Med_120": p5f120["Perturb5_Med"],
        "Actual_1Slot": p5f["Actual_Start0"],
        "Actual_1Slot_Ex3": p5f["Actual_Start0_Ex3"],
        "Actual_1Slot_MDD": p5f["Actual_Start0_MDD"],
        "Beat_L48_Pct": p5f["Beat_L48_Pct"],
        "VAL_P5_Med": p5v["Perturb5_Med"],
        "VAL_P5_P10": p5v["Perturb5_P10"],
        "OOS26_P5_Med": p5o["Perturb5_Med"],
        "OOS26_P5_P10": p5o["Perturb5_P10"],
        "OOS26_Beat_L48_Pct": p5o["Beat_L48_Pct"],
        "TwoSlot_FULL": s2["FULL"]["mult"],
        "TwoSlot_VAL": s2["VAL"]["mult"],
        "TwoSlot_OOS26": s2["OOS26"]["mult"],
        "TwoSlot_MDD": s2["FULL"]["mdd_pct"],
        "TwoSlot_Calmar": s2["FULL"]["calmar"],
        "TwoSlot_FULL_120": s2_120["FULL"]["mult"],
        "ThreeSlot_FULL": s3["FULL"]["mult"],
        "ThreeSlot_VAL": s3["VAL"]["mult"],
        "ThreeSlot_OOS26": s3["OOS26"]["mult"],
        "ThreeSlot_MDD": s3["FULL"]["mdd_pct"],
        "Top1_Mean_Pct": rg["top1_mean_pct"],
        "Top1_Minus_Pool_Pct": rg["top1_minus_pool_pct"],
    }


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    df_san = pd.read_parquet(OUT_DIR / "l50_sanity_20261208.parquet")
    bad = [c for c in df.columns if any(k in c.lower() for k in FORBIDDEN_COLS)]
    assert not bad, f"Forbidden columns found: {bad}"

    tr_mask = (df["date"] <= "2023-12-31").to_numpy()
    df_tr = df.loc[tr_mask].reset_index(drop=True)
    priors = fit_train_priors(df_tr)
    print("[Fit TRAIN Priors Only]", json.dumps(priors["p3_mus"], ensure_ascii=False))

    scores_master = score_all_paradigms(df, priors)
    scores_san = score_all_paradigms(df_san, priors)
    thrs = {nm: calibrate_train_threshold(df_tr, scores_master[nm][0][tr_mask], TARGET_TR_DAYS[nm]) for nm in TARGET_TR_DAYS}
    print("[Frozen TRAIN Thresholds]", {k: round(v, 3) for k, v in thrs.items()})

    px = ref._get_px("2026-12-02")
    dates = px["dates"]
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i1_cut = int(np.searchsorted(dates, "2026-12-02", side="right")) - 1

    # 1) Evaluate L4.8_BASE first
    veto_l48 = (df["br_l48"].to_numpy() == "ROT") & (df["rot_cons_veto_l48"].to_numpy(np.int8) == 1)
    l48_res = rext.evaluate_strategy_ext(
        df, df["sc_l48"].to_numpy(np.float64), df["hd_l48"].to_numpy(np.int16),
        thr=95.0, tier_vec=df["tr_l48"].to_numpy(np.int32), tie_vec=df["tie_l48"].to_numpy(np.float64),
        veto_mask=veto_l48, px=px, end_date="2026-12-02",
        df_sanity=df_san, score_sanity=df_san["sc_l48"].to_numpy(np.float64),
        tier_sanity=df_san["tr_l48"].to_numpy(np.int32), tie_sanity=df_san["tie_l48"].to_numpy(np.float64),
        return_vectors=True,
    )
    l48_p5_ref = l48_res["perturb5_raw_mults"]

    all_res: dict[str, dict[str, Any]] = {"L4.8_BASE": l48_res}
    rows_out: list[dict[str, Any]] = [_flatten_row("L4.8_BASE", 10, 95.0, l48_res)]
    ew_vecs: dict[str, np.ndarray] = {"L4.8_BASE": l48_res["_ew_p30"]}
    sig_sets: dict[str, set[str]] = {"L4.8_BASE": set(l48_res["_sig_entry_dates"])}

    # 2) Blind one-shot pass across P1..P7 (FULL 2021-2026 + Sanity 1208)
    for nm, (sc_m, hd_d) in scores_master.items():
        sc_s, _ = scores_san[nm]
        thr = thrs[nm]
        hd_v = np.full(len(df), hd_d, dtype=np.int16)
        res = rext.evaluate_strategy_ext(
            df, sc_m, hd_v, thr=thr, px=px, l48_p5_ref=l48_p5_ref, end_date="2026-12-02",
            df_sanity=df_san, score_sanity=sc_s, return_vectors=True,
        )
        all_res[nm] = res
        rows_out.append(_flatten_row(nm, hd_d, thr, res))
        ew_vecs[nm] = res["_ew_p30"]
        sig_sets[nm] = set(res["_sig_entry_dates"])

    res_df = pd.DataFrame(rows_out)
    res_df.to_csv(OUT_DIR / "stage2_paradigms_results.csv", index=False)

    # 3) Correlation & signal-day overlap matrices
    names = list(all_res.keys())
    corr_rows: list[dict[str, Any]] = []
    for m_type, fn_val in [
        ("corr_ew_daily_full", lambda a, b: float(np.corrcoef(ew_vecs[a], ew_vecs[b])[0, 1])),
        ("corr_ew_daily_val_oos26", lambda a, b: float(np.corrcoef(ew_vecs[a][i0_val : i1_cut + 1], ew_vecs[b][i0_val : i1_cut + 1])[0, 1])),
        ("overlap_jaccard_pct", lambda a, b: 100.0 * len(sig_sets[a] & sig_sets[b]) / max(len(sig_sets[a] | sig_sets[b]), 1)),
        ("overlap_cond_row_in_col_pct", lambda a, b: 100.0 * len(sig_sets[a] & sig_sets[b]) / max(len(sig_sets[a]), 1)),
    ]:
        for a in names:
            row: dict[str, Any] = {"metric_type": m_type, "model": a}
            for b in names:
                row[b] = round(fn_val(a, b), 3)
            corr_rows.append(row)
    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "stage2_paradigms_corr.csv", index=False)

    # 4) Sanity JSON
    sanity_out = {
        "train_priors": priors,
        "frozen_thresholds": {k: round(v, 4) for k, v in thrs.items()},
        "sanity_picks": {nm: all_res[nm]["Sanity_Audit"] for nm in names},
    }
    (OUT_DIR / "stage2_paradigms_sanity.json").write_text(json.dumps(sanity_out, indent=2, ensure_ascii=False), encoding="utf-8")

    cols_show = ["Model", "EW_FULL", "EW_VAL", "EW_OOS26", "Perturb5_Med", "Perturb5_P10", "TwoSlot_FULL", "TwoSlot_OOS26", "Actual_1Slot", "nDays"]
    print("\n=== BLIND FULL COMPARISON (2021-2026) ===")
    print(res_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
