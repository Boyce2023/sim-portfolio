#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_eval_engine.py — D15 Backtest Simulator, Monotonicity Tester & V23 ZT Relay Analyzer
Strict T+1, limit-down/halt deferral, 30/60/100/120 bps slippage matrix, ex3, CSI300 benchmark.
Zero yfinance (D12).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

BINS_6 = [
    ("<50", -1e9, 50.0),
    ("50-60", 50.0, 60.0),
    ("60-70", 60.0, 70.0),
    ("70-80", 70.0, 80.0),
    ("80-90", 80.0, 90.0),
    (">=90", 90.0, 1e9),
]


def _csi_period_mult(date_list: list[str], csi_map: dict[str, float]) -> float:
    """Compute exact buy-and-hold CSI300 multiplier over date_list (from prev trading day close to last date close)."""
    all_csi_dates = sorted(csi_map.keys())
    if not date_list or not all_csi_dates:
        return 1.0
    d0, d1 = date_list[0], date_list[-1]
    if d0 not in csi_map or d1 not in csi_map:
        return 1.0
    idx0 = all_csi_dates.index(d0)
    base_d = all_csi_dates[max(0, idx0 - 1)]
    return round(float(csi_map[d1] / csi_map[base_d]), 4)


def _nav_stats(rets: np.ndarray, n_days: int) -> dict[str, float]:
    if len(rets) == 0:
        return {"mult": 1.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}
    r = np.clip(np.asarray(rets, dtype=np.float64), -0.99, 10.0)
    eq = np.cumprod(1.0 + r)
    mult = float(eq[-1])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    mdd = float(-np.min(dd))
    yrs = max(n_days / 242.0, 0.05)
    tpy = len(r) / yrs
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = float((np.mean(r) / sd) * math.sqrt(tpy)) if sd > 1e-12 else 0.0
    ann_ret = mult ** (1.0 / yrs) - 1.0 if mult > 0 else -1.0
    calmar = float(ann_ret / mdd) if mdd > 1e-6 else (99.0 if ann_ret > 0 else 0.0)
    return {
        "mult": round(mult, 4),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
    }


def _compute_slice_d15(
    sub: pd.DataFrame,
    score_col: str,
    ret_col: str,
    ex_dt_col: str,
    period_dates: list[str],
    csi_map: dict[str, float],
    cost_bps: int,
    tie_col: str = "a3_auc_amt_yi",
    top_k_ew: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    cost_rt = cost_bps / 10000.0
    csi_mult = _csi_period_mult(period_dates, csi_map)
    n_days = len(period_dates)
    dt_set = set(period_dates)
    s = sub[sub["date"].isin(dt_set)].copy()
    s = s[np.isfinite(s[ret_col]) & np.isfinite(s[score_col]) & (s[ex_dt_col].astype(str) != "")].copy()
    if len(s) == 0:
        return {
            "n": 0, "ew_days": 0, "ew_mult": 1.0, "ew_wr_pct": 0.0, "ew_mean_pct": 0.0,
            "s1_n": 0, "s1_mult": 1.0, "s1_ex3_mult": 1.0, "s1_wr_pct": 0.0, "s1_plr": 0.0,
            "s1_mean_pct": 0.0, "s1_mdd_pct": 0.0, "csi300_mult": csi_mult, "s1_excess_pp": round((1.0 - csi_mult) * 100.0, 2),
            "ew_excess_pp": round((1.0 - csi_mult) * 100.0, 2),
        }, pd.DataFrame()

    s["gross_ret"] = s[ret_col].to_numpy(dtype=np.float64)
    s["net_ret"] = (1.0 + s["gross_ret"]) * (1.0 - cost_rt) - 1.0
    s["_tie"] = s[tie_col].fillna(0.0).to_numpy(dtype=np.float64) if tie_col in s.columns else 0.0

    # Date Equal-Weight (all passing or top_k_ew per day)
    s_sorted = s.sort_values(["date", score_col, "_tie"], ascending=[True, False, False], kind="mergesort")
    if top_k_ew is not None:
        s_ew = s_sorted.groupby("date", sort=False).head(top_k_ew)
    else:
        s_ew = s_sorted
    ew_daily = s_ew.groupby("date", sort=True)["net_ret"].mean()
    ew_rets = ew_daily.to_numpy(dtype=np.float64)
    ew_nav = _nav_stats(ew_rets, n_days)
    ew_wr = float((ew_rets > 0).mean() * 100.0) if len(ew_rets) else 0.0

    # 1-Slot Sequential Rotation (S1): enter only when entry_date > prev_exit_date
    s1_rows = []
    busy_until = ""
    cur_entry_day = ""
    for row in s_sorted.itertuples(index=False):
        ed = str(row.date)
        if ed == cur_entry_day or ed <= busy_until:
            continue
        s1_rows.append(row)
        cur_entry_day = ed
        busy_until = str(getattr(row, ex_dt_col))

    s1_df = pd.DataFrame(s1_rows)
    s1_rets = s1_df["net_ret"].to_numpy(dtype=np.float64) if len(s1_df) > 0 else np.array([], dtype=np.float64)
    s1_nav = _nav_stats(s1_rets, n_days)
    if len(s1_rets) > 0:
        w = s1_rets > 0
        s1_wr = float(w.mean() * 100.0)
        aw = float(s1_rets[w].mean()) if w.any() else 0.0
        al = float(-s1_rets[~w].mean()) if (~w).any() else 0.0
        s1_plr = float(aw / al) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
        s1_mean = float(s1_rets.mean() * 100.0)
        s1_med = float(np.median(s1_rets) * 100.0)
        s1_ex3 = float(np.prod(1.0 + np.sort(s1_rets)[:-3])) if len(s1_rets) > 3 else 1.0
    else:
        s1_wr = s1_plr = s1_mean = s1_med = 0.0
        s1_ex3 = 1.0

    all_rets = s_ew["net_ret"].to_numpy(dtype=np.float64)
    aw_all = all_rets > 0
    tr_aw = float(all_rets[aw_all].mean()) if aw_all.any() else 0.0
    tr_al = float(-all_rets[~aw_all].mean()) if (~aw_all).any() else 0.0
    tr_plr = float(tr_aw / tr_al) if tr_al > 1e-9 else (99.0 if tr_aw > 0 else 0.0)
    ew_ex3 = float(np.prod(1.0 + np.sort(ew_rets)[:-3])) if len(ew_rets) > 3 else 1.0

    stats = {
        "n": int(len(s_ew)),
        "trade_wr_pct": round(float(aw_all.mean() * 100.0), 2),
        "trade_plr": round(tr_plr, 3),
        "trade_mean_pct": round(float(all_rets.mean() * 100.0), 2),
        "ew_days": int(len(ew_rets)),
        "ew_mult": ew_nav["mult"],
        "ew_ex3_mult": round(ew_ex3, 4),
        "ew_mdd_pct": ew_nav["mdd_pct"],
        "ew_wr_pct": round(ew_wr, 2),
        "ew_mean_pct": round(float(ew_rets.mean() * 100.0), 2) if len(ew_rets) else 0.0,
        "ew_excess_pp": round((ew_nav["mult"] - csi_mult) * 100.0, 2),
        "s1_n": int(len(s1_rets)),
        "s1_wr_pct": round(s1_wr, 2),
        "s1_plr": round(s1_plr, 3),
        "s1_mean_pct": round(s1_mean, 2),
        "s1_med_pct": round(s1_med, 2),
        "s1_mult": s1_nav["mult"],
        "s1_ex3_mult": round(s1_ex3, 4),
        "s1_mdd_pct": s1_nav["mdd_pct"],
        "s1_sharpe": s1_nav["sharpe"],
        "csi300_mult": csi_mult,
        "s1_excess_pp": round((s1_nav["mult"] - csi_mult) * 100.0, 2),
        "s1_ex3_excess_pp": round((s1_ex3 - csi_mult) * 100.0, 2),
    }
    return stats, s1_df


def evaluate_d15_matrix(
    df_cand: pd.DataFrame,
    score_col: str,
    ret_col: str,
    ex_dt_col: str,
    clean_dates: list[str],
    is_dates: list[str],
    oos_dates: list[str],
    csi_map: dict[str, float],
    costs_bps: tuple[int, ...] = (30, 60, 100, 120),
    tie_col: str = "a3_auc_amt_yi",
    top_k_ew: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    out: dict[str, Any] = {}
    s1_all_30 = pd.DataFrame()
    periods = {"IS_AUC": is_dates, "OOS_AUC": oos_dates, "ALL_47D": clean_dates}
    for p_nm, p_dts in periods.items():
        p_res: dict[str, Any] = {}
        for bps in costs_bps:
            st, s1_df = _compute_slice_d15(
                df_cand, score_col, ret_col, ex_dt_col, p_dts, csi_map, bps, tie_col=tie_col, top_k_ew=top_k_ew
            )
            p_res[f"{bps}bps"] = st
            if p_nm == "ALL_47D" and bps == 30:
                s1_all_30 = s1_df
        out[p_nm] = p_res
    return out, s1_all_30


def check_monotonicity(
    df_pool: pd.DataFrame,
    score_col: str,
    ret_col: str,
    is_dates: list[str],
    oos_dates: list[str],
    clean_dates: list[str],
    cost_bps: int = 30,
) -> dict[str, Any]:
    cost_rt = cost_bps / 10000.0
    out: dict[str, Any] = {}
    for p_nm, dts in [("IS_AUC", is_dates), ("OOS_AUC", oos_dates), ("ALL_47D", clean_dates)]:
        sub = df_pool[df_pool["date"].isin(set(dts)) & np.isfinite(df_pool[ret_col]) & np.isfinite(df_pool[score_col])].copy()
        sub["net"] = (1.0 + sub[ret_col].to_numpy(dtype=np.float64)) * (1.0 - cost_rt) - 1.0
        ic, pval = spearmanr(sub[score_col].to_numpy(), sub["net"].to_numpy()) if len(sub) >= 10 else (np.nan, np.nan)
        bins_res = []
        for lbl, lo, hi in BINS_6:
            b = sub[(sub[score_col] >= lo) & (sub[score_col] < hi)]
            nr = b["net"].to_numpy(dtype=np.float64)
            n_b = len(nr)
            if n_b == 0:
                bins_res.append({"bin": lbl, "n": 0, "mean_pct": None, "wr_pct": None, "plr": None, "zt_rate_pct": None, "big_loss5_pct": None})
                continue
            w = nr > 0
            aw = float(nr[w].mean()) if w.any() else 0.0
            al = float(-nr[~w].mean()) if (~w).any() else 0.0
            plr = float(aw / al) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
            zt_r = float(b["t_sealed_zt"].mean() * 100.0) if "t_sealed_zt" in b.columns else 0.0
            bl5 = float((nr <= -0.05).mean() * 100.0)
            bins_res.append({
                "bin": lbl,
                "n": int(n_b),
                "mean_pct": round(float(nr.mean() * 100.0), 3),
                "med_pct": round(float(np.median(nr) * 100.0), 3),
                "wr_pct": round(float(w.mean() * 100.0), 2),
                "plr": round(plr, 3),
                "zt_rate_pct": round(zt_r, 2),
                "big_loss5_pct": round(bl5, 2),
            })
        b_means = [x["mean_pct"] for x in bins_res if x["n"] >= 5 and x["mean_pct"] is not None]
        spread_top_bot = round(float(b_means[-1] - b_means[0]), 3) if len(b_means) >= 2 else None
        out[p_nm] = {
            "n": int(len(sub)),
            "spearman_ic": round(float(ic), 4) if np.isfinite(ic) else None,
            "spearman_p": round(float(pval), 6) if np.isfinite(pval) else None,
            "top_minus_bot_pct": spread_top_bot,
            "bins": bins_res,
        }
    return out


def _group_stats(sub: pd.DataFrame, cost_bps: int = 30) -> dict[str, Any]:
    if len(sub) == 0:
        return {"n": 0}
    cost_rt = cost_bps / 10000.0
    tc = (1.0 + sub["ret_t_close"].dropna().to_numpy()) * (1.0 - cost_rt) - 1.0
    t1o = (1.0 + sub["ret_t1_open"].dropna().to_numpy()) * (1.0 - cost_rt) - 1.0
    t1c = (1.0 + sub["ret_t1_close"].dropna().to_numpy()) * (1.0 - cost_rt) - 1.0
    ztr = (1.0 + sub["ret_zt_ride"].dropna().to_numpy()) * (1.0 - cost_rt) - 1.0
    return {
        "n": int(len(sub)),
        "t_seal_zt_pct": round(float(sub["t_sealed_zt"].mean() * 100.0), 2),
        "t_touch_zt_pct": round(float(sub["t_touched_zt"].mean() * 100.0), 2),
        "t_close_mean_pct": round(float(tc.mean() * 100.0), 2) if len(tc) else None,
        "t_close_wr_pct": round(float((tc > 0).mean() * 100.0), 2) if len(tc) else None,
        "t_day_bigloss5_pct": round(float(sub["t_day_big_loss5"].mean() * 100.0), 2),
        "t1_open_mean_pct": round(float(t1o.mean() * 100.0), 2) if len(t1o) else None,
        "t1_close_mean_pct": round(float(t1c.mean() * 100.0), 2) if len(t1c) else None,
        "t1_close_wr_pct": round(float((t1c > 0).mean() * 100.0), 2) if len(t1c) else None,
        "t1_bigloss5_pct": round(float(sub["t1_big_loss5"].mean() * 100.0), 2),
        "t1_bigloss7_pct": round(float(sub["t1_big_loss7"].mean() * 100.0), 2),
        "zt_ride_mean_pct": round(float(ztr.mean() * 100.0), 2) if len(ztr) else None,
        "zt_ride_wr_pct": round(float((ztr > 0).mean() * 100.0), 2) if len(ztr) else None,
    }


def analyze_mainline2_zt_relay(df_all: pd.DataFrame, meta: dict[str, Any]) -> dict[str, Any]:
    """
    Mainline 2: Quantitative audit of Pool_ZT_RELAY (yesterday ZT, non-one-word openable today)
    broken down by V23 relay tiers (1to2, 2to3, 3to4, 4to5+, 20cm_zt) + matched V22 candidates.
    Answers Buwen's 3 core live-orderbook questions with IS vs OOS cross-validation.
    """
    is_set = set(meta["is_dates"])
    oos_set = set(meta["oos_dates"])
    zt = df_all[(df_all["open_buyable"] == 1) & (df_all["prev_is_zt"] == 1)].copy()

    # Sub-cohorts aligned to V23 relay boards
    zt["relay_tier"] = np.where(
        zt["is_20cm"] == 1,
        "20cm_zt",
        np.where(
            zt["prev_zt_streak"] <= 1,
            "1to2_10cm",
            np.where(zt["prev_zt_streak"] == 2, "2to3_10cm", np.where(zt["prev_zt_streak"] == 3, "3to4_10cm", "4to5plus_10cm")),
        ),
    )

    # Q1: 09:15-09:20 fake pump + 09:20 instant cancel/dump ("大面毒药"检验)
    q1_tests = {
        "Q1_fake_zt_pull": zt["a1_p1_fake_zt_flag"] == 1,
        "Q1_cancel_drop_lt_m3pct": zt["a1_cancel_drop_20"] <= -0.03,
        "Q1_cancel_drop_lt_m2pct": zt["a1_cancel_drop_20"] <= -0.02,
        "Q1_cancel_drop_lt_m1pct": zt["a1_cancel_drop_20"] <= -0.01,
        "Q1_cancel_vol_halved": zt["a1_cancel_vol_ratio"] <= 0.50,
        "Q1_clean_no_spoof_drop": zt["a1_cancel_drop_20"] >= -0.005,
        "Q1_rebound_0920_gt_p1pct": zt["a1_cancel_drop_19to20"] >= 0.01,
    }
    q1_res = {"baseline_all_zt": _group_stats(zt)}
    for nm, cond in q1_tests.items():
        q1_res[nm] = {
            "ALL": _group_stats(zt[cond]),
            "IS": _group_stats(zt[cond & zt["date"].isin(is_set)]),
            "OOS": _group_stats(zt[cond & zt["date"].isin(oos_set)]),
        }

    # Q2: 09:24-09:25 last-minute violent grab ("最后1分钟偷袭抢筹"检验)
    q2_tests = {
        "Q2_last60_slope_ge_1.5pct": zt["a2_slope_last60_end"] >= 0.015,
        "Q2_last60_slope_ge_1.0pct": zt["a2_slope_last60_end"] >= 0.010,
        "Q2_last60_pre_ge_0.8pct": zt["a2_slope_last60_pre"] >= 0.008,
        "Q2_tail_sneak_ge_0.8pct": zt["a2_tail_sneak_end"] >= 0.008,
        "Q2_tail_vol_surge_ge_1.5x": zt["a3_tail_vol_surge_end"] >= 1.50,
        "Q2_post_imb_ge_0.4_and_last60_ge_0.5pct": (zt["a4_post_imb_ratio"] >= 0.40) & (zt["a2_slope_last60_end"] >= 0.005),
        "Q2_violent_grab_combo": (zt["a2_slope_last60_end"] >= 0.010) & (zt["a3_last60_amt_share_end"] >= 0.45) & (zt["a4_post_imb_ratio"] >= 0.25),
        "Q2_mediocre_flat": (zt["a2_slope_last60_end"].abs() < 0.005) & (zt["a4_post_imb_ratio"].abs() < 0.25),
        "Q2_last60_fade_le_m1pct": zt["a2_slope_last60_end"] <= -0.010,
    }
    q2_res = {"baseline_all_zt": _group_stats(zt)}
    for nm, cond in q2_tests.items():
        q2_res[nm] = {
            "ALL": _group_stats(zt[cond]),
            "IS": _group_stats(zt[cond & zt["date"].isin(is_set)]),
            "OOS": _group_stats(zt[cond & zt["date"].isin(oos_set)]),
        }

    # Q3: Actionable Veto (VETO_AB: excludes naive 09:20 spoof-drop) & Booster (BOOST_B) by Relay Tier + Matched V22
    def _veto_ab_mask(d: pd.DataFrame) -> pd.Series:
        return (
            ((d["a2_slope_last60_end"] <= -0.010) & (d["a4_post_imb_ratio"] <= -0.30))
            | ((d["a2_r_23_last"] >= 0.055) & ((d["a4_post_imb_ratio"] < 0.0) | (d["a3_tail_vol_surge_end"] < 1.10)))
        )

    def _boost_b_mask(d: pd.DataFrame, veto_m: pd.Series) -> pd.Series:
        return (
            (~veto_m)
            & ((d["a2_slope_last60_end"] >= 0.008) | (d["a4_post_imb_ratio"] >= 0.35))
            & (d["a2_mono_up_ratio"] >= 0.55)
        )

    zt_v_all = _veto_ab_mask(zt)
    zt_b_all = _boost_b_mask(zt, zt_v_all)
    tier_breakdown: dict[str, Any] = {
        "overall_zt": {
            "all": _group_stats(zt),
            "poison_flagged": _group_stats(zt[zt_v_all]),
            "clean_after_veto": _group_stats(zt[~zt_v_all]),
            "boost_flagged": _group_stats(zt[zt_b_all]),
        }
    }
    for tier in ["1to2_10cm", "2to3_10cm", "3to4_10cm", "4to5plus_10cm", "20cm_zt"]:
        sub_t = zt[zt["relay_tier"] == tier]
        poison_mask = _veto_ab_mask(sub_t)
        boost_mask = _boost_b_mask(sub_t, poison_mask)
        tier_breakdown[tier] = {
            "all": _group_stats(sub_t),
            "poison_flagged": _group_stats(sub_t[poison_mask]),
            "clean_after_veto": _group_stats(sub_t[~poison_mask]),
            "boost_flagged": _group_stats(sub_t[boost_mask]),
        }

    # Matched V22 candidates & passing trades inside window (unified VETO_AB & BOOST_B)
    v22_cand = df_all[(df_all["v22_strategy"] != "") & (df_all["open_buyable"] == 1)].copy()
    vc_veto = _veto_ab_mask(v22_cand)
    vc_boost = _boost_b_mask(v22_cand, vc_veto)
    v22_pass = v22_cand[v22_cand["v22_pass"] == 1].copy()
    vp_veto = _veto_ab_mask(v22_pass)
    vp_boost = _boost_b_mask(v22_pass, vp_veto)
    v22_res = {
        "n_matched_cand": int(len(v22_cand)),
        "n_matched_pass": int(len(v22_pass)),
        "cand_all": _group_stats(v22_cand),
        "cand_poison": _group_stats(v22_cand[vc_veto]),
        "cand_clean": _group_stats(v22_cand[~vc_veto]),
        "cand_boost": _group_stats(v22_cand[vc_boost]),
        "pass_all": _group_stats(v22_pass),
        "pass_poison": _group_stats(v22_pass[vp_veto]),
        "pass_clean": _group_stats(v22_pass[~vp_veto]),
        "pass_boost": _group_stats(v22_pass[vp_boost]),
        "pass_records": v22_pass[
            ["date", "code", "v22_strategy", "v22_score", "in_v22_champion", "open_pct", "a1_cancel_drop_20", "a2_r_23_last", "a2_slope_last60_end", "a4_post_imb_ratio", "a3_tail_vol_surge_end", "a3_open_vol_ratio_prev", "ret_t_close", "ret_t1_close", "ret_zt_ride", "t_sealed_zt"]
        ].to_dict("records"),
    }

    return {
        "q1_spoof_cancel_poison": q1_res,
        "q2_last60_violent_grab": q2_res,
        "q3_tier_veto_and_boost": tier_breakdown,
        "v22_matched_audit": v22_res,
    }
