#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_factor_scorecard.py
Fangong-2 (T+1 09:25 low-open rebound) master pipeline:
  --stage is_scan : Build 10Y PIT dataset & run STRICTLY IS-ONLY (2021-2023) factor atlas scan.
  --stage full    : Evaluate locked IS-selected orthogonal scorecards across 10Y double-blind OOS & D15.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _data_builder as db  # noqa: E402
import _eval_utils as eu  # noqa: E402
import _report_gen as rg  # noqa: E402

PARQUET_OUT = HERE / "scored_signals_10y.parquet"
IS_SCAN_JSON = HERE / "is_scan_only.json"
SUMMARY_OUT = HERE / "summary.json"
REPORT_OUT = HERE / "report.md"

FACTOR_SPECS: list[tuple[str, str, str]] = [
    # Axis 1: Price-Volume & Two-Leg Geometry
    ("ret1_t", "Axis1_PriceVol", "cont"),
    ("gap_t1", "Axis1_PriceVol", "cont"),
    ("cum_drop_2d", "Axis1_PriceVol", "cont"),
    ("vol_prev_ratio", "Axis1_PriceVol", "cont"),
    ("vol_ma5_ratio", "Axis1_PriceVol", "cont"),
    ("vol_ma20_ratio", "Axis1_PriceVol", "cont"),
    ("amt_ma5_ratio", "Axis1_PriceVol", "cont"),
    ("amt_ma20_ratio", "Axis1_PriceVol", "cont"),
    ("upper_shadow_t", "Axis1_PriceVol", "cont"),
    ("lower_shadow_t", "Axis1_PriceVol", "cont"),
    ("body_ret_t", "Axis1_PriceVol", "cont"),
    ("clv_t", "Axis1_PriceVol", "cont"),
    ("amp_t", "Axis1_PriceVol", "cont"),
    ("dist_ma5_t", "Axis1_PriceVol", "cont"),
    ("dist_ma5_t1o", "Axis1_PriceVol", "cont"),
    ("dist_ma10_t", "Axis1_PriceVol", "cont"),
    ("dist_ma10_t1o", "Axis1_PriceVol", "cont"),
    ("dist_ma20_t1o", "Axis1_PriceVol", "cont"),
    ("pos60", "Axis1_PriceVol", "cont"),
    ("pos180", "Axis1_PriceVol", "cont"),
    ("hr10_pit_t", "Axis1_PriceVol", "cont"),
    ("hr10_pit_t1o", "Axis1_PriceVol", "cont"),
    ("r20_pre", "Axis1_PriceVol", "cont"),
    ("ret1_t_m1", "Axis1_PriceVol", "cont"),
    # Axis 2: Chips, Elasticity & Fundamentals
    ("is_20cm", "Axis2_ChipElast", "binary"),
    ("pre_zt_flag", "Axis2_ChipElast", "binary"),
    ("r3_pre", "Axis2_ChipElast", "cont"),
    ("zt_cnt_3d", "Axis2_ChipElast", "cont"),
    ("has_ow_123", "Axis2_ChipElast", "binary"),
    ("log_fmv", "Axis2_ChipElast", "cont"),
    ("log_real_fmv", "Axis2_ChipElast", "cont"),
    ("log_amt_t", "Axis2_ChipElast", "cont"),
    ("amt20_yi", "Axis2_ChipElast", "cont"),
    ("turn_t", "Axis2_ChipElast", "cont"),
    ("turn_shrink_prev", "Axis2_ChipElast", "cont"),
    ("turn_shrink_ma5", "Axis2_ChipElast", "cont"),
    ("zt_cnt_60", "Axis2_ChipElast", "cont"),
    ("close_raw_t", "Axis2_ChipElast", "cont"),
    ("ep_ttm_pit", "Axis2_ChipElast", "cont"),
    ("pbMRQ_pit", "Axis2_ChipElast", "cont"),
    ("is_loss_pit", "Axis2_ChipElast", "binary"),
    ("fund_hold_pct", "Axis2_ChipElast", "cont"),
    ("fund_cnt_qoq", "Axis2_ChipElast", "cont"),
    ("top50_pm_cnt", "Axis2_ChipElast", "cont"),
    ("top50_pm_wt_sum", "Axis2_ChipElast", "cont"),
    ("margin_rzyezb", "Axis2_ChipElast", "cont"),
    ("margin_rzjme_5d_ratio", "Axis2_ChipElast", "cont"),
    ("margin_rzye_chg5d", "Axis2_ChipElast", "cont"),
    ("earn_pre_pos_60d", "Axis2_ChipElast", "binary"),
    ("earn_pre_neg_60d", "Axis2_ChipElast", "binary"),
    ("mainop_max_rev_pct", "Axis2_ChipElast", "cont"),
    # Axis 3: Theme, Micro Tape, Sentiment & Veto
    ("kpl_burst_best_rk", "Axis3_ThemeVeto", "cont"),
    ("kpl_burst_plate_cnt", "Axis3_ThemeVeto", "cont"),
    ("kpl_burst_is_rk1", "Axis3_ThemeVeto", "binary"),
    ("kpl_burst_is_rk2_3", "Axis3_ThemeVeto", "binary"),
    ("kpl_burst_zt_leader", "Axis3_ThemeVeto", "binary"),
    ("kpl_t_best_rk", "Axis3_ThemeVeto", "cont"),
    ("sw2_rk20", "Axis3_ThemeVeto", "cont"),
    ("double_hot_crowd", "Axis3_ThemeVeto", "binary"),
    ("rel_sw2_ret_t", "Axis3_ThemeVeto", "cont"),
    ("intra_sw2_r5_pct", "Axis3_ThemeVeto", "cont"),
    ("flash_heat_z60", "Axis3_ThemeVeto", "cont"),
    ("flash_inst_lead_z", "Axis3_ThemeVeto", "cont"),
    ("flash_retail_lag_z", "Axis3_ThemeVeto", "cont"),
    ("flash_inst_minus_retail", "Axis3_ThemeVeto", "cont"),
    ("broker_cov_60d", "Axis3_ThemeVeto", "cont"),
    ("has_tox_90d", "Axis3_ThemeVeto", "binary"),
    ("has_reg_10d", "Axis3_ThemeVeto", "binary"),
    ("has_veto_t1", "Axis3_ThemeVeto", "binary"),
    ("xq_heat_ratio_t", "Axis3_ThemeVeto", "cont"),
    ("xq_2d_cnt", "Axis3_ThemeVeto", "cont"),
    ("gb_heat_ratio_t", "Axis3_ThemeVeto", "cont"),
    ("zt_pre_seal_mins", "Axis3_ThemeVeto", "cont"),
    ("zt_pre_seal_amt_ratio", "Axis3_ThemeVeto", "cont"),
    ("zt_pre_open_cnt", "Axis3_ThemeVeto", "cont"),
    ("mkt_ew_ret_t", "Axis3_MarketCtx", "cont"),
    ("mkt_nuke_cnt_t", "Axis3_MarketCtx", "cont"),
    ("mkt_zt_tot_tm1", "Axis3_MarketCtx", "cont"),
    ("t1_mkt_gap_med", "Axis3_MarketCtx", "cont"),
]


def inspect_nonlinear_buckets_is(df_is: pd.DataFrame, target: str) -> dict[str, Any]:
    """Check non-linear / bell-shaped / categorical buckets strictly on IS (2021-2023)."""
    s = df_is.dropna(subset=[target]).copy()
    out: dict[str, Any] = {}

    def _agg(mask_dict: dict[str, pd.Series]) -> dict[str, Any]:
        res = {}
        for k, m in mask_dict.items():
            sub = s[m]
            res[k] = {
                "n": int(len(sub)),
                "days": int(sub["date"].nunique()),
                "mean_pct": round(float(sub[target].mean()) * 100, 3) if len(sub) else None,
                "wr_pct": round(float((sub[target] > 0).mean()) * 100, 1) if len(sub) else None,
            }
        return res

    out["gap_t1_buckets"] = _agg({
        "<-7%": s["gap_t1"] < -0.07,
        "[-7%,-5%)": (s["gap_t1"] >= -0.07) & (s["gap_t1"] < -0.05),
        "[-5%,-3%)": (s["gap_t1"] >= -0.05) & (s["gap_t1"] < -0.03),
        "[-3%,-1%)": (s["gap_t1"] >= -0.03) & (s["gap_t1"] < -0.01),
        "[-1%,-0.5%]": s["gap_t1"] >= -0.01,
    })
    out["pos60_buckets"] = _agg({
        "<0.25": s["pos60"] < 0.25,
        "[0.25,0.50)": (s["pos60"] >= 0.25) & (s["pos60"] < 0.50),
        "[0.50,0.75)": (s["pos60"] >= 0.50) & (s["pos60"] < 0.75),
        ">=0.75": s["pos60"] >= 0.75,
    })
    out["pos180_buckets"] = _agg({
        "<0.25": s["pos180"] < 0.25,
        "[0.25,0.50)": (s["pos180"] >= 0.25) & (s["pos180"] < 0.50),
        "[0.50,0.75)": (s["pos180"] >= 0.50) & (s["pos180"] < 0.75),
        ">=0.75": s["pos180"] >= 0.75,
    })
    out["pre_strength_buckets"] = _agg({
        "PoolA_ZT_1B": (s["pre_zt_flag"] == 1) & (s["zt_cnt_3d"] == 1),
        "PoolA_ZT_2B+": (s["pre_zt_flag"] == 1) & (s["zt_cnt_3d"] >= 2),
        "PoolB_5_10": (s["pre_zt_flag"] == 0) & (s["r3_pre"] >= 0.05) & (s["r3_pre"] < 0.10),
        "PoolB_10_15": (s["pre_zt_flag"] == 0) & (s["r3_pre"] >= 0.10) & (s["r3_pre"] <= 0.15),
        "PoolB_15+": (s["pre_zt_flag"] == 0) & (s["r3_pre"] > 0.15),
    })
    out["kpl_burst_buckets"] = _agg({
        "Rank1": s["kpl_burst_best_rk"] == 1,
        "Rank2_3": (s["kpl_burst_best_rk"] >= 2) & (s["kpl_burst_best_rk"] <= 3),
        "Rank4_8": (s["kpl_burst_best_rk"] >= 4) & (s["kpl_burst_best_rk"] <= 8),
        "Rank9+_or_None": s["kpl_burst_best_rk"] >= 9,
    })
    out["fmv_buckets"] = _agg({
        "<30yi": s["float_mv_yi"] < 30,
        "[30,80)yi": (s["float_mv_yi"] >= 30) & (s["float_mv_yi"] < 80),
        "[80,200)yi": (s["float_mv_yi"] >= 80) & (s["float_mv_yi"] < 200),
        ">=200yi": s["float_mv_yi"] >= 200,
    })
    out["turn_buckets"] = _agg({
        "<3%": s["turn_t"] < 0.03,
        "[3%,8%)": (s["turn_t"] >= 0.03) & (s["turn_t"] < 0.08),
        "[8%,15%)": (s["turn_t"] >= 0.08) & (s["turn_t"] < 0.15),
        ">=15%": s["turn_t"] >= 0.15,
    })
    out["hr10_buckets"] = _agg({
        "<0.20": s["hr10_pit_t1o"] < 0.20,
        "[0.20,0.40)": (s["hr10_pit_t1o"] >= 0.20) & (s["hr10_pit_t1o"] < 0.40),
        ">=0.40": s["hr10_pit_t1o"] >= 0.40,
    })
    out["xq_heat_buckets"] = _agg({
        "0_posts": s["xq_2d_cnt"] == 0,
        "1-2_posts": (s["xq_2d_cnt"] >= 1) & (s["xq_2d_cnt"] <= 2),
        ">=3_posts": s["xq_2d_cnt"] >= 3,
    })
    return out


def compute_locked_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply strictly IS-selected integer scorecards (<= 6 orthogonal factors + guardrails).
    Rank tiebreak: deeper two-leg drop (-cum_drop_2d) + tiny amt_ma20_ratio.
    """
    x = df.copy()

    # SC1_PurePV_10Y: 10-year pure price-volume + SW2 + Top50PM (usable 2016-2026)
    sc1 = (
        np.where(x["pos180"] >= 0.75, 2, 0)
        + np.where(x["lower_shadow_t"] < 0.15, 2, np.where(x["lower_shadow_t"] < 0.30, 1, np.where(x["lower_shadow_t"] >= 0.35, -1, 0)))
        + np.where((x["gap_t1"] >= -0.055) & (x["gap_t1"] < -0.025), 2, np.where((x["gap_t1"] >= -0.025) & (x["gap_t1"] < -0.010), 1, 0))
        + np.where(x["cum_drop_2d"] <= -0.055, 2, np.where(x["cum_drop_2d"] <= -0.035, 1, 0))
        + np.where(x["sw2_rk20"] <= 15, 2, np.where(x["sw2_rk20"] <= 35, 1, 0))
        + np.where(x["turn_t"] >= 0.03, 1, -2)
        + np.where(x["top50_pm_cnt"] == 0, 1, 0)
        + np.where(x["has_ow_123"] == 1, -3, 0)
        + np.where(x["hr10_pit_t1o"] < 0.20, -5, 0)
    )

    # SC2_KPL_8Y: 8.7-year price-volume + KPL mainline (usable 2018-04..2026)
    sc2 = (
        np.where(x["pos180"] >= 0.75, 2, 0)
        + np.where(x["lower_shadow_t"] < 0.15, 2, np.where(x["lower_shadow_t"] < 0.30, 1, np.where(x["lower_shadow_t"] >= 0.35, -1, 0)))
        + np.where((x["gap_t1"] >= -0.055) & (x["gap_t1"] < -0.025), 2, np.where((x["gap_t1"] >= -0.025) & (x["gap_t1"] < -0.010), 1, 0))
        + np.where(x["cum_drop_2d"] <= -0.055, 2, np.where(x["cum_drop_2d"] <= -0.035, 1, 0))
        + np.where(x["sw2_rk20"] <= 15, 1, 0)
        + np.where((x["kpl_burst_best_rk"] >= 1) & (x["kpl_burst_best_rk"] <= 3), 2, np.where(x["kpl_burst_best_rk"] <= 8, 1, 0))
        + np.where(x["turn_t"] >= 0.03, 1, -2)
        + np.where(x["has_ow_123"] == 1, -3, 0)
        + np.where(x["hr10_pit_t1o"] < 0.20, -5, 0)
    )

    # SC3_Full_5Y: 5-year full multi-source (PV + KPL + Anti-Inst + Guba Heat, usable 2021-2026)
    sc3_base = (
        np.where(x["pos180"] >= 0.75, 2, 0)
        + np.where(x["lower_shadow_t"] < 0.15, 2, np.where(x["lower_shadow_t"] < 0.30, 1, np.where(x["lower_shadow_t"] >= 0.35, -1, 0)))
        + np.where((x["gap_t1"] >= -0.055) & (x["gap_t1"] < -0.025), 2, np.where((x["gap_t1"] >= -0.025) & (x["gap_t1"] < -0.010), 1, 0))
        + np.where(x["sw2_rk20"] <= 15, 1, 0)
        + np.where((x["kpl_burst_best_rk"] >= 1) & (x["kpl_burst_best_rk"] <= 3), 2, np.where(x["kpl_burst_best_rk"] <= 8, 1, 0))
        + np.where(x["fund_hold_pct"] < 1.0, 2, np.where(x["fund_hold_pct"] >= 5.0, -1, 0))
        + np.where(x["turn_t"] < 0.03, -2, 0)
        + np.where(x["gb_heat_ratio_t"] >= 1.5, 2, np.where(x["gb_heat_ratio_t"] >= 0.8, 1, 0))
        + np.where(x["cum_drop_2d"] <= -0.055, 1, 0)
        + np.where(x["has_ow_123"] == 1, -3, 0)
        + np.where(x["hr10_pit_t1o"] < 0.20, -5, 0)
    )
    sc3_veto = sc3_base + np.where(x["has_veto_t1"] == 1, -3, 0)

    # SC4_SameSign_10Y & SC5_SameSign_KPL_8Y: sensitivity test using ONLY cross-period same-sign dayIC factors
    sc4 = (
        np.where(x["cum_drop_2d"] > -0.060, 2, np.where(x["cum_drop_2d"] > -0.085, 1, 0))
        + np.where(x["margin_rzye_chg5d"] < 0.0, 2, np.where(x["margin_rzye_chg5d"] >= 0.03, -1, 0))
        + np.where(x["top50_pm_cnt"] == 0, 1, 0)
        + np.where(x["pos60"] >= 0.50, 1, 0)
        + np.where(x["turn_t"] >= 0.03, 1, -2)
        + np.where(x["has_ow_123"] == 1, -3, 0)
        + np.where(x["hr10_pit_t1o"] < 0.20, -5, 0)
    )
    sc5 = sc4 + (
        np.where(x["kpl_burst_is_rk2_3"] == 1, 2, np.where(x["kpl_burst_is_rk1"] == 1, -1, 0))
        + np.where(x["xq_2d_cnt"] >= 3, -2, 0)
    )

    # Deterministic tie-break encoded into *_rank (integer score + 1e-3*(-cum_drop_2d) for IS-locked; +cum_drop_2d for SC4/SC5)
    tie = 1e-3 * np.clip(-x["cum_drop_2d"].fillna(0.0), 0.0, 0.30)
    tie_shallow = 1e-3 * np.clip(x["cum_drop_2d"].fillna(-0.1), -0.30, 0.0)
    x["sc1_pv_int"] = sc1.astype(int)
    x["sc2_kpl_int"] = sc2.astype(int)
    x["sc3_5y_int"] = sc3_base.astype(int)
    x["sc3_5y_veto_int"] = sc3_veto.astype(int)
    x["sc4_samesign_int"] = sc4.astype(int)
    x["sc5_samesign_kpl_int"] = sc5.astype(int)

    x["sc1_pv_rank"] = x["sc1_pv_int"] + tie
    x["sc2_kpl_rank"] = x["sc2_kpl_int"] + tie
    x["sc3_5y_rank"] = x["sc3_5y_int"] + tie
    x["sc3_5y_veto_rank"] = x["sc3_5y_veto_int"] + tie
    x["sc4_samesign_rank"] = x["sc4_samesign_int"] + tie_shallow
    x["sc5_samesign_kpl_rank"] = x["sc5_samesign_kpl_int"] + tie_shallow
    return x


def cross_period_factor_stability(df_wide: pd.DataFrame, target: str = "e3_tp5_ztr") -> list[dict[str, Any]]:
    """Audit cross-period same-sign consistency across PRE, IS, and OOS_ex924 for key factors."""
    sub = df_wide.dropna(subset=[target]).copy()
    p_masks = {
        "PRE_16_20": (sub["date"] >= "2016-01-01") & (sub["date"] <= "2020-12-31"),
        "PRE_18_20": (sub["date"] >= "2018-04-03") & (sub["date"] <= "2020-12-31"),
        "IS_21_23": (sub["date"] >= "2021-01-01") & (sub["date"] <= "2023-12-31"),
        "OOS_ex924": (sub["date"] >= "2024-01-01") & (sub["date"] <= "2026-11-30") & ~((sub["date"] >= "2024-09-24") & (sub["date"] <= "2024-11-15")),
        "REC_25_26": (sub["date"] >= "2025-01-01") & (sub["date"] <= "2026-11-30"),
    }
    audit_factors = [
        ("pos180", "PRE_16_20"),
        ("lower_shadow_t", "PRE_16_20"),
        ("gap_t1", "PRE_16_20"),
        ("cum_drop_2d", "PRE_16_20"),
        ("ret1_t", "PRE_16_20"),
        ("sw2_rk20", "PRE_16_20"),
        ("turn_t", "PRE_16_20"),
        ("top50_pm_cnt", "PRE_16_20"),
        ("has_ow_123", "PRE_16_20"),
        ("hr10_pit_t1o", "PRE_16_20"),
        ("pre_zt_flag", "PRE_16_20"),
        ("is_20cm", "PRE_16_20"),
        ("kpl_burst_best_rk", "PRE_18_20"),
        ("kpl_burst_is_rk1", "PRE_18_20"),
        ("kpl_burst_is_rk2_3", "PRE_18_20"),
        ("double_hot_crowd", "PRE_18_20"),
        ("fund_hold_pct", "PRE_16_20"),
        ("gb_heat_ratio_t", "IS_21_23"),
        ("xq_2d_cnt", "IS_21_23"),
        ("has_veto_t1", "IS_21_23"),
        ("zt_pre_seal_mins", "IS_21_23"),
        ("mkt_ew_ret_t", "PRE_16_20"),
    ]
    rows = []
    for f, pre_key in audit_factors:
        rec: dict[str, Any] = {"factor": f, "pre_window": pre_key}
        for pk in (pre_key, "IS_21_23", "OOS_ex924", "REC_25_26"):
            ss = sub[p_masks[pk]].dropna(subset=[f])
            if len(ss) < 20 or ss[f].nunique() < 2:
                rec[pk] = {"n": int(len(ss)), "ic_pool": None, "day_ic": None}
                continue
            ic_p, _ = stats.spearmanr(ss[f], ss[target])
            dics = []
            for _, g in ss.groupby("date"):
                if len(g) >= 5 and g[f].nunique() >= 2:
                    ric, _ = stats.spearmanr(g[f], g[target])
                    if np.isfinite(ric):
                        dics.append(float(ric))
            rec[pk] = {
                "n": int(len(ss)),
                "ic_pool": round(float(ic_p), 4) if np.isfinite(ic_p) else 0.0,
                "day_ic": round(float(np.mean(dics)), 4) if dics else None,
            }
        # Check same sign on day_ic across PRE, IS, OOS_ex924
        d_is = rec["IS_21_23"].get("day_ic")
        d_oos = rec["OOS_ex924"].get("day_ic")
        d_pre = rec[pre_key].get("day_ic")
        if d_is is not None and d_oos is not None and d_pre is not None:
            same_all = (d_pre * d_is > 0) and (d_is * d_oos > 0)
            same_is_oos = (d_is * d_oos > 0)
        elif d_is is not None and d_oos is not None:
            same_all = (d_is * d_oos > 0)
            same_is_oos = same_all
        else:
            same_all, same_is_oos = False, False
        rec["same_sign_all"] = bool(same_all)
        rec["same_sign_is_oos"] = bool(same_is_oos)
        rows.append(rec)
    return rows


def run_is_scan() -> None:
    d = db.load_base_10y()
    df, meta = db.build_unified_mother_pool(d)
    df.to_parquet(PARQUET_OUT, index=False)
    print(f"[IS Scan] Saved raw base pool to {PARQUET_OUT} ({len(df)} rows)")

    df_is_wide = df[(df["in_cal_wide"] == 1) & (df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    scan_wide_e2 = eu.scan_factors_is_only(df_is_wide, FACTOR_SPECS, target_col="e2_t2c")
    scan_wide_tp5 = eu.scan_factors_is_only(df_is_wide, FACTOR_SPECS, target_col="e3_tp5_ztr")
    scan_wide_t3c = eu.scan_factors_is_only(df_is_wide, FACTOR_SPECS, target_col="e4_t3c")
    nl_wide_e2 = inspect_nonlinear_buckets_is(df_is_wide, "e2_t2c")
    nl_wide_tp5 = inspect_nonlinear_buckets_is(df_is_wide, "e3_tp5_ztr")
    IS_SCAN_JSON.write_text(
        json.dumps(
            {
                "meta": meta,
                "scan_wide_e2": scan_wide_e2,
                "scan_wide_tp5": scan_wide_tp5,
                "scan_wide_t3c": scan_wide_t3c,
                "nl_wide_e2": nl_wide_e2,
                "nl_wide_tp5": nl_wide_tp5,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_full_validation() -> None:
    t0 = time.time()
    d = db.load_base_10y()
    if PARQUET_OUT.exists():
        df = pd.read_parquet(PARQUET_OUT)
        print(f"[Full] Loaded cached {PARQUET_OUT.name} ({len(df)} rows)")
    else:
        df, _ = db.build_unified_mother_pool(d)

    df = compute_locked_scorecards(df)
    df.to_parquet(PARQUET_OUT, index=False)

    dates = d["dates"]
    csi300_c = d["csi300_c"]

    df_wide = df[df["in_cal_wide"] == 1].copy()
    df_mid = df[df["in_cal_mid"] == 1].copy()
    df_sharp = df[(df["in_cal_wide"] == 1) & (df["mkt_ew_ret_t"] < -0.005)].copy()

    # Run IS scan JSON if not present
    if not IS_SCAN_JSON.exists():
        df_is_wide = df_wide[(df_wide["date"] >= "2021-01-01") & (df_wide["date"] <= "2023-12-31")].copy()
        scan_wide_tp5 = eu.scan_factors_is_only(df_is_wide, FACTOR_SPECS, target_col="e3_tp5_ztr")
        scan_wide_e2 = eu.scan_factors_is_only(df_is_wide, FACTOR_SPECS, target_col="e2_t2c")
        nl_wide_tp5 = inspect_nonlinear_buckets_is(df_is_wide, "e3_tp5_ztr")
        is_scan_obj = {"scan_wide_tp5": scan_wide_tp5, "scan_wide_e2": scan_wide_e2, "nl_wide_tp5": nl_wide_tp5}
    else:
        is_scan_obj = json.loads(IS_SCAN_JSON.read_text(encoding="utf-8"))

    # Cross-period factor stability
    stability_tp5 = cross_period_factor_stability(df_wide, "e3_tp5_ztr")
    stability_e2 = cross_period_factor_stability(df_wide, "e2_t2c")

    # D15 evaluation matrix across calendars, models, topk, exits, min_scores
    d15_results: dict[str, Any] = {}
    configs = [
        ("CalMid_64d", df_mid),
        ("CalWide_111d", df_wide),
        ("CalWide_SharpDiv", df_sharp),
    ]
    models = [
        ("SC1_PurePV_10Y", "sc1_pv_rank", "sc1_pv_int", eu.PERIODS_10Y, [None, 7]),
        ("SC2_KPL_8Y", "sc2_kpl_rank", "sc2_kpl_int", eu.PERIODS_5Y_KPL, [None, 7]),
        ("SC3_Full_5Y_NoVeto", "sc3_5y_rank", "sc3_5y_int", eu.PERIODS_5Y_STRICT, [None, 7]),
        ("SC3_Full_5Y_WithVeto", "sc3_5y_veto_rank", "sc3_5y_veto_int", eu.PERIODS_5Y_STRICT, [None, 7]),
        ("SC4_SameSign_10Y_Diag", "sc4_samesign_rank", "sc4_samesign_int", eu.PERIODS_10Y, [None]),
        ("SC5_SameSign_KPL_8Y_Diag", "sc5_samesign_kpl_rank", "sc5_samesign_kpl_int", eu.PERIODS_5Y_KPL, [None]),
    ]
    exits = [
        ("e3_tp5_ztr", "ex_tp5_ztr"),
        ("e3_tp7_ztr", "ex_tp7_ztr"),
        ("e2_t2c", "ex_t2c"),
    ]

    for cal_name, sub_cal in configs:
        d15_results[cal_name] = {}
        # Also evaluate unfiltered mother pool baseline (equal weight all candidates)
        d15_results[cal_name]["MotherPool_AllEW"] = {}
        for ret_col, ex_col in exits:
            d15_results[cal_name]["MotherPool_AllEW"][ret_col] = eu.compute_d15_metrics(
                sub_cal, ret_col, ex_col, "amt_ma20_ratio", dates, csi300_c, eu.PERIODS_10Y, topk=999
            )
        for mname, rk_col, int_col, pdict, min_scs in models:
            d15_results[cal_name][mname] = {}
            for ms in min_scs:
                ms_lbl = f"min_{ms}" if ms is not None else "all"
                sub_m = sub_cal if ms is None else sub_cal[sub_cal[int_col] >= ms]
                d15_results[cal_name][mname][ms_lbl] = {}
                for ret_col, ex_col in exits:
                    d15_results[cal_name][mname][ms_lbl][ret_col] = {}
                    for topk in (1, 2, 3):
                        d15_results[cal_name][mname][ms_lbl][ret_col][f"Top{topk}"] = eu.compute_d15_metrics(
                            sub_m, ret_col, ex_col, rk_col, dates, csi300_c, pdict, topk=topk
                        )

    # Check live incomplete day (2026-12-01 -> 2026-12-02)
    live_rows = df[df["is_live_incomplete"] == 1].sort_values("sc3_5y_rank", ascending=False)
    live_summary = []
    if not live_rows.empty:
        for r in live_rows.head(10).itertuples(index=False):
            live_summary.append({
                "date": r.date,
                "buy_date": r.buy_date,
                "ticker": r.ticker,
                "ret1_t_pct": round(r.ret1_t * 100, 2),
                "gap_t1_pct": round(r.gap_t1 * 100, 2),
                "t1_intra_pct": round(r.t1_intra * 100, 2) if np.isfinite(r.t1_intra) else None,
                "sc1_pv_int": int(r.sc1_pv_int),
                "sc3_5y_int": int(r.sc3_5y_int),
                "pos180": round(r.pos180, 3),
                "lower_shadow_t": round(r.lower_shadow_t, 3),
                "kpl_burst_best_rk": int(r.kpl_burst_best_rk),
                "sw2_name": r.sw2_name,
            })

    summary_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_rows": int(len(df)),
        "cal_mid_days": int(df_mid["date"].nunique()),
        "cal_wide_days": int(df_wide["date"].nunique()),
        "cal_sharp_days": int(df_sharp["date"].nunique()),
        "is_factor_scan_top25_tp5": is_scan_obj["scan_wide_tp5"]["factors"][:25],
        "is_collinear_clusters": is_scan_obj["scan_wide_tp5"]["collinear_clusters_gt070"],
        "cross_period_stability_tp5": stability_tp5,
        "cross_period_stability_e2": stability_e2,
        "d15_results": d15_results,
        "live_20261201_top10": live_summary,
    }
    SUMMARY_OUT.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_OUT.write_text(rg.build_report_md(summary_payload), encoding="utf-8")
    print(f"[Full Done] Saved summary.json, report.md & scored_signals_10y.parquet in {time.time()-t0:.1f}s.")

    # Print concise double-blind headline summary for inspection
    print("\n=== DOUBLE-BLIND VALIDATION HEADLINES (e3_tp5_ztr | 80 bps | Top1 & Top3) ===")
    for cal_name in ("CalMid_64d", "CalWide_111d", "CalWide_SharpDiv"):
        print(f"\n>>> {cal_name} <<<")
        for mname, _, _, pdict, _ in models:
            for topk in ("Top1", "Top3"):
                res_p = d15_results[cal_name][mname]["all"]["e3_tp5_ztr"][topk]
                parts = []
                for pk in pdict.keys():
                    if pk.startswith("ALL_"):
                        continue
                    v = res_p[pk]
                    if v.get("days", 0) == 0:
                        parts.append(f"{pk}=0")
                    else:
                        c80 = v["costs"]["80bps"]
                        parts.append(
                            f"{pk}:d={v['days']} g={v['gross_ew_mean_pct']:+.2f}% net80={c80['ew_day_mean_pct']:+.2f}% "
                            f"ew={c80['ew_mult']:.2f}x(ex3={c80['ew_ex3_mult']:.2f}) s1={c80['seq_top1_mult']:.2f}x(csi={v['csi300_mult']:.2f})"
                        )
                print(f"  {mname:21s} {topk}: " + " | ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["is_scan", "full"], default="full")
    args = parser.parse_args()
    if args.stage == "is_scan":
        run_is_scan()
    else:
        run_full_validation()


if __name__ == "__main__":
    main()
