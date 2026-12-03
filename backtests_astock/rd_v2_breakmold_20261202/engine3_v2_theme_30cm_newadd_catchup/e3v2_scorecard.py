#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_scorecard.py
Weighted 0-100 multi-pillar scorecards (strictly calibrated on IS 2021-2023 orthogonal factors),
IS-to-OOS monotonicity verifier, and Top-1 / Top-2 slot evaluation for Engine 3 V2.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from e3v2_eval import EX924_HI, EX924_LO, PERIODS_8Y, PERIODS_30CM, _idx_period_mult, _plr


SCORECARD_DEFS: dict[str, dict[str, Any]] = {
    "SC_A_30CM": {
        "base": 40,
        "pillars": [
            "P1_DragonHighPressure(+0..+19): drag_streak>=5(+8)/4(+5)/3(+2), hr10<=15(+8)/<=25(+4), wave2|yizi(+3)",
            "P2_ThemeEchelonPeer(-5..+14): echelon>=4(+6)/3(+3), bj_peer_up(+5), hot_streak>=3(+3), rk5<0.78(-5)",
            "P3_LagLowChip(-12..+15): lag_th5<=-8%(+7)/<=-3%(+4)/>+4%(-7), r5<3%(+4), pos60<=0.50(+4)/>0.75(-5)",
            "P4_MicroCap(-8..+6): fmv<12(+6)/<20(+3)/>=35(-8)",
            "P5_NewAddVolume(-5..+8): newadd20|mainop20(+4), vol_ma20>=1.8&clv>=0.65(+4), upsh>=0.40(-5)",
            "P6_RegimeAntiOverheat(-8..+2): bj_r5>=10%(-8), zt_dt>=15(+2)",
        ],
    },
    "SC_B_20CM": {
        "base": 42,
        "pillars": [
            "P1_ThemeSurge(-7..+16): th_ew_r1>=2.5%(+8)/1.5%(+5)/0.5%(+2)/<0(-7), sw2_r1>=2.5%(+4), hot_streak>=3(+4)/2(+2)",
            "P2_DragonSwitch(0..+11): hr10<=20(+5)/<=30(+2), wave2(+3), drag_streak>=4(+3)",
            "P3_StagAntiBull(-12..+10): r10_prev<-3%(+5)/<3%(+2)/>=10%(-6), ~ma_bull&pos60<=0.55(+5)/<=0.70(+2), ma_bull(-6)",
            "P4_EfficiencyAntiCrowd(-12..+10): ret_per_turn*clv>=0.012(+6)/0.006(+3), clv>=0.80(+4)/0.65(+2), upsh>=0.35(-5), turn>=11%|amt>=2.9e(-7)",
            "P5_SmallCapNewAdd(-5..+9): fmv<=30(+5)/<=55(+2)/>75(-5), newadd20|th_org_3d>=1.5e(+4)",
            "P6_MarketFlow(-5..+6): mkt_amt_5v20>=1.05(+3), mkt_ew_r1>=0.8%(+3), bj_r20>=10%(-5)",
        ],
    },
    "SC_C1_KPL": {
        "base": 55,
        "pillars": [
            "P1_ThemeAccel(-6..+12): zt_accel>=1.35(+6), th_ew_r1>=1.2%(+6), top5_20d>=4(-6)",
            "P2_AntiLhasa(-12..+6): inst_vs_lhasa>=-5000(+6), lhasa_3d>=40(-8), retail_lag_z>=1.5(-4)",
            "P3_PreStagOldStock(-6..+10): r10_prev<10%(+5), lag_th10>=9%(-6), old_cold_new_theme(+5)",
            "P4_TurnSweetSize(-8..+8): turn_2_12%(+5), turn>=12%(-8), fmv<35(+3)",
        ],
    },
    "SC_C2_IR": {
        "base": 55,
        "pillars": [
            "P1_ThemeSW2(-4..+12): sw2_r5>=1.8%(+6), th_ew_r5>=2%(+6), th_ew_r5<-2%(-4)",
            "P2_SmallCapAntiMargin(-10..+10): fmv<35(+6)/<60(+4), tot_mv>=75(-6), rzye>=1.2y(-4)",
            "P3_CompressLaunch(-6..+12): vol_compress>=1.0(+4), turn_surge>=1.2(+4), ret_turn_clv>=0.002(+4), reb60>=25%(-6)",
            "P4_InstEarlyRegime(-4..+8): early_inst(+5), zt_20_30>=7(+3), inst_3layer>=0.65&pos60>0.7(-4)",
        ],
    },
}


def compute_sc_a_30cm(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    p1 = (
        np.where(x["d2_drag_streak"] >= 5, 8, np.where(x["d2_drag_streak"] >= 4, 5, np.where(x["d2_drag_streak"] >= 3, 2, 0)))
        + np.where(x["d2_drag_min_hr10"] <= 15.0, 8, np.where(x["d2_drag_min_hr10"] <= 25.0, 4, 0))
        + np.where((x["d2_drag_wave2"] > 0.5) | (x["d2_drag_yizi"] > 0.5), 3, 0)
    )
    p2 = (
        np.where(x["d1_th_echelon_depth"] >= 4, 6, np.where(x["d1_th_echelon_depth"] >= 3, 3, 0))
        + np.where(x["d1_th_bj_peer_up"] > 0.5, 5, 0)
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_rk_r5"] < 0.78, -5, 0))
    )
    p3 = (
        np.where(x["d3_lag_vs_th5"] <= -0.08, 7, np.where(x["d3_lag_vs_th5"] <= -0.03, 4, np.where(x["d3_lag_vs_th5"] > 0.04, -7, 0)))
        + np.where(x["d3_r5_prev"] < 0.03, 4, 0)
        + np.where(x["d3_pos60"] <= 0.50, 4, np.where(x["d3_pos60"] > 0.75, -5, 0))
    )
    p4 = np.where(x["d4_fmv_yi"] < 12.0, 6, np.where(x["d4_fmv_yi"] < 20.0, 3, np.where(x["d4_fmv_yi"] >= 35.0, -8, 0)))
    p5 = (
        np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d5_mainop_ge20"] > 0.5), 4, 0)
        + np.where((x["d3_vol_ma20_ratio"] >= 1.8) & (x["d3_clv"] >= 0.65), 4, 0)
        + np.where(x["d3_upper_shadow"] >= 0.40, -5, 0)
    )
    p6 = np.where(x["d8_bj_ew_r5"] >= 0.10, -8, 0) + np.where(x["d8_mkt_zt_dt_ratio"] >= 15.0, 2, 0)
    raw_int = np.clip(40 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    tie = 0.001 * np.clip(-x["d3_lag_vs_th5"] * 5.0 + (40.0 - x["d4_fmv_yi"]) * 0.05, 0.0, 9.0)
    x["sc_int"] = raw_int
    x["score"] = raw_int.astype(float) + tie
    return x


def compute_sc_b_20cm(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    p1 = (
        np.where(x["d1_th_ew_r1"] >= 0.025, 8, np.where(x["d1_th_ew_r1"] >= 0.015, 5, np.where(x["d1_th_ew_r1"] >= 0.005, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0))))
        + np.where(x["d1_sw2_r1"] >= 0.025, 4, 0)
        + np.where(x["d1_th_hot_streak"] >= 3, 4, np.where(x["d1_th_hot_streak"] >= 2, 2, 0))
    )
    p2 = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 5, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < -0.03, 5, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 5, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
    )
    p4 = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 6, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 3, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    p5 = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d7_th_yz_org_3d"] >= 15000.0), 4, 0)
    )
    p6 = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 3, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 3, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
    )
    x["p1_theme_surge"] = p1
    x["p2_dragon_switch"] = p2
    x["p3_stag_antibull"] = p3
    x["p4_eff_anticrowd"] = p4
    x["p5_size_newadd"] = p5
    x["p6_mkt_flow"] = p6
    raw_int = np.clip(42 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    tie = 0.001 * np.clip(x["d1_th_ew_r1"] * 100.0 + x["d3_clv"], 0.0, 9.0)
    x["sc_int"] = raw_int
    x["score"] = raw_int.astype(float) + tie
    return x


def compute_sc_c1_kpl(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    p1 = (
        np.where(x["d1_th_zt_accel"] >= 1.35, 6, 0)
        + np.where(x["d1_th_ew_r1"] >= 0.012, 6, 0)
        + np.where(x["d6_top5_days_in_20d"] >= 4, -6, 0)
    )
    p2 = (
        np.where(x["d7_th_inst_vs_lhasa"] >= -5000.0, 6, 0)
        + np.where(x["d7_th_lhasa_3d"] >= 40, -8, 0)
        + np.where(x["d6_retail_lag_z"] >= 1.5, -4, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < 0.10, 5, 0)
        + np.where(x["d3_lag_vs_th10"] >= 0.09, -6, 0)
        + np.where(x["d5_old_cold_new_theme"] > 0.5, 5, 0)
    )
    p4 = (
        np.where(x["d4_turn_sweet"] > 0.5, 5, np.where(x["d4_turn_pct"] >= 12.0, -8, 0))
        + np.where(x["d4_fmv_yi"] < 35.0, 3, 0)
    )
    raw_int = np.clip(55 + p1 + p2 + p3 + p4, 0, 100).astype(int)
    tie = 0.001 * np.clip(x["d1_th_zt_accel"], 0.0, 9.0)
    x["sc_int"] = raw_int
    x["score"] = raw_int.astype(float) + tie
    return x


def compute_sc_c2_ir(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    p1 = (
        np.where(x["d1_sw2_r5"] >= 0.018, 6, 0)
        + np.where(x["d1_th_ew_r5"] >= 0.020, 6, np.where(x["d1_th_ew_r5"] < -0.02, -4, 0))
    )
    p2 = (
        np.where(x["d4_fmv_yi"] < 35.0, 6, np.where(x["d4_fmv_yi"] < 60.0, 4, 0))
        + np.where(x["d4_tot_mv_yi"] >= 75.0, -6, 0)
        + np.where(x["d7_rzye_yi"] >= 1.2, -4, 0)
    )
    p3 = (
        np.where(x["d3_vol_compress"] >= 1.0, 4, 0)
        + np.where(x["d4_turn_surge"] >= 1.2, 4, 0)
        + np.where(x["d9_ret_per_turn_x_clv"] >= 0.002, 4, 0)
        + np.where(x["d3_reb60"] >= 0.25, -6, 0)
    )
    p4 = (
        np.where(x["d6_early_inst_golden_flag"] > 0.5, 5, 0)
        + np.where(x["d8_mkt_zt_20_30"] >= 7, 3, 0)
        + np.where((x["d6_inst_ind_lead_z_3layer"] >= 0.65) & (x["d3_pos60"] > 0.70), -4, 0)
    )
    raw_int = np.clip(55 + p1 + p2 + p3 + p4, 0, 100).astype(int)
    tie = 0.001 * np.clip((80.0 - x["d4_fmv_yi"]) * 0.1, 0.0, 9.0)
    x["sc_int"] = raw_int
    x["score"] = raw_int.astype(float) + tie
    return x


def evaluate_score_monotonicity(
    df: pd.DataFrame,
    score_col: str,
    ret_col: str,
    bps: int = 50,
    bins: tuple[tuple[str, float, float], ...] = (
        ("<50", -999.0, 50.0),
        ("50-60", 50.0, 60.0),
        ("60-70", 60.0, 70.0),
        ("70-80", 70.0, 80.0),
        ("80-90", 80.0, 90.0),
        (">=90", 90.0, 999.0),
    ),
    is_lo: str = "2021-01-01",
    is_hi: str = "2023-12-31",
    oos_lo: str = "2024-01-01",
    oos_hi: str = "2026-12-01",
) -> dict[str, Any]:
    cost = bps / 10000.0
    work = df[np.isfinite(df[ret_col]) & np.isfinite(df[score_col])].copy()
    work["net"] = (1.0 + work[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0

    def _slice_stats(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"bins": [], "spearman_rho": None, "spearman_p": None, "n": 0}
        b_rows = []
        for lbl, lo, hi in bins:
            m = (sub[score_col] >= lo) & (sub[score_col] < hi)
            g = sub[m]
            if g.empty:
                b_rows.append({"bin": lbl, "n": 0, "ew_days": 0})
                continue
            ew = g.groupby("buy_ti")["net"].mean().to_numpy(float)
            raw_n = g["net"].to_numpy(float)
            b_rows.append({
                "bin": lbl,
                "n": int(len(g)),
                "ew_days": int(len(ew)),
                "gross_mean_pct": round(float(g[ret_col].mean() * 100.0), 2),
                "net_mean_pct": round(float(raw_n.mean() * 100.0), 2),
                "ew_net_mean_pct": round(float(ew.mean() * 100.0), 2),
                "wr_pct": round(float((raw_n > 0).mean() * 100.0), 1),
                "ew_wr_pct": round(float((ew > 0).mean() * 100.0), 1),
                "plr": _plr(raw_n),
            })
        rho, pval = stats.spearmanr(sub[score_col].to_numpy(float), sub["net"].to_numpy(float))
        return {
            "n": int(len(sub)),
            "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else None,
            "spearman_p": round(float(pval), 4) if np.isfinite(pval) else None,
            "bins": b_rows,
        }

    is_sub = work[(work["buy_date"] >= is_lo) & (work["buy_date"] <= is_hi)]
    oos_sub = work[
        (work["buy_date"] >= oos_lo)
        & (work["buy_date"] <= oos_hi)
        & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))
    ]
    y25_sub = work[(work["buy_date"] >= "2025-01-01") & (work["buy_date"] <= oos_hi)]

    return {
        "bps": bps,
        "IS": _slice_stats(is_sub),
        "OOS_ex924": _slice_stats(oos_sub),
        "Y25_26": _slice_stats(y25_sub),
    }


def eval_2slot_rotation(
    df: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rk_col: str,
    bps: int = 80,
    periods: list[tuple[str, str, str, bool]] = PERIODS_8Y,
) -> dict[str, Any]:
    dates, csi300_c, bj_ew_idx = d["dates"], d["csi300_c"], d["bj_ew_idx"]
    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"])].copy()
    if work.empty:
        return {"empty": True}
    cost = bps / 10000.0
    work["net"] = (1.0 + work[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
    work = work.sort_values(["buy_ti", rk_col], ascending=[True, False])

    out: dict[str, Any] = {}
    for pn, lo, hi, ex924 in periods:
        csi300_m = _idx_period_mult(dates, csi300_c, lo, hi, ex924)
        bj_m = _idx_period_mult(dates, bj_ew_idx, lo, hi, ex924)
        sub = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)].copy()
        if ex924:
            sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
        if sub.empty:
            out[pn] = {"n": 0}
            continue

        slot_free = [-1, -1]
        trades_r = []
        nav = 1.0
        nav_curve = [1.0]
        for bti, grp in sub.groupby("buy_ti", sort=True):
            bti_i = int(bti)
            free_idxs = [si for si in (0, 1) if bti_i >= slot_free[si]]
            if not free_idxs:
                continue
            take = grp.head(len(free_idxs))
            day_contrib = 0.0
            for idx_row, (_, r0) in enumerate(take.iterrows()):
                si = free_idxs[idx_row]
                slot_free[si] = int(r0[ex_col]) + 1
                nr = float(r0["net"])
                trades_r.append(nr)
                day_contrib += 0.5 * nr
            nav *= (1.0 + day_contrib)
            nav_curve.append(nav)

        arr = np.asarray(trades_r, dtype=float)
        nc = np.asarray(nav_curve, dtype=float)
        pk = np.maximum.accumulate(nc)
        mdd = float(np.max((pk - nc) / pk) * 100.0) if len(nc) else 0.0
        if len(arr) > 3:
            top3 = np.sort(arr)[-3:]
            ex3_nav = nav / float(np.prod(1.0 + 0.5 * np.maximum(top3, 0.0)))
        else:
            ex3_nav = 1.0

        out[pn] = {
            "n": int(len(arr)),
            "wr_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "mean_pct": round(float(arr.mean() * 100.0), 2) if len(arr) else 0.0,
            "plr": _plr(arr),
            "s2_mult": round(nav, 4),
            "s2_ex3_mult": round(ex3_nav, 4),
            "s2_mdd_pct": round(mdd, 2),
            "excess_csi300_pp": round((nav - csi300_m) * 100.0, 2),
            "excess_bj_pp": round((nav - bj_m) * 100.0, 2),
        }
    return out
