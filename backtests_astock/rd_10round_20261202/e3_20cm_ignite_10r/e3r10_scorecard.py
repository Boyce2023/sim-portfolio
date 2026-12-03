#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_scorecard.py
Round 5-7 locked 0-100 Orthogonal Scorecard (SC_R10_20CM) + Round 6 Ecological Regime Lights
+ Monotonicity Evaluator + 2-Slot Equal Weight MTM Evaluator.
Zero saturation: Base(36) + MaxPositive(64) == 100.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from e3r10_eval import EX924_HI, EX924_LO, calc_mdd, calc_plr, idx_period_mult

SCORECARD_DEFS: dict[str, Any] = {
    "SC_R10_20CM": {
        "base": 36,
        "max_positive": 64,
        "ceiling": 100,
        "threshold": 80,
        "pillars": [
            "P1_ThemeThrust(-11..+16): th_ew_r1>=2.5%(+7)/1.5%(+4)/0.5%(+2)/<0(-7), sw2_r1>=2.5%(+3)/<-0.5%(-4), hot_streak>=3(+3)/2(+1), th_r1_accel>=0.8%(+3)",
            "P2_DragonSwitch(0..+10): hr10<=20(+4)/<=30(+2), wave2(+3), drag_streak>=4(+3)",
            "P3_StagGeneWashout(-15..+13): r10_prev<-3%(+4)/<3%(+2)/>=10%(-6), ~ma_bull&pos60<=0.55(+4)/<=0.70(+2)|ma_bull(-6), dd120<-35%(+2), zt_cnt_60d>=1(+3), bias_ma60>=14%(-3)",
            "P4_EffAntiCrowd(-12..+9): ret_per_turn*clv>=0.012(+5)/0.006(+2), clv>=0.80(+4)/0.65(+2), upsh>=0.35(-5), turn>=11%|amt>=2.9e(-7)",
            "P5_CapValueInst(-11..+10): fmv<=30(+5)/<=55(+2)/>75(-5), newadd20|th_org_3d>=1.5e(+3), th_org_gt_cap(+2), pb>=5.5(-3), kpl_add20(-3)",
            "P6_MarketEco(-9..+6): mkt_amt_5v20>=1.05(+2), mkt_ew_r1>=0.8%(+2), mkt_zt20_30>=8|yest_zt20_wr>=0.75(+2), bj_r20>=10%(-5), mkt_zb_rate>=35%(-4)",
        ],
        "tie_breaker": "0.001 * clip((90.0 - float_mv_yi) * 0.1, 0.0, 9.0)",
        "eco_lights": [
            "L1_ChiNext_Trend: chinext_vs_ma20 > -0.04 (exempt if csi1000_dd20 <= -0.11 red-floor)",
            "L2_AntiPanic: mkt_dt_tot < 35",
            "L3_AntiBlowout: mkt_zb_rate < 0.45",
        ],
    }
}


def compute_sc_r10(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    p1 = (
        np.where(x["d1_th_ew_r1"] >= 0.025, 7, np.where(x["d1_th_ew_r1"] >= 0.015, 4, np.where(x["d1_th_ew_r1"] >= 0.005, 2, np.where(x["d1_th_ew_r1"] < 0.0, -7, 0))))
        + np.where(x["d1_sw2_r1"] >= 0.025, 3, np.where(x["d1_sw2_r1"] < -0.005, -4, 0))
        + np.where(x["d1_th_hot_streak"] >= 3, 3, np.where(x["d1_th_hot_streak"] >= 2, 1, 0))
        + np.where(x["d1_th_r1_accel"] >= 0.008, 3, 0)
    )
    p2 = (
        np.where(x["d2_drag_min_hr10"] <= 20.0, 4, np.where(x["d2_drag_min_hr10"] <= 30.0, 2, 0))
        + np.where(x["d2_drag_wave2"] > 0.5, 3, 0)
        + np.where(x["d2_drag_streak"] >= 4, 3, 0)
    )
    p3 = (
        np.where(x["d3_r10_prev"] < -0.03, 4, np.where(x["d3_r10_prev"] < 0.03, 2, np.where(x["d3_r10_prev"] >= 0.10, -6, 0)))
        + np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.55), 4, np.where((x["d3_ma_bull"] < 0.5) & (x["d3_pos60"] <= 0.70), 2, np.where(x["d3_ma_bull"] > 0.5, -6, 0)))
        + np.where(x["d4_deep_drawdown_120"] > 0.5, 2, 0)
        + np.where(x["d3_zt_cnt_60d"] >= 1.0, 3, 0)
        + np.where(x["d3_bias_ma60"] >= 0.14, -3, 0)
    )
    p4 = (
        np.where(x["d9_ret_per_turn_x_clv"] >= 0.012, 5, np.where(x["d9_ret_per_turn_x_clv"] >= 0.006, 2, 0))
        + np.where(x["d3_clv"] >= 0.80, 4, np.where(x["d3_clv"] >= 0.65, 2, 0))
        + np.where(x["d3_upper_shadow"] >= 0.35, -5, 0)
        + np.where((x["d4_turn_pct"] >= 11.0) | (x["d4_amt_wan"] >= 29000.0), -7, 0)
    )
    p5 = (
        np.where(x["d4_fmv_yi"] <= 30.0, 5, np.where(x["d4_fmv_yi"] <= 55.0, 2, np.where(x["d4_fmv_yi"] > 75.0, -5, 0)))
        + np.where((x["d5_any_newadd_20d"] > 0.5) | (x["d7_th_yz_org_3d"] >= 15000.0), 3, 0)
        + np.where(x["d7_th_org_gt_cap"] > 0.5, 2, 0)
        + np.where(x["d4_pb_mrq"] >= 5.5, -3, 0)
        + np.where(x["d5_kpl_add_20d"] > 0.5, -3, 0)
    )
    p6 = (
        np.where(x["d8_mkt_amt_5v20"] >= 1.05, 2, 0)
        + np.where(x["d8_mkt_ew_r1"] >= 0.008, 2, 0)
        + np.where((x["d8_mkt_zt_20_30"] >= 8) | (x["d8_yest_zt20_wr"] >= 0.75), 2, 0)
        + np.where(x["d8_bj_ew_r20"] >= 0.10, -5, 0)
        + np.where(x["d8_mkt_zb_rate"] >= 0.35, -4, 0)
    )
    x["p1_theme_thrust"] = p1
    x["p2_dragon_switch"] = p2
    x["p3_stag_gene"] = p3
    x["p4_eff_anticrowd"] = p4
    x["p5_cap_val_inst"] = p5
    x["p6_mkt_eco"] = p6
    raw = np.clip(36 + p1 + p2 + p3 + p4 + p5 + p6, 0, 100).astype(int)
    tie = 0.001 * np.clip((90.0 - x["d4_fmv_yi"]) * 0.1, 0.0, 9.0)
    x["sc_int"] = raw
    x["score"] = raw.astype(float) + tie
    return x


def attach_eco_flags(df: pd.DataFrame, d: dict[str, Any]) -> pd.DataFrame:
    x = df.copy()
    ti = x["sig_ti"].to_numpy(dtype=int)
    c1k_s = pd.Series(d["csi1000_c"])
    c1k_dd20 = (c1k_s / c1k_s.rolling(20, min_periods=5).max() - 1.0).fillna(0.0).to_numpy()
    x["dt_today"] = d["mkt_dt_tot"][ti]
    x["zt20_today"] = d["zt_20_cnt"][ti]
    x["c1k_dd20"] = c1k_dd20[ti]
    x["eco_pass"] = (
        ((x["d8_chinext_vs_ma20"] > -0.04) | (x["c1k_dd20"] <= -0.11))
        & (x["dt_today"] < 35)
        & (x["d8_mkt_zb_rate"] < 0.45)
    )
    return x


def eval_monotonicity_3split(
    df: pd.DataFrame,
    score_col: str,
    ret_col: str,
    bps: int = 50,
) -> dict[str, Any]:
    bins = (("<50", -999.0, 50.0), ("50-60", 50.0, 60.0), ("60-70", 60.0, 70.0), ("70-80", 70.0, 80.0), ("80-90", 80.0, 90.0), (">=90", 90.0, 999.0))
    cost = bps / 10000.0
    work = df[np.isfinite(df[ret_col]) & np.isfinite(df[score_col])].copy()
    work["net"] = (1.0 + work[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0

    def _slice(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "spearman_rho": None, "bins": []}
        b_rows = []
        for lbl, lo, hi in bins:
            g = sub[(sub[score_col] >= lo) & (sub[score_col] < hi)]
            if g.empty:
                b_rows.append({"bin": lbl, "n": 0})
                continue
            raw_n = g["net"].to_numpy(float)
            ew = g.groupby("buy_ti")["net"].mean().to_numpy(float)
            b_rows.append({
                "bin": lbl, "n": int(len(g)), "ew_days": int(len(ew)),
                "net_mean_pct": round(float(raw_n.mean() * 100.0), 2),
                "ew_net_mean_pct": round(float(ew.mean() * 100.0), 2),
                "wr_pct": round(float((raw_n > 0).mean() * 100.0), 1),
                "plr": calc_plr(raw_n),
            })
        rho, pv = stats.spearmanr(sub[score_col].to_numpy(float), sub["net"].to_numpy(float))
        return {"n": int(len(sub)), "spearman_rho": round(float(rho), 4), "spearman_p": round(float(pv), 6), "bins": b_rows}

    is_sub = work[(work["buy_date"] >= "2020-08-24") & (work["buy_date"] <= "2023-12-31")]
    val_sub = work[(work["buy_date"] >= "2024-01-01") & (work["buy_date"] <= "2025-06-30") & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))]
    vault_sub = work[(work["buy_date"] >= "2025-07-01") & (work["buy_date"] <= "2026-12-01")]
    oos_all_sub = work[(work["buy_date"] >= "2024-01-01") & (work["buy_date"] <= "2026-12-01") & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))]
    return {
        "bps": bps,
        "IS_20_23": _slice(is_sub),
        "VAL_24_25H1": _slice(val_sub),
        "VAULT_25H2_26": _slice(vault_sub),
        "OOS_ALL_24_26": _slice(oos_all_sub),
    }


def eval_2slot_mtm(
    df: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rk_col: str,
    bps: int,
    periods: list[tuple[str, str, str, bool]],
) -> dict[str, Any]:
    dates, ac, ht = d["dates"], d["adj_close"], d["has_trade"]
    csi300_c, csi1000_c = d["csi300_c"], d["csi1000_c"]
    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"])].sort_values(["buy_ti", rk_col], ascending=[True, False]).copy()
    cost = bps / 10000.0
    c_buy = 1.0 - (bps / 20000.0)
    c_sell = (1.0 - cost) / c_buy
    out: dict[str, Any] = {}

    for pn, lo, hi, ex924 in periods:
        csi300_m = idx_period_mult(dates, csi300_c, lo, hi, ex924)
        csi1000_m = idx_period_mult(dates, csi1000_c, lo, hi, ex924)
        sub = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)].copy()
        if ex924:
            sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
        mask = (dates >= lo) & (dates <= hi)
        if ex924:
            mask &= ~((dates >= EX924_LO) & (dates <= EX924_HI))
        cal_idx = np.flatnonzero(mask)
        if sub.empty or len(cal_idx) == 0:
            out[pn] = {"n": 0, "s2_nav": 1.0}
            continue
        ti_to_pos = {int(ti): pos for pos, ti in enumerate(cal_idx)}
        lo_ti, hi_ti = int(cal_idx[0]), int(cal_idx[-1])
        by_ti = {int(k): v for k, v in sub.groupby("buy_ti", sort=True)}
        slot_free = [-1, -1]
        slot_pos: list[dict[str, Any] | None] = [None, None]
        dr2 = np.zeros(len(cal_idx), dtype=float)
        tr_nets: list[float] = []
        for ti_i in range(lo_ti, hi_ti + 1):
            in_cal = ti_i in ti_to_pos
            step_ret = 0.0
            for si in (0, 1):
                sp = slot_pos[si]
                if sp is not None:
                    jj = sp["j"]
                    if ti_i == sp["ex_ti"]:
                        step_ret += 0.5 * ((sp["p_ex"] / sp["last_px"]) * c_sell - 1.0)
                        tr_nets.append((sp["p_ex"] / sp["p_in"]) * (1.0 - cost) - 1.0)
                        slot_pos[si] = None
                    else:
                        px = float(ac[ti_i, jj]) if (ht[ti_i, jj] and np.isfinite(ac[ti_i, jj])) else sp["last_px"]
                        step_ret += 0.5 * (px / sp["last_px"] - 1.0)
                        sp["last_px"] = px
            if in_cal and ti_i in by_ti:
                grp = by_ti[ti_i]
                row_idx = 0
                for si in (0, 1):
                    if slot_pos[si] is None and ti_i >= slot_free[si] and row_idx < len(grp):
                        r0 = grp.iloc[row_idx]
                        row_idx += 1
                        jj = int(r0["j"])
                        ex_i = int(r0[ex_col])
                        g = float(r0[ret_col])
                        p_in = float(ac[ti_i, jj])
                        if np.isfinite(g) and ex_i > ti_i and np.isfinite(p_in) and p_in > 0:
                            slot_pos[si] = {"buy_ti": ti_i, "ex_ti": ex_i, "j": jj, "p_in": p_in, "p_ex": p_in * (1.0 + g), "last_px": p_in}
                            slot_free[si] = ex_i + 1
                            step_ret += 0.5 * (c_buy - 1.0)
            if in_cal:
                dr2[ti_to_pos[ti_i]] = step_ret
        nav_m = float(np.prod(1.0 + dr2))
        mdd_m = calc_mdd(dr2)
        ann_m = (nav_m ** (242.0 / max(1, len(dr2))) - 1.0) * 100.0
        sh_m = float(np.mean(dr2) / max(np.std(dr2, ddof=1), 1e-12) * np.sqrt(242.0))
        arr = np.asarray(tr_nets, float)
        ex3_m = nav_m / float(np.prod(1.0 + 0.5 * np.maximum(np.sort(arr)[-3:], 0.0))) if len(arr) > 3 else 1.0
        out[pn] = {
            "n": int(len(arr)), "wr_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else 0.0,
            "plr": calc_plr(arr), "s2_mult": round(nav_m, 4), "s2_ex3_mult": round(ex3_m, 4),
            "s2_mdd_pct": round(mdd_m, 2), "s2_ann_pct": round(ann_m, 2),
            "s2_sharpe": round(sh_m, 3), "s2_calmar": round(ann_m / max(mdd_m, 1e-6), 2),
            "excess_csi300_pp": round((nav_m - csi300_m) * 100.0, 2),
            "excess_csi1000_pp": round((nav_m - csi1000_m) * 100.0, 2),
        }
    return out
