#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_scorecard_and_ablation.py
===============================
1. Compute transparent, integer-anchored 0..100 scorecards across 4 tracks:
     - Track 1: Info_Only (pure text/news/IR/broker)
     - Track 2: Money_Only (pure 1-2d capital flow + 20cm inst ZT beacon)
     - Track 3: Static_Resonance (Money + Info 4-quadrant cross-validation & noise filter)
     - Track 4: Full_Reflexivity (Track 3 + Dim D multi-wave spiral + spiral break alert)
2. Strictly lock weights/rules on IS (<= 2024-12-31), run blind OOS (2025-01-01..2026-12-02),
   run +/-25% weight perturbation + component leave-one-out ablation + CSI300 excess.
3. Generate daily_mainline_reflexivity_pit.parquet & verify 2024-12-31 truncation_drift == 0.0.
4. Print 2026-11-24..2026-12-02 strict zero-lookahead daily rotation diary + 2026-12-02
   stock-level scores for 智明达 (688636) vs 飞利信 (300287) vs 泛亚微透 (688386).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"


def score_panel_all_tracks(
    df_in: pd.DataFrame,
    w_mult: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Pure causal row-by-row & cross-sectional within-day scoring (0..100).
    Zero lookahead: only uses columns on row t (all strictly <= t).
    """
    wm = w_mult or {}
    df = df_in.copy()
    n = len(df)

    def gcol(name: str, default: float = 0.0) -> np.ndarray:
        return df[name].fillna(default).to_numpy(dtype=np.float64)

    fl_av = gcol("flash_avail_flag", 0.0) > 0.5
    mg_av = gcol("margin_avail_flag", 0.0) > 0.5

    # --- Track 1: Info_Only (0..100) ---
    z7 = np.clip(gcol("F_news_delta_7d", 0.0), 0.0, 3.0) / 3.0
    z1 = np.clip(gcol("F_flash_1d_z60", 0.0), 0.0, 3.0) / 3.0
    irz = np.clip(gcol("F_ir_z60", 0.0), 0.0, 3.0) / 3.0
    brz = np.clip(gcol("F_broker_z60", 0.0), 0.0, 3.0) / 3.0
    cw = np.clip(gcol("F_catalyst_waves_10d", 0.0), 0.0, 4.0) / 4.0
    sc_info = np.where(fl_av, z7 * 35.0 + z1 * 15.0 + cw * 10.0, 0.0) + irz * 25.0 + brz * 15.0
    df["score_track1_info"] = np.round(np.clip(sc_info, 0.0, 100.0), 2)

    # --- Track 2: Money_Only (0..100) ---
    w_amt = 18.0 * wm.get("amt", 1.0)
    w_sp = 16.0 * wm.get("spread", 1.0)
    w_bc = 12.0 * wm.get("bigcore", 1.0)
    w_zt = 14.0 * wm.get("zt", 1.0)
    w_es = 12.0 * wm.get("early", 1.0)
    w_lhb = 12.0 * wm.get("lhb", 1.0)
    w_bcn = 8.0 * wm.get("beacon", 1.0)
    w_mg = 4.0 * wm.get("margin", 1.0)
    w_rel = 4.0 * wm.get("rel", 1.0)

    p_amt = gcol("rk_amt_sh_2d_chg", 0.5) * (w_amt * 0.67) + np.clip((gcol("amt_surge_20d", 1.0) - 1.0) / 0.8, 0.0, 1.0) * (w_amt * 0.33)
    p_sp = np.clip(gcol("F_rel_spread_ratio_2d", 0.0), 0.0, 1.0) * (w_sp * 0.625) + gcol("rk_spread_2d", 0.5) * (w_sp * 0.375)
    bc_up2 = gcol("F_big_core_up_2d", 0.0)
    bc_net = gcol("F_big_core_net", 0.0)
    p_bc = np.clip(bc_up2 / 8.0, 0.0, 1.0) * (w_bc * 0.667) + np.where(bc_net >= 2, w_bc * 0.333, np.where(bc_net > 0, w_bc * 0.167, 0.0))
    p_zt = np.clip(gcol("F_zt_breadth_2d", 0.0) / 10.0, 0.0, 1.0) * (w_zt * 0.571) + np.clip(gcol("F_20cm_elastic_cnt_2d", 0.0) / 5.0, 0.0, 1.0) * (w_zt * 0.429)
    p_es = np.clip(gcol("F_early_seal_ratio_2d", 0.0) / 0.50, 0.0, 1.0) * (w_es * 0.5) + np.clip(gcol("F_consec_zt_2d", 0.0) / 4.0, 0.0, 1.0) * (w_es * 0.5)
    p_lhb = np.clip(gcol("F_lhb_inst_cnt_2d", 0.0) / 4.0, 0.0, 1.0) * (w_lhb * 0.5) + np.clip(gcol("F_lhb_inst_net_2d_yi", 0.0) / 3.0, 0.0, 1.0) * (w_lhb * 0.5)
    b05 = gcol("F_beacon_20cm_05_cnt_2d", 0.0)
    b08 = gcol("F_beacon_20cm_08_cnt_2d", 0.0)
    p_bcn = np.where(b08 >= 2, w_bcn, np.where(b08 >= 1, w_bcn * 0.875, np.where(b05 >= 1, w_bcn * 0.625, 0.0)))
    p_mg = np.where(mg_av, np.clip(gcol("F_margin_net_2d_chg", 0.0) / 0.004, 0.0, 1.0) * w_mg, 0.0)
    p_rel = gcol("rk_rel_2d", 0.5) * w_rel

    raw_m = p_amt + p_sp + p_bc + p_zt + p_es + p_lhb + p_bcn + p_mg + p_rel
    denom_m = (w_amt + w_sp + w_bc + w_zt + w_es + w_lhb + w_bcn + np.where(mg_av, w_mg, 0.0) + w_rel)
    sc_money = raw_m / np.maximum(denom_m, 1.0) * 100.0
    df["score_track2_money"] = np.round(np.clip(sc_money, 0.0, 100.0), 2)
    df["score_money_no_beacon"] = np.round(np.clip((raw_m - p_bcn) / np.maximum(denom_m - w_bcn, 1.0) * 100.0, 0.0, 100.0), 2)

    # --- Four Quadrants Classification (strictly IS-locked economic rules) ---
    amt_sh = gcol("amt_share", 0.0)
    amt_chg1 = gcol("F_amt_share_1d_chg", 0.0)
    amt_chg2 = gcol("F_amt_share_2d_chg", 0.0)
    sp1 = gcol("F_up_dn_spread_ratio", 0.0)
    sp2 = gcol("F_up_dn_spread_ratio_2d", 0.0)
    rsp1 = gcol("F_rel_spread_ratio", 0.0)
    rsp2 = gcol("F_rel_spread_ratio_2d", 0.0)
    zt2 = gcol("F_zt_breadth_2d", 0.0)
    nd7 = gcol("F_news_delta_7d", 0.0)
    f1z = gcol("F_flash_1d_z60", 0.0)
    ir_z = gcol("F_ir_z60", 0.0)

    money_strong = (sc_money >= 46.0) & ((amt_chg2 > 0.0) | (rsp2 >= 0.20)) & ((zt2 >= 2.0) | (bc_up2 >= 2.0) | (b05 >= 1.0))
    info_inc = fl_av & ((nd7 >= 0.30) | (f1z >= 0.65) | (ir_z >= 1.0))
    info_hot = fl_av & ((nd7 >= 0.70) | (f1z >= 1.20))
    bleed_cond = ((sp1 <= -0.10) | (bc_net <= -3.0)) & ((amt_chg1 < 0.0) | (rsp1 < 0.0)) & ((amt_sh >= 0.018) | (gcol("amt_surge_20d", 1.0) >= 1.15))

    quad = np.full(n, "Q0_Neutral", dtype=object)
    quad = np.where(bleed_cond, "Q4_BleedSource", quad)
    quad = np.where(info_hot & (~money_strong) & (sp2 <= 0.05) & (rsp2 <= 0.08), "Q3_EmptyNoise", quad)
    quad = np.where(money_strong & (~info_inc), "Q2_StealthFlow", quad)
    quad = np.where(money_strong & info_inc, "Q1_Resonance", quad)
    df["quadrant"] = quad

    # --- Track 3: Static_Resonance (0..100) ---
    w_q1 = 15.0 * wm.get("q1", 1.0)
    w_q2 = 8.0 * wm.get("q2", 1.0)
    w_q3 = -18.0 * wm.get("q3", 1.0)
    w_q4 = -15.0 * wm.get("q4", 1.0)
    w_us = 6.0 * wm.get("us_dec", 1.0)
    w_reg = -5.0 * wm.get("reg", 1.0)

    q_adj = np.where(quad == "Q1_Resonance", w_q1,
            np.where(quad == "Q2_StealthFlow", w_q2,
            np.where(quad == "Q3_EmptyNoise", w_q3,
            np.where(quad == "Q4_BleedSource", w_q4, 0.0))))
    info_sub = np.where(fl_av, np.clip(nd7 / 2.5, 0.0, 1.0) * 6.0 + np.clip(ir_z / 2.5, 0.0, 1.0) * 2.0 + np.clip(gcol("F_broker_z60", 0.0) / 2.5, 0.0, 1.0) * 2.0, 0.0) * wm.get("info_sub", 1.0)
    us_dec = (gcol("F_us_decouple_signal", 0.0) > 0.5).astype(np.float64) * w_us
    reg_pen = np.where(gcol("F_reg_suppression_5d", 0.0) >= 3.0, w_reg * 1.6, np.where(gcol("F_reg_suppression_5d", 0.0) >= 1.0, w_reg, 0.0))

    sc_t3 = sc_money * (0.65 * wm.get("m_t3", 1.0)) + q_adj + info_sub + us_dec + reg_pen
    df["score_track3_static"] = np.round(np.clip(sc_t3, 0.0, 100.0), 2)

    # --- Track 4: Full_Reflexivity (Dim A 55 + Dim B 20 + Dim D Multi-Wave Spiral 25, 0..100) ---
    w_cw = 7.0 * wm.get("cat_waves", 1.0)
    w_sp_d = 11.0 * wm.get("spiral", 1.0)
    w_dif = 7.0 * wm.get("diff", 1.0)
    w_brk = -14.0 * wm.get("break_pen", 1.0)

    p_cw = np.clip(np.maximum(gcol("F_catalyst_waves_10d", 0.0) - 1.0, 0.0) / 3.0, 0.0, 1.0) * w_cw
    p_spiral = np.clip(gcol("F_news_to_flow_spiral", 0.0) / 3.0, 0.0, 1.0) * w_sp_d
    # Reward breadth diffusion ONLY when 2d money spread is positive (healthy relay, not dying bounce)
    p_diff = np.where(rsp2 > 0.0, np.clip(gcol("F_diffusion_relay_5d", 0.0) / 0.45, 0.0, 1.0) * w_dif, 0.0)
    p_brk = (gcol("F_spiral_break_alert", 0.0) > 0.5).astype(np.float64) * w_brk

    q_adj4 = np.where(quad == "Q1_Resonance", 13.0 * wm.get("q1", 1.0),
             np.where(quad == "Q2_StealthFlow", 7.0 * wm.get("q2", 1.0),
             np.where(quad == "Q3_EmptyNoise", -18.0 * wm.get("q3", 1.0),
             np.where(quad == "Q4_BleedSource", -14.0 * wm.get("q4", 1.0), 0.0))))
    sc_t4 = sc_money * (0.55 * wm.get("m_t4", 1.0)) + q_adj4 + info_sub * 0.4 + us_dec * 0.7 + reg_pen + p_cw + p_spiral + p_diff + p_brk
    df["score_track4_reflex"] = np.round(np.clip(sc_t4, 0.0, 100.0), 2)

    # Also compute ablation variants:
    # (a) Track 4 without Beacon
    sc_m_nb = df["score_money_no_beacon"].to_numpy(np.float64)
    df["score_t4_no_beacon"] = np.round(np.clip(sc_m_nb * 0.55 + q_adj4 + info_sub * 0.4 + us_dec * 0.7 + reg_pen + p_cw + p_spiral + p_diff + p_brk, 0.0, 100.0), 2)
    # (b) Track 4 without Spiral Break penalty
    df["score_t4_no_brk_pen"] = np.round(np.clip(sc_t4 - p_brk, 0.0, 100.0), 2)

    return df


def eval_track_predictive_power(
    df: pd.DataFrame,
    layer: str,
    lo: str,
    hi: str,
    c300_map: dict[str, float],
    score_cols: list[str],
    top_k: int = 5,
) -> dict[str, Any]:
    sub = df[(df["theme_layer"] == layer) & (df["trade_date"] >= lo) & (df["trade_date"] <= hi) & (df["n_const"] >= 5)].copy()
    if sub.empty:
        return {}
    dts = sorted(sub["trade_date"].unique())
    # Baseline equal-weight across all valid themes in layer on day t
    base_oc1 = float(sub["fwd_oc_ex_1d"].mean() * 1e4)
    base_oc2 = float(sub["fwd_oc_ex_2d"].mean() * 1e4)
    base_ew5 = float(sub["fwd_ew_ex_5d"].mean() * 1e4)
    base_zt_r = float(sub["fwd_zt_rate_1d"].mean() * 100.0)
    # Market total ZT per day inside layer
    day_tot_zt = sub.groupby("trade_date")["fwd_zt_cnt_1d"].sum()
    c3_cum = 1.0
    for d in dts:
        c3_cum *= (1.0 + c300_map.get(d, 0.0))

    res: dict[str, Any] = {
        "n_days": len(dts),
        "csi300_mult": round(c3_cum, 4),
        "base_oc1_bps": round(base_oc1, 2),
        "base_oc2_bps": round(base_oc2, 2),
        "base_ew5_bps": round(base_ew5, 2),
        "base_zt_rate_pct": round(base_zt_r, 3),
        "tracks": {},
    }
    for col in score_cols:
        # Rank IC across all days
        ic_oc1 = float(sub[col].corr(sub["fwd_oc_ex_1d"], method="spearman"))
        ic_oc2 = float(sub[col].corr(sub["fwd_oc_ex_2d"], method="spearman"))
        ic_ew5 = float(sub[col].corr(sub["fwd_ew_ex_5d"], method="spearman"))
        ic_zt = float(sub[col].corr(sub["fwd_zt_rate_1d"], method="spearman"))

        # Top-K daily selection (no ties leakage: deterministic tie-break by theme_id)
        srt = sub.sort_values(["trade_date", col, "theme_id"], ascending=[True, False, True], kind="mergesort")
        topk = srt.groupby("trade_date", sort=True).head(top_k)
        botk = srt.groupby("trade_date", sort=True).tail(top_k)

        t_oc1 = float(topk["fwd_oc_ex_1d"].mean() * 1e4)
        t_oc2 = float(topk["fwd_oc_ex_2d"].mean() * 1e4)
        t_ew5 = float(topk["fwd_ew_ex_5d"].mean() * 1e4)
        b_oc2 = float(botk["fwd_oc_ex_2d"].mean() * 1e4)
        b_ew5 = float(botk["fwd_ew_ex_5d"].mean() * 1e4)
        t_zt_r = float(topk["fwd_zt_rate_1d"].mean() * 100.0)
        # Next-day limit-up capture ratio: how many next-day ZT stocks sit in Top-K themes
        topk_zt_sum = topk.groupby("trade_date")["fwd_zt_cnt_1d"].sum().reindex(day_tot_zt.index, fill_value=0)
        zt_capture_pct = float((topk_zt_sum / np.maximum(day_tot_zt, 1)).mean() * 100.0)

        # Daily simulated long-only Top-K open->close 1d portfolio compounded (gross vs CSI300)
        d_oc1 = topk.groupby("trade_date")["fwd_oc_ex_1d"].mean().fillna(0.0)
        # Note: fwd_oc_ex_1d is already excess over market equal-weight; compute excess Sharpe!
        ex_sh = float(d_oc1.mean() / max(d_oc1.std(ddof=1), 1e-9) * np.sqrt(242.0))

        # Top-3 vs Top-K
        top3 = srt.groupby("trade_date", sort=True).head(3)
        top3_zt_sum = top3.groupby("trade_date")["fwd_zt_cnt_1d"].sum().reindex(day_tot_zt.index, fill_value=0)
        zt_cap3_pct = float((top3_zt_sum / np.maximum(day_tot_zt, 1)).mean() * 100.0)

        res["tracks"][col] = {
            "ic_oc1": round(ic_oc1, 4),
            "ic_oc2": round(ic_oc2, 4),
            "ic_ew5": round(ic_ew5, 4),
            "ic_zt": round(ic_zt, 4),
            "topK_oc1_bps": round(t_oc1, 2),
            "topK_oc2_bps": round(t_oc2, 2),
            "topK_ew5_bps": round(t_ew5, 2),
            "botK_oc2_bps": round(b_oc2, 2),
            "botK_ew5_bps": round(b_ew5, 2),
            "ls_oc2_bps": round(t_oc2 - b_oc2, 2),
            "ls_ew5_bps": round(t_ew5 - b_ew5, 2),
            "topK_zt_rate_pct": round(t_zt_r, 3),
            "topK_zt_capture_pct": round(zt_capture_pct, 2),
            "top3_zt_capture_pct": round(zt_cap3_pct, 2),
            "top3_oc1_bps": round(float(top3["fwd_oc_ex_1d"].mean() * 1e4), 2),
            "top3_ew5_bps": round(float(top3["fwd_ew_ex_5d"].mean() * 1e4), 2),
            "excess_oc1_sharpe": round(ex_sh, 3),
        }
    return res


def run_diary_nov24_dec02(df_scored: pd.DataFrame) -> list[dict[str, Any]]:
    sub_all = df_scored[(df_scored["theme_layer"] == "SUB_THEME") & (df_scored["trade_date"] >= "2026-11-24") & (df_scored["trade_date"] <= "2026-12-02")].copy()
    sw2_all = df_scored[(df_scored["theme_layer"] == "SW2") & (df_scored["trade_date"] >= "2026-11-24") & (df_scored["trade_date"] <= "2026-12-02")].copy()
    diary = []
    for dt in sorted(sub_all["trade_date"].unique()):
        g = sub_all[sub_all["trade_date"] == dt].copy()
        g_sw = sw2_all[sw2_all["trade_date"] == dt].copy()

        # Top 3 Mainlines (Track 4 Full Reflexivity)
        top3 = g.sort_values(["score_track4_reflex", "score_track2_money"], ascending=False).head(3)
        top3_sw = g_sw.sort_values(["score_track4_reflex", "score_track2_money"], ascending=False).head(3)

        # Top 2 Bleeding Sources (Q4_BleedSource or lowest negative spread with amt_share >= 1.5%)
        bleed_c = g[(g["quadrant"] == "Q4_BleedSource") | ((g["F_up_dn_spread_ratio"] < 0) & (g["amt_share"] >= 0.02))].sort_values(
            ["F_up_dn_spread_2d_bps", "F_up_dn_spread_ratio"], ascending=True
        ).head(2)
        bleed_sw = g_sw[(g_sw["quadrant"] == "Q4_BleedSource") | ((g_sw["F_up_dn_spread_ratio"] < 0) & (g_sw["amt_share"] >= 0.015))].sort_values(
            ["F_up_dn_spread_2d_bps", "F_up_dn_spread_ratio"], ascending=True
        ).head(2)

        # Exposed Empty Noise (Q3_EmptyNoise or high news + weak money)
        noise = g[(g["quadrant"] == "Q3_EmptyNoise") | ((g["F_news_delta_7d"] >= 0.7) & (g["score_track2_money"] < 38.0))].sort_values(
            ["F_news_delta_7d", "score_track2_money"], ascending=[False, True]
        ).head(3)

        # Spiral Break Alerts
        brk = g[g["F_spiral_break_alert"] == 1].sort_values("amt_share", ascending=False)
        brk_sw = g_sw[g_sw["F_spiral_break_alert"] == 1].sort_values("amt_share", ascending=False)

        # Rotation Radar: Top 3 Outflow (lowest rk_rot_vel with amt_share >= 1.5%) -> Top 3 Inflow (highest rk_rot_vel & score_track4 >= 50)
        rot_out = g[g["amt_share"] >= 0.015].sort_values("F_rotation_velocity", ascending=True).head(3)
        rot_in = g[g["score_track4_reflex"] >= 45.0].sort_values("F_rotation_velocity", ascending=False).head(3)
        rot_intensity = round(float(rot_in["F_rotation_velocity"].mean() - rot_out["F_rotation_velocity"].mean()), 3) if (not rot_in.empty and not rot_out.empty) else 0.0

        def pack_rows(gdf: pd.DataFrame) -> list[dict[str, Any]]:
            out = []
            for r in gdf.itertuples(index=False):
                out.append({
                    "theme": r.theme_name,
                    "t4_reflex": float(r.score_track4_reflex),
                    "t3_static": float(r.score_track3_static),
                    "t2_money": float(r.score_track2_money),
                    "t1_info": float(r.score_track1_info),
                    "quad": str(r.quadrant),
                    "amt_sh_pct": round(float(r.amt_share * 100.0), 2),
                    "rel_sp": round(float(r.F_rel_spread_ratio), 3),
                    "raw_sp": round(float(r.F_up_dn_spread_ratio), 3),
                    "zt_1d": int(r.F_zt_1d),
                    "bcn08_2d": int(r.F_beacon_20cm_08_cnt_2d),
                    "news_z7": round(float(r.F_news_delta_7d) if pd.notna(r.F_news_delta_7d) else 0.0, 2),
                    "waves10": int(r.F_catalyst_waves_10d),
                    "spiral": round(float(r.F_news_to_flow_spiral), 2),
                    "brk": int(r.F_spiral_break_alert),
                    "diff5": round(float(r.F_diffusion_relay_5d), 3),
                })
            return out

        diary.append({
            "date": dt,
            "top3_sub": pack_rows(top3),
            "top3_sw2": pack_rows(top3_sw),
            "bleed_sub": pack_rows(bleed_c),
            "bleed_sw2": pack_rows(bleed_sw),
            "empty_noise_sub": pack_rows(noise),
            "spiral_break_sub": [r["theme"] for r in pack_rows(brk)],
            "spiral_break_sw2": [r["theme"] for r in pack_rows(brk_sw)],
            "rotation_radar": {
                "outflow_top3": [r.theme_name for r in rot_out.itertuples(index=False)],
                "inflow_top3": [r.theme_name for r in rot_in.itertuples(index=False)],
                "intensity": rot_intensity,
            },
        })
    return diary


def score_dec02_three_stocks(df_scored: pd.DataFrame) -> list[dict[str, Any]]:
    """Evaluate 2026-12-02 EOD mainline scores for 智明达 (688636), 飞利信 (300287), 泛亚微透 (688386)."""
    npz = np.load(CACHE_DIR / "stock_theme_pit_20261202.npz", allow_pickle=True)
    cal = list(npz["cal"])
    codes = list(npz["codes"])
    sw2_list = list(npz["sw2_list"])
    sub_ids = list(npz["sub_ids"])
    sub_names = list(npz["sub_names"])
    stock_sw2 = npz["stock_sw2"]
    sub_mask = npz["sub_mask"]
    kpl_rec = json.loads((CACHE_DIR / "kpl_recent_20261202.json").read_text())

    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    t_idx = d2i["2026-12-02"]

    d02 = df_scored[df_scored["trade_date"] == "2026-12-02"].copy()
    sub_lu = d02[d02["theme_layer"] == "SUB_THEME"].set_index("theme_id").to_dict("index")
    sw2_lu = d02[d02["theme_layer"] == "SW2"].set_index("theme_id").to_dict("index")

    # Also read ZT micro tape & 20cm_deepopen_premarket_cache for exact base score
    pm_cache = json.loads((SIM / "data/20cm_deepopen_premarket_cache.json").read_text())
    pm_map = {str(c["code"]).zfill(6): c for c in pm_cache.get("candidates", [])}

    targets = [("688636", "智明达"), ("300287", "飞利信"), ("688386", "泛亚微透")]
    out = []
    for c6, nm in targets:
        j = c2j[c6]
        sw2_i = int(stock_sw2[t_idx, j])
        sw2_nm = sw2_list[sw2_i] if sw2_i >= 0 else ""
        sw2_rec = sw2_lu.get(sw2_nm, {})

        mask_val = int(sub_mask[t_idx, j])
        active_subs = [sub_ids[si] for si in range(len(sub_ids)) if (mask_val >> si) & 1]
        # Recent exact KPL plates in [11-26..12-02]
        kpl_5d = []
        for dd in cal[max(0, t_idx - 4):t_idx + 1]:
            kpl_5d.extend(kpl_rec.get(f"{dd}|{c6}", []))
        kpl_5d = sorted(set(kpl_5d))

        sub_scores = []
        for tid in active_subs:
            r = sub_lu.get(tid)
            if r:
                sub_scores.append({
                    "theme_id": tid, "theme_name": r["theme_name"],
                    "t4_reflex": r["score_track4_reflex"], "t2_money": r["score_track2_money"],
                    "quad": r["quadrant"], "spiral": r["F_news_to_flow_spiral"], "news_z7": r["F_news_delta_7d"],
                })
        sub_scores.sort(key=lambda x: x["t4_reflex"], reverse=True)
        best_sub = sub_scores[0] if sub_scores else {}
        mean_sub_t4 = round(float(np.mean([x["t4_reflex"] for x in sub_scores])), 2) if sub_scores else 0.0

        # Dual-Layer Cross Score = 0.65 * best_sub_t4 + 0.35 * sw2_t4
        best_sub_t4 = float(best_sub.get("t4_reflex", 0.0))
        sw2_t4 = float(sw2_rec.get("score_track4_reflex", 0.0))
        dual_cross_t4 = round(0.65 * best_sub_t4 + 0.35 * sw2_t4, 2) if best_sub else sw2_t4

        pm_info = pm_map.get(c6, {})
        out.append({
            "code": c6,
            "name": nm,
            "v231_static_score": pm_info.get("static_score"),
            "v231_lhb_inst_net_wan": pm_info.get("lhb_inst_net"),
            "sw2": sw2_nm,
            "sw2_t4_reflex": sw2_t4,
            "sw2_t2_money": sw2_rec.get("score_track2_money"),
            "sw2_spiral": sw2_rec.get("F_news_to_flow_spiral"),
            "kpl_5d_plates": kpl_5d,
            "active_sub_themes": sub_scores,
            "best_sub_theme": best_sub.get("theme_name", ""),
            "best_sub_t4_reflex": best_sub_t4,
            "mean_sub_t4_reflex": mean_sub_t4,
            "dual_cross_t4_reflex": dual_cross_t4,
        })
    return out


def main() -> None:
    t0 = time.time()
    p_full = pd.read_parquet(CACHE_DIR / "panel_pit_full.parquet")
    p_trunc = pd.read_parquet(CACHE_DIR / "panel_pit_trunc2024.parquet")

    df_scored = score_panel_all_tracks(p_full)
    df_scored_tr = score_panel_all_tracks(p_trunc)

    # Verify zero truncation drift on all scored columns
    sc_cols = ["score_track1_info", "score_track2_money", "score_track3_static", "score_track4_reflex", "score_t4_no_beacon", "score_t4_no_brk_pen"]
    f_is = df_scored[df_scored["trade_date"] <= "2024-12-31"].sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)
    t_is = df_scored_tr.sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)
    assert len(f_is) == len(t_is)
    for c in sc_cols:
        md = float(np.max(np.abs(f_is[c].to_numpy() - t_is[c].to_numpy())))
        assert md == 0.0, f"Score truncation drift on {c}: {md}"
    assert (f_is["quadrant"].to_numpy() == t_is["quadrant"].to_numpy()).all()
    print("[Step2] Scorecard truncation_drift == 0.0 PASSED across all 4 tracks + quadrants!", flush=True)

    # Save required artifact: daily_mainline_reflexivity_pit.parquet
    out_pq = OUT_DIR / "daily_mainline_reflexivity_pit.parquet"
    df_scored.to_parquet(out_pq, index=False)
    print(f"[Step2] Saved {out_pq} ({len(df_scored):,} rows)", flush=True)

    # CSI300 daily returns map
    idx_j = json.loads(IDX_CACHE_JSON.read_text())
    sh300 = idx_j["sh000300"]
    sh_dts = sorted(sh300.keys())
    c300_map = {sh_dts[i]: sh300[sh_dts[i]] / sh300[sh_dts[i - 1]] - 1.0 for i in range(1, len(sh_dts))}

    # Ablation evaluation across IS (2021-03..2024-12) and OOS (2025-01..2026-12-02)
    ablation = {}
    for lyr in ("SUB_THEME", "SW2"):
        ablation[lyr] = {}
        for wn, lo, hi in [("IS_21_24", "2021-03-01", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-02"), ("Y2026", "2026-01-01", "2026-12-02")]:
            ablation[lyr][wn] = eval_track_predictive_power(df_scored, lyr, lo, hi, c300_map, sc_cols, top_k=5)

    print("\n=== [ABLAION RESULTS: SUB_THEME] ===", flush=True)
    for wn in ("IS_21_24", "OOS_25_26", "Y2026"):
        b = ablation["SUB_THEME"][wn]
        print(f"\n[{wn}] n_days={b['n_days']} | base_oc2={b['base_oc2_bps']:+.1f}bps base_ew5={b['base_ew5_bps']:+.1f}bps base_zt={b['base_zt_rate_pct']:.2f}%")
        for c in sc_cols:
            t = b["tracks"][c]
            print(f"  {c:22s} | IC(oc2={t['ic_oc2']:+.4f}, ew5={t['ic_ew5']:+.4f}, zt={t['ic_zt']:+.4f}) | Top5(oc2={t['topK_oc2_bps']:+.1f}, ew5={t['topK_ew5_bps']:+.1f}, LS5={t['ls_ew5_bps']:+.1f}, ztCap={t['topK_zt_capture_pct']:.1f}%) | Top3(oc1={t['top3_oc1_bps']:+.1f}, ew5={t['top3_ew5_bps']:+.1f}, ztCap={t['top3_zt_capture_pct']:.1f}%)")

    print("\n=== [ABLAION RESULTS: SW2] ===", flush=True)
    for wn in ("IS_21_24", "OOS_25_26", "Y2026"):
        b = ablation["SW2"][wn]
        print(f"\n[{wn}] n_days={b['n_days']} | base_oc2={b['base_oc2_bps']:+.1f}bps base_ew5={b['base_ew5_bps']:+.1f}bps")
        for c in sc_cols:
            t = b["tracks"][c]
            print(f"  {c:22s} | IC(oc2={t['ic_oc2']:+.4f}, ew5={t['ic_ew5']:+.4f}, zt={t['ic_zt']:+.4f}) | Top5(oc2={t['topK_oc2_bps']:+.1f}, ew5={t['topK_ew5_bps']:+.1f}, LS5={t['ls_ew5_bps']:+.1f}, ztCap={t['topK_zt_capture_pct']:.1f}%)")

    # +/-25% Weight Perturbation on Track 4 vs Track 2 (IS & OOS)
    perturb_keys = ["amt", "spread", "bigcore", "zt", "early", "lhb", "beacon", "cat_waves", "spiral", "diff"]
    rng = np.random.default_rng(42)
    pert_res = []
    for i_p in range(12):
        wm = {k: (1.25 if rng.random() > 0.5 else 0.75) for k in perturb_keys}
        dp = score_panel_all_tracks(p_full, w_mult=wm)
        ev_is = eval_track_predictive_power(dp, "SUB_THEME", "2021-03-01", "2024-12-31", c300_map, ["score_track2_money", "score_track4_reflex"], top_k=5)
        ev_oos = eval_track_predictive_power(dp, "SUB_THEME", "2025-01-01", "2026-12-02", c300_map, ["score_track2_money", "score_track4_reflex"], top_k=5)
        pert_res.append({
            "trial": i_p,
            "is_t4_ew5": ev_is["tracks"]["score_track4_reflex"]["topK_ew5_bps"],
            "is_t2_ew5": ev_is["tracks"]["score_track2_money"]["topK_ew5_bps"],
            "oos_t4_ew5": ev_oos["tracks"]["score_track4_reflex"]["topK_ew5_bps"],
            "oos_t2_ew5": ev_oos["tracks"]["score_track2_money"]["topK_ew5_bps"],
            "oos_t4_ztCap": ev_oos["tracks"]["score_track4_reflex"]["topK_zt_capture_pct"],
            "oos_t2_ztCap": ev_oos["tracks"]["score_track2_money"]["topK_zt_capture_pct"],
        })
    df_pert = pd.DataFrame(pert_res)
    print("\n=== [+/-25% WEIGHT PERTURBATION SURVIVAL: Track 4 vs Track 2] ===", flush=True)
    print(f"  IS  Track4 beats Track2 on Top5 5d excess: {(df_pert['is_t4_ew5'] > df_pert['is_t2_ew5']).sum()}/12")
    print(f"  OOS Track4 beats Track2 on Top5 5d excess: {(df_pert['oos_t4_ew5'] > df_pert['oos_t2_ew5']).sum()}/12")
    print(f"  OOS Track4 beats Track2 on ZT Capture:     {(df_pert['oos_t4_ztCap'] > df_pert['oos_t2_ztCap']).sum()}/12")

    # Diary 2026-11-24..2026-12-02 & 12-02 3-stock scores
    diary = run_diary_nov24_dec02(df_scored)
    stocks_02 = score_dec02_three_stocks(df_scored)

    print("\n=== [2026-11-24..12-02 ZERO-LOOKAHEAD ROTATION DIARY] ===", flush=True)
    for d in diary:
        print(f"\n>>> {d['date']} | RotIntensity={d['rotation_radar']['intensity']:.3f} | {d['rotation_radar']['outflow_top3']} -> {d['rotation_radar']['inflow_top3']}")
        print("  Top3 SUB:", [(x['theme'], x['t4_reflex'], x['quad'], f"M={x['t2_money']}", f"Sp={x['spiral']}", f"Bcn={x['bcn08_2d']}") for x in d["top3_sub"]])
        print("  Top3 SW2:", [(x['theme'], x['t4_reflex'], x['quad'], f"M={x['t2_money']}", f"Sp={x['spiral']}") for x in d["top3_sw2"]])
        print("  Bleed SUB:", [(x['theme'], f"T4={x['t4_reflex']}", f"sp={x['raw_sp']}", f"sh={x['amt_sh_pct']}%") for x in d["bleed_sub"]])
        print("  EmptyNoise:", [(x['theme'], f"z7={x['news_z7']}", f"M={x['t2_money']}", f"T4={x['t4_reflex']}") for x in d["empty_noise_sub"]])
        print("  SpiralBreak SUB:", d["spiral_break_sub"], "| SW2:", d["spiral_break_sw2"])

    print("\n=== [2026-12-02 EOD -> 2026-12-03 STOCK COMPARISON] ===", flush=True)
    print(json.dumps(stocks_02, ensure_ascii=False, indent=2))

    # Save step2 intermediate results
    out_json = {
        "ablation": ablation,
        "perturbation_12": pert_res,
        "diary_nov24_dec02": diary,
        "dec02_three_stocks": stocks_02,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "step2_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step2 COMPLETE in {time.time()-t0:.2f}s]")


if __name__ == "__main__":
    main()
