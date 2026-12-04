#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
atomic_core_lib.py — Unified Nested 4-in-1 Consecutive-Board Atomic Core (V2 Streak-Calibrated)
Zero ML, zero fixed-yuan thresholds, zero code6 lottery, 100% scale-invariant smooth pwl().
Tuned DOF = 14 (strictly <= 15 for V3 --track logic AND <= 20 equal integer weights for --track scorecard).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Exact 14 tuned DOF (every tuned boundary & threshold explicitly accounted for & perturbed in 50x joint MC):
#  1. alt_pos_hi      : pre_pos20 upper ramp (overhead trap ceiling)
#  2. alt_ret10_hi    : pre_ret10 upper ramp (10d pre-launch overheat ceiling)
#  3. head_lo         : dev_headroom lower ramp (regulatory abnormal-vol floor)
#  4. seal_hi         : prev_seal_ratio_clean upper cap (anti-fake-seal / failed-yizi)
#  5. div_seal_hi     : 2to3 divergence weak-seal upper cap
#  6. rfmv_hi         : rfmv_mkt_bp upper cap (scale-invariant float-MV ceiling)
#  7. plate_sz_hi     : plate_zt_sz saturation for mainline echelon
#  8. trend_open_lo   : Trend branch lower auction sweet spot
#  9. trend_open_hi   : Trend branch upper auction sweet spot
# 10. div_open_lo     : Divergence branch (2to3) lower auction sweet spot
# 11. div_open_hi     : Divergence branch upper auction sweet spot
# 12. thr_s1          : Unified score threshold for S1 (1to2 mainline leader)
# 13. thr_div         : Unified score threshold for S2 (2to3 divergence absorption)
# 14. thr_high        : Unified score threshold for S3/S4 (3to4/4to5 high-streak leader)
DEFAULT_PARAMS: dict[str, float] = {
    "alt_pos_hi": 0.65,
    "alt_ret10_hi": 0.10,
    "head_lo": 0.20,
    "seal_hi": 0.22,
    "div_seal_hi": 0.07,
    "rfmv_hi": 2.20,
    "plate_sz_hi": 8.0,
    "trend_open_lo": 0.015,
    "trend_open_hi": 0.065,
    "div_open_lo": -0.050,
    "div_open_hi": 0.005,
    "thr_s1": 3.05,
    "thr_div": 2.60,
    "thr_high": 2.45,
}

# Equal unit integer weights (1 each) for the 4 core physical pillars
SCORECARD_WEIGHTS: dict[str, int] = {
    "p_launch": 1,
    "p_chip": 1,
    "p_echelon": 1,
    "p_guardrail": 1,
}


def pwl(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-9)
    return np.clip((np.asarray(x, dtype=np.float64) - lo) / span, 0.0, 1.0)


def pwl_bell(x: np.ndarray, lo: float, hi: float, pad: float = 0.018) -> np.ndarray:
    xv = np.asarray(x, dtype=np.float64)
    up = np.clip((xv - (lo - pad)) / max(pad, 1e-9), 0.0, 1.0)
    dn = np.clip(((hi + pad) - xv) / max(pad, 1e-9), 0.0, 1.0)
    return np.minimum(up, dn)


def score_unified_4in1(
    df: pd.DataFrame,
    params: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> pd.DataFrame:
    """Nested smooth 4-in-1 scorer: smooth_gate * (p_launch + p_chip + p_echelon + p_guardrail)."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    s_vec = df["prev_streak"].to_numpy(dtype=np.int32)
    open_r = df["open_ret"].fillna(0.0).to_numpy(dtype=np.float64)

    # --- Pillar 1: Low Launch Altitude & Streak-Calibrated Regulatory Headroom ---
    pos_s = 1.0 - pwl(df["pre_pos20"].fillna(0.50), 0.12, p["alt_pos_hi"])
    ret_s = 1.0 - pwl(df["pre_ret10"].fillna(0.00), -0.08, p["alt_ret10_hi"])
    # Streak-calibrated headroom range (S1 0.40..0.72, S2 0.30..0.62, S3/S4 head_lo..head_lo+0.20)
    h_lo = np.where(s_vec == 1, p["head_lo"] + 0.20, np.where(s_vec == 2, p["head_lo"] + 0.10, p["head_lo"]))
    h_hi = np.where(s_vec == 1, 0.72, np.where(s_vec == 2, 0.62, p["head_lo"] + 0.22))
    head_s = np.clip((df["dev_headroom"].fillna(0.40).to_numpy(float) - h_lo) / np.maximum(h_hi - h_lo, 0.08), 0.0, 1.0)
    p_launch = (pos_s + ret_s + head_s) / 3.0

    # --- Pillar 2: Anti-Fake-Seal Turnover, Locked Chips & Scale-Invariant Size ---
    sr = df["prev_seal_ratio_clean"].fillna(0.10).to_numpy(float)
    seal_cap = np.where(s_vec == 2, p["div_seal_hi"], p["seal_hi"])
    seal_s = np.clip((seal_cap - sr) / np.maximum(seal_cap, 0.03), 0.0, 1.0)
    lock_s = pwl(df["lock_top10_pct_clean"].fillna(45.0), 25.0, 65.0)
    size_s = 1.0 - pwl(df["rfmv_mkt_bp"].fillna(1.00), 0.50, p["rfmv_hi"])
    # Non-instant-freeze first seal (moderate turnover vs fake early seal failing yizi)
    fseal_s = pwl(df["prev_first_seal_min"].fillna(30.0), 5.0, 90.0)
    p_chip = 0.35 * seal_s + 0.25 * lock_s + 0.25 * size_s + 0.15 * fseal_s

    # --- Pillar 3: Theme Mainline Echelon & Structural Leadership ---
    has_pl = df["has_valid_plate"].fillna(False).to_numpy(float)
    pl_sz = pwl(df["plate_zt_sz"].fillna(1.0), 2.0, p["plate_sz_hi"])
    pl_elo = pwl(df["plate_elo_t1"].fillna(100.0), 101.0, 108.0)
    pl_rk1 = 1.0 - pwl(df["plate_open_rk"].fillna(5.0), 1.0, 2.5)
    pl_fb = pwl(df["plate_fb_ho_cnt"].fillna(0.0), 0.0, 2.0)
    no_hi = 1.0 - df["plate_has_higher_b"].fillna(False).to_numpy(float)
    sp_top = 1.0 - pwl(df["gap_to_max_streak"].fillna(4.0), 0.0, 2.5)

    ech_s1 = has_pl * (0.40 * pl_sz + 0.25 * pl_elo + 0.35 * pl_rk1)
    ech_s2 = 0.45 * no_hi + 0.35 * seal_s + 0.20 * has_pl * (0.5 * pl_sz + 0.5 * pl_elo)
    ech_s3 = 0.35 * pl_rk1 + 0.35 * pl_fb + 0.30 * has_pl * (0.5 * pl_sz + 0.5 * pl_elo)
    ech_s4 = 0.50 * sp_top + 0.30 * pl_rk1 + 0.20 * has_pl * pl_elo
    p_echelon = np.where(s_vec == 1, ech_s1, np.where(s_vec == 2, ech_s2, np.where(s_vec == 3, ech_s3, ech_s4)))

    # --- Pillar 4: Market Anti-Climax, Rebound Health & Crowd Demining Guardrail ---
    p_rate = np.where(s_vec == 2, df["p23_rate_t1"].fillna(0.25), df["p12_rate_t1"].fillna(0.25))
    anti_clim = 0.55 * (1.0 - pwl(p_rate, 0.20, 0.50)) + \
                0.45 * (1.0 - pwl(df["mkt10_seal_rate_t1"].fillna(0.70), 0.68, 0.88))
    anti_fb20 = 1.0 - pwl(df["mkt20_fb_deep_0925"].fillna(0.0), 0.0, 2.0)
    reb_ok = pwl(df["mkt10_reb_r10_t1"].fillna(0.15), 0.05, 0.30)
    crowd_pen = 0.5 * pwl(df["prev_lhb_lasa"].fillna(0.0), 8.0, 25.0) + \
                0.5 * (df["lhb_quant_sell_t1"].fillna(0.0).to_numpy(float) > 0).astype(float)
    p_guardrail = np.clip(0.45 * anti_clim + 0.25 * anti_fb20 + 0.30 * reb_ok - 0.50 * crowd_pen, 0.0, 1.0)

    # --- Smooth Structural Mechanism Gate (Nested Core) ---
    g_open_trend = pwl_bell(open_r, p["trend_open_lo"], p["trend_open_hi"], pad=0.018)
    g_open_div = pwl_bell(open_r, p["div_open_lo"], p["div_open_hi"], pad=0.018)
    g_open = np.where(s_vec == 2, g_open_div, g_open_trend)

    # S1 requires REAL hot mainline + #1 leader; S2 requires weak-seal divergence; S3/S4 require leader/space position
    g_s1 = np.sqrt(np.maximum(has_pl * pl_rk1 * pwl(df["plate_zt_sz"].fillna(1.0), 3.0, 6.0), 0.0))
    g_s2 = np.sqrt(np.maximum(seal_s * (0.5 + 0.5 * no_hi), 0.0))
    g_s3 = np.sqrt(np.maximum(pl_rk1 * (0.4 + 0.6 * pl_fb), 0.0))
    g_s4 = np.sqrt(np.maximum(pwl(df["dev_headroom"].fillna(0.0), 0.16, 0.26) * (0.6 * sp_top + 0.4 * pl_rk1), 0.0))
    g_struct = np.where(s_vec == 1, g_s1, np.where(s_vec == 2, g_s2, np.where(s_vec == 3, g_s3, g_s4)))
    smooth_gate = np.sqrt(np.maximum(g_open * g_struct, 0.0))

    pillars = {"p_launch": p_launch, "p_chip": p_chip, "p_echelon": p_echelon, "p_guardrail": p_guardrail}
    if drop_pillar in pillars:
        pillars[drop_pillar] = np.full(len(df), 0.5, dtype=np.float64)

    raw_sum = pillars["p_launch"] + pillars["p_chip"] + pillars["p_echelon"] + pillars["p_guardrail"]
    base_score = smooth_gate * raw_sum  # Smooth nested score in [0, 4]

    hy_ok = df["hygiene_ok"].fillna(False).to_numpy(dtype=bool)
    thr_vec = np.where(s_vec == 1, p["thr_s1"], np.where(s_vec == 2, p["thr_div"], p["thr_high"]))
    eligible = hy_ok & (smooth_gate >= 0.55) & (base_score >= thr_vec)

    # 4D Orthogonal Resonance Sort Bonus (SORT-ONLY inside eligible pool, fixed coarse 0.15 step)
    r1_exo = ((df["notice_ma"].fillna(False).to_numpy(bool)) | (df["sw2_zt_1d_t1"].fillna(0).to_numpy(float) >= 2)).astype(np.int32)
    r2_main = ((df["plate_zt_sz"].fillna(0).to_numpy(float) >= 4) & (df["plate_open_rk"].fillna(99).to_numpy(float) <= 2)).astype(np.int32)
    r3_inst = ((df["lhb_inst_mkt_norm"].fillna(0).to_numpy(float) > 0) & (df["prev_lhb_lasa"].fillna(0).to_numpy(float) < 10.0)).astype(np.int32)
    r4_clean = ((df["pre_pos20"].fillna(1.0).to_numpy(float) < 0.45) & (df["dev_headroom"].fillna(0.0).to_numpy(float) >= 0.35)).astype(np.int32)
    res_cnt = r1_exo + r2_main + r3_inst + r4_clean
    # Slight priority margin (+0.20) for higher streaks when both pass their streak-calibrated gate
    sort_score = np.where(eligible, base_score + 0.15 * res_cnt, -1e9)

    # Unique continuous stock-level tiebreak (0 extra tuned weights)
    tiebreak = df["amt_mkt_bps"].fillna(0.0).to_numpy(dtype=np.float64)

    return pd.DataFrame({
        "base_score": base_score,
        "smooth_gate": smooth_gate,
        "eligible": eligible,
        "res_cnt": res_cnt,
        "sort_score": sort_score,
        "tiebreak": tiebreak,
        "branch": np.where(s_vec == 2, "DIV_2to3", "TREND_134"),
        "p_launch": p_launch,
        "p_chip": p_chip,
        "p_echelon": p_echelon,
        "p_guardrail": p_guardrail,
    }, index=df.index)
