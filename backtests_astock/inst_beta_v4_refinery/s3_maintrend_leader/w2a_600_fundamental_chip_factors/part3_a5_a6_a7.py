#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part3_a5_a6_a7.py
Generates Domains A5, A6 & A7 (`~222` independent PIT factors) from the shared `deps_dir`:
  - `A5_Trend_Structure_Breakout` (96 factors): Mid-term bull MA stack, 60/120/250/ATH breakout & clean overhead air, E6-friendly washout resilience, path R^2 & IR smoothness, low ZT dependency, SW2/SW3 RS alpha
  - `A6_Valuation_PEG_G1G4` (56 factors): Strictly D8-compliant G1/G2/G3/G4 growth-driven PEG, PS/GM matching, FCF/EV valuation repair & cluster-routed rulers
  - `A7_CrossDomain_PreInteraction` (70 factors): High-purity Wave 8 D8 resonances + cross-domain combinations across A1..A6.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.3 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2a_common import (
    CONSUMER_PHARMA_SW1,
    HARD_CYCLICAL_SW1,
    TECH_TMT_SW1,
    TMP_SLICE_DIR,
    DiskArrayStore,
    FactorCollector,
    LazyPtrCols,
    check_mem,
    cs_rank_pct,
    within_sw_excess,
    within_sw_rank_pct,
)


def _get_stmt_cols(ds: DiskArrayStore):
    return LazyPtrCols(ds, "stmt", max_items=4)


def _get_fp_cols(ds: DiskArrayStore):
    return LazyPtrCols(ds, "fp", max_items=2)


def _tent(x: np.ndarray, lo: float, mid: float, hi: float, tail_lo: float, tail_hi: float) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float32)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    xv = x[fin].astype(np.float64)
    val = np.where(
        xv <= mid,
        np.where(xv >= lo, (xv - lo) / max(mid - lo, 1e-6), np.maximum(-1.0, (xv - lo) / max(lo - tail_lo, 1e-6))),
        np.where(xv <= hi, (hi - xv) / max(hi - mid, 1e-6), np.maximum(-1.0, (hi - xv) / max(tail_hi - hi, 1e-6))),
    )
    out[fin] = np.clip(val, -1.0, 1.0).astype(np.float32)
    return out


def run_a5(ds: DiskArrayStore, fc: FactorCollector) -> dict[str, np.ndarray]:
    """Emit all 96 `A5_Trend_Structure_Breakout` factors and return core trend vars for A7."""
    D = "A5_Trend_Structure_Breakout"
    trad = ds["trad_e"]
    sw2, sw3 = ds["sw2_e"], ds["sw3_e"]
    voc = ds["vocab"]
    unk2, unk3 = voc["unk2"], voc["unk3"]
    n_sw2 = len(voc["sw2"])
    M, N = trad.shape

    def reg(name, mat, desc="", gran="continuous"):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(name, D, arr, desc, gran, "10y_full")
        return arr

    ac = ds["ac_e"]
    ma5, ma10, ma20, ma30 = ds["ma5_e"], ds["ma10_e"], ds["ma20_e"], ds["ma30_e"]
    ma60, ma120, ma250 = ds["ma60_e"], ds["ma120_e"], ds["ma250_e"]
    m20s, m60s, m120s = ds["ma20_slp10_e"], ds["ma60_slp10_e"], ds["ma120_slp10_e"]
    hi60, lo60 = ds["hi60_e"], ds["lo60_e"]
    hi120, lo120 = ds["hi120_e"], ds["lo120_e"]
    hi250, lo250 = ds["hi250_e"], ds["lo250_e"]
    ath = ds["ath_e"]
    r5, r10, r20, r40, r60, r120, r250 = ds["r5_e"], ds["r10_e"], ds["r20_e"], ds["r40_e"], ds["r60_e"], ds["r120_e"], ds["r250_e"]
    vol20, vol60, vol120, dnvol60 = ds["vol20_e"], ds["vol60_e"], ds["vol120_e"], ds["dnvol60_e"]
    r2_40, r2_60 = ds["r2_40_e"], ds["r2_60_e"]
    zt40, yz20 = ds["zt_40_e"], ds["yz_20_e"]
    amt_r20, amt5_60 = ds["amt_ratio_20_e"], ds["amt5_vs_60_e"]
    wdu10, wdu40 = ds["washout_du_10_e"], ds["washout_du_40_e"]
    trapped = ds["trapped_500_60_e"]
    anom_hr = ds["anom_headroom_e"]

    # --- Block 1: Mid/Long Bull MA Alignment & Slope Momentum (18) ---
    bull_20_60_120 = ((ac > ma20) & (ma20 > ma60) & (ma60 > ma120)).astype(np.float32)
    bull_5_60 = ((ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60)).astype(np.float32)
    full_stack = ((ac > ma10) & (ma10 > ma20) & (ma20 > ma60) & (ma60 > ma120)).astype(np.float32) * np.clip((ma20 - ma120) / np.maximum(ma120, 1e-4), 0.0, 0.80)
    reg("a5_ma_bull_20_60_120", bull_20_60_120, "Bull stack close>MA20>MA60>MA120", "binary")
    reg("a5_ma_bull_5_10_20_60", bull_5_60, "Mid-short stack MA5>MA10>MA20>MA60", "binary")
    reg("a5_ma_full_stack_spread", full_stack, "S3_D1_01 ordered MA stack spread (MA20-MA120)/MA120")
    reg("a5_ma_spread_20_60", ma20 / np.maximum(ma60, 1e-4) - 1.0, "MA20/MA60 spread")
    reg("a5_ma_spread_60_120", ma60 / np.maximum(ma120, 1e-4) - 1.0, "MA60/MA120 spread")
    reg("a5_ma_spread_60_250", ma60 / np.maximum(ma250, 1e-4) - 1.0, "MA60/MA250 secular spread")
    reg("a5_ma20_slope10", m20s, "MA20 10d slope")
    reg("a5_ma60_slope10", m60s, "MA60 10d slope")
    reg("a5_ma120_slope10", m120s, "MA120 10d slope")
    reg("a5_ma_slope_accel_20v60", m20s - m60s, "MA20 slope minus MA60 slope acceleration")
    reg("a5_ma_golden_spread_ac_60", ac / np.maximum(ma60, 1e-4) - 1.0, "Close distance above MA60")
    reg("a5_ma_ac_vs_ma250", ac / np.maximum(ma250, 1e-4) - 1.0, "Close distance above MA250")
    reg("a5_ma_ribbon_order_score", 0.25 * ((ac > ma20).astype(np.float32) + (ma20 > ma60).astype(np.float32) + (ma60 > ma120).astype(np.float32) + (ma120 > ma250).astype(np.float32)), "MA ribbon alignment fraction")
    reg("a5_ma60_launchpad", (ac > ma60).astype(np.float32) * np.clip(r20, -0.1, 0.4) * (1.0 - np.clip(np.abs(ac / np.maximum(ma60, 1e-4) - 1.0) * 5.0, 0.0, 1.0)), "MA60 support launchpad ignition")
    reg("a5_ma_bull_x_ma60_up", ((ac > ma20) & (ma20 > ma60)).astype(np.float32) * np.clip(m60s * 10.0, 0.0, 2.0), "Bull trend x rising MA60 slope")
    reg("a5_ma_compress_before_exp", np.where((ac > ma60) & (m20s > 0), -np.abs(ma20 / np.maximum(ma60, 1e-4) - 1.0), -0.3), "MA20/MA60 coiled compression above MA60")
    mdd60 = np.clip(1.0 - ac / np.maximum(hi60, 1e-4), 0.0, 1.0)
    ma20_int = ds["ma20_hold_40_e"] * (1.0 - np.clip(mdd60 / 0.25, 0.0, 1.0))
    reg("a5_ma20_hold_40d_integrity", ma20_int, "S3_D1_09 MA20 shallow pullback integrity 40d")
    reg("a5_above_ma20_not_overext", (ac > ma20).astype(np.float32) * (1.0 - np.clip((ac / np.maximum(ma20, 1e-4) - 1.0) / 0.25, 0.0, 1.0)), "Above MA20 without short-term climax overextension")
    del ma5, ma10, ma30, ma250, m20s, m60s, m120s
    ds._lru.clear()

    # --- Block 2: Breakout Quality, Clean Overhead & VCP Tightness (20) ---
    d_h60 = ac / np.maximum(hi60, 1e-4) - 1.0
    d_h120 = ac / np.maximum(hi120, 1e-4) - 1.0
    d_h250 = ac / np.maximum(hi250, 1e-4) - 1.0
    d_ath = ac / np.maximum(ath, 1e-4) - 1.0
    clean_air = 1.0 - np.nan_to_num(trapped, nan=0.5)
    reg("a5_dist_high_60d", d_h60, "Proximity to 60d high")
    reg("a5_dist_high_120d", d_h120, "Proximity to 120d high")
    reg("a5_dist_high_250d", d_h250, "Proximity to 52W 250d high")
    reg("a5_dist_ath", d_ath, "Proximity to expanding all-time high")
    reg("a5_near_250d_high_95", ((ac >= 0.95 * hi250) & (r20 > 0)).astype(np.float32) * (1.0 + np.clip(r20, 0.0, 0.5)), "Within 5% of 52W high with 20d strength")
    reg("a5_breakout_ath_clean", 0.6 * (ac >= 0.95 * hi250).astype(np.float32) + 0.4 * (ac >= 0.92 * ath).astype(np.float32), "S3_D1_02 52W & ATH breakout persistence")
    reg("a5_gain_from_low_60d", np.clip(ac / np.maximum(lo60, 1e-4) - 1.0, 0.0, 3.0), "Gain off 60d low")
    reg("a5_gain_from_low_120d", np.clip(ac / np.maximum(lo120, 1e-4) - 1.0, 0.0, 4.0), "Gain off 120d low")
    reg("a5_gain_from_low_250d", np.clip(ac / np.maximum(lo250, 1e-4) - 1.0, 0.0, 5.0), "Gain off 250d low")
    reg("a5_pos_in_60d_range", (ac - lo60) / np.maximum(hi60 - lo60, 1e-4), "60d range position")
    reg("a5_pos_in_120d_range", (ac - lo120) / np.maximum(hi120 - lo120, 1e-4), "120d range position")
    reg("a5_pos_in_250d_range", (ac - lo250) / np.maximum(hi250 - lo250, 1e-4), "250d range position")
    reg("a5_overhead_clean_air_500d", clean_air, "1 - overhead trapped volume fraction [T-500..T-60]")
    vcp = 1.0 - np.clip((hi60 / np.maximum(lo60, 1e-4) - 1.0) / np.maximum(hi250 / np.maximum(lo250, 1e-4) - 1.0, 0.10), 0.0, 2.0)
    reg("a5_vcp_range_tight_60v250", vcp, "VCP volatility contraction 60d range vs 250d range")
    reg("a5_breakout_after_base", (ac >= 0.95 * hi60).astype(np.float32) * np.clip(ds["days_below_ma60_250_e"] / 120.0, 0.0, 1.0), "Fresh 60d breakout emerging from MA60 base")
    reg("a5_pocket_pivot_amt_x_pos", (amt_r20 > 1.2).astype(np.float32) * (r5 > 0).astype(np.float32) * (ac >= 0.90 * hi60).astype(np.float32) * np.clip(amt5_60, 0.5, 3.0), "Pocket pivot accumulation near highs")
    reg("a5_breakout_pool_core", ((ac > ma60) & (ma20 >= 0.98 * ma60) & (ac >= 0.92 * hi60)).astype(np.float32) * np.clip(r20, -0.2, 0.6), "S3 breakout pool momentum core")
    reg("a5_fresh_breakout_no_chase", (ac >= 0.95 * hi120).astype(np.float32) * (1.0 - np.clip(r20 / 0.40, 0.0, 1.0)), "120d high breakout without 20d over-chasing")
    reg("a5_clean_air_x_ma_stack", clean_air * bull_20_60_120, "Clean overhead air x MA20>MA60>MA120 bull stack")
    reg("a5_low_dd60_resilience", np.where(ac > ma60, -mdd60, -0.5), "Shallow 60d drawdown resilience above MA60")
    del hi60, lo60, hi120, lo120, hi250, lo250, ath, trapped, d_h60, d_h120, d_ath, vcp, mdd60
    ds._lru.clear()

    # --- Block 3: E6-Friendly Washout Resilience & Smoothness (24) ---
    ir20 = np.clip(r20 / np.maximum(vol20 * np.float32(np.sqrt(20.0 / 252.0)), 0.05), -4.0, 8.0)
    ir60 = np.clip(r60 / np.maximum(vol60 * np.float32(np.sqrt(60.0 / 252.0)), 0.08), -4.0, 8.0)
    ir120 = np.clip(r120 / np.maximum(vol120 * np.float32(np.sqrt(120.0 / 252.0)), 0.12), -4.0, 8.0)
    ir250 = np.clip(r250 / np.maximum(vol120 * np.float32(np.sqrt(250.0 / 252.0)), 0.18), -4.0, 8.0)
    reg("a5_ir_20d", ir20, "20d trend Information Ratio")
    reg("a5_ir_60d", ir60, "60d trend Information Ratio")
    reg("a5_ir_120d", ir120, "120d trend Information Ratio")
    reg("a5_ir_250d", ir250, "250d trend Information Ratio")
    sm_20cm = ir60 * np.where(ds["is_20_e"] > 0.5, 1.25, 1.0)
    reg("a5_smooth_20cm_ir", sm_20cm, "S3_D1_03 smooth 20cm institutional trend IR")
    reg("a5_sortino_60d", np.clip(r60 / np.maximum(dnvol60 * np.float32(np.sqrt(60.0 / 252.0)), 0.05), -4.0, 10.0), "60d upside-vs-downside Sortino climb")
    reg("a5_trend_r2_40d", r2_40 * np.sign(r40), "40d signed log-price path R^2 smoothness")
    reg("a5_trend_r2_60d", r2_60 * np.sign(r60), "60d signed log-price path R^2 smoothness")
    r2_x_ir = r2_60 * np.clip(ir60, -2.0, 6.0)
    reg("a5_r2_x_ir_60d", r2_x_ir, "60d trend R^2 x Information Ratio")
    low_zt = np.clip(r40, 0.0, 1.5) * (1.0 - np.minimum(1.0, zt40 / 6.0))
    reg("a5_low_zt_climb_40d", low_zt, "S3_D1_04 steady 40d trend with low limit-up dependency")
    reg("a5_low_yz_inst_climb", np.clip(r60, 0.0, 2.0) * (1.0 - np.minimum(1.0, yz20 / 3.0)), "Steady 60d trend excluding one-word Yizi spikes")
    reg("a5_washout_up_vs_dn_10d", -np.log1p(np.clip(wdu10, 0.0, 5.0)), "10d up-day vs down-day amount asymmetry")
    wash40 = np.log1p(1.0 / np.maximum(wdu40, 0.15))
    reg("a5_washout_up_vs_dn_40d", wash40, "S3_D1_07 40d institutional volume expansion on up-days")
    reg("a5_shrink_vol_pullback", (ac > ma60).astype(np.float32) * (r5 < 0.02).astype(np.float32) * np.clip(1.2 - amt_r20, 0.0, 1.0), "Low-volume pullback resilience above MA60")
    reg("a5_gentle_vol_exp_5v60", np.clip(amt5_60, 0.5, 3.0) * (r20 > 0).astype(np.float32) * (amt_r20 < 2.2).astype(np.float32), "Healthy 5v60 volume ramp without climax spike")
    reg("a5_anti_climax_exhaustion", 1.0 - ((amt_r20 >= 2.0) & (r40 >= 0.35)).astype(np.float32), "S3_D7_04 shield against 2x-volume extended exhaustion", "binary")
    reg("a5_low_vol_uptrend_qual", np.where(r60 > 0, (ac > ma60).astype(np.float32) / np.maximum(vol60, 0.15), -0.5 / np.maximum(vol60, 0.15)), "Return stability per unit 60d volatility")
    reg("a5_dnvol_vs_totvol_ratio", 1.0 - np.clip(dnvol60 / np.maximum(vol60, 0.10), 0.0, 1.5), "Asymmetric downside volatility compression")
    reg("a5_anom_headroom", anom_hr, "S3_D7_02 severe-anomaly regulatory cooling headroom")
    reg("a5_anom_headroom_x_ir", np.clip(anom_hr, 0.1, 1.8) * np.clip(ir60, -1.0, 5.0), "Trend IR scaled by remaining anomaly runway")
    reg("a5_amt20_inst_sweet", _tent(ds["amt20_e"] / np.float32(1e8), 3.0, 10.0, 30.0, 2.0, 100.0), "Institutional liquidity 3-30yi sweet band")
    reg("a5_ret_stab_20_60_120", ((r20 > 0).astype(np.float32) + (r60 > 0).astype(np.float32) + (r120 > 0).astype(np.float32)) / 3.0, "Multi-horizon positive return consistency")
    reg("a5_trend_persist_60d", r2_60 * ds["ma20_hold_40_e"], "Path R^2 x MA20 support persistence")
    e6_f = 0.25 * (cs_rank_pct(r2_x_ir, trad) + cs_rank_pct(wash40, trad) + cs_rank_pct(ma20_int, trad) + cs_rank_pct(low_zt, trad))
    reg("a5_e6_friendly_composite", e6_f, "E6 anti-premature-sell trend smoothness composite")
    del ir20, ir120, ir250, vol20, vol60, vol120, dnvol60, r2_40, zt40, yz20, amt_r20, amt5_60, wdu10, wdu40, sm_20cm, ma20_int
    ds._lru.clear()
    gc.collect()

    # --- Block 4: Industry-Neutral & Cross-Sectional RS Alpha (34) ---
    rk20 = reg("a5_rs_cs_r20", cs_rank_pct(r20, trad), "CS Rank of 20d return")
    rk40 = reg("a5_rs_cs_r40", cs_rank_pct(r40, trad), "CS Rank of 40d return")
    rk60 = reg("a5_rs_cs_r60", cs_rank_pct(r60, trad), "CS Rank of 60d return")
    rk120 = reg("a5_rs_cs_r120", cs_rank_pct(r120, trad), "CS Rank of 120d return")
    rk250 = reg("a5_rs_cs_r250", cs_rank_pct(r250, trad), "CS Rank of 250d return")
    # Note r60_lag20_e rank vs rk60
    reg("a5_rs_60d_accel_20d", cs_rank_pct(r60, trad) - cs_rank_pct(ds["r60_lag20_e"], trad), "S3_D1_10 60d RS cross-sectional rank acceleration")
    reg("a5_rs_20_vs_120_ign", rk20 - rk120, "Short-vs-medium 20d-120d RS leadership shift")
    reg("a5_rs_60_vs_250_inflect", rk60 - rk250, "60d-vs-250d secular RS transition")
    reg("a5_rs_multi_h_comp", 0.25 * rk20 + 0.25 * rk40 + 0.30 * rk60 + 0.20 * rk120, "Multi-horizon cross-sectional RS score")
    reg("a5_non_extreme_rs_sweet", _tent(rk60, 0.55, 0.78, 0.94, 0.15, 1.02), "Inverted-U 60d RS sweet spot (top 6-45%, avoids blow-off top 5%)")

    for h_nm, r_mat in [("r20", r20), ("r40", r40), ("r60", r60), ("r120", r120)]:
        reg(f"a5_sw2_ex_{h_nm}", within_sw_excess(r_mat, sw2, trad, unk_id=unk2, min_peers=3), f"Excess {h_nm} vs causal SW2 mean")
    for tag, mat_sw in [
        ("r20", r20), ("r60", r60), ("r120", r120), ("ir60", ir60), ("r2_60", r2_60),
        ("dist250", d_h250), ("clean_air", clean_air), ("washout40", wash40),
        ("ma_spread", ma20 / np.maximum(ma60, 1e-4) - 1.0), ("anom_hr", anom_hr),
    ]:
        reg(f"a5_sw2_rk_{tag}", within_sw_rank_pct(mat_sw, sw2, trad, unk_id=unk2, min_peers=3), f"Intra-SW2 rank of {tag}")

    for h_nm, r_mat in [("r20", r20), ("r60", r60), ("r120", r120)]:
        reg(f"a5_sw3_ex_{h_nm}", within_sw_excess(r_mat, sw3, trad, unk_id=unk3, min_peers=2), f"Excess {h_nm} vs causal SW3 mean")
    for tag, mat_sw in [("r60", r60), ("ir60", ir60), ("r2_60", r2_60), ("dist250", d_h250), ("clean_air", clean_air)]:
        reg(f"a5_sw3_rk_{tag}", within_sw_rank_pct(mat_sw, sw3, trad, unk_id=unk3, min_peers=2), f"Intra-SW3 rank of {tag}")

    # Causal SW2 peer mean 60d return (trend mainline beta strength)
    s2_r60 = np.full((M, N), np.nan, dtype=np.float32)
    for t in range(M):
        cols = np.flatnonzero(trad[t] & np.isfinite(r60[t]) & (sw2[t] != unk2) & (sw2[t] >= 0))
        if not len(cols):
            continue
        g = sw2[t, cols].astype(np.int32)
        cnt = np.bincount(g, minlength=n_sw2)
        sr = np.bincount(g, weights=r60[t, cols].astype(np.float64), minlength=n_sw2)
        means = np.where(cnt >= 4, sr / np.maximum(cnt, 1), np.nan)
        s2_r60[t, cols] = means[g].astype(np.float32)
    reg("a5_sw2_sector_mom_r60", s2_r60, "Causal SW2 sector equal-weight 60d momentum")
    a5_grand = 0.30 * e6_f + 0.25 * cs_rank_pct(full_stack, trad) + 0.25 * cs_rank_pct(clean_air, trad) + 0.20 * cs_rank_pct(d_h250, trad)
    reg("a5_trend_grand_composite", a5_grand, "A5 grand S3 trend structure & breakout composite")

    return {
        "bull_20_60_120": bull_20_60_120, "ir60": ir60, "r2_x_ir": r2_x_ir, "clean_air": clean_air,
        "wash40": wash40, "low_zt": low_zt, "d_h250": d_h250, "e6_f": e6_f, "a5_grand": a5_grand, "s2_r60": s2_r60,
    }


def run_a6(ds: DiskArrayStore, fc: FactorCollector, st: dict[str, np.ndarray], fp: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Emit all 56 strictly D8-compliant `A6_Valuation_PEG_G1G4` factors."""
    D = "A6_Valuation_PEG_G1G4"
    trad = ds["trad_e"]
    sw1, sw2, sw3 = ds["sw1_e"], ds["sw2_e"], ds["sw3_e"]
    voc = ds["vocab"]
    unk2, unk3 = voc["unk2"], voc["unk3"]
    n_sw2 = len(voc["sw2"])
    M, N = trad.shape
    rows_ix = np.arange(M)[:, None]

    def reg(name, mat, desc="", gran="continuous"):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(name, D, arr, desc, gran, "10y_full")
        return arr

    pe, pb, ps = ds["pe_pit_e"], ds["pb_pit_e"], ds["ps_pit_e"]
    tmv = ds["tmv_e"]
    pe_c2, ps_c2 = ds["pe_comp2y_e"], ds["ps_comp2y_e"]
    r250 = ds["r250_e"]
    ev = np.maximum(tmv + np.maximum(0.0, np.nan_to_num(st["dnet_yi"], nan=0.0)), 1.0)

    rqy = np.clip(st["rev_q_yoy"], -0.5, 2.5)
    rqa = np.clip(st["rev_q_accel"], -1.5, 2.0)
    dqy = np.clip(st["dnp_q_yoy"], -1.0, 5.0)
    gmq, gmq_q, opm_q = st["gm_q"], st["gm_q_qoq"], st["opm_q"]
    cly, clq = np.clip(st["cl_yoy"], -0.8, 4.0), np.clip(st["cl_qoq"], -0.8, 3.0)
    ocf_ni = np.clip(st["ocf_ni_t"], -1.0, 4.0)
    fcf_ev = np.clip(st["fcf_t_yi"] / ev, -0.5, 0.5)
    gp_ev = np.clip(st["gp_t_yi"] / ev, -0.3, 0.8)
    sjlhz = np.clip(fp["SJLHZ"] / 100.0, -0.3, 0.8)

    p_amp = ds["pre_amp"]
    p_pos = ds["pre_pos"]
    p_imp_ep = np.where((tmv > 0) & np.isfinite(ds["pre_imp_np"]), np.clip(ds["pre_imp_np"] / (tmv * 1e8), -0.3, 0.3), np.nan)

    # --- G1: Preannounce / Realized Deduct YoY (10) ---
    g1_base = np.where((p_pos > 0.5) & np.isfinite(p_amp), np.maximum(p_amp, np.nan_to_num(dqy * 100.0, nan=-999.0)), dqy * 100.0)
    g1_c = np.clip(g1_base, -50.0, 200.0)
    peg_g1 = np.where((pe > 0) & (g1_c > 5.0), np.clip(pe / np.clip(g1_c, 10.0, 150.0), 0.2, 2.5), np.nan)
    peg_g1_inv = 1.5 - peg_g1

    reg("a6_g1_growth_rate", g1_c, "G1 realized deduct / positive preannounce growth %")
    reg("a6_peg_g1_inv", peg_g1_inv, "S3_D4_06 1.5 - PEG_G1 growth-adjusted value")
    reg("a6_peg_g1_sweet_gate", np.where(np.isfinite(peg_g1), np.where((peg_g1 >= 0.3) & (peg_g1 <= 1.2), 1.0, np.where(peg_g1 > 2.0, -0.5, 0.0)), np.nan), "PEG_G1 0.3-1.2 sweet spot gate")
    reg("a6_pre_imp_ep", p_imp_ep, "G1 management preannounce implied annual E/P yield")
    reg("a6_g1_lynch_total_yield", np.where((pe > 0) & np.isfinite(g1_c), np.clip(1.0 / np.maximum(pe, 1.0) + g1_c / 1000.0, -0.2, 0.5), np.nan), "Lynch earnings yield + G1 growth score")
    reg("a6_sw2_rk_peg_g1", within_sw_rank_pct(peg_g1_inv, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 rank of PEG_G1 value")
    reg("a6_g1_minus_pe_spread", cs_rank_pct(g1_c, trad) - cs_rank_pct(np.where(pe > 0, pe, np.nan), trad), "G1 growth rank minus PE_pit rank")
    reg("a6_g1_growth_to_ps", np.where(ps > 0, np.clip(g1_c / np.maximum(ps, 0.5), -20.0, 50.0), np.nan), "G1 growth / PS_pit efficiency")
    reg("a6_g1_peg_x_ocf", np.where(ocf_ni >= 0.6, peg_g1_inv, np.minimum(peg_g1_inv, 0.0) - 0.3), "G1 PEG gated by OCF/NI >= 0.60")
    reg("a6_sw3_rk_peg_g1", within_sw_rank_pct(peg_g1_inv, sw3, trad, unk_id=unk3, min_peers=2), "Intra-SW3 rank of PEG_G1 value")
    del g1_base, peg_g1, p_amp, p_pos, p_imp_ep

    # --- G2: Order / Contract-Liability / Prepay Backed Growth (8) ---
    g2_c = np.clip((0.5 * np.nan_to_num(cly, nan=rqy) + 0.5 * rqy) * 100.0, -50.0, 200.0)
    peg_g2 = np.where((pe > 0) & (g2_c > 5.0), np.clip(pe / np.clip(g2_c, 10.0, 150.0), 0.2, 2.5), np.nan)
    peg_g2_inv = 1.5 - peg_g2
    ev_gp_ord = gp_ev * (1.0 + np.clip(np.nan_to_num(clq, nan=0.0), -0.3, 1.0))
    reg("a6_g2_order_growth", g2_c, "G2 order-backlog backed revenue growth %")
    reg("a6_peg_g2_inv", peg_g2_inv, "1.5 - PEG_G2 order-backed growth valuation")
    reg("a6_ev_gp_order_adj", ev_gp_ord, "GP/EV adjusted by contract liability inflow")
    reg("a6_cl_backlog_to_ps", np.where(ps > 0, np.clip(st["cl_rq"] / np.maximum(ps, 0.5), 0.0, 2.0), np.nan), "Order backlog per unit PS_pit")
    reg("a6_sw2_rk_peg_g2", within_sw_rank_pct(peg_g2_inv, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 rank of PEG_G2 value")
    reg("a6_g2_minus_ps_spread", cs_rank_pct(g2_c, trad) - cs_rank_pct(np.where(ps > 0, ps, np.nan), trad), "G2 order-growth rank minus PS_pit rank")
    reg("a6_g2_prep_backed_gp_ev", gp_ev * (1.0 + np.clip(np.nan_to_num(st["prep_cq_qoq"], nan=0.0), -0.2, 0.5)), "GP/EV adjusted by prepayment supply lock-in")
    reg("a6_sw2_rk_ev_gp_order", within_sw_rank_pct(ev_gp_ord, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 order-adjusted GP/EV rank")
    del cly, peg_g2, ev_gp_ord
    ds._lru.clear()

    # --- G3: TTM & Sequential Run-Rate Annualized Valuation (16) ---
    seq_src = np.where(np.isfinite(sjlhz), sjlhz, np.clip(st["dnp_q_qoq"], -0.3, 0.8))
    g3_seq = ((1.0 + np.clip(seq_src, -0.3, 0.8)) ** 2 - 1.0) * 100.0
    g3_yoy = dqy * 100.0
    g3_blend = 0.5 * g3_yoy + 0.5 * g3_seq
    peg_g3_y = np.where((pe > 0) & (g3_yoy > 5.0), np.clip(pe / np.clip(g3_yoy, 10.0, 150.0), 0.2, 2.5), np.nan)
    peg_g3_s = np.where((pe > 0) & (g3_seq > 5.0), np.clip(pe / np.clip(g3_seq, 15.0, 160.0), 0.2, 2.5), np.nan)
    peg_g3_b = np.where((pe > 0) & (g3_blend > 5.0), np.clip(pe / np.clip(g3_blend, 10.0, 150.0), 0.2, 2.5), np.nan)
    peg_g3_inv = 1.5 - peg_g3_b

    reg("a6_g3_seq_runrate", g3_seq, "G3 sequential annualized NP run-rate %")
    reg("a6_peg_g3_yoy_inv", 1.5 - peg_g3_y, "1.5 - PEG_G3 (realized YoY)")
    reg("a6_peg_g3_seq_inv", 1.2 - peg_g3_s, "S3_D4_07 1.2 - PEG_G3 (sequential run-rate)")
    reg("a6_peg_g3_blend_inv", peg_g3_inv, "1.5 - PEG_G3 (YoY + sequential blend)")
    reg("a6_peg_g3_sweet_04_12", np.where(np.isfinite(peg_g3_b), np.where((peg_g3_b >= 0.4) & (peg_g3_b <= 1.2), 1.0, np.where(peg_g3_b > 2.0, -0.5, 0.0)), np.nan), "S3F_D7_10 PEG_G3 0.4-1.2 sweet spot")
    reg("a6_anti_peg_12_20_deadzone", np.where(np.isfinite(peg_g3_b), np.where((peg_g3_b > 1.2) & (peg_g3_b <= 2.0), -1.0, np.where(peg_g3_b <= 1.2, 0.5, -0.5)), np.nan), "S3F_D7_04 shield vs 1.2-2.0 PEG valuation deadzone")
    reg("a6_anti_sub02_cyc_trap", np.where(np.isfinite(peg_g3_y) & (peg_g3_y <= 0.25) & (gmq_q < 0), -1.0, 0.3), "Anti-sub-0.25 optical PEG cyclical trap shield")
    reg("a6_sw2_rk_peg_g3", within_sw_rank_pct(peg_g3_inv, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 rank of PEG_G3")
    reg("a6_sw3_rk_peg_g3", within_sw_rank_pct(peg_g3_inv, sw3, trad, unk_id=unk3, min_peers=2), "Intra-SW3 rank of PEG_G3")
    rev_ps = np.where(ps > 0, np.clip((rqy * 100.0) / np.maximum(ps, 0.5), -10.0, 30.0), np.nan)
    gm_ps = np.where(ps > 0, np.clip((gmq * 100.0) / np.maximum(ps, 0.5), -5.0, 25.0), np.nan)
    r40_ps = np.where(ps > 0, np.clip(((rqy + np.nan_to_num(opm_q, nan=0.0)) * 100.0) / np.maximum(ps, 0.5), -20.0, 40.0), np.nan)
    reg("a6_rev_growth_to_ps", rev_ps, "S3F_D7_02 Rev growth % / PS_pit")
    reg("a6_gm_matched_ps", gm_ps, "Gross Margin % / PS_pit valuation profitability match")
    reg("a6_rule40_vs_ps", r40_ps, "(RevYoY + OpMargin)% / PS_pit efficiency")
    fcf_g3 = np.clip(fcf_ev * 100.0 + np.clip(g3_seq, -30.0, 80.0) * 0.5, -30.0, 60.0)
    reg("a6_fcf_ev_plus_g3", fcf_g3, "FCF/EV yield + 0.5 * sequential G3 run-rate")
    reg("a6_justified_pb_roe_sw2", within_sw_rank_pct(st["roe_t"], sw2, trad, unk_id=unk2, min_peers=3) - within_sw_rank_pct(np.where(pb > 0, pb, np.nan), sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 ROE rank minus PB rank justified PB residual")
    reg("a6_pe_repair_with_gm_turn", np.where(np.isfinite(pe_c2) & (gmq_q >= 0.01), pe_c2, 0.0), "2Y PE compression backed by GM QoQ turn")
    reg("a6_ps_repair_with_rev_accel", np.where(np.isfinite(ps_c2) & (rqa >= 0.05), ps_c2, 0.0), "2Y PS compression backed by Rev acceleration")
    del sjlhz, seq_src, g3_seq, g3_yoy, peg_g3_y, peg_g3_s, pe_c2, ps_c2, r40_ps
    ds._lru.clear()

    # --- G4: Industry-Chain Peer-Validated Growth & Wave 8 Cluster Rulers (22) ---
    s2c = np.clip(sw2, 0, n_sw2 - 1)
    s2_gp_m = np.where((sw2 != unk2) & (sw2 >= 0), ds["sw2_gp_med"][rows_ix, s2c], np.nan)
    g4_c = np.clip(0.5 * np.clip(st["gp_t_yoy"] * 100.0, -30.0, 150.0) + 0.5 * np.clip(s2_gp_m * 100.0, -30.0, 150.0), -30.0, 150.0)
    peg_g4 = np.where((pe > 0) & (g4_c > 5.0), np.clip(pe / np.clip(g4_c, 10.0, 150.0), 0.2, 2.5), np.nan)
    peg_g4_inv = 1.5 - peg_g4
    reg("a6_g4_ind_validated_g", g4_c, "G4 stock + SW2 peer median gross-profit growth %")
    reg("a6_peg_g4_inv", peg_g4_inv, "1.5 - PEG_G4 industry-validated growth valuation")
    reg("a6_sw2_rk_peg_g4", within_sw_rank_pct(peg_g4_inv, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 rank of PEG_G4")
    reg("a6_g4_rev_to_ps_sw2", within_sw_rank_pct(np.where(ps > 0, (0.5 * rqy + 0.5 * np.nan_to_num(s2_gp_m, nan=rqy)) / np.maximum(ps, 0.5), np.nan), sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 G4 growth / PS_pit")

    # Cluster masks mapped from causal SW1
    sw1_names = voc["sw1"]
    tech_set = np.array([nm in TECH_TMT_SW1 for nm in sw1_names], dtype=bool)
    cyc_set = np.array([nm in HARD_CYCLICAL_SW1 for nm in sw1_names], dtype=bool)
    cons_set = np.array([nm in CONSUMER_PHARMA_SW1 for nm in sw1_names], dtype=bool)
    s1_c = np.clip(sw1, 0, len(sw1_names) - 1)
    is_tech = tech_set[s1_c]
    is_cyc = cyc_set[s1_c]
    is_cons = cons_set[s1_c]

    rev_ps_med = np.full((M, 1), 0.0, dtype=np.float32)
    for t in range(M):
        mk = trad[t] & np.isfinite(rev_ps[t])
        if mk.any():
            rev_ps_med[t, 0] = np.float32(np.median(rev_ps[t, mk]))
    reg("a6_tech_peg_le12", np.where(is_tech, ((peg_g3_b > 0) & (peg_g3_b <= 1.2)).astype(np.float32), 0.3), "S3F_D7_01 TechGrowth dynamic PEG <= 1.2")
    reg("a6_tech_rev_ps_scissor", np.where(is_tech, rev_ps, rev_ps_med), "S3F_D7_02 TechGrowth Rev growth / PS_pit")
    reg("a6_tech_highg_ps_le10", np.where(is_tech, ((rqy >= 0.25) & (ps > 0) & (ps <= 10.0)).astype(np.float32), 0.3), "S3F_D7_03 TechGrowth high-growth PS<=10")
    reg("a6_cyc_gm_turn_anchor", np.where(is_cyc, (gmq_q >= 0.015).astype(np.float32), 0.3), "S3F_D7_05 HardCyclical GM QoQ inflection")
    reg("a6_cyc_lowpb_gm_turn", np.where(is_cyc, ((pb > 0) & (pb <= 2.5) & (gmq_q >= 0.01)).astype(np.float32), 0.3), "S3F_D7_06 HardCyclical PB<=2.5 + GM turn")
    glut_d = (st["neg_inv_sc"] < -0.20) | ((st["capex_3y_pk"] > 0.5) & (r250 > 0.80))
    reg("a6_cyc_anti_inv_capex_glut", np.where(is_cyc & glut_d, -1.0, 0.2), "S3F_D7_07 HardCyclical anti-glut shield")
    reg("a6_cons_ocf_gm_turn", np.where(is_cons, ((ocf_ni >= 0.80) & (gmq_q >= 0.01)).astype(np.float32), 0.3), "S3F_D7_08 ConsumerPharma OCF>=0.8 + GM turn")
    reg("a6_cons_ocf_anchor", np.where(is_cons, ocf_ni, 0.8), "S3F_D7_09 ConsumerPharma OCF/NI quality")

    # S3F_D8_07 Cluster-routed universal ruler (continuous!)
    rk_tech = cs_rank_pct(rev_ps, trad)
    rk_cyc = 0.5 * cs_rank_pct(gmq_q, trad) + 0.5 * cs_rank_pct(np.where((pb > 0) & (gmq_q > 0), 1.0 / np.maximum(pb, 0.3), -1.0), trad)
    rk_cons = 0.5 * cs_rank_pct(ocf_ni, trad) + 0.5 * cs_rank_pct(peg_g1_inv, trad)
    routed = np.where(is_tech, rk_tech, np.where(is_cyc, rk_cyc, np.where(is_cons, rk_cons, cs_rank_pct(peg_g4_inv, trad))))
    reg("a6_cluster_routed_ruler", routed, "S3F_D8_07 style-cluster routed valuation ruler")

    reg("a6_sw2_rk_gp_ev_val", within_sw_rank_pct(gp_ev, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 Gross Profit / EV rank")
    reg("a6_sw2_rk_fcf_plus_g3", within_sw_rank_pct(fcf_g3, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 FCF + G3 growth rank")
    reg("a6_sw2_rk_justified_pb", within_sw_rank_pct(st["roe_t"] / np.maximum(np.where(pb > 0, pb, np.nan), 0.3), sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 ROE/PB value-creation rank")
    reg("a6_sw2_rk_rev_ps", within_sw_rank_pct(rev_ps, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 RevGrowth / PS rank")
    reg("a6_sw2_rk_gm_ps", within_sw_rank_pct(gm_ps, sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 GrossMargin / PS rank")
    reg("a6_ev_gp_x_gm_qoq", gp_ev * (1.0 + np.clip(np.nan_to_num(gmq_q, nan=0.0) * 10.0, -0.5, 1.5)), "GP/EV amplified by margin expansion")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g_stack = np.stack([g1_c, g2_c, g3_blend, g4_c], axis=0)
        g_min = np.nanmin(g_stack, axis=0)
        g_mean = np.nanmean(g_stack, axis=0)
    peg_min_c = np.where((pe > 0) & (g_min > 5.0), 1.5 - np.clip(pe / np.clip(g_min, 10.0, 150.0), 0.2, 2.5), np.nan)
    peg_mean_c = np.where((pe > 0) & (g_mean > 5.0), 1.5 - np.clip(pe / np.clip(g_mean, 10.0, 150.0), 0.2, 2.5), np.nan)
    reg("a6_g1g2g3g4_min_peg_inv", peg_min_c, "Conservative 1.5 - PE / min(G1..G4)")
    reg("a6_g1g2g3g4_mean_peg_inv", peg_mean_c, "Consensus 1.5 - PE / mean(G1..G4)")
    a6_grand = (cs_rank_pct(peg_g1_inv, trad) + cs_rank_pct(peg_g2_inv, trad) + cs_rank_pct(peg_g3_inv, trad) + cs_rank_pct(peg_g4_inv, trad) + cs_rank_pct(routed, trad) + cs_rank_pct(fcf_g3, trad)) / 6.0
    reg("a6_grand_valuation_composite", a6_grand, "A6 grand D8-compliant G1..G4 valuation composite")
    del g1_c, g2_c, g3_blend, g4_c, g_stack, g_min, g_mean, peg_min_c, peg_mean_c, fcf_g3, peg_g2_inv, glut_d, rev_ps, gm_ps, peg_g3_b, peg_g4
    del rk_tech, rk_cyc, rk_cons, is_tech, is_cyc, is_cons, pe, pb, ps, tmv, r250, ev, rqy, rqa, dqy, gmq, gmq_q, opm_q, clq, ocf_ni, gp_ev, s2_gp_m
    ds._lru.clear()
    gc.collect()

    return {"peg_g1_inv": peg_g1_inv, "peg_g3_inv": peg_g3_inv, "peg_g4_inv": peg_g4_inv, "routed": routed, "a6_grand": a6_grand, "fcf_ev": fcf_ev}


def run_a7(ds: DiskArrayStore, fc: FactorCollector, st: dict[str, np.ndarray], a5: dict[str, np.ndarray], a6: dict[str, np.ndarray]) -> None:
    """Emit 70 high-purity `A7_CrossDomain_PreInteraction` cross-domain resonance factors."""
    D = "A7_CrossDomain_PreInteraction"
    trad = ds["trad_e"]
    sw2, sw3 = ds["sw2_e"], ds["sw3_e"]
    voc = ds["vocab"]
    unk2, unk3 = voc["unk2"], voc["unk3"]
    n_sw2, n_sw3 = len(voc["sw2"]), len(voc["sw3"])
    M, N = trad.shape
    rows_ix = np.arange(M)[:, None]

    def reg(name, mat, desc="", gran="continuous"):
        arr = np.where(trad, np.asarray(mat, dtype=np.float32), np.nan).astype(np.float32)
        fc.add(name, D, arr, desc, gran, "10y_full")
        return arr

    # Core building blocks across A1..A6
    rqy = np.clip(st["rev_q_yoy"], -0.5, 2.5)
    rqa = np.clip(st["rev_q_accel"], -1.5, 2.0)
    dqy = np.clip(st["dnp_q_yoy"], -1.0, 5.0)
    gmq, gmq_q, gmq_y = st["gm_q"], st["gm_q_qoq"], st["gm_q_yoy"]
    nisc = np.clip(st["neg_inv_sc"], -1.0, 1.0)
    clq = np.clip(st["cl_qoq"], -0.8, 3.0)
    opx_q = st["opex_qoq"]
    ocf_ni = np.clip(st["ocf_ni_t"], -1.0, 4.0)
    roic = st["roic_t"]
    roic_sw = np.clip(-np.abs(roic - 0.16), -1.0, 0.0)
    gp_ev = np.clip(st["gp_t_yi"] / np.maximum(ds["tmv_e"] + np.maximum(0.0, np.nan_to_num(st["dnet_yi"], nan=0.0)), 1.0), -0.3, 0.8)
    dy = np.where((ds["tmv_e"] > 0.1) & np.isfinite(ds["dat12_e"]), np.clip(ds["dat12_e"] / np.maximum(ds["tmv_e"], 0.1), 0.0, 0.25), np.nan)

    cur_pm, prev1_pm, pk12_pm = ds["pm_cur_pm"], ds["pm_prev1_pm"], ds["pm_pk12_pm"]
    t30_4q, pm_drop = ds["pm_t30_cnt_4q"], ds["pm_pm_drop_pk"]
    wchg, avg_wt, avg_wt_qoq = ds["pm_cur_wchg"], ds["pm_cur_avg_wt"], ds["pm_avg_wt_qoq"]
    dd2y = ds["dd_2y_pt_e"]
    fmv, pe, ar20, vol60 = ds["fmv_e"], ds["pe_pit_e"], ds["amt_ratio_20_e"], ds["vol60_e"]
    p_amp, p_pos, p_neg = ds["pre_amp"], ds["pre_pos"], ds["pre_neg"]
    dl_e, r20, r60, r120, r250 = ds["dl_e"], ds["r20_e"], ds["r60_e"], ds["r120_e"], ds["r250_e"]

    s2c = np.clip(sw2, 0, n_sw2 - 1)
    s2_cx_pct = np.where((sw2 != unk2) & (sw2 >= 0), ds["sw2_cx_pct3y"][rows_ix, s2c], np.nan)
    s2_cx_yoy = np.where((sw2 != unk2) & (sw2 >= 0), ds["sw2_cx_yoy"][rows_ix, s2c], np.nan)
    s2_cp_dn = np.where((sw2 != unk2) & (sw2 >= 0), ds["sw2_cip_down_q"][rows_ix, s2c], np.nan)
    s2_rev_t = np.where((sw2 != unk2) & (sw2 >= 0), ds["sw2_rev_t"][rows_ix, s2c], np.nan)
    s3c = np.clip(sw3, 0, n_sw3 - 1)
    s3_cx_yoy = np.where((sw3 != unk3) & (sw3 >= 0), ds["sw3_cx_yoy"][rows_ix, s3c], np.nan)
    s3_cnt = np.where((sw3 != unk3) & (sw3 >= 0), ds["sw3_cnt"][rows_ix, s3c], np.nan)

    # Old-king crack count (0..5)
    ok_cracks = (
        ((pe > 0) & (pe < 20.0) & (dqy > 0.50) & (gmq_q < -0.015)).astype(np.float32)
        + ((pe > 0) & (pe < 20.0) & (dqy > 0.50) & (nisc < -0.20)).astype(np.float32)
        + ((pe > 0) & (pe < 20.0) & (dqy > 0.50) & (ocf_ni < 0.40)).astype(np.float32)
        + ((st["capex_3y_pk"] > 0.5) & (r250 > 1.00)).astype(np.float32)
        + ((cur_pm >= 4.0) & (wchg < 0.0) & (pe > 0) & (pe < 20.0)).astype(np.float32)
    )
    ok_safe = 1.0 - np.clip(ok_cracks / 2.0, 0.0, 1.5)

    # Precomputed ranks
    rk_nisc = cs_rank_pct(nisc, trad)
    rk_gmq = cs_rank_pct(gmq_q, trad)
    rk_clq = cs_rank_pct(clq, trad)
    rk_rqa = cs_rank_pct(rqa, trad)
    rk_ocf = cs_rank_pct(ocf_ni, trad)
    rk_fcf = cs_rank_pct(a6["fcf_ev"], trad)
    rk_dy = cs_rank_pct(dy, trad)
    rk_tight = cs_rank_pct(1.0 - s2_cx_pct, trad)
    rk_ir60 = cs_rank_pct(a5["ir60"], trad)
    rk_r2ir = cs_rank_pct(a5["r2_x_ir"], trad)
    rk_air = cs_rank_pct(a5["clean_air"], trad)
    rk_w40 = cs_rank_pct(a5["wash40"], trad)
    rk_peg3 = cs_rank_pct(a6["peg_g3_inv"], trad)
    rk_peg4 = cs_rank_pct(a6["peg_g4_inv"], trad)
    rk_pmwc = cs_rank_pct(wchg, trad)
    rk_awt = cs_rank_pct(avg_wt, trad)

    # --- 1. Wave 8 S3F_D8 Composite Resonances (10) ---
    reg("a7_w8_d801_invsc_x_gm_turn", ((nisc >= 0.10) & (gmq_q >= 0.01)).astype(np.float32) * (0.5 * rk_nisc + 0.5 * rk_gmq), "S3F_D8_01 neg inv scissors x GM turn")
    reg("a7_w8_d802_opex_gm_rev_accel", ((opx_q <= -0.01) & (gmq_q >= 0.01) & (rqa >= 0.05)).astype(np.float32), "S3F_D8_02 OpEx leverage + GM turn + Rev accel", "binary")
    reg("a7_w8_d803_backlog_gm_cash", ((clq >= 0.15) & (gmq_q >= 0.01) & (ocf_ni >= 0.70)).astype(np.float32), "S3F_D8_03 contract liab + GM + OCF triple confirm", "binary")
    reg("a7_w8_d804_preann_beat_clean_inv", ((p_pos > 0.5) & (p_amp >= 50.0) & (nisc >= -0.05)).astype(np.float32), "S3F_D8_04 preannounce beat >=50% + clean inv", "binary")
    reg("a7_w8_d805_pm_early_x_inflect", (((cur_pm >= 1) & (cur_pm <= 10) & (wchg > 0) & ((gmq_q >= 0.01) | (rqa >= 0.10)))).astype(np.float32) * np.clip(wchg + 1.0, 0.5, 4.0), "S3F_D8_05 early Top50 PM x GM/rev inflection")
    reg("a7_w8_d806_zero_crack_x_e6", (ok_cracks == 0).astype(np.float32) * a5["e6_f"], "S3F_D8_06 zero old-king crack x smooth E6 trend")
    reg("a7_w8_d807_routed_val_x_trend", a6["routed"] * a5["a5_grand"], "S3F_D8_07 cluster-routed valuation x trend")
    reg("a7_w8_d808_inflect_plus_safety", 0.30 * rk_nisc + 0.25 * rk_gmq + 0.20 * rk_clq + 0.25 * ok_safe, "S3F_D8_10 fundamental alpha minus old-king trap net")
    reg("a7_w8_d809_preann_x_backlog_x_gm", np.clip(np.nan_to_num(p_amp, nan=0.0) / 100.0, 0.0, 2.0) * (rk_gmq + rk_clq) * 0.5, "Preannounce strength x GM/order inflection")
    reg("a7_w8_d810_op_flywheel_cont", rk_nisc * rk_gmq * rk_rqa, "Continuous 3-way fundamental operating flywheel")

    # --- 2. A1 Fundamental Inflection x A3 NewFace vs Wave-2 (15) ---
    nf_gate = ((t30_4q == 0) & (cur_pm >= 1) & (cur_pm <= 5)).astype(np.float32)
    nf_soft = np.where(t30_4q == 0, np.clip(1.0 - cur_pm / 12.0 + 0.3 * np.clip(wchg, 0.0, 3.0), 0.1, 2.0), 0.1)
    w2_soft = ((dd2y >= 0.15) & (dd2y < 0.45)).astype(np.float32) * np.clip(pm_drop + 0.3, 0.2, 1.3)
    reg("a7_a1a3_newface_x_gm_turn", nf_soft * rk_gmq, "Track-switch new face x GM QoQ inflection")
    reg("a7_a1a3_newface_x_inv_sc", nf_soft * rk_nisc, "Track-switch new face x negative inventory scissors")
    reg("a7_a1a3_newface_x_backlog", nf_soft * rk_clq, "Track-switch new face x contract liability surge")
    reg("a7_a1a3_newface_x_preann", nf_soft * np.clip(np.nan_to_num(p_amp, nan=0.0) / 100.0 + 0.2 * p_pos, -0.5, 2.0), "Track-switch new face x earnings preannounce")
    reg("a7_a1a3_newface_x_opex_lev", nf_soft * cs_rank_pct(-opx_q, trad), "Track-switch new face x OpEx ratio compression")
    reg("a7_a1a3_newface_full_stack", nf_gate * (rk_gmq + rk_nisc + rk_rqa) / 3.0 * (ok_cracks == 0).astype(np.float32), "Wave 2 S3_D8_02 NewFace full-stack resonance")
    reg("a7_a1a3_wave2_x_gm_turn", w2_soft * rk_gmq * cs_rank_pct(avg_wt_qoq, trad), "Old-leader Wave-2 reset x GM turn x surviving PM slope")
    reg("a7_a1a3_wave2_x_inv_sc", w2_soft * rk_nisc, "Old-leader Wave-2 reset x clean inventory scissors")
    reg("a7_a1a3_wave2_x_backlog", w2_soft * rk_clq, "Old-leader Wave-2 reset x order backlog expansion")
    reg("a7_a1a3_wave2_full_stack", (pm_drop >= 0.40).astype(np.float32) * w2_soft * (0.4 * rk_gmq + 0.3 * rk_clq + 0.3 * rk_peg3), "Wave 2 S3_D8_03 continuation flagship stack")
    reg("a7_a1a3_pm_early_x_gp_yoy", rk_pmwc * cs_rank_pct(st["gp_q_yoy"], trad), "Top50 PM weight add x gross profit YoY surge")
    reg("a7_a1a3_pm_conv_x_ocf", rk_awt * rk_ocf, "Top50 PM NAV conviction x OCF cash conversion")
    reg("a7_a1a3_fresh4q_x_rev_accel", np.where(ds["pm_prev4_max_pm"] <= 2, rk_rqa, 0.2 * rk_rqa), "Under-owned <=2 PM x revenue YoY acceleration")
    reg("a7_a1a3_fh_lowbase_x_gm", np.where(ds["fh_hpf"] <= 8.0, rk_gmq + 0.5 * cs_rank_pct(ds["fh_hpfy"], trad), 0.2), "Low broad-fund base x GM QoQ expansion")
    reg("a7_a1a3_young_chip_x_inflect", (dl_e <= 1250.0).astype(np.float32) * (0.5 * rk_gmq + 0.5 * rk_nisc), "Young <5Y light chip x GM/inventory inflection")

    # --- 3. A4 Supply Contraction / FCF / Div x A5 Trend Breakout (15) ---
    reg("a7_a4a5_sw2_tight_x_break250", rk_tight * cs_rank_pct(a5["d_h250"], trad), "SW2 supply trough x 52W breakout")
    reg("a7_a4a5_sw2_tight_x_r2ir", rk_tight * rk_r2ir, "SW2 supply trough x smooth trend R2*IR")
    reg("a7_a4a5_sw2_tight_x_bull_ma", rk_tight * a5["bull_20_60_120"] * rk_ir60, "SW2 supply trough x Bull MA stack")
    reg("a7_a4a5_sw3_scarcity_x_trend", cs_rank_pct(1.0 / np.maximum(s3_cnt, 1.0), trad) * a5["a5_grand"], "SW3 niche scarcity x clean breakout trend")
    reg("a7_a4a5_sw3_tight_x_clean_air", cs_rank_pct(-s3_cx_yoy, trad) * rk_air, "SW3 CapEx contraction x minimal overhead trapped supply")
    reg("a7_a4a5_sw2_cip_dn_x_rs60", cs_rank_pct(s2_cp_dn, trad) * cs_rank_pct(r60, trad), "SW2 consecutive CIP contraction x 60d RS")
    reg("a7_a4a5_fcf_ev_x_r2ir", rk_fcf * rk_r2ir, "High FCF/EV cash cow x smooth trend R2*IR")
    reg("a7_a4a5_fcf_ev_x_washout", rk_fcf * rk_w40, "High FCF/EV x institutional volume washout")
    reg("a7_a4a5_fcf_ev_x_clean_air", rk_fcf * rk_air, "High FCF/EV x clean overhead air")
    reg("a7_a4a5_div_x_bull_ma", rk_dy * a5["bull_20_60_120"] * rk_ir60, "Cash dividend yield x bull MA primary trend")
    reg("a7_a4a5_div_x_low_vol_climb", rk_dy * cs_rank_pct(-vol60, trad) * cs_rank_pct(a5["low_zt"], trad), "Dividend low-vol steady trend climber")
    reg("a7_a4a5_gp_ev_x_r2ir", cs_rank_pct(gp_ev, trad) * rk_r2ir, "Novy-Marx GP/EV x smooth trend R2*IR")
    reg("a7_a4a5_roic_sweet_x_break", cs_rank_pct(roic_sw, trad) * cs_rank_pct(a5["d_h250"], trad), "ROIC 16% sweet spot x 52W breakout")
    reg("a7_a4a5_share_gain_x_ir60", cs_rank_pct(np.where(s2_rev_t > 1.0, st["rev_t_yi"] / np.maximum(s2_rev_t, 1.0), np.nan), trad) * rk_ir60, "SW2 leader share x 60d trend IR")
    reg("a7_a4a5_supply_cash_break_comp", (rk_tight + rk_fcf + rk_r2ir + rk_air) / 4.0, "4-pillar supply-trough + FCF + smooth breakout")

    # --- 4. A2 Inverted-U Sweet Spot x A3/A4/A5 (15) ---
    s_rev = _tent(rqy, 0.15, 0.275, 0.40, -0.10, 1.00)
    s_gm = _tent(gmq, 0.25, 0.325, 0.40, 0.08, 0.65)
    s_fmv = _tent(fmv, 80.0, 220.0, 500.0, 20.0, 1500.0)
    s_amt = _tent(ar20, 0.80, 1.05, 1.30, 0.30, 2.50)
    s_pm = _tent(cur_pm, 3.0, 6.0, 10.0, 0.0, 18.0)

    reg("a7_a2a3_fund_sweet_x_low_crowd", 0.5 * (np.nan_to_num(s_rev, nan=0.0) + np.nan_to_num(s_gm, nan=0.0)) * nf_soft, "Inverted-U rev/GM sweet spot x low PM crowding")
    reg("a7_a2a3_fmv_sweet_x_pm_early", np.nan_to_num(s_fmv, nan=0.0) * (1.0 + np.nan_to_num(s_pm, nan=0.0)) * np.clip(wchg + 1.0, 0.2, 3.0), "80-500yi float sweet spot x 3-10 PM adding")
    reg("a7_a2a3_gentle_vol_x_newface", np.nan_to_num(s_amt, nan=0.0) * nf_soft * a5["e6_f"], "Gentle 0.8-1.3x accumulation x low crowding x smooth trend")
    reg("a7_a2a4_capex_sweet_x_fcf", _tent(st["cap_rt"], 0.05, 0.10, 0.15, 0.0, 0.30) * rk_fcf, "CapEx 5-15% sweet spot x FCF/EV")
    reg("a7_a2a4_roic_sweet_x_supply", cs_rank_pct(roic_sw, trad) * rk_tight, "ROIC 16% bell x SW2 supply trough")
    reg("a7_a2a5_sweet_fund_x_e6_trend", 0.5 * (cs_rank_pct(s_rev, trad) + cs_rank_pct(s_gm, trad)) * a5["e6_f"], "Inverted-U rev/GM sweet spot x E6 smooth trend")
    reg("a7_a2a5_fmv_sweet_x_r2ir", cs_rank_pct(s_fmv, trad) * rk_r2ir, "80-500yi elasticity band x smooth 60d trend")
    reg("a7_a2a5_pos250_sweet_x_gm", _tent(np.where(ds["hi250_e"] > ds["lo250_e"], (ds["ac_e"] - ds["lo250_e"]) / np.maximum(ds["hi250_e"] - ds["lo250_e"], 1e-4), np.nan), 0.55, 0.72, 0.88, 0.15, 1.05) * rk_gmq, "Mid-climb 250d price zone x GM turn")
    reg("a7_a2a5_dnp_sweet_x_washout", _tent(dqy, 0.30, 0.55, 0.80, -0.20, 2.00) * rk_w40, "Deduct NP 30-80% sweet spot x washout resilience")
    reg("a7_a2a6_gm_sweet_x_peg3", cs_rank_pct(s_gm, trad) * rk_peg3, "GM 25-40% sweet spot x G3 PEG value")
    reg("a7_a2a6_rev_sweet_x_peg4", cs_rank_pct(s_rev, trad) * rk_peg4, "Rev 15-40% sweet spot x G4 industry-validated PEG")
    reg("a7_a2a3_dd2y_sweet_x_pm_slope", _tent(dd2y, 0.15, 0.30, 0.45, 0.0, 0.70) * cs_rank_pct(avg_wt_qoq, trad), "15-45% Wave-2 pullback sweet spot x surviving PM slope")
    reg("a7_a2a4_div_sweet_x_fcf_cov", _tent(dy, 0.02, 0.035, 0.05, 0.0, 0.09) * rk_fcf, "2-5% quality dividend sweet spot x FCF/EV")
    reg("a7_a2a5_vol_sweet_x_anom_hr", _tent(vol60, 0.25, 0.35, 0.45, 0.10, 0.75) * cs_rank_pct(ds["anom_headroom_e"], trad), "25-45% vol sweet spot x regulatory anomaly headroom")
    reg("a7_a2_anti_overheat_x_all", (cs_rank_pct(s_rev, trad) + cs_rank_pct(s_gm, trad) + cs_rank_pct(s_amt, trad) + rk_peg3) / 4.0 * ok_safe, "Sweet-spot quartet gated by anti-overheat & old-king shield")

    # --- 5. A1 x A4 x A6 & All-6-Era All-Weather Master Intersections (15) ---
    reg("a7_a1a6_gm_turn_x_peg1", rk_gmq * cs_rank_pct(a6["peg_g1_inv"], trad), "GM QoQ turn x G1 PEG value")
    reg("a7_a1a6_inv_sc_x_peg3", rk_nisc * rk_peg3, "Negative inventory scissors x G3 PEG value")
    reg("a7_a1a6_backlog_x_peg4", rk_clq * rk_peg4, "Contract liability surge x G4 PEG value")
    reg("a7_a1a4a6_moat_growth_peg", (rk_gmq + rk_fcf + rk_peg4 + rk_nisc) / 4.0, "Margin turn + FCF/EV + G4 PEG + clean inventory")
    reg("a7_a5a6_smooth_20cm_x_peg", cs_rank_pct(a5["ir60"] * np.where(ds["is_20_e"] > 0.5, 1.25, 1.0), trad) * rk_peg3, "Smooth 20cm trend x G3 PEG value")
    reg("a7_a5a6_break_x_routed_val", a5["a5_grand"] * a6["routed"], "Breakout structure x cluster-routed valuation")
    reg("a7_a3a5a6_newface_trend_peg", nf_soft * a5["e6_f"] * rk_peg3, "NewFace x E6 smooth trend x G3 PEG")
    reg("a7_a3a5_pm_conv_x_clean_air", rk_awt * rk_air * rk_w40, "PM NAV conviction x clean overhead x washout resilience")
    reg("a7_a3a5_low_zt_x_pm_add", cs_rank_pct(a5["low_zt"], trad) * rk_pmwc * ok_safe, "Low-ZT steady trend x Top50 PM add x zero cracks")
    reg("a7_a4a6_fcf_x_g4_peg_x_tight", (rk_fcf + rk_peg4 + rk_tight) / 3.0, "Supply trough + FCF/EV + G4 PEG defensive alpha")
    reg("a7_a1a4a5_sw2_leader_moat", within_sw_rank_pct(gmq_q, sw2, trad, unk_id=unk2, min_peers=3) * within_sw_rank_pct(a6["fcf_ev"], sw2, trad, unk_id=unk2, min_peers=3) * within_sw_rank_pct(a5["ir60"], sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 triple leader: GM turn x FCF/EV x 60d IR")
    reg("a7_a1a3a5_sw2_alpha_leader", within_sw_rank_pct(nisc, sw2, trad, unk_id=unk2, min_peers=3) * within_sw_rank_pct(wchg, sw2, trad, unk_id=unk2, min_peers=3) * within_sw_rank_pct(a5["clean_air"], sw2, trad, unk_id=unk2, min_peers=3), "Intra-SW2 clean-inv x PM-add x clean-overhead leader")
    reg("a7_all_era_growth_ballast_blend", 0.30 * (0.5 * rk_gmq + 0.5 * rk_nisc) + 0.30 * (0.5 * rk_fcf + 0.5 * rk_dy) + 0.25 * a5["e6_f"] + 0.15 * rk_peg4, "6-Era Balanced Growth + Cash Ballast + Smooth Trend")
    reg("a7_all_era_inflect_plus_supply", 0.35 * (0.4 * rk_nisc + 0.3 * rk_gmq + 0.3 * rk_clq) + 0.35 * (0.5 * rk_tight + 0.5 * rk_fcf) + 0.30 * a5["a5_grand"], "6-Era Inflection + Supply Contraction + Trend Master")
    reg("a7_w2a_grand_steel_composite", (0.20 * (0.5 * rk_nisc + 0.5 * rk_gmq) + 0.20 * (0.5 * rk_pmwc + 0.5 * rk_awt) + 0.20 * (0.5 * rk_tight + 0.5 * rk_fcf) + 0.20 * a5["a5_grand"] + 0.20 * rk_peg4) * ok_safe, "W2A 7-Domain Grand Steel Composite")


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--deps-dir", required=True)
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=("slice", "cache_selected"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    ds = DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2)
    out_idx = ds["out_idx"]
    keep_names = set(json.loads(Path(args.keep_json).read_text(encoding="utf-8"))) if args.keep_json else None
    cutoff_tag = "trunc2024" if args.cutoff == "2024-12-31" else ("full" if not args.cutoff else args.cutoff.replace("-", ""))
    fc = FactorCollector(args.mode, Path(args.out_dir), out_idx if args.mode == "slice" else None, keep_names, cutoff_tag)

    a5_vars = run_a5(ds, fc)
    ds._lru.clear()
    gc.collect()
    st = _get_stmt_cols(ds)
    fp = _get_fp_cols(ds)
    a6_vars = run_a6(ds, fc, st, fp)
    fp.clear()
    del fp
    st.clear()
    ds._lru.clear()
    gc.collect()
    run_a7(ds, fc, st, a5_vars, a6_vars)
    st.clear()
    ds._lru.clear()
    del st, a5_vars, a6_vars
    gc.collect()

    if args.mode == "slice":
        (Path(args.out_dir) / f"_manifest_part3_{cutoff_tag}.json").write_text(json.dumps(fc.registry, ensure_ascii=False, indent=2), encoding="utf-8")
    rss = check_mem("Part3_A5_A6_A7_complete")
    print(f"[Part3 DONE] A5+A6+A7 emitted {len(fc.registry)} factors in {time.time()-t0:.1f}s | RSS={rss:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
