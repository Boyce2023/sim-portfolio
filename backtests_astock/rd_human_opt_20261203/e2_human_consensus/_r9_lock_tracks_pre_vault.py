#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r9_lock_tracks_pre_vault.py — Strictly <= 2025-06-30 ONLY (ZERO VAULT!).
1. Polishes & LOCKS Track A (`sc_human` 15-pillar on Classic Liq10) with Base=40 (zero 100.0 tie-clipping).
2. Polishes & LOCKS Track B (`sc_deep_quant` 12-pillar on Wide Deep-Washout Pool, 2024-2026 Quant Specialist)
   with Base=40, refined zt20/zb3 & pe_pos & name genes, plateau check across [68..82], S1 & S2 & NOOCT.
3. Runs pre-VAULT `+-20%` neighborhood perturbation & Leave-One-Out pillar ablation on BOTH tracks!
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(WORK_DIR))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, simulate_exits_batch
from _r8b_fix8_sniper_calibration import sim_tp_fixed_stop
from _r8_sniper_deep_forge_24_25h1 import sim_arm_trail


def compute_sc_human_locked(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Track A: 15-Pillar Full-Modern Human-Consensus Scorecard (Base=40.0, 0..100, zero 100-saturation).
    Locked strictly inside IS + VAL_EX924 (<= 2025-06-30).
    """
    p = perturb or {}
    m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0); m_amp = p.get("amp", 1.0)
    m_hr = p.get("hr", 1.0); m_pos = p.get("pos", 1.0); m_zb = p.get("zb", 1.0); m_rz = p.get("rz", 1.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) if c in df.columns else np.full(len(df), default, float)

    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("d2_vol_ratio_pk", 0.5)
    amp = ga("d2_amp_t", 0.05)
    ampr = ga("d2_amp_ratio", 0.7)
    r1 = ga("d2_ret1_t", 0.0)
    clv = ga("d2_clv_t", 0.5)
    min_h10 = ga("d5_min_hr10_wave", 0.5)
    h10 = ga("d5_hr10_t", 0.5)
    min_h30 = ga("d5_min_hr30_wave", 0.5)
    h30 = ga("d5_hr30_t", 0.5)
    pos180 = ga("v33_pos180", 0.5)
    dma20 = ga("d2_dist_ma20", 0.10)
    pk_ma250 = ga("d1_pk_vs_ma250", 1.0)
    sw2dd = np.nan_to_num(ga("v33_sw2_dd120", 0.0), nan=0.0)
    pk_open = ga("d1_pk_tot_open_cnt", 0.0)
    big_y20 = ga("d1_big_yang_20", 2.0)
    wlen = ga("d1_wave_len_days", 14.0)
    kpl20 = ga("cs_kpl_in20d_clean", 0.0)
    kpl_cnt = ga("d7_kpl_concept_cnt", 5.0)
    old_m2y = ga("ng_old_monster_2y", 0.0)
    old_diff = ga("nc_hd_old_face_diff_plate", 0.0)
    outsider = ga("nc_is_pure_outsider_causal", 0.0)
    ir90 = ga("nc_has_ir_survey_90d", 0.0)
    lock10 = ga("cs_lock10_merged", 40.0)
    rfmv = ga("cs_real_free_mcap", 30.0)
    fund_pct = ga("d7_fund_pct_float", 0.0)
    c601 = ga("ng_code_board_601", 0.0)
    rzyezb = ga("d6_rzyezb_pct", 0.0)
    lhd = np.nan_to_num(ga("d3_lhb_days_eod", 0.0), nan=0.0)
    lhm = np.nan_to_num(ga("d3_lhasa_max_eod", 0.0), nan=0.0)
    surf = ga("nc_lhb_day_surf_cnt", 0.0)
    qsell = ga("cs_4to5_quant_sell", 0.0)
    sw2ex = np.nan_to_num(ga("d4_sw2_ex5_t", 0.0), nan=0.0)
    etf_spk = ga("v33_etf22_amt_spike", 1.0)
    etf_r1 = np.nan_to_num(ga("rd50_prim_etf_ret1", 0.0), nan=0.0)
    intra_r20 = ga("v33_intra_sw2_r20", 0.5)
    zb = ga("d8_mkt_zhaban_rate_t", 0.3)
    zb3 = ga("d8_mkt_zb_3d_avg", 0.3)
    mew = ga("d8_mkt_ew_ret_t", 0.0)
    mkt_amt = ga("d8_mkt_amt_vs_20d", 1.0)
    epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0)
    xqt = ga("alt_xq_crowd_trap", 0.0)
    s1_eod = ga("v33_s1_eod_ge60", 0.0)

    h1 = np.where(rturn < 5.5 * m_rt, 11.0, np.where(rturn < 8.5 * m_rt, 7.0, np.where(rturn < 12.0 * m_rt, 3.0, np.where(rturn >= 24.0 * m_rt, -14.0, np.where(rturn >= 17.5 * m_rt, -8.0, 0.0)))))
    h2 = np.where(vpk < 0.24 * m_vpk, 8.0, np.where(vpk < 0.38 * m_vpk, 4.0, np.where(vpk >= 0.65 * m_vpk, -10.0, 0.0)))
    h3 = (
        np.where((amp <= 0.055 * m_amp) & (ampr >= 0.68) & (r1 >= -0.015) & (r1 <= 0.028) & (clv < 0.90), 7.0,
                 np.where((amp <= 0.068 * m_amp) & (ampr >= 0.56) & (r1 >= -0.025) & (r1 <= 0.035), 2.0, 0.0))
        + np.where((ampr < 0.50) | (amp >= 0.10 * m_amp), -5.0, 0.0)
        + np.where((r1 >= 0.038) | (clv >= 0.92), -5.0, 0.0)
    )
    h4 = np.where(
        (min_h10 <= 0.06) | (min_h30 <= 0.12) | (h10 < 0.15 * m_hr), -11.0,
        np.where((min_h10 > 0.48), -4.0,
                 np.where((min_h10 > 0.10) & (min_h10 <= 0.34) & (h10 >= 0.24 * m_hr) & (h30 >= 0.35 * m_hr), 7.0,
                          np.where((min_h10 > 0.06) & (min_h10 <= 0.44) & (h10 >= 0.18 * m_hr), 3.0, 0.0)))
    )
    h5 = (
        np.where(pos180 <= 0.65 * m_pos, 3.0, np.where(pos180 >= 0.86 * m_pos, -5.0, 0.0))
        + np.where((dma20 >= -0.02) & (dma20 <= 0.12), 2.0, np.where(dma20 >= 0.24, -5.0, 0.0))
        + np.where(pk_ma250 >= 1.80, -4.0, 0.0) + np.where(sw2dd <= -0.10, 1.0, 0.0)
    )
    h6 = (
        np.where((pk_open >= 1.0) & (pk_open <= 3.0), 3.0, np.where(pk_open < 0.5, -2.0, 0.0))
        + np.where((big_y20 >= 2.0) & (big_y20 <= 6.0), 2.0, np.where((big_y20 <= 1.0) | (big_y20 >= 8.0), -3.0, 0.0))
        + np.where(wlen < 10.0, -3.0, 0.0)
    )
    h7 = (
        np.where((kpl20 >= 1.0) & (kpl20 <= 5.0), 3.0, np.where(kpl20 < 0.5, -2.0, 0.0))
        + np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(old_diff > 0.5, 2.0, 0.0) + np.where(kpl_cnt >= 11.0, -3.0, 0.0)
    )
    h8 = np.where(outsider > 0.5, -6.0, 0.0) + np.where(ir90 > 0.5, 3.0, 0.0)
    h9 = (
        np.where((lock10 >= 40.0) & (rfmv >= 30.0), 2.0, np.where(rfmv < 18.0, -2.0, 0.0))
        + np.where(fund_pct >= 1.5, 2.0, 0.0) + np.where(c601 > 0.5, 1.0, 0.0)
        + np.where(rzyezb >= 5.5 * m_rz, -5.0, np.where(rzyezb >= 3.8 * m_rz, -2.0, 0.0))
    )
    h10 = (
        np.where(lhm >= 0.25, -9.0, np.where((lhd > 0.0) & (lhm < 0.10), 3.0, 0.0))
        + np.where(surf >= 0.5, -3.0, 0.0) + np.where(qsell >= 0.5, -3.0, 0.0)
    )
    h11 = (
        np.where(sw2ex < 0.02, 2.0, np.where(sw2ex >= 0.045, -4.0, 0.0))
        + np.where((etf_spk >= 1.10) & (etf_spk <= 1.32), -4.0, np.where(etf_spk <= 1.05, 1.0, 0.0))
        + np.where(etf_r1 >= 0.008, 2.0, np.where(etf_r1 <= -0.015, -2.0, 0.0))
    )
    h12 = np.where(intra_r20 <= 0.65, 3.0, np.where(intra_r20 > 0.88, -4.0, 0.0))
    h13 = (
        np.where((zb <= 0.26 * m_zb) & (zb3 <= 0.31 * m_zb) & (mew >= -0.003), 4.0,
                 np.where((zb >= 0.35 * m_zb) | (zb3 >= 0.35 * m_zb) | (mew <= -0.012), -7.0, 0.0))
        + np.where(mkt_amt >= 1.00, 1.0, np.where(mkt_amt < 0.80, -3.0, 0.0))
    )
    h14 = np.where(epneg > 0.5, -7.0, 0.0) + np.where(clx > 0.5, -9.0, 0.0) + np.where(xqt > 0.5, -8.0, 0.0)
    h15 = np.where(s1_eod >= 1.0, 4.0, 0.0)

    pillars = [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
    if drop_pillar and drop_pillar.startswith("h") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars): pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(40.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_human")
    comp = pd.DataFrame({f"h{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def compute_sc_deep_quant_locked(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Track B: 12-Pillar 2024-2026 Quant-Era Deep-Washout Sniper Scorecard (`sc_deep_quant`, Base=40.0, 0..100).
    Calibrated strictly inside 2024-01..2025-06 (ZERO VAULT!).
    """
    p = perturb or {}
    m_dd = p.get("dd", 1.0); m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0)
    m_ma = p.get("ma", 1.0); m_zt20 = p.get("zt20", 1.0); m_zb = p.get("zb", 1.0)

    def ga(c: str, default: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(default).to_numpy(float) if c in df.columns else np.full(len(df), default, float)

    dd_t = ga("dd_t", -0.15)
    dist_ma20 = ga("dist_ma20", 0.0)
    dist_ma60 = ga("d2_dist_ma60", 0.1)
    w_days = ga("w_days", 10.0)
    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("vpk", 0.4)
    amp_r = ga("d2_amp_ratio", 0.7)
    r1 = ga("r1_t", 0.0)
    pk_ma250 = ga("d1_pk_vs_ma250", 1.0)
    pos180 = ga("pos180", 0.5)
    sw2dd = ga("sw2_dd120", 0.0)
    intr20 = ga("v33_intra_sw2_r20", 0.5)
    ex30 = ga("ex30_t", 0.5)
    min_h10 = ga("min_hr10", 0.3)
    zt20 = ga("d8_mkt_zt20", 6.0)
    hb_rep = ga("cs_3to4_hb_repack_10d", 0.25)
    zb3 = ga("zb3", 0.30)
    mew5 = ga("mew5", 0.0)
    rd49_x = ga("rd49_x_score", 0.0)
    pe_pos = ga("d6_pe_pos_flag", 1.0)
    fund_pct = ga("d7_fund_pct_float", 0.0)
    ir90 = ga("nc_has_ir_90d", 0.0)
    old_m2y = ga("ng_old_monster_2y", 0.0)
    c603 = ga("ng_code_board_603", 0.0)
    c000 = ga("ng_code_board_000", 0.0)
    lhm = ga("d3_lhasa_proxy", 0.0)
    surf = ga("nc_lhb_day_surf", 0.0)
    epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0)
    xqt = ga("alt_xq_crowd_trap", 0.0)

    is_extreme_panic = (mew5 <= -0.08) | (rd49_x >= 40.0)

    d1 = (
        np.where((dd_t <= -0.21 * m_dd) & (dd_t >= -0.37 / max(m_dd, 0.5)), 9.0,
                 np.where((dd_t <= -0.17 * m_dd) & (dd_t > -0.21 * m_dd), 4.0, -10.0))
        + np.where(dist_ma20 <= -0.05 * m_ma, 5.0, np.where(dist_ma20 <= -0.02, 2.0, -4.0))
    )
    d2 = np.where((w_days >= 10.0) & (w_days <= 20.0), 5.0, np.where((w_days >= 7.0) & (w_days < 10.0), 2.0, -6.0))
    d3 = (
        np.where((rturn >= 3.5) & (rturn <= 10.5 * m_rt), 5.0, np.where(rturn < 3.5, 1.0, np.where(rturn >= 14.0 * m_rt, -8.0, 0.0)))
        + np.where(vpk <= 0.28 * m_vpk, 3.0, np.where(vpk >= 0.46 * m_vpk, -6.0, 0.0))
    )
    d4 = np.where(dist_ma60 <= 0.08, 4.0, np.where(dist_ma60 >= 0.30, -5.0, 0.0)) + np.where(pk_ma250 <= 0.65, 2.0, np.where(pk_ma250 >= 1.45, -4.0, 0.0)) + np.where(pos180 <= 0.55, 1.0, 0.0)
    d5 = np.where(sw2dd <= -0.12, 3.0, np.where(sw2dd > -0.03, -3.0, 0.0)) + np.where(intr20 <= 0.60, 2.0, np.where(intr20 > 0.88, -2.0, 0.0))
    d6 = np.where((min_h10 <= 0.06) | (ex30 >= 0.80), -8.0, np.where(ex30 <= 0.45, 3.0, 0.0))
    d7 = np.where((amp_r >= 0.68) & (r1 <= 0.035), 4.0, np.where(amp_r < 0.48, -4.0, 0.0))
    d8 = (
        np.where(zt20 >= 8.0 * m_zt20, 5.0, np.where((zt20 <= 3.0 * m_zt20) & (~is_extreme_panic), -11.0, np.where((zt20 <= 5.0 * m_zt20) & (~is_extreme_panic), -5.0, 0.0)))
        + np.where(hb_rep >= 0.24, 3.0, np.where(hb_rep < 0.14, -3.0, 0.0))
    )
    d9 = (
        np.where((zb3 <= 0.33 * m_zb), 4.0, np.where((zb3 >= 0.37 * m_zb) & (~is_extreme_panic), -8.0, 0.0))
        + np.where(rd49_x >= 20.0, 3.0, 0.0)
        + np.where((mew5 > -0.06) & (mew5 <= -0.025) & (rd49_x < 25.0), -3.0, 0.0)
    )
    d10 = np.where(pe_pos < 0.5, -7.0, 1.0) + np.where(fund_pct >= 1.0, 3.0, 0.0) + np.where(ir90 > 0.5, 2.0, 0.0)
    d11 = np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(c603 > 0.5, -3.0, np.where(c000 > 0.5, 2.0, 0.0))
    d12 = (
        np.where(lhm >= 0.25, -8.0, np.where((ga("d3_lhb_days") > 0) & (lhm < 0.10), 2.0, 0.0))
        + np.where(surf > 0.5, -3.0, 0.0) + np.where(epneg > 0.5, -6.0, 0.0)
        + np.where(clx > 0.5, -7.0, 0.0) + np.where(xqt > 0.5, -7.0, 0.0)
    )

    pillars = [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12]
    if drop_pillar and drop_pillar.startswith("d") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars): pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(40.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_deep_quant")
    comp = pd.DataFrame({f"d{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def main() -> None:
    t0 = time.time()
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]; sh = build_sell_helpers(d, strict_dt_close=True)

    # ---- PART 1: Track A (`sc_human` Base=40) on Classic Liq10 ----
    df_a = pd.read_parquet(CACHE_DIR / "liq10_is_val_enriched.parquet")
    assert df_a["date"].max() <= "2025-06-30"
    df_a["buy_ti_hub"] = df_a["ti_hub"]
    df_a["sc_human"], cm_a = compute_sc_human_locked(df_a)
    sub_a = df_a[df_a["sc_human"] >= 72.0].copy().reset_index(drop=True)
    sub_a = simulate_exits_batch(sh, sub_a, [("TP16D7", "X_TP_STALL_16_7", {"tp": 0.16, "stall_day": 7, "max_hold": 10})], is_eod=True)
    sub_a = sim_tp_fixed_stop(sh, sub_a, "TP15_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=10)
    g16_a = (sub_a["d8_mkt_ew_ret_5d"] > -0.03) & (sub_a["d8_mkt_zhaban_rate_t"] < 0.36)
    p_a = {"IS_20_23": ("2020-08-24", "2023-12-31", None), "VAL_EX924": ("2024-01-01", "2025-06-30", "short")}
    print("=== TRACK A (Classic Liq10 `sc_human` Base=40) IN IS & VAL_EX924 ===")
    for thr in (76, 78, 80, 82, 84):
        for ex in ("SPL40", "TP15D7", "TP16D7", "TP15_F8"):
            ev = eval_d15_modern(sub_a[g16_a & (sub_a["sc_human"] >= thr)], f"{ex}_ret", f"{ex}_ex", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,))
            is1, vx1 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["VAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  A >={thr} {ex:8s} | IS:n={is1['n']:2d},wr={is1['wr_pct']:4.1f}%,m={is1['mean_pct']:+5.2f}%,{is1['mult']:4.2f}x | VAL:n={vx1['n']:2d},wr={vx1['wr_pct']:4.1f}%,m={vx1['mean_pct']:+5.2f}%,{vx1['mult']:4.2f}x")

    # ---- PART 2: Track B (`sc_deep_quant` Base=40) on Wide Pool (CAL_24_25H1) ----
    df_b = pd.read_parquet(CACHE_DIR / "wide_pool_enriched_20250630.parquet")
    assert df_b["date"].max() <= "2025-06-30"
    df_b["sc_deep_quant"], cm_b = compute_sc_deep_quant_locked(df_b)
    cmat_b = cm_b.corr(method="spearman").to_numpy(); np.fill_diagonal(cmat_b, 0.0)
    print(f"\n[Track B Orthogonality] 12 Pillars max |Spearman r| = {np.nanmax(np.abs(cmat_b)):.4f}")
    print("Track B quantiles (CAL_EX924):", np.round(np.quantile(df_b.loc[df_b["date"] >= "2024-01-01", "sc_deep_quant"], [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]), 2))

    # 6-bin monotonicity on Track B
    m_cal = ((df_b["date"] >= "2024-01-01") & (df_b["date"] <= "2025-06-30") & ~((df_b["date"] >= "2024-09-24") & (df_b["date"] <= "2024-10-10"))).to_numpy()
    m_nooct = ((df_b["date"] >= "2024-01-01") & (df_b["date"] <= "2025-06-30") & ~((df_b["date"] >= "2024-09-24") & (df_b["date"] <= "2024-10-31"))).to_numpy()
    sub_b = df_b[df_b["sc_deep_quant"] >= 62.0].copy().reset_index(drop=True)
    sub_b = sim_tp_fixed_stop(sh, sub_b, "TP15_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=10)
    sub_b = sim_tp_fixed_stop(sh, sub_b, "ZTU15_28_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=12, zt_unlock_tp=0.28)
    sub_b = sim_arm_trail(sh, sub_b, "A14_TR5_F8", arm_h=0.14, trail_dd=0.05, tp_cap=0.28, stop_mode="fixed", hard_stop=0.08, stall_day=7, max_hold=12)

    p_b = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "CAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "Y24H1": ("2024-01-01", "2024-06-30", None),
        "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }
    print("\n=== TRACK B (Wide Deep-Washout `sc_deep_quant` Base=40) PLATEAU IN CAL_EX924 ===")
    nooct_m = ~((sub_b["date"] >= "2024-10-11") & (sub_b["date"] <= "2024-10-31"))
    for thr in (66, 68, 70, 72, 74, 76, 78):
        for ex in ("TP15_F8", "ZTU15_28_F8", "A14_TR5_F8"):
            ev = eval_d15_modern(sub_b[sub_b["sc_deep_quant"] >= thr], f"{ex}_ret", f"{ex}_ex", "sc_deep_quant", d["dates"], d["csi300_c"], p_b, costs_bps=(30,))
            c1, c2 = ev["CAL_EX924"]["costs"]["30bps"]["s1"], ev["CAL_EX924"]["costs"]["30bps"]["s2"]
            ew = ev["CAL_EX924"]["costs"]["30bps"]
            h1, h2, h3 = ev["Y24H1"]["costs"]["30bps"]["s1"], ev["Y24H2_EX924"]["costs"]["30bps"]["s1"], ev["Y25H1"]["costs"]["30bps"]["s1"]
            no1 = eval_d15_modern(sub_b[(sub_b["sc_deep_quant"] >= thr) & nooct_m], f"{ex}_ret", f"{ex}_ex", "sc_deep_quant", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  B >={thr} {ex:12s} | CAL_S1:n={c1['n']:2d} wr={c1['wr_pct']:5.1f}% m={c1['mean_pct']:+5.2f}% md={c1['med_pct']:+5.2f}% plr={c1['plr']:4.2f} {c1['mult']:5.2f}x(ex3={c1['ex3_mult']:4.2f}x) mdd={c1['mdd_pct']:4.1f}% | S2:{c2['mult']:4.2f}x | NOOCT:{no1['mult']:4.2f}x(wr={no1['wr_pct']:4.1f}%) | {h1['mult']:4.2f}/{h2['mult']:4.2f}/{h3['mult']:4.2f}")

    # ---- PART 3: Pre-VAULT +-20% Perturbation & LOO Pillar Ablation on Track B (>=68 TP15_F8) ----
    print("\n=== TRACK B PRE-VAULT ROBUSTNESS CHECKS AT >=68 & >=70 (TP15_F8) ===")
    for thr_t in (68.0, 70.0):
        print(f"  --- Perturbations (thr >= {thr_t}) ---")
        for p_nm, pt in [("BASE", {}), ("ALL_0.8x", {k: 0.8 for k in ("dd", "rturn", "vpk", "ma", "zt20", "zb")}), ("ALL_1.2x", {k: 1.2 for k in ("dd", "rturn", "vpk", "ma", "zt20", "zb")})]:
            sc_p, _ = compute_sc_deep_quant_locked(sub_b, perturb=pt)
            sub_b["sc_tmp"] = sc_p
            ev = eval_d15_modern(sub_b[sub_b["sc_tmp"] >= thr_t], "TP15_F8_ret", "TP15_F8_ex", "sc_tmp", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"    {p_nm:10s}: n={ev['n']:2d} wr={ev['wr_pct']:5.1f}% m={ev['mean_pct']:+5.2f}% {ev['mult']:4.2f}x(ex3={ev['ex3_mult']:4.2f}x)")
        print(f"  --- LOO Pillar Ablation (thr >= {thr_t}) ---")
        base_m = eval_d15_modern(sub_b[sub_b["sc_deep_quant"] >= thr_t], "TP15_F8_ret", "TP15_F8_ex", "sc_deep_quant", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]["mult"]
        for k in range(1, 13):
            sc_d, _ = compute_sc_deep_quant_locked(sub_b, drop_pillar=f"d{k}")
            sub_b["sc_tmp"] = sc_d
            ev = eval_d15_modern(sub_b[sub_b["sc_tmp"] >= thr_t], "TP15_F8_ret", "TP15_F8_ex", "sc_tmp", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"    drop d{k:2d}: n={ev['n']:2d} wr={ev['wr_pct']:5.1f}% m={ev['mean_pct']:+5.2f}% {ev['mult']:4.2f}x (delta={ev['mult']-base_m:+.2f}x)")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
