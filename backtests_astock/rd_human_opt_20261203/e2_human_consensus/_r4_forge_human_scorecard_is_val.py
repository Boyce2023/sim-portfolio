#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r4_forge_human_scorecard_is_val.py — Strictly IS + VAL_EX924 (<= 2025-06-30) ONLY!
Tests refined 15-pillar `sc_human`:
  - Checks pillar IS/VAL IC, orthogonality (max |Spearman r| <= 0.55)
  - Checks 6-bin monotonicity in IS & VAL_EX924 (including >=90 tier)
  - Tests threshold plateau (76..88), tie-breakers, regime filters, S1 vs S2, and exit suites
ZERO VAULT access. Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
from _hub_500vec import load_price_hub
from _exits_500vec import IS_SUBPERIODS, VAL_PERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch


def compute_sc_human(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    p = perturb or {}
    m_rt = p.get("rturn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_amp = p.get("amp", 1.0)
    m_hr = p.get("hr", 1.0)
    m_pos = p.get("pos", 1.0)
    m_zb = p.get("zb", 1.0)
    m_rz = p.get("rz", 1.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        if c not in df.columns:
            return np.full(len(df), default, dtype=float)
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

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

    # 15 Orthogonal Human-Consensus Pillars (Base = 44.0, range 0..100 without ceiling clip)
    h1 = np.where(rturn < 5.5 * m_rt, 11.0, np.where(rturn < 8.5 * m_rt, 7.0, np.where(rturn < 12.0 * m_rt, 3.0, np.where(rturn >= 24.0 * m_rt, -14.0, np.where(rturn >= 17.5 * m_rt, -8.0, 0.0)))))
    h2 = np.where(vpk < 0.24 * m_vpk, 8.0, np.where(vpk < 0.38 * m_vpk, 4.0, np.where(vpk >= 0.65 * m_vpk, -10.0, 0.0)))
    h3 = (
        np.where((amp <= 0.055 * m_amp) & (ampr >= 0.68) & (r1 >= -0.015) & (r1 <= 0.028) & (clv < 0.90), 7.0,
                 np.where((amp <= 0.068 * m_amp) & (ampr >= 0.56) & (r1 >= -0.025) & (r1 <= 0.035), 2.0, 0.0))
        + np.where((ampr < 0.50) | (amp >= 0.10 * m_amp), -5.0, 0.0)
        + np.where((r1 >= 0.038) | (clv >= 0.92), -5.0, 0.0)
    )
    # Fixed H4: strong penalty for regulatory cliff (<=0.06 / <=0.12), soft -4 penalty for weak non-monsters (>0.48)
    h4 = np.where(
        (min_h10 <= 0.06) | (min_h30 <= 0.12) | (h10 < 0.15 * m_hr), -11.0,
        np.where((min_h10 > 0.48), -4.0,
                 np.where((min_h10 > 0.10) & (min_h10 <= 0.34) & (h10 >= 0.24 * m_hr) & (h30 >= 0.35 * m_hr), 7.0,
                          np.where((min_h10 > 0.06) & (min_h10 <= 0.44) & (h10 >= 0.18 * m_hr), 3.0, 0.0)))
    )
    h5 = (
        np.where(pos180 <= 0.65 * m_pos, 3.0, np.where(pos180 >= 0.86 * m_pos, -5.0, 0.0))
        + np.where((dma20 >= -0.02) & (dma20 <= 0.12), 2.0, np.where(dma20 >= 0.24, -5.0, 0.0))
        + np.where(pk_ma250 >= 1.80, -4.0, 0.0)
        + np.where(sw2dd <= -0.10, 1.0, 0.0)
    )
    h6 = (
        np.where((pk_open >= 1.0) & (pk_open <= 3.0), 3.0, np.where(pk_open < 0.5, -2.0, 0.0))
        + np.where((big_y20 >= 2.0) & (big_y20 <= 6.0), 2.0, np.where((big_y20 <= 1.0) | (big_y20 >= 8.0), -3.0, 0.0))
        + np.where(wlen < 10.0, -3.0, 0.0)
    )
    h7 = (
        np.where((kpl20 >= 1.0) & (kpl20 <= 5.0), 3.0, np.where(kpl20 < 0.5, -2.0, 0.0))
        + np.where(old_m2y > 0.5, -4.0, 0.0)
        + np.where(old_diff > 0.5, 2.0, 0.0)
        + np.where(kpl_cnt >= 11.0, -3.0, 0.0)
    )
    h8 = np.where(outsider > 0.5, -6.0, 0.0) + np.where(ir90 > 0.5, 3.0, 0.0)
    h9 = (
        np.where((lock10 >= 40.0) & (rfmv >= 30.0), 2.0, np.where(rfmv < 18.0, -2.0, 0.0))
        + np.where(fund_pct >= 1.5, 2.0, 0.0)
        + np.where(c601 > 0.5, 1.0, 0.0)
        + np.where(rzyezb >= 5.5 * m_rz, -5.0, np.where(rzyezb >= 3.8 * m_rz, -2.0, 0.0))
    )
    h10 = (
        np.where(lhm >= 0.25, -9.0, np.where((lhd > 0.0) & (lhm < 0.10), 3.0, 0.0))
        + np.where(surf >= 0.5, -3.0, 0.0)
        + np.where(qsell >= 0.5, -3.0, 0.0)
    )
    h11 = (
        np.where(sw2ex < 0.02, 2.0, np.where(sw2ex >= 0.045, -4.0, 0.0))
        + np.where((etf_spk >= 1.10) & (etf_spk <= 1.32), -4.0, np.where(etf_spk <= 1.05, 1.0, 0.0))
        + np.where(etf_r1 >= 0.008, 2.0, np.where(etf_r1 <= -0.015, -2.0, 0.0))
    )
    # H12: Sector lag / non-overextended relative position (replaces flipped alt_fh_heat_20d_z!)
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
        if 0 <= idx < len(pillars):
            pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(44.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_human")
    comp = pd.DataFrame({f"h{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "liq10_is_val_enriched.parquet")
    assert df["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df["buy_ti_hub"] = df["ti_hub"]

    df["sc_human"], comp = compute_sc_human(df)
    df["sc_blend_5050"] = 0.5 * df["sc_human"] + 0.5 * df["sc_500vec"]
    df["neg_rturn"] = -df["cs_real_turn"].to_numpy(float)
    df["neg_vpk"] = -df["d2_vol_ratio_pk"].to_numpy(float)
    cm = comp.corr(method="spearman").to_numpy()
    np.fill_diagonal(cm, 0.0)
    print(f"[Orthogonality] 15 Human Pillars max |Spearman r| = {np.nanmax(np.abs(cm)):.4f} (target <= 0.55)")
    print("Score quantiles (IS+VAL):", np.round(np.quantile(df["sc_human"], [0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 1.0]), 2))

    # 1. Monotonicity
    m_is = (df["date"] <= "2023-12-31").to_numpy()
    m_val = ((df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))).to_numpy()
    bins = [(-999, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    print("\n=== 1. 6-BIN MONOTONICITY (sc_human vs SPL40 & TP15D7, 30bps) ===")
    for seg_nm, mask in [("IS", m_is), ("VAL_EX924", m_val)]:
        sub = df[mask].dropna(subset=["SPL40_ret", "TP15D7_ret"])
        rho_sp = float(spearmanr(sub["sc_human"], sub["SPL40_ret"]).statistic)
        rho_tp = float(spearmanr(sub["sc_human"], sub["TP15D7_ret"]).statistic)
        print(f"  [{seg_nm}] rho(SPL40)={rho_sp:+.4f}, rho(TP15)={rho_tp:+.4f}")
        for lo, hi, lbl in bins:
            g = sub[(sub["sc_human"] >= lo) & (sub["sc_human"] < hi)]
            nr_sp = (1.0 + g["SPL40_ret"].to_numpy(float)) * 0.997 - 1.0
            nr_tp = (1.0 + g["TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
            print(f"    {lbl:6s} n={len(g):4d} | SPL40: m={nr_sp.mean()*100:+5.2f}% md={np.median(nr_sp)*100:+5.2f}% wr={(nr_sp>0).mean()*100:4.1f}% | TP15: m={nr_tp.mean()*100:+5.2f}% md={np.median(nr_tp)*100:+5.2f}% wr={(nr_tp>0).mean()*100:4.1f}%")

    # 2. Simulate exits on >= 72
    sub = df[df["sc_human"] >= 72.0].copy().reset_index(drop=True)
    exit_specs = [
        ("SPL40_8_16_D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("SPL35_8_16_D6", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.35, "be_floor": 1.000, "stall_day": 6}),
        ("SPL30_8_18_D6", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.30, "be_floor": 0.995, "stall_day": 6}),
        ("SPL35_7_16_D6", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.35, "be_floor": 1.000, "stall_day": 6}),
        ("BE7_TP15D6", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.005, "stall_day": 6}),
        ("ZTU_11_24_D6", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.11, "tp_zt": 0.24, "stall_day": 6}),
        ("ZTU_12_22_D7", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.12, "tp_zt": 0.22, "stall_day": 7}),
        ("TP15D7", "X_TP_STALL_15_7", None),
        ("TP16D7", "X_TP_STALL_16_7", None),
    ]
    sub = simulate_exits_batch(sh, sub, exit_specs, is_eod=True)
    g16 = (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)
    g16_zb3 = g16 & (sub["d8_mkt_zb_3d_avg"] < 0.35)
    periods = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "VAL_EX924": VAL_PERIODS["VAL_EX924"], "Y2024_EX924": VAL_PERIODS["Y2024_EX924"], "Y2025H1": VAL_PERIODS["Y2025H1"]}

    print("\n=== 2. THRESHOLD PLATEAU (G16, tie=amt_t_yi DESC, S1) ===")
    for thr in (76, 78, 80, 82, 84, 86, 88):
        for ex in ("SPL35_8_16_D6", "SPL40_8_16_D5", "ZTU_12_22_D7", "TP15D7", "TP16D7"):
            ev = eval_d15_modern(sub[g16 & (sub["sc_human"] >= thr)], f"{ex}_ret", f"{ex}_ex", "sc_human", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
            is1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
            vx1 = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  >={thr} {ex:13s} | IS: n={is1['n']:2d} wr={is1['wr_pct']:5.1f}% m={is1['mean_pct']:+5.2f}% md={is1['med_pct']:+5.2f}% {is1['mult']:5.2f}x(ex3={is1['ex3_mult']:4.2f}x) mdd={is1['mdd_pct']:4.1f}%"
                  f" | VAL: n={vx1['n']:2d} wr={vx1['wr_pct']:5.1f}% m={vx1['mean_pct']:+5.2f}% md={vx1['med_pct']:+5.2f}% {vx1['mult']:4.2f}x(ex3={vx1['ex3_mult']:4.2f}x) mdd={vx1['mdd_pct']:4.1f}%")

    print("\n=== 3. TIE-BREAKER & REGIME & S2 CHECK AT >=80 & >=82 ===")
    for thr in (80, 82, 84):
        for reg_nm, gm in [("G16", g16), ("G16+ZB3", g16_zb3)]:
            for tie_nm, tcol in [("amtDESC", "amt_t_yi"), ("rturnASC", "neg_rturn"), ("vpkASC", "neg_vpk")]:
                for ex in ("SPL35_8_16_D6", "TP15D7"):
                    ev = eval_d15_modern(sub[gm & (sub["sc_human"] >= thr)], f"{ex}_ret", f"{ex}_ex", "sc_human", d["dates"], d["csi300_c"], periods, costs_bps=(30,), tie_col=tcol)
                    is1, vx1 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["VAL_EX924"]["costs"]["30bps"]["s1"]
                    is2, vx2 = ev["IS_20_23"]["costs"]["30bps"]["s2"], ev["VAL_EX924"]["costs"]["30bps"]["s2"]
                    print(f"  >={thr} {reg_nm:7s} {tie_nm:8s} {ex:13s} | IS_S1: n={is1['n']:2d} wr={is1['wr_pct']:4.1f}% m={is1['mean_pct']:+5.2f}% {is1['mult']:4.2f}x | VAL_S1: n={vx1['n']:2d} wr={vx1['wr_pct']:4.1f}% m={vx1['mean_pct']:+5.2f}% {vx1['mult']:4.2f}x | VAL_S2:{vx2['mult']:4.2f}x(wr={vx2['wr_pct']:4.1f}%)")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
