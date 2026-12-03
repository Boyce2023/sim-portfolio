#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7d_design_500vec_scorecard_is.py — STRICT IS ONLY (<= 2023-12-31)!
Builds & benchmarks upgraded 0-100 Cross-Strategy Scorecards (`W2_VEC18_STEP`, `W2_14F_PLUS_8V`,
and `Equal-Z 10-Vec Hybrid`) vs baseline `W2_14F_Pro` inside IS (`2020-08-24..2023-12-31`).
Checks:
  1. Max pairwise |Spearman r| <= 0.55 across all orthogonal scorecard components.
  2. 6-bin monotonicity (<50, 50-60, 60-70, 70-80, 80-90, >=90) on full Liq10cm IS pool.
  3. Year-by-year IS S1 & S2 performance (Y2020H2, Y2021, Y2022, Y2023) on TP15D7, BE7_TP15D7, SPL_w30_8_15_f985_D7.
Zero VAL/VAULT access. Zero yfinance (D12).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro


def compute_w2_vec18(df: pd.DataFrame, perturb: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Clean, orthogonal, strictly PIT 18-pillar 0-100 Cross-Strategy Scorecard (`Base=26`).
    Integrates all 8 strategies + V3.3 + RD035 + RD050 + Top10 Lockup + Alt-Text Anti-Drift.
    """
    p = perturb or {}
    m_turn = p.get("turn", 1.0)
    m_rturn = p.get("rturn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_hr = p.get("hr10", 1.0)
    m_ma20 = p.get("ma20", 1.0)
    m_zb = p.get("zb", 1.0)
    m_lsh = p.get("lsh", 1.0)
    m_etf = p.get("etf", 1.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        if c not in df.columns:
            return np.full(len(df), default, dtype=float)
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    turn = ga("d6_turn_pct_t", 10.0)
    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("d2_vol_ratio_pk", 0.5)
    min_h10 = ga("d5_min_hr10_wave", 0.5)
    h10 = ga("d5_hr10_t", 0.0)
    dma20 = ga("d2_dist_ma20", 0.15)
    r1 = ga("d2_ret1_t", 0.0)
    clv = ga("d2_clv_t", 0.5)
    ampr = ga("d2_amp_ratio", 0.7)
    lsh_p = ga("d2_pull_lsh_mean", 0.2)
    pk_open = ga("d1_pk_tot_open_cnt", 0.0)
    wlen = ga("d1_wave_len_days", 14.0)
    etf_spk = ga("v33_etf22_amt_spike", 1.0)
    rzyezb = ga("d6_rzyezb_pct", 0.0)
    fh_z = ga("alt_fh_heat_20d_z", 0.0)
    sw2ex = np.nan_to_num(ga("d4_sw2_ex5_t", 0.0), nan=0.0)
    lhd = np.nan_to_num(ga("d3_lhb_days_eod", 0.0), nan=0.0)
    lhm = np.nan_to_num(ga("d3_lhasa_max_eod", 0.0), nan=0.0)
    org_sell = np.nan_to_num(ga("cs_3to4_org_sell_2kw", 0.0), nan=0.0)
    zb = ga("d8_mkt_zhaban_rate_t", 0.3)
    zb3 = ga("d8_mkt_zb_3d_avg", 0.3)
    mew = ga("d8_mkt_ew_ret_t", 0.0)
    damian = ga("rd35_l1_duanban_damian", 15.0)
    mkt_amt = ga("d8_mkt_amt_vs_20d", 1.0)
    etf_r1 = np.nan_to_num(ga("rd50_prim_etf_ret1", 0.0), nan=0.0)
    ff = ga("d6_free_float_ratio", 0.9)
    is20 = ga("is_20", 0.0)
    epneg = np.nan_to_num(ga("d7_earn_pre_neg_90d", 0.0), nan=0.0)
    clx = np.nan_to_num(ga("v33_clx_mine", 0.0), nan=0.0)
    xqt = np.nan_to_num(ga("alt_xq_crowd_trap", 0.0), nan=0.0)
    qsell = np.nan_to_num(ga("cs_4to5_quant_sell", 0.0), nan=0.0)

    p1 = np.where(turn < 5.0 * m_turn, 13.0, np.where(turn < 8.0 * m_turn, 8.0, np.where(turn < 11.0 * m_turn, 4.0, np.where(turn >= 16.0 * m_turn, -15.0, 0.0))))
    # Orthogonalize P2 against P1: use lock-adjusted residual (real_turn - turn >= 10% excess lock concentration trap, or high lock ratio penalty if already high turn)
    lock_excess_turn = np.where(np.isfinite(rturn) & np.isfinite(turn), rturn - turn, 0.0)
    p2 = np.where(lock_excess_turn >= 12.0 * m_rturn, -5.0, np.where((rturn < 7.0 * m_rturn) & (turn < 5.0 * m_turn), 3.0, 0.0))
    p3 = np.where((vpk >= 0.14) & (vpk < 0.36 * m_vpk), 9.0, np.where(vpk < 0.48 * m_vpk, 4.0, np.where(vpk >= 0.70 * m_vpk, -10.0, 0.0)))
    p4 = np.where((min_h10 <= 0.20) & (h10 >= 0.28 * m_hr), 9.0, np.where((min_h10 <= 0.32) & (h10 >= 0.18 * m_hr), 5.0, np.where(min_h10 > 0.50, -9.0, 0.0)))
    p5 = np.where(dma20 <= 0.08 * m_ma20, 4.0, np.where(dma20 <= 0.16 * m_ma20, 2.0, np.where(dma20 >= 0.26 * m_ma20, -9.0, 0.0)))
    p6 = np.where((r1 >= 0.005) & (r1 < 0.065) & (clv >= 0.65) & (clv < 0.92), 7.0, np.where((r1 >= 0.0) & (clv >= 0.50), 3.0, np.where(r1 < -0.015, -7.0, 0.0)))
    p7 = np.where(ampr >= 0.85, 5.0, np.where(ampr >= 0.68, 2.0, np.where(ampr < 0.52, -5.0, 0.0)))
    p8 = np.where(lsh_p >= 0.33 * m_lsh, 5.0, np.where(lsh_p < 0.16 * m_lsh, -4.0, 0.0))
    p9 = np.where(pk_open >= 2.0, 6.0, np.where(pk_open >= 1.0, 3.0, -4.0)) + np.where(wlen >= 15.0, 2.0, np.where(wlen < 11.0, -3.0, 0.0))
    p10 = np.where(np.isfinite(etf_spk) & (etf_spk >= 1.12 * m_etf), 6.0, np.where(np.isfinite(etf_spk) & (etf_spk >= 0.98 * m_etf), 3.0, np.where(etf_spk < 0.80 * m_etf, -5.0, 0.0)))
    p11 = np.where(rzyezb >= 5.5, -7.0, np.where(rzyezb >= 3.5, -3.0, np.where((rzyezb > 0.01) & (rzyezb < 2.5), 4.0, 0.0)))
    p12 = np.where(np.isfinite(fh_z) & (fh_z <= -0.15), 4.0, np.where(np.isfinite(fh_z) & (fh_z >= 0.80), -5.0, 0.0))
    p13 = np.where(sw2ex >= 0.045, -6.0, np.where(sw2ex < 0.02, 4.0, 0.0))
    p14 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 3.0, 0.0)) + np.where(org_sell >= 0.5, 4.0, 0.0)
    p15 = np.where((zb <= 0.26 * m_zb) & (zb3 <= 0.30 * m_zb) & (mew >= -0.003), 5.0, np.where((zb >= 0.36 * m_zb) | (zb3 >= 0.34 * m_zb) | (mew <= -0.012), -8.0, 0.0)) + np.where(damian < 4.5, -4.0, np.where(damian >= 16.0, 2.0, 0.0))
    p16 = np.where((mkt_amt >= 1.00) | (etf_r1 >= 0.008), 3.0, np.where((mkt_amt < 0.82) & (etf_r1 < -0.005), -4.0, 0.0))
    p17 = np.where(ff >= 0.88, 2.0, np.where(ff < 0.70, -3.0, 0.0)) + np.where(is20 == 0, 4.0, -6.0)
    p18 = np.where(epneg > 0.5, -8.0, 0.0) + np.where(clx > 0.5, -10.0, 0.0) + np.where(xqt > 0.5, -10.0, 0.0) + np.where(qsell > 0.5, -4.0, 0.0)

    pillars = [p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18]
    raw = 25.0 + sum(pillars)
    sc = pd.Series(np.clip(raw, 0.0, 100.0), index=df.index, name="sc_vec18")
    comp = pd.DataFrame({f"p{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def compute_w2_plus_cross8(df: pd.DataFrame) -> pd.Series:
    """
    Focused Hybrid: Keep proven W2_14F_Pro core, REMOVE wrong-sign F7/F8/F14 (-13/+11 noise),
    and ADD the 8 highest-conviction 3/3-yr orthogonal cross-strategy vectors!
    """
    sc_w2, comp = compute_w2_14f_pro(df)
    # Remove noisy/wrong-sign F7 (amp_t<=5.5), F8 (rzye_vs_amt), F13 (main_rev), F14_pkamt (>=8)
    f8 = comp["f8"].to_numpy(float)
    f13 = comp["f13"].to_numpy(float)
    pkamt = pd.to_numeric(df["d1_pk_amt_yi"], errors="coerce").fillna(0.0).to_numpy(float)
    f14_pk = np.where(pkamt >= 8.0, 2.0, 0.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    rturn = ga("cs_real_turn", 12.0)
    pk_open = ga("d1_pk_tot_open_cnt", 0.0)
    etf_spk = ga("v33_etf22_amt_spike", 1.0)
    rzyezb = ga("d6_rzyezb_pct", 0.0)
    fh_z = ga("alt_fh_heat_20d_z", 0.0)
    org_sell = np.nan_to_num(ga("cs_3to4_org_sell_2kw", 0.0), nan=0.0)
    damian = ga("rd35_l1_duanban_damian", 15.0)
    zb3 = ga("d8_mkt_zb_3d_avg", 0.3)
    mkt_amt = ga("d8_mkt_amt_vs_20d", 1.0)
    clx = np.nan_to_num(ga("v33_clx_mine", 0.0), nan=0.0)
    xqt = np.nan_to_num(ga("alt_xq_crowd_trap", 0.0), nan=0.0)

    bonus = (
        np.where(pk_open >= 2.0, 4.0, np.where(pk_open >= 1.0, 2.0, -3.0))
        + np.where(np.isfinite(etf_spk) & (etf_spk >= 1.15), 4.0, np.where(etf_spk >= 1.00, 2.0, np.where(etf_spk < 0.80, -3.0, 0.0)))
        + np.where(rzyezb >= 5.5, -5.0, np.where((rzyezb > 0.01) & (rzyezb < 2.5), 3.0, 0.0))
        + np.where(np.isfinite(fh_z) & (fh_z <= -0.15), 3.0, np.where(fh_z >= 0.80, -4.0, 0.0))
        + np.where(org_sell >= 0.5, 3.0, 0.0)
        + np.where(damian < 4.5, -3.0, np.where(damian >= 16.0, 2.0, 0.0))
        + np.where(zb3 <= 0.28, 2.0, np.where(zb3 >= 0.34, -3.0, 0.0))
        + np.where(mkt_amt >= 1.05, 2.0, np.where(mkt_amt < 0.82, -2.0, 0.0))
        + np.where(rturn >= 20.0, -4.0, np.where(rturn < 7.5, 2.0, 0.0))
        + np.where(clx > 0.5, -10.0, 0.0) + np.where(xqt > 0.5, -10.0, 0.0)
    )
    sc_base_clean = sc_w2.to_numpy(float) - f8 - f13 - f14_pk
    return pd.Series(np.clip(sc_base_clean + bonus - 2.0, 0.0, 100.0), index=df.index, name="sc_w2_plus8")


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    df_is = df[df["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del df
    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["days_listed_hub"] = d["days_listed"][df_is["ti_hub"].to_numpy(), df_is["j_hub"].to_numpy()]

    df_is["sc_w2"], _ = compute_w2_14f_pro(df_is)
    df_is["sc_vec18"], comp18 = compute_w2_vec18(df_is)
    df_is["sc_w2_plus8"] = compute_w2_plus_cross8(df_is)
    df_is["sc_5050"] = 0.5 * df_is["sc_w2"] + 0.5 * df_is["sc_vec18"]

    # Check max |Spearman r| among p1..p18 on Liq10cm
    corr_mat = comp18.corr(method="spearman").to_numpy()
    np.fill_diagonal(corr_mat, 0.0)
    max_r_p18 = float(np.nanmax(np.abs(corr_mat)))
    print(f"[W2_VEC18 Orthogonal Check] 18 pillars max |Spearman r| = {max_r_p18:.4f}")
    # Print any pairs > 0.35
    for i in range(18):
        for j in range(i + 1, 18):
            if abs(corr_mat[i, j]) > 0.35:
                print(f"  pair p{i+1}-p{j+1}: r={corr_mat[i,j]:+.3f}")

    # Load full Liq10cm IS exits for 6-bin monotonicity check
    liq = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    liq["sc_w2"], _ = compute_w2_14f_pro(liq)
    liq["sc_vec18"], _ = compute_w2_vec18(liq)
    liq["sc_w2_plus8"] = compute_w2_plus_cross8(liq)
    liq["sc_5050"] = 0.5 * liq["sc_w2"] + 0.5 * liq["sc_vec18"]

    # Also simulate exits cleanly on Liq10cm where sc_vec18 >= 75 or sc_w2_plus8 >= 75 or sc_w2 >= 75
    g16 = (df_is["d8_mkt_ew_ret_5d"] > -0.03) & (df_is["d8_mkt_zhaban_rate_t"] < 0.36)
    base_m = (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180) & (df_is["true_veto_eod"] == 0)
    cand_m = base_m & ((df_is["sc_w2"] >= 72) | (df_is["sc_vec18"] >= 72) | (df_is["sc_w2_plus8"] >= 72) | (df_is["sc_5050"] >= 72))
    sub = df_is[cand_m].copy().reset_index(drop=True)
    sub = simulate_exits_batch(
        sh, sub,
        [
            ("TP15D7", "X_TP_STALL_15_7", None),
            ("BE7_TP15D7", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.01, "stall_day": 7}),
            ("SPL30_8_15", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
            ("SPL35_7_15", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.35, "be_floor": 0.990, "stall_day": 7}),
        ],
        is_eod=True,
    )

    print("\n=== 6-BIN MONOTONICITY IN FULL IS Liq10cm (TP15D7) ===")
    y_l = (1.0 + liq["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    ok_l = np.isfinite(y_l)
    bins = [("<50", -1e9, 50), ("50-60", 50, 60), ("60-70", 60, 70), ("70-80", 70, 80), ("80-90", 80, 90), (">=90", 90, 1e9)]
    for scol in ["sc_w2", "sc_vec18", "sc_w2_plus8", "sc_5050"]:
        sv = liq[scol].to_numpy(float)
        rho = float(spearmanr(sv[ok_l], y_l[ok_l]).statistic)
        parts = []
        for bnm, lo, hi in bins:
            bm = ok_l & (sv >= lo) & (sv < hi)
            parts.append(f"{bnm}:n={bm.sum()}|w={(y_l[bm]>0).mean()*100:.0f}%|m={y_l[bm].mean()*100:+.2f}%")
        print(f"  {scol:12s} (rho={rho:+.4f}): " + " ; ".join(parts))

    print("\n=== S1 & S2 YEAR-BY-YEAR IS BENCHMARK (G16 Switch) ===")
    g16_s = (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)
    configs = [
        ("BASE_W2>=85_TP15D7", "sc_w2", 85, "TP15D7"),
        ("BASE_W2>=85_SPL30", "sc_w2", 85, "SPL30_8_15"),
        ("VEC18>=85_TP15D7", "sc_vec18", 85, "TP15D7"),
        ("VEC18>=83_TP15D7", "sc_vec18", 83, "TP15D7"),
        ("VEC18>=85_SPL30", "sc_vec18", 85, "SPL30_8_15"),
        ("VEC18>=83_SPL30", "sc_vec18", 83, "SPL30_8_15"),
        ("VEC18>=83_BE7", "sc_vec18", 83, "BE7_TP15D7"),
        ("W2P8>=85_TP15D7", "sc_w2_plus8", 85, "TP15D7"),
        ("W2P8>=85_SPL30", "sc_w2_plus8", 85, "SPL30_8_15"),
        ("W2P8>=87_TP15D7", "sc_w2_plus8", 87, "TP15D7"),
        ("W2P8>=87_SPL30", "sc_w2_plus8", 87, "SPL30_8_15"),
        ("H5050>=85_TP15D7", "sc_5050", 85, "TP15D7"),
        ("H5050>=85_SPL30", "sc_5050", 85, "SPL30_8_15"),
        ("H5050>=83_SPL30", "sc_5050", 83, "SPL30_8_15"),
    ]
    for nm, scol, thr, exp in configs:
        ev = eval_d15_modern(sub[g16_s & (sub[scol] >= thr)], f"{exp}_ret", f"{exp}_ex", scol, d["dates"], d["csi300_c"], IS_SUBPERIODS, costs_bps=(30,))
        a = ev["IS_20_23"].get("costs", {}).get("30bps", {}).get("s1", {"n":0,"wr_pct":0,"mean_pct":0,"med_pct":0,"plr":0,"mult":1,"ex3_mult":1,"mdd_pct":0})
        a2 = ev["IS_20_23"].get("costs", {}).get("30bps", {}).get("s2", {"mult":1,"wr_pct":0})
        y20 = ev["Y2020H2"].get("costs", {}).get("30bps", {}).get("s1", {}).get("mult", 1.0)
        y21 = ev["Y2021"].get("costs", {}).get("30bps", {}).get("s1", {}).get("mult", 1.0)
        y22 = ev["Y2022"].get("costs", {}).get("30bps", {}).get("s1", {}).get("mult", 1.0)
        y23 = ev["Y2023"].get("costs", {}).get("30bps", {}).get("s1", {}).get("mult", 1.0)
        print(f"  {nm:20s} | n={a['n']:2d} wr={a['wr_pct']:5.1f}% m={a['mean_pct']:+5.2f}% md={a['med_pct']:+5.2f}% plr={a['plr']:4.2f} {a['mult']:5.2f}x(ex3={a['ex3_mult']:4.2f}x) mdd={a['mdd_pct']:4.1f}% | S2={a2['mult']:4.2f}x({a2['wr_pct']:4.1f}%) | yrs=[{y20:.2f},{y21:.2f},{y22:.2f},{y23:.2f}]")

    print(f"\n[R7d Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
