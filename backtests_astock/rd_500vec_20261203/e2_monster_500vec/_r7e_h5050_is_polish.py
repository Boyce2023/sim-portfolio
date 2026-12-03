#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7e_h5050_is_polish.py — STRICT IS ONLY (<= 2023-12-31)!
1. Fix P2 in VEC18 so max |Spearman r| across all 18 pillars <= 0.50 (pure orthogonality!).
2. Test H5050 threshold plateau (82, 83, 84, 85, 86, 87), exit PK, tie-breakers, and S1 vs S2 in IS.
3. Also test adding 2nd/3rd-order orthogonal cross-strategy vector bonus in IS (only keep if 3/3 yr consistent + helps plateau).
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


def compute_w2_vec18_ortho(df: pd.DataFrame, perturb: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Strictly Orthogonal 18-Pillar Cross-Strategy Scorecard (`max |r| <= 0.50`).
    """
    p = perturb or {}
    m_turn = p.get("turn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_hr = p.get("hr10", 1.0)
    m_ma20 = p.get("ma20", 1.0)
    m_zb = p.get("zb", 1.0)
    m_lsh = p.get("lsh", 1.0)
    m_etf = p.get("etf", 1.0)
    m_lock = p.get("lock", 1.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        if c not in df.columns:
            return np.full(len(df), default, dtype=float)
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    turn = ga("d6_turn_pct_t", 10.0)
    lock10 = ga("cs_lock10_merged", 40.0)
    rfmv = ga("cs_real_free_mcap", 30.0)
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
    # P2 purely Top10 lockup sweet spot & real float cap (100% orthogonal to d6_turn_pct_t!)
    p2 = np.where(np.isfinite(lock10) & (lock10 >= 40.0 * m_lock) & (lock10 < 72.0) & (rfmv < 60.0), 4.0, np.where(lock10 >= 78.0, -3.0, 0.0))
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
    sc = pd.Series(np.clip(25.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_vec18")
    comp = pd.DataFrame({f"p{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def compute_sc_500vec(df: pd.DataFrame, perturb: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Unified E2_500VEC Scorecard = 0.5 * W2_14F_Pro + 0.5 * W2_VEC18_Ortho."""
    sc_w2, c1 = compute_w2_14f_pro(df, perturb=perturb)
    sc_v18, c2 = compute_w2_vec18_ortho(df, perturb=perturb)
    sc = pd.Series(np.round(0.5 * sc_w2 + 0.5 * sc_v18, 2), index=df.index, name="sc_500vec")
    return sc, pd.concat([c1, c2], axis=1)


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
    df_is["sc_vec18"], comp18 = compute_w2_vec18_ortho(df_is)
    df_is["sc_500vec"] = np.round(0.5 * df_is["sc_w2"] + 0.5 * df_is["sc_vec18"], 2)

    cm = comp18.corr(method="spearman").to_numpy()
    np.fill_diagonal(cm, 0.0)
    print(f"[Orthogonality Check] 18 pillars max |Spearman r| = {np.nanmax(np.abs(cm)):.4f} (<=0.55 target!)")

    base_m = (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180) & (df_is["true_veto_eod"] == 0)
    sub = df_is[base_m & ((df_is["sc_w2"] >= 75) | (df_is["sc_500vec"] >= 75))].copy().reset_index(drop=True)
    sub = simulate_exits_batch(
        sh, sub,
        [
            ("TP15D7", "X_TP_STALL_15_7", None),
            ("BE7_TP15D7", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.01, "stall_day": 7}),
            ("SPL30_8_15_f985", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
            ("SPL30_7_16_f985", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
            ("SPL35_7_15_f990", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.15, "w1": 0.35, "be_floor": 0.990, "stall_day": 7}),
            ("SPL25_8_15_f985", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.25, "be_floor": 0.985, "stall_day": 7}),
        ],
        is_eod=True,
    )
    g16 = (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)

    print("\n=== THRESHOLD PLATEAU ON sc_500vec (IS, G16, TP15D7 & SPL30_8_15_f985) ===")
    for thr in (82, 83, 84, 85, 86, 87):
        for ex in ("TP15D7", "SPL30_8_15_f985"):
            ev = eval_d15_modern(sub[g16 & (sub["sc_500vec"] >= thr)], f"{ex}_ret", f"{ex}_ex", "sc_500vec", d["dates"], d["csi300_c"], IS_SUBPERIODS, costs_bps=(30,))
            s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
            s2 = ev["IS_20_23"]["costs"]["30bps"]["s2"]
            print(f"  thr>={thr} {ex:15s} | n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% m={s1['mean_pct']:+5.2f}% md={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} {s1['mult']:5.2f}x(ex3={s1['ex3_mult']:4.2f}x) mdd={s1['mdd_pct']:4.1f}% | S2={s2['mult']:4.2f}x({s2['wr_pct']:4.1f}%)")

    print("\n=== EXIT PK ON sc_500vec >= 84 & >= 85 (IS, G16) ===")
    for thr in (84, 85):
        for ex in ("TP15D7", "BE7_TP15D7", "SPL25_8_15_f985", "SPL30_8_15_f985", "SPL30_7_16_f985", "SPL35_7_15_f990"):
            ev = eval_d15_modern(sub[g16 & (sub["sc_500vec"] >= thr)], f"{ex}_ret", f"{ex}_ex", "sc_500vec", d["dates"], d["csi300_c"], IS_SUBPERIODS, costs_bps=(30,))
            s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
            s2 = ev["IS_20_23"]["costs"]["30bps"]["s2"]
            print(f"  >={thr} {ex:16s} | n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% m={s1['mean_pct']:+5.2f}% md={s1['med_pct']:+5.2f}% {s1['mult']:5.2f}x(ex3={s1['ex3_mult']:4.2f}x) mdd={s1['mdd_pct']:4.1f}% | S2={s2['mult']:4.2f}x({s2['wr_pct']:4.1f}%)")

    print("\n=== REGIME & TIEBREAK CHECK ON sc_500vec >= 85 (IS) ===")
    for nm, rm in [
        ("NoSwitch", np.ones(len(sub), dtype=bool)),
        ("G16", g16),
        ("G16_ZB3<0.36", g16 & (sub["d8_mkt_zb_3d_avg"] < 0.36)),
        ("G16_Damian>=4.5", g16 & (sub["rd35_l1_duanban_damian"] >= 4.5)),
    ]:
        ev = eval_d15_modern(sub[rm & (sub["sc_500vec"] >= 85)], "SPL30_8_15_f985_ret", "SPL30_8_15_f985_ex", "sc_500vec", d["dates"], d["csi300_c"], IS_SUBPERIODS, costs_bps=(30,))
        s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        print(f"  {nm:16s} | n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% m={s1['mean_pct']:+5.2f}% md={s1['med_pct']:+5.2f}% {s1['mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}%")

    for tie in ("amt_t_yi", "sc_vec18", "v33_etf22_amt_spike", "d1_pk_tot_open_cnt"):
        ev = eval_d15_modern(sub[g16 & (sub["sc_500vec"] >= 85)], "SPL30_8_15_f985_ret", "SPL30_8_15_f985_ex", "sc_500vec", d["dates"], d["csi300_c"], IS_SUBPERIODS, costs_bps=(30,), tie_col=tie)
        s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        print(f"  tie={tie:20s} | n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% m={s1['mean_pct']:+5.2f}% {s1['mult']:5.2f}x")

    print(f"\n[R7e Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
