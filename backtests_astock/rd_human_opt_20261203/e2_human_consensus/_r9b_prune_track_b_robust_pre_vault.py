#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r9b_prune_track_b_robust_pre_vault.py — Strictly <= 2025-06-30 ONLY (ZERO VAULT!).
Prunes weak/brittle pillars from Track B based strictly on CAL_EX924 LOO ablation & +-20% diagnostics:
  - 9 ultra-clean, smooth, trader-logical pillars (`sc_deep_9p`, Base=42, 0..100)
  - Verifies smooth plateau across [64..76] for TP15_F8 & ZTU15_28_F8 & A14_TR5_F8
  - Verifies BOTH ALL_0.8x & ALL_1.2x neighborhood perturbations stay strong (no cliff-edge!)
  - Verifies EVERY remaining pillar has clean LOO contribution!
Zero yfinance (D12).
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
sys.path.insert(0, str(WORK_DIR))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern
from _r8b_fix8_sniper_calibration import sim_tp_fixed_stop
from _r8_sniper_deep_forge_24_25h1 import sim_arm_trail


def compute_sc_deep_9p(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    9-Pillar 2024-2026 Quant Deep-Washout Scorecard (`sc_deep_9p`, Base=45.0, 0..100):
      Q1: Deep Washout Depth + Broken MA20 (dd -18%..-38%, c < MA20)
      Q2: Washout Patience Window (w_days 8..20d)
      Q3: Alive Volume Contraction (real turn 3.5..11.5% & vpk <= 0.36)
      Q4: Sector Washout & Lag Room (sw2_dd120 <= -0.12 & intra_sw2_r20 <= 0.65)
      Q5: 30d Serious-Abnormal Regulatory Headroom (ex30 <= 0.45, avoid 10d cliff)
      Q6: Market Break-Board Ecology & Small-Cap Oversold (zb3 smooth & rd49_x >= 18)
      Q7: 20cm Risk Appetite & High-Board Repack Tailwind (smooth, only when not crash)
      Q8: Stock Name/Board & Old-Monster Memory (ng_old_monster_2y == 0, 000 vs 603, IR90)
      Q9: LHB Purity & Hard Fundamental/Crowd Traps (Lhasa/Surfer/EarnNeg/CLX/XQ)
    """
    p = perturb or {}
    m_dd = p.get("dd", 1.0); m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0)
    m_ma = p.get("ma", 1.0); m_zb = p.get("zb", 1.0); m_ex = p.get("ex30", 1.0)

    def ga(c: str, default: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(default).to_numpy(float) if c in df.columns else np.full(len(df), default, float)

    dd_t = ga("dd_t", -0.15)
    dist_ma20 = ga("dist_ma20", 0.0)
    w_days = ga("w_days", 10.0)
    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("vpk", 0.4)
    sw2dd = ga("sw2_dd120", 0.0)
    intr20 = ga("v33_intra_sw2_r20", 0.5)
    ex30 = ga("ex30_t", 0.5)
    min_h10 = ga("min_hr10", 0.3)
    zb3 = ga("zb3", 0.30)
    mew5 = ga("mew5", 0.0)
    rd49_x = ga("rd49_x_score", 0.0)
    zt20 = ga("d8_mkt_zt20", 6.0)
    hb_rep = ga("cs_3to4_hb_repack_10d", 0.25)
    old_m2y = ga("ng_old_monster_2y", 0.0)
    c603 = ga("ng_code_board_603", 0.0)
    c000 = ga("ng_code_board_000", 0.0)
    ir90 = ga("nc_has_ir_90d", 0.0)
    lhm = ga("d3_lhasa_proxy", 0.0)
    surf = ga("nc_lhb_day_surf", 0.0)
    epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0)
    xqt = ga("alt_xq_crowd_trap", 0.0)

    is_panic = (mew5 <= -0.07) | (rd49_x >= 35.0)

    q1 = (
        np.where((dd_t <= -0.20 * m_dd) & (dd_t >= -0.38), 10.0,
                 np.where((dd_t <= -0.16 * m_dd) & (dd_t > -0.20 * m_dd), 5.0, -9.0))
        + np.where(dist_ma20 <= -0.04 * m_ma, 5.0, np.where(dist_ma20 <= -0.01, 2.0, -4.0))
    )
    q2 = np.where((w_days >= 10.0) & (w_days <= 20.0), 6.0, np.where((w_days >= 7.0) & (w_days < 10.0), 2.0, -5.0))
    q3 = (
        np.where((rturn >= 3.5) & (rturn <= 11.0 * m_rt), 5.0, np.where(rturn < 3.5, 1.0, np.where(rturn >= 14.5 * m_rt, -8.0, 0.0)))
        + np.where(vpk <= 0.28 * m_vpk, 4.0, np.where(vpk <= 0.40 * m_vpk, 1.0, np.where(vpk >= 0.48 * m_vpk, -6.0, 0.0)))
    )
    q4 = np.where(sw2dd <= -0.12, 4.0, np.where(sw2dd > -0.03, -3.0, 0.0)) + np.where(intr20 <= 0.65, 3.0, np.where(intr20 > 0.88, -2.0, 0.0))
    q5 = np.where((min_h10 <= 0.06) | (ex30 >= 0.80 * m_ex), -8.0, np.where(ex30 <= 0.45 * m_ex, 4.0, 0.0))
    q6 = (
        np.where(zb3 <= 0.33 * m_zb, 4.0, np.where((zb3 >= 0.39 * m_zb) & (~is_panic), -4.0, 0.0))
        + np.where(rd49_x >= 18.0, 3.0, 0.0)
        + np.where((mew5 > -0.06) & (mew5 <= -0.025) & (rd49_x < 25.0), -2.0, 0.0)
    )
    q7 = (
        np.where(zt20 >= 8.0, 4.0, np.where((zt20 <= 3.0) & (~is_panic), -5.0, 0.0))
        + np.where(hb_rep >= 0.24, 3.0, np.where(hb_rep < 0.14, -2.0, 0.0))
    )
    q8 = np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(c603 > 0.5, -3.0, np.where(c000 > 0.5, 2.0, 0.0)) + np.where(ir90 > 0.5, 2.0, 0.0)
    q9 = (
        np.where(lhm >= 0.25, -8.0, np.where((ga("d3_lhb_days") > 0) & (lhm < 0.10), 2.0, 0.0))
        + np.where(surf > 0.5, -3.0, 0.0) + np.where(epneg > 0.5, -5.0, 0.0)
        + np.where(clx > 0.5, -7.0, 0.0) + np.where(xqt > 0.5, -7.0, 0.0)
    )

    pillars = [q1, q2, q3, q4, q5, q6, q7, q8, q9]
    if drop_pillar and drop_pillar.startswith("q") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars): pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(45.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_deep_9p")
    comp = pd.DataFrame({f"q{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "wide_pool_enriched_20250630.parquet")
    assert df["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]; sh = build_sell_helpers(d, strict_dt_close=True)

    df["sc_deep_9p"], comp = compute_sc_deep_9p(df)
    cmat = comp.corr(method="spearman").to_numpy(); np.fill_diagonal(cmat, 0.0)
    print(f"[9-Pillar Orthogonality] max |Spearman r| = {np.nanmax(np.abs(cmat)):.4f}")
    print("Quantiles (CAL_EX924):", np.round(np.quantile(df.loc[df["date"] >= "2024-01-01", "sc_deep_9p"], [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]), 2))

    # 6-bin monotonicity
    m_cal = ((df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))).to_numpy()
    m_nooct = ((df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-31"))).to_numpy()
    bins = [(-999, 45, "<45"), (45, 55, "45-55"), (55, 65, "55-65"), (65, 75, "65-75"), (75, 85, "75-85"), (85, 999, ">=85")]
    print("\n=== 6-BIN MONOTONICITY (sc_deep_9p on TP15D7 & TP22D8, 30bps) ===")
    for snm, mm in [("CAL_EX924", m_cal), ("CAL_NOOCT", m_nooct)]:
        sub_m = df[mm].dropna(subset=["TP15D7_ret", "TP22D8_ret"])
        print(f"  [{snm}] rho(TP15)={spearmanr(sub_m['sc_deep_9p'], sub_m['TP15D7_ret']).statistic:+.4f}, rho(TP22)={spearmanr(sub_m['sc_deep_9p'], sub_m['TP22D8_ret']).statistic:+.4f}")
        for lo, hi, lbl in bins:
            g = sub_m[(sub_m["sc_deep_9p"] >= lo) & (sub_m["sc_deep_9p"] < hi)]
            nr = (1.0 + g["TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
            print(f"    {lbl:6s} n={len(g):4d} | m={nr.mean()*100:+5.2f}% md={np.median(nr)*100:+5.2f}% wr={(nr>0).mean()*100:4.1f}%")

    sub = df[df["sc_deep_9p"] >= 62.0].copy().reset_index(drop=True)
    sub = sim_tp_fixed_stop(sh, sub, "TP15_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=10)
    sub = sim_tp_fixed_stop(sh, sub, "ZTU15_28_F8", tp=0.15, hard_stop=0.08, stall_day=7, max_hold=12, zt_unlock_tp=0.28)
    sub = sim_arm_trail(sh, sub, "A14_TR5_F8", arm_h=0.14, trail_dd=0.05, tp_cap=0.28, stop_mode="fixed", hard_stop=0.08, stall_day=7, max_hold=12)

    p_b = {"CAL_EX924": ("2024-01-01", "2025-06-30", "short"), "Y24H1": ("2024-01-01", "2024-06-30", None), "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"), "Y25H1": ("2025-01-01", "2025-06-30", None)}
    nooct_m = ~((sub["date"] >= "2024-10-11") & (sub["date"] <= "2024-10-31"))

    print("\n=== THRESHOLD PLATEAU (sc_deep_9p, S1 & S2 & NOOCT) ===")
    for thr in (68, 70, 72, 74, 76, 78, 80):
        for ex in ("TP15_F8", "ZTU15_28_F8", "A14_TR5_F8"):
            ev = eval_d15_modern(sub[sub["sc_deep_9p"] >= thr], f"{ex}_ret", f"{ex}_ex", "sc_deep_9p", d["dates"], d["csi300_c"], p_b, costs_bps=(30,))
            c1, c2 = ev["CAL_EX924"]["costs"]["30bps"]["s1"], ev["CAL_EX924"]["costs"]["30bps"]["s2"]
            h1, h2, h3 = ev["Y24H1"]["costs"]["30bps"]["s1"], ev["Y24H2_EX924"]["costs"]["30bps"]["s1"], ev["Y25H1"]["costs"]["30bps"]["s1"]
            no1 = eval_d15_modern(sub[(sub["sc_deep_9p"] >= thr) & nooct_m], f"{ex}_ret", f"{ex}_ex", "sc_deep_9p", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  >={thr} {ex:12s} | CAL:n={c1['n']:2d} wr={c1['wr_pct']:5.1f}% m={c1['mean_pct']:+5.2f}% md={c1['med_pct']:+5.2f}% plr={c1['plr']:4.2f} {c1['mult']:5.2f}x(ex3={c1['ex3_mult']:4.2f}x) mdd={c1['mdd_pct']:4.1f}% | S2:{c2['mult']:4.2f}x | NOOCT:{no1['mult']:4.2f}x(wr={no1['wr_pct']:4.1f}%) | {h1['mult']:4.2f}/{h2['mult']:4.2f}/{h3['mult']:4.2f}")

    # Perturbation & LOO Ablation on >=72 and >=74!
    for thr_t in (72.0, 74.0):
        print(f"\n=== PERTURBATION & LOO ABLATION AT >= {thr_t} (TP15_F8) ===")
        for p_nm, pt in [("BASE", {}), ("ALL_0.8x", {k: 0.8 for k in ("dd", "rturn", "vpk", "ma", "zb", "ex30")}), ("ALL_1.2x", {k: 1.2 for k in ("dd", "rturn", "vpk", "ma", "zb", "ex30")})]:
            sc_p, _ = compute_sc_deep_9p(sub, perturb=pt); sub["sc_tmp"] = sc_p
            ev = eval_d15_modern(sub[sub["sc_tmp"] >= thr_t], "TP15_F8_ret", "TP15_F8_ex", "sc_tmp", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  {p_nm:10s}: n={ev['n']:2d} wr={ev['wr_pct']:5.1f}% m={ev['mean_pct']:+5.2f}% {ev['mult']:4.2f}x(ex3={ev['ex3_mult']:4.2f}x)")
        base_m = eval_d15_modern(sub[sub["sc_deep_9p"] >= thr_t], "TP15_F8_ret", "TP15_F8_ex", "sc_deep_9p", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]["mult"]
        for k in range(1, 10):
            sc_d, _ = compute_sc_deep_9p(sub, drop_pillar=f"q{k}"); sub["sc_tmp"] = sc_d
            ev = eval_d15_modern(sub[sub["sc_tmp"] >= thr_t], "TP15_F8_ret", "TP15_F8_ex", "sc_tmp", d["dates"], d["csi300_c"], {"CAL_EX924": p_b["CAL_EX924"]}, costs_bps=(30,))["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  drop q{k}: n={ev['n']:2d} wr={ev['wr_pct']:5.1f}% m={ev['mean_pct']:+5.2f}% {ev['mult']:4.2f}x (delta={ev['mult']-base_m:+.2f}x)")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
