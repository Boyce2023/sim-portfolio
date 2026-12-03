#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r3_pillar_diagnosis_and_forge_is_val.py — Strictly IS + VAL_EX924 (<= 2025-06-30) ONLY!
1. Audits all 14 W2_14F pillars and 18 VEC18 pillars across IS and VAL_EX924.
2. Tests human-consensus nonlinear / directional tuning on key semi-effective factors:
   - Buy-day candle (d2_ret1_t + d2_clv_t + d2_amp_t + d2_amp_ratio)
   - Abnormal headroom sweet spot (avoiding <=0.06 regulatory cliff!)
   - True lockup real turnover (cs_real_turn) & volume shrink (d2_vol_ratio_pk)
   - KPL mainline memory inside shrink-volume (cs_kpl_in20d_clean)
   - Old monster / repeat plate penalty vs fresh face
   - Market ecology (zhaban_rate, zb_3d_avg, ex_reg_dense)
   - Name & cross-strategy consensus genes (pure outsider, day surfer, IR survey, 601/lockup)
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
from _scorecard_500vec import compute_sc_500vec


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "liq10_is_val_enriched.parquet")
    assert df["date"].max() <= "2025-06-30"
    _, comp = compute_sc_500vec(df)

    m_is = (df["date"] <= "2023-12-31").to_numpy()
    m_val = ((df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))).to_numpy()
    m_hi = (df["sc_500vec"] >= 75.0).to_numpy()
    r_spl = df["SPL40_ret"].to_numpy(float)
    r_tp15 = df["TP15D7_ret"].to_numpy(float)

    print("=== 1. EXISTING PILLAR AUDIT (W2 f1..f14 & VEC18 p1..p18) IN IS vs VAL ===")
    p_rows = []
    for c in comp.columns:
        if c in ("sc_w2", "sc_vec18"):
            continue
        v = comp[c].to_numpy(float)
        ic_is = float(spearmanr(v[m_is], r_spl[m_is]).statistic)
        ic_vl = float(spearmanr(v[m_val], r_spl[m_val]).statistic)
        ic_is_h = float(spearmanr(v[m_is & m_hi], r_spl[m_is & m_hi]).statistic) if (m_is & m_hi).sum() > 30 else 0.0
        ic_vl_h = float(spearmanr(v[m_val & m_hi], r_spl[m_val & m_hi]).statistic) if (m_val & m_hi).sum() > 30 else 0.0
        ic_is15 = float(spearmanr(v[m_is], r_tp15[m_is]).statistic)
        ic_vl15 = float(spearmanr(v[m_val], r_tp15[m_val]).statistic)
        p_rows.append({
            "pillar": c,
            "is_spl": round(ic_is, 4), "val_spl": round(ic_vl, 4),
            "is_tp15": round(ic_is15, 4), "val_tp15": round(ic_vl15, 4),
            "is_hi75": round(ic_is_h, 4), "val_hi75": round(ic_vl_h, 4),
            "keep": "YES" if (ic_is * ic_vl > 0 and ic_is > 0) else ("MIXED" if ic_vl > 0 or ic_is > 0 else "FAIL"),
        })
    print(pd.DataFrame(p_rows).to_string(index=False))

    # 2. Test Human-Logic Candidate Transforms inside DRY POOL (rturn<11.5% & vpk<0.40)
    m_dry = ((df["cs_real_turn"] < 11.5) & (df["d2_vol_ratio_pk"] < 0.40)).to_numpy()
    print(f"\n=== 2. HUMAN-CONSENSUS CANDLE & MICROSTRUCTURE TESTS INSIDE DRY POOL (IS={int((m_is & m_dry).sum())}, VAL={int((m_val & m_dry).sum())}) ===")
    r1 = df["d2_ret1_t"].to_numpy(float)
    clv = df["d2_clv_t"].to_numpy(float)
    amp = df["d2_amp_t"].to_numpy(float)
    ampr = df["d2_amp_ratio"].to_numpy(float)
    min_h10 = df["d5_min_hr10_wave"].to_numpy(float)
    h10 = df["d5_hr10_t"].to_numpy(float)
    min_h30 = df["d5_min_hr30_wave"].to_numpy(float)
    h30 = df["d5_hr30_t"].to_numpy(float)
    dma20 = df["d2_dist_ma20"].to_numpy(float)
    pos180 = df["v33_pos180"].to_numpy(float)
    kpl20 = df["cs_kpl_in20d_clean"].to_numpy(float)
    zb = df["d8_mkt_zhaban_rate_t"].to_numpy(float)
    zb3 = df["d8_mkt_zb_3d_avg"].to_numpy(float)
    open_cnt = df["d1_pk_tot_open_cnt"].to_numpy(float)
    etf_spk = df["v33_etf22_amt_spike"].to_numpy(float)

    candle_tests = [
        ("C0_all_dry", np.ones(len(df), dtype=bool)),
        ("C1_old_F5_chase(r1>=2.5%&clv>=0.55)", (r1 >= 0.025) & (clv >= 0.55)),
        ("C2_quiet_yang(0.5%<=r1<2.8%&0.5<=clv<0.90)", (r1 >= 0.005) & (r1 < 0.028) & (clv >= 0.50) & (clv < 0.90)),
        ("C3_doji_stab(-1.2%<=r1<2.2%&amp<=5.5%)", (r1 >= -0.012) & (r1 < 0.022) & (amp <= 0.055)),
        ("C4_underwater_hold(-2.5%<=r1<0.5%&clv>=0.40)", (r1 >= -0.025) & (r1 < 0.005) & (clv >= 0.40)),
        ("C5_gentle_awake(-1.5%<=r1<3.0%&ampr>=0.65&clv<0.92)", (r1 >= -0.015) & (r1 < 0.030) & (ampr >= 0.65) & (clv < 0.92)),
        ("C6_extreme_tail_chase(r1>=3.5%|clv>=0.92)", (r1 >= 0.035) | (clv >= 0.92)),
        ("H1_old_F4_cliff(min_hr10<=0.06)", min_h10 <= 0.06),
        ("H2_sweet_press(0.08<min_hr10<=0.28&h10>=0.28)", (min_h10 > 0.08) & (min_h10 <= 0.28) & (h10 >= 0.28)),
        ("H3_press_broad(0.06<min_hr10<=0.32&h10>=0.22&min_h30>=0.15)", (min_h10 > 0.06) & (min_h10 <= 0.32) & (h10 >= 0.22) & (min_h30 >= 0.15)),
        ("H4_too_far_no_press(min_hr10>0.48)", min_h10 > 0.48),
        ("K1_kpl_1to5_in_dry", (kpl20 >= 1) & (kpl20 <= 5)),
        ("K2_kpl_0_in_dry", kpl20 == 0),
        ("E1_etf_quiet(etf<=1.08)", etf_spk <= 1.08),
        ("E2_etf_overheat(1.10<=etf<=1.32)", (etf_spk >= 1.10) & (etf_spk <= 1.32)),
        ("M1_zb_good(zb<=0.28&zb3<=0.32)", (zb <= 0.28) & (zb3 <= 0.32)),
        ("M2_zb_bad(zb>=0.35|zb3>=0.35)", (zb >= 0.35) | (zb3 >= 0.35)),
        ("O1_pk_open_1to3", (open_cnt >= 1) & (open_cnt <= 3)),
        ("P1_pos180_le70&dma20_0_12", (pos180 <= 0.70) & (dma20 >= -0.02) & (dma20 <= 0.12)),
    ]
    for nm, cm in candle_tests:
        s_is = df[m_is & m_dry & cm]
        s_vl = df[m_val & m_dry & cm]
        print(
            f"  {nm:48s} | IS: n={len(s_is):4d} spl={s_is['SPL40_ret'].mean()*100:+5.2f}%({(s_is['SPL40_ret']>0).mean()*100:4.1f}%) tp15={s_is['TP15D7_ret'].mean()*100:+5.2f}%"
            f" | VAL: n={len(s_vl):4d} spl={s_vl['SPL40_ret'].mean()*100:+5.2f}%({(s_vl['SPL40_ret']>0).mean()*100:4.1f}%) tp15={s_vl['TP15D7_ret'].mean()*100:+5.2f}%"
        )

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
