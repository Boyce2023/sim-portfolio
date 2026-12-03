#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5_new_ecology_probe_24_25h1.py — Strictly 2024-01-01 .. 2025-06-30 ONLY (ZERO VAULT!).
1. Probes physical ceiling of Win Rate & Mean Return across 24H1, 24H2_ex924, 25H1.
2. Compares Exit Trees (SPL40 vs high-TP / ZT-unlock / BE-ride / high-split) to check if SPL40@8% caps mean.
3. Scans 100% stable non-stoppage features across ALL 3 calibration halves (24H1, 24H2_ex924_nooct, 25H1).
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
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, simulate_exits_batch


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "liq10_is_val_enriched.parquet")
    assert df["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df["buy_ti_hub"] = df["ti_hub"]

    # Sub-periods strictly within 2024-01..2025-06
    m24h1 = (df["date"] >= "2024-01-01") & (df["date"] <= "2024-06-30")
    m24h2_nooct = (df["date"] >= "2024-07-01") & (df["date"] <= "2024-12-31") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-31"))
    m24h2_ex924 = (df["date"] >= "2024-07-01") & (df["date"] <= "2024-12-31") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))
    m25h1 = (df["date"] >= "2025-01-01") & (df["date"] <= "2025-06-30")
    m_cal = m24h1 | m24h2_nooct | m25h1

    # Exclude non-causal / leaky / discontinued / return cols
    bad_pfx = ("r4_", "v2_", "gap_t1", "t1o_", "SPL", "TP1", "sc_", "vec_")
    bad_ex = {"code", "date", "name", "pit_name", "sw2", "pk_date", "t1_date", "ti_hub", "j_hub", "buy_ti_hub",
              "pk_ti", "days_listed_hub", "d8_top3_jaccard_5d", "d8_top3_share_20d", "d8_top3_20v120_z",
              "nc_3to4_ex_reg_dense"}
    # Wait: let's also scan vec_bell / alt_ / nc_ / ng_ (exclude alt_gb_* scraper drift and alt_news_* spike)
    fcols = [
        c for c in df.columns
        if c not in bad_ex
        and not c.startswith(("r4_", "v2_", "gap_t1", "t1o_", "SPL", "TP1", "sc_", "alt_gb_"))
        and "gb_cs" not in c and "news_mention" not in c and "news_5d" not in c
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    # 1. Stability scan across ALL THREE 2024-2025H1 halves (24H1, 24H2_nooct, 25H1) on Shrink Pool (rturn<=13% & vpk<=0.50)
    shrink = (df["cs_real_turn"] <= 13.0) & (df["d2_vol_ratio_pk"] <= 0.50)
    print(f"Counts in Shrink: 24H1={int((m24h1&shrink).sum())}, 24H2_nooct={int((m24h2_nooct&shrink).sum())}, 25H1={int((m25h1&shrink).sum())}")
    r_tp = df["TP15D7_ret"].to_numpy(float)
    r_sp = df["SPL40_ret"].to_numpy(float)

    stab_rows = []
    for c in fcols:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        ics = []
        for mm in (m24h1 & shrink, m24h2_nooct & shrink, m25h1 & shrink):
            ok = mm.to_numpy() & np.isfinite(v) & np.isfinite(r_tp)
            if ok.sum() < 100 or np.std(v[ok]) < 1e-12:
                ics.append(0.0)
            else:
                ics.append(float(spearmanr(v[ok], r_tp[ok]).statistic))
        if all(x > 0.02 for x in ics) or all(x < -0.02 for x in ics):
            min_abs = min(abs(x) for x in ics)
            # Also check SPL40 on combined m_cal & shrink
            ok_c = (m_cal & shrink).to_numpy() & np.isfinite(v) & np.isfinite(r_sp)
            ic_spl = float(spearmanr(v[ok_c], r_sp[ok_c]).statistic)
            stab_rows.append({
                "factor": c,
                "ic_24h1": round(ics[0], 4),
                "ic_24h2": round(ics[1], 4),
                "ic_25h1": round(ics[2], 4),
                "min_abs": round(min_abs, 4),
                "spl_cal": round(ic_spl, 4),
            })
    sdf = pd.DataFrame(stab_rows).sort_values("min_abs", ascending=False)
    print(f"\n=== 1. CONSISTENT ACROSS ALL 3 HALVES (24H1, 24H2_nooct, 25H1) IN SHRINK POOL ({len(sdf)} factors!) ===")
    print(sdf.head(60).to_string(index=False))

    # 2. Check Market/Regime Predictors specifically across 24H1, 24H2_nooct, 25H1!
    print("\n=== 2. REGIME & MARKET TIMING BY HALF-YEAR (Shrink Pool EW TP15D7 & SPL40) ===")
    s_df = df[(m24h1 | m24h2_ex924 | m25h1) & shrink].copy()
    regime_tests = [
        ("ALL_SHRINK", np.ones(len(s_df), dtype=bool)),
        ("v33_score>=5", s_df["v33_score_eod"] >= 5),
        ("v33_s1_ge60==1", s_df["v33_s1_eod_ge60"] >= 1),
        ("rd49_x>=15", s_df["rd49_x_score"] >= 15),
        ("rd49_x>=25", s_df["rd49_x_score"] >= 25),
        ("rd49_union>=25", s_df["rd49_r_union"] >= 25),
        ("zb<=0.28&zb3<=0.32", (s_df["d8_mkt_zhaban_rate_t"] <= 0.28) & (s_df["d8_mkt_zb_3d_avg"] <= 0.32)),
        ("mew5 in [-1.5%,+1.5%]", (s_df["d8_mkt_ew_ret_5d"] >= -0.015) & (s_df["d8_mkt_ew_ret_5d"] <= 0.015)),
        ("not_cold_slump(mew5>=-1.5%|rd49_x>=20)", (s_df["d8_mkt_ew_ret_5d"] >= -0.015) | (s_df["rd49_x_score"] >= 20)),
        ("csi300_pos60<=0.65", s_df["d8_csi300_pos60"] <= 0.65),
        ("mkt_amt<=1.10", s_df["d8_mkt_amt_vs_20d"] <= 1.10),
        ("damian>=12", s_df["rd35_l1_duanban_damian"] >= 12.0),
        ("mkt_zt10>=35", s_df["d8_mkt_zt10_t"] >= 35),
        ("etf_spk<=1.08", s_df["v33_etf22_amt_spike"] <= 1.08),
    ]
    for nm, cm in regime_tests:
        sub_r = s_df[cm]
        parts = []
        for h_nm, h_cond in [
            ("24H1", sub_r["date"] <= "2024-06-30"),
            ("24H2n", (sub_r["date"] >= "2024-07-01") & (sub_r["date"] <= "2024-12-31") & ~((sub_r["date"] >= "2024-09-24") & (sub_r["date"] <= "2024-10-31"))),
            ("25H1", sub_r["date"] >= "2025-01-01"),
        ]:
            g = sub_r[h_cond]
            ew = g.groupby("date")["TP15D7_ret"].mean()
            parts.append(f"{h_nm}:d={len(ew):2d},tp={ew.mean()*100:+.2f}%(wr={(ew>0).mean()*100:.0f}%)")
        print(f"  {nm:38s} | " + " | ".join(parts))

    # 3. Exit Suite Diagnostic on Alive Quality Shrink Pool in CAL_24_25H1
    # Check whether SPL40@8% suppresses mean vs TP18/TP22/ZTU/Trail!
    qual = df[
        (m24h1 | m24h2_ex924 | m25h1)
        & (df["cs_real_turn"] >= 4.0) & (df["cs_real_turn"] <= 11.5)
        & (df["d2_vol_ratio_pk"] >= 0.15) & (df["d2_vol_ratio_pk"] <= 0.45)
        & (df["d5_min_hr10_wave"] > 0.08) & (df["d5_min_hr10_wave"] <= 0.36)
        & (df["d2_amp_t"] >= 0.030) & (df["d2_amp_t"] <= 0.068)
        & (df["d2_amp_ratio"] >= 0.65)
        & (df["d3_lhasa_max_eod"].fillna(0) < 0.25)
        & (df["v33_clx_mine"].fillna(0) == 0) & (df["alt_xq_crowd_trap"].fillna(0) == 0) & (df["d7_earn_pre_neg_90d"].fillna(0) == 0)
    ].copy().reset_index(drop=True)
    print(f"\n=== 3. EXIT TREE CEILING PROBE ON ALIVE MONSTER SHRINK IN 24-25H1 (n={len(qual)}, {qual['date'].nunique()} days) ===")
    exit_specs = [
        ("SPL40_8_16_D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("SPL30_10_22_D6", "X_SPLIT_LADDER", {"tp1": 0.10, "tp2": 0.22, "w1": 0.30, "be_floor": 1.005, "stall_day": 6}),
        ("SPL25_12_25_D7", "X_SPLIT_LADDER", {"tp1": 0.12, "tp2": 0.25, "w1": 0.25, "be_floor": 1.005, "stall_day": 7}),
        ("TP12D5", "X_TP_STALL_12_5", None),
        ("TP15D7", "X_TP_STALL_15_7", None),
        ("TP18D8", "X_TP_STALL_18_8", {"tp": 0.18, "stall_day": 8, "max_hold": 11}),
        ("TP20D8", "X_TP_STALL_20_8", {"tp": 0.20, "stall_day": 8, "max_hold": 12}),
        ("TP25D9", "X_TP_STALL_25_9", {"tp": 0.25, "stall_day": 9, "max_hold": 13}),
        ("BE7_TP20D7", "X_BE_WIN_RIDE", {"tp": 0.20, "arm_h": 0.07, "be_floor": 1.01, "stall_day": 7, "max_hold": 11}),
        ("BE9_TP24D8", "X_BE_WIN_RIDE", {"tp": 0.24, "arm_h": 0.09, "be_floor": 1.015, "stall_day": 8, "max_hold": 12}),
        ("ZTU_11_24_D6", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.11, "tp_zt": 0.24, "stall_day": 6, "max_hold": 11}),
        ("ZTU_13_28_D7", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.13, "tp_zt": 0.28, "stall_day": 7, "max_hold": 12}),
        ("ZTU_15_32_D8", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.15, "tp_zt": 0.32, "stall_day": 8, "max_hold": 13}),
    ]
    qual = simulate_exits_batch(sh, qual, exit_specs, is_eod=True)
    qual["rank_tmp"] = -qual["cs_real_turn"]
    periods_cal = {
        "CAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "Y24H1": ("2024-01-01", "2024-06-30", None),
        "Y24H2_NOOCT": ("2024-07-01", "2024-12-31", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }
    for ex, _, _ in exit_specs:
        ev = eval_d15_modern(qual, f"{ex}_ret", f"{ex}_ex", "rank_tmp", d["dates"], d["csi300_c"], periods_cal, costs_bps=(30,))
        c1 = ev["CAL_EX924"]["costs"]["30bps"]["s1"]
        ew = ev["CAL_EX924"]["costs"]["30bps"]
        h1 = ev["Y24H1"]["costs"]["30bps"]["s1"]
        h3 = ev["Y25H1"]["costs"]["30bps"]["s1"]
        print(f"  {ex:15s} | CAL_S1: n={c1['n']:2d} wr={c1['wr_pct']:5.1f}% m={c1['mean_pct']:+5.2f}% md={c1['med_pct']:+5.2f}% plr={c1['plr']:4.2f} {c1['mult']:5.2f}x mdd={c1['mdd_pct']:4.1f}% | EW:{ew['ew_mult']:4.2f}x(wr={ew['ew_wr_pct']:4.1f}%) | 24H1:{h1['mult']:4.2f}x | 25H1:{h3['mult']:4.2f}x")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
