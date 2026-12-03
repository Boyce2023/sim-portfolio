#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r1_audit_is_val_factors.py — Strictly IS (2020-08-24..2023-12-31) + VAL (2024-01-01..2025-06-30 ex924) ONLY.
Zero VAULT access. Zero yfinance (D12).
Evaluates effective & semi-effective 606 factors on both IS and VAL_EX924 and inspects bucket shapes.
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
from _exits_500vec import build_sell_helpers, simulate_exits_batch
from _scorecard_500vec import compute_sc_500vec


def calc_stats(vals: np.ndarray, rets: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(vals) & np.isfinite(rets)
    v, r = vals[ok], rets[ok]
    if len(v) < 50 or np.std(v) < 1e-12:
        return {"ic": 0.0, "q_lift": 0.0, "wr_lift": 0.0}
    rho = float(spearmanr(v, r).statistic)
    q20, q80 = np.quantile(v, 0.2), np.quantile(v, 0.8)
    if q80 <= q20 + 1e-12:
        hi = v > np.median(v)
        lo = ~hi
    else:
        hi = v >= q80
        lo = v <= q20
    if hi.sum() < 10 or lo.sum() < 10:
        return {"ic": rho, "q_lift": 0.0, "wr_lift": 0.0}
    return {
        "ic": rho,
        "q_lift": float((r[hi].mean() - r[lo].mean()) * 100.0),
        "wr_lift": float(((r[hi] > 0).mean() - (r[lo] > 0).mean()) * 100.0),
    }


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(OLD500 / "_cache/modern_candidates_600f.parquet")
    df = df[df["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    df["ti_hub"] = df["date"].map(d["d2i"]).astype(np.int32)
    df["j_hub"] = df["code"].map(d["c2j"]).astype(np.int32)
    df["buy_ti_hub"] = df["ti_hub"]
    df["days_listed_hub"] = d["days_listed"][df["ti_hub"].to_numpy(), df["j_hub"].to_numpy()]
    df["sc_500vec"], comp = compute_sc_500vec(df)
    df["sc_w2"] = comp["sc_w2"]
    df["sc_vec18"] = comp["sc_vec18"]

    liq10 = df[(df["is_20"] == 0) & (df["amt_t_yi"] >= 1.5) & (df["days_listed_hub"] >= 180) & (df["true_veto_eod"] == 0)].copy().reset_index(drop=True)
    liq10 = simulate_exits_batch(sh, liq10, [
        ("SPL40", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
        ("TP15D7", "X_TP_STALL_15_7", None),
        ("TP12D5", "X_TP_STALL_12_5", None),
    ], is_eod=True)
    liq10.to_parquet(CACHE_DIR / "liq10_is_val_base.parquet", index=False)

    m_is = (liq10["date"] <= "2023-12-31").to_numpy()
    m_val = ((liq10["date"] >= "2024-01-01") & (liq10["date"] <= "2025-06-30") & ~((liq10["date"] >= "2024-09-24") & (liq10["date"] <= "2024-10-10"))).to_numpy()
    m_hi = (liq10["sc_w2"] >= 70.0).to_numpy()
    print(f"Liq10 IS={m_is.sum()} (hi={int((m_is & m_hi).sum())}), VAL_EX924={m_val.sum()} (hi={int((m_val & m_hi).sum())})")

    # Check all 606 factors in IS and VAL_EX924
    fa = pd.read_csv(OLD500 / "factor_atlas_200plus.csv")
    rows = []
    r_spl = liq10["SPL40_ret"].to_numpy(float)
    r_tp15 = liq10["TP15D7_ret"].to_numpy(float)
    for r in fa.itertuples(index=False):
        fn = r.factor
        if fn not in liq10.columns:
            continue
        v = pd.to_numeric(liq10[fn], errors="coerce").to_numpy(float)
        st_is = calc_stats(v[m_is], r_spl[m_is])
        st_val = calc_stats(v[m_val], r_spl[m_val])
        st_is15 = calc_stats(v[m_is], r_tp15[m_is])
        st_val15 = calc_stats(v[m_val], r_tp15[m_val])
        rows.append({
            "factor": fn, "dimension": r.dimension, "orig_dir": r.direction,
            "is_ic_spl": round(st_is["ic"], 4), "val_ic_spl": round(st_val["ic"], 4),
            "is_wr_lift": round(st_is["wr_lift"], 2), "val_wr_lift": round(st_val["wr_lift"], 2),
            "is_mean_lift": round(st_is["q_lift"], 2), "val_mean_lift": round(st_val["q_lift"], 2),
            "is_ic_tp15": round(st_is15["ic"], 4), "val_ic_tp15": round(st_val15["ic"], 4),
            "same_sign_spl": int(st_is["ic"] * st_val["ic"] > 0),
            "same_sign_tp15": int(st_is15["ic"] * st_val15["ic"] > 0),
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(CACHE_DIR / "is_val_606_audit.csv", index=False, encoding="utf-8-sig")

    # Bucket shapes for key human-logic pillars in IS & VAL
    def show_buckets(col, bins, ret_col="SPL40_ret"):
        print(f"\n--- {col} vs {ret_col} ---")
        for seg_nm, mask in [("IS", m_is), ("VAL", m_val), ("IS_W2>=70", m_is & m_hi), ("VAL_W2>=70", m_val & m_hi)]:
            sub = liq10[mask].dropna(subset=[col, ret_col])
            cat = pd.cut(sub[col], bins=bins, include_lowest=True)
            g = sub.groupby(cat, observed=False)[ret_col].agg(
                n="count",
                mean_pct=lambda s: round(float(s.mean()) * 100, 2) if len(s) else 0.0,
                med_pct=lambda s: round(float(s.median()) * 100, 2) if len(s) else 0.0,
                wr_pct=lambda s: round(float((s > 0).mean()) * 100, 1) if len(s) else 0.0,
            )
            pts = " | ".join([f"{str(idx)}:n={int(row['n'])},m={row['mean_pct']:+.2f}%,md={row['med_pct']:+.2f}%,wr={row['wr_pct']:.1f}%" for idx, row in g.iterrows()])
            print(f"  [{seg_nm:10s}] {pts}")

    buckets_list = [
        ("d2_ret1_t", [-0.11, -0.035, -0.01, 0.01, 0.025, 0.05, 0.11]),
        ("d2_clv_t", [0.0, 0.25, 0.50, 0.72, 0.90, 1.01]),
        ("d2_amp_t", [0.0, 0.025, 0.04, 0.055, 0.08, 0.25]),
        ("d2_amp_ratio", [0.0, 0.5, 0.7, 0.9, 1.2, 5.0]),
        ("cs_real_turn", [0.0, 5.0, 7.5, 11.5, 16.0, 25.0, 200.0]),
        ("d6_turn_pct_t", [0.0, 3.0, 5.0, 8.0, 11.0, 16.0, 100.0]),
        ("d2_vol_ratio_pk", [0.0, 0.14, 0.25, 0.36, 0.50, 0.70, 5.0]),
        ("d5_min_hr10_wave", [-1.0, 0.05, 0.15, 0.25, 0.40, 2.0]),
        ("d5_hr10_t", [-1.0, 0.15, 0.28, 0.42, 0.60, 2.0]),
        ("v33_etf22_amt_spike", [0.0, 0.80, 0.95, 1.12, 1.30, 5.0]),
        ("d6_rzyezb_pct", [-1.0, 0.001, 2.5, 4.0, 5.5, 50.0]),
        ("d6_rzye_vs_amt", [-1.0, 0.001, 2.0, 5.0, 10.0, 100.0]),
        ("alt_xq_cs_pct_3d", [0.0, 0.25, 0.50, 0.75, 0.90, 1.01]),
        ("alt_gb_cs_pct_3d", [0.0, 0.25, 0.50, 0.75, 0.90, 1.01]),
        ("alt_fh_heat_20d_z", [-5.0, -0.5, 0.0, 0.5, 1.0, 10.0]),
        ("v33_pos180", [0.0, 0.30, 0.50, 0.70, 0.85, 1.01]),
        ("d2_dist_ma20", [-0.5, 0.0, 0.05, 0.12, 0.22, 2.0]),
        ("d2_pull_lsh_mean", [0.0, 0.16, 0.25, 0.33, 0.45, 1.0]),
        ("d1_pk_tot_open_cnt", [-1, 0, 1, 2, 5, 50]),
        ("rd51_hist_zt_lb_rate", [-0.1, 0.01, 0.20, 0.35, 0.50, 1.1]),
        ("d8_mkt_zhaban_rate_t", [0.0, 0.22, 0.30, 0.36, 0.45, 1.1]),
        ("d8_mkt_zb_3d_avg", [0.0, 0.24, 0.30, 0.36, 0.45, 1.1]),
        ("d7_fund_cnt_qoq", [-500, -3, 0, 3, 15, 1000]),
        ("d7_top50_pm_cnt", [-1, 0, 1, 2, 5, 100]),
        ("cs_lock10_merged", [0, 25, 45, 60, 75, 100]),
        ("cs_real_free_mcap", [0, 15, 30, 45, 80, 5000]),
    ]
    for col, bins in buckets_list:
        if col in liq10.columns:
            show_buckets(col, bins, "SPL40_ret")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
