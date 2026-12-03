#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r2_test_names_and_human_is_val.py — Strictly IS + VAL_EX924 (<= 2025-06-30) evaluation of
all 52 Stock Name & Cross-Strategy Consensus factors. ZERO VAULT access!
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
from _feat_name_consensus import add_name_and_consensus_factors


def eval_factor_seg(v: np.ndarray, r: np.ndarray) -> tuple[float, float, float, float]:
    """Return (ic, pos_or_top_mean_pct, neg_or_bot_mean_pct, wr_diff_pp)."""
    ok = np.isfinite(v) & np.isfinite(r)
    v, r = v[ok], r[ok]
    if len(v) < 50 or np.std(v) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    rho = float(spearmanr(v, r).statistic)
    uv = np.unique(v)
    if len(uv) <= 2:
        hi = v > uv.min()
        lo = ~hi
    else:
        q20, q80 = np.quantile(v, 0.2), np.quantile(v, 0.8)
        if q80 <= q20 + 1e-12:
            med = np.median(v)
            hi = v > med
            lo = v <= med
            if hi.sum() < 15:
                hi = v > v.min()
                lo = ~hi
        else:
            hi = v >= q80
            lo = v <= q20
    if hi.sum() < 10 or lo.sum() < 10:
        return rho, 0.0, 0.0, 0.0
    return (
        rho,
        float((r[hi].mean() - r[lo].mean()) * 100.0),
        float(((r[hi] > 0).mean() - (r[lo] > 0).mean()) * 100.0),
        float(hi.mean() * 100.0),
    )


def main() -> None:
    t0 = time.time()
    liq10 = pd.read_parquet(CACHE_DIR / "liq10_is_val_base.parquet")
    assert liq10["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    nc_df, dim_new, pit_nm = add_name_and_consensus_factors(liq10, hub, end_cutoff="2025-06-30")
    for c in nc_df.columns:
        liq10[c] = nc_df[c]
    liq10["pit_name"] = pit_nm
    liq10.to_parquet(CACHE_DIR / "liq10_is_val_enriched.parquet", index=False)

    m_is = (liq10["date"] <= "2023-12-31").to_numpy()
    m_val = ((liq10["date"] >= "2024-01-01") & (liq10["date"] <= "2025-06-30") & ~((liq10["date"] >= "2024-09-24") & (liq10["date"] <= "2024-10-10"))).to_numpy()
    m_dry = ((liq10["cs_real_turn"] < 10.0) & (liq10["d2_vol_ratio_pk"] < 0.35)).to_numpy()

    r_spl = liq10["SPL40_ret"].to_numpy(float)
    r_tp15 = liq10["TP15D7_ret"].to_numpy(float)

    rows = []
    for col in nc_df.columns:
        v = liq10[col].to_numpy(float)
        ic_is, ml_is, wrl_is, hit_is = eval_factor_seg(v[m_is], r_spl[m_is])
        ic_vl, ml_vl, wrl_vl, hit_vl = eval_factor_seg(v[m_val], r_spl[m_val])
        ic_is_dry, ml_is_dry, wrl_is_dry, _ = eval_factor_seg(v[m_is & m_dry], r_spl[m_is & m_dry])
        ic_vl_dry, ml_vl_dry, wrl_vl_dry, _ = eval_factor_seg(v[m_val & m_dry], r_spl[m_val & m_dry])
        ic_is15, ml_is15, _, _ = eval_factor_seg(v[m_is], r_tp15[m_is])
        ic_vl15, ml_vl15, _, _ = eval_factor_seg(v[m_val], r_tp15[m_val])
        rows.append({
            "factor": col,
            "dimension": dim_new[col],
            "hit_pct_is": round(hit_is, 1),
            "is_ic_spl": round(ic_is, 4),
            "val_ic_spl": round(ic_vl, 4),
            "is_ml_pp": round(ml_is, 2),
            "val_ml_pp": round(ml_vl, 2),
            "is_wrl_pp": round(wrl_is, 2),
            "val_wrl_pp": round(wrl_vl, 2),
            "is_dry_ml": round(ml_is_dry, 2),
            "val_dry_ml": round(ml_vl_dry, 2),
            "is_dry_wrl": round(wrl_is_dry, 2),
            "val_dry_wrl": round(wrl_vl_dry, 2),
            "is_ic_tp15": round(ic_is15, 4),
            "val_ic_tp15": round(ic_vl15, 4),
            "same_all": int(ic_is * ic_vl > 0),
            "same_dry": int(ml_is_dry * ml_vl_dry > 0),
        })
    res = pd.DataFrame(rows)
    res.to_csv(CACHE_DIR / "name_consensus_atlas_is_val.csv", index=False, encoding="utf-8-sig")

    print("\n=== ALL 52 NAME & CROSS-STRAT CONSENSUS FACTORS (IS vs VAL_EX924, Liq10 & DRY POOL) ===")
    print(res.sort_values(["dimension", "is_ml_pp"], ascending=[True, False]).to_string(index=False))
    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
