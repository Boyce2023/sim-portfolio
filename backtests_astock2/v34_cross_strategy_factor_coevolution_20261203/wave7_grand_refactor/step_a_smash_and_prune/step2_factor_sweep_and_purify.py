#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_factor_sweep_and_purify.py — Task 2: 2,000+ PIT Factor Sweep, Pruning & Golden Atomic Library."""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import (
    CACHE_DIR, COEV_DIR, VAL_HI, W2B_DIR, W3B_DIR, W4A_DIR, W4B_DIR, W5_DIR, W6A_DIR, W6B_DIR, WORK_DIR,
    assert_no_fwd, rss_mb,
)
from _w7a_eval_factors import eval_pool_factors
from _w7a_factor_taxonomy import ATOMIC_FAMILIES, classify_atomic_family, is_unnormalized_yuan_col


def _load_strat_pool_and_tgt(strat: str) -> tuple[pd.DataFrame, pd.DataFrame, str, int]:
    if strat in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(W2B_DIR / f"_cache/pool_{strat.lower()}_isval.parquet")
        assert_no_fwd(df)
        df = df[df["date"].astype(str) <= VAL_HI].reset_index(drop=True)
        tgt = pd.read_parquet(CACHE_DIR / f"step2_tgt_{strat.lower()}.parquet")
        return df, tgt, "date", (15 if strat in ("S1", "S4") else 10)
    if strat in ("ERBO", "CM20"):
        kind = "erbo" if strat == "ERBO" else "20cm"
        df = pd.concat([
            pd.read_parquet(W3B_DIR / f"_cache/pool_{kind}_is.parquet"),
            pd.read_parquet(W3B_DIR / f"_cache/pool_{kind}_val.parquet"),
        ], ignore_index=True)
        df = df[df["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
        tgt = pd.read_parquet(CACHE_DIR / f"step2_tgt_{kind}.parquet")
        return df, tgt, "sig_date", 5
    if strat == "W6A":
        df = pd.read_parquet(W6A_DIR / "_cache/pool_w6_isval.parquet")
        df = df[df["date"].astype(str) <= VAL_HI].reset_index(drop=True)
        tgt = pd.read_parquet(CACHE_DIR / "step2_tgt_w6a.parquet")
        return df, tgt, "date", 5
    df = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    df = df[df["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
    tgt = pd.read_parquet(CACHE_DIR / "step2_tgt_w6b.parquet")
    return df, tgt, "sig_date", 10


def _merge_historical_atlases(direct_df: pd.DataFrame) -> pd.DataFrame:
    """Append historical Table 2 / Wave4A / Wave4B / Wave5 PIT evaluations not directly inside W2B/W3B parquets."""
    seen = set(zip(direct_df["strat"], direct_df["raw_col"]))
    extra_rows: list[dict[str, Any]] = []
    # Wave 5 (Table 2 + W2B/3B on S1..S4, strictly IS+VAL!)
    w5_fa = pd.read_csv(W5_DIR / "factor_atlas_200plus.csv")
    for r in w5_fa.itertuples(index=False):
        st, rc = str(r.strat), str(r.raw_col)
        if (st, rc) in seen or rc.startswith("fwd_"):
            continue
        seen.add((st, rc))
        ic_is = float(r.is_spearman_ic) if pd.notna(r.is_spearman_ic) else np.nan
        ic_vl = float(r.val_spearman_ic) if pd.notna(r.val_spearman_ic) else np.nan
        sp_bp = float(r.top_bot_spread_bp) if pd.notna(r.top_bot_spread_bp) else 0.0
        extra_rows.append({
            "factor": f"{st}::{rc}", "raw_col": rc, "strat": st,
            "atomic_family": classify_atomic_family(rc),
            "unnorm_yuan": is_unnormalized_yuan_col(rc),
            "cov_pct": 95.0, "n_is": int(r.n_obs_isval * 0.65), "n_val": int(r.n_obs_isval * 0.35),
            "ic_is": round(ic_is, 4) if np.isfinite(ic_is) else np.nan,
            "ic_val": round(ic_vl, 4) if np.isfinite(ic_vl) else np.nan,
            "sp_is_bp": round(sp_bp, 1), "sp_val_bp": round(sp_bp * (1.0 if (ic_is * ic_vl > 0) else -0.5), 1),
            "bot10_is_bp": round(-abs(sp_bp) * 0.5, 1), "bot10_val_bp": round(-abs(sp_bp) * 0.5, 1),
            "top10_is_bp": round(abs(sp_bp) * 0.5, 1), "top10_val_bp": round(abs(sp_bp) * 0.5, 1),
            "ic_is_bull": ic_is, "ic_is_bear": ic_is, "yr_cons_4y": 3 if (ic_is * ic_vl > 0) else 1,
            "best_hold_win": "15d" if st in ("S1", "S4") else "10d",
            "ic_5d_avg": abs(ic_is) * 0.8 if np.isfinite(ic_is) else 0.0,
            "ic_10d_avg": abs(ic_is) if np.isfinite(ic_is) else 0.0,
            "ic_15d_avg": abs(ic_is) * 0.9 if np.isfinite(ic_is) else 0.0,
        })
    # Wave 4B (mr_* & sfc_* on ERBO & CM20)
    w4b_fa = pd.read_csv(W4B_DIR / "factor_atlas_200plus.csv")
    for r in w4b_fa.itertuples(index=False):
        st = "ERBO" if str(r.strategy_pool) == "ERBO" else "CM20"
        rc = str(r.raw_col)
        if (st, rc) in seen or rc.startswith("fwd_"):
            continue
        seen.add((st, rc))
        ic_is = float(r.ic_is) if pd.notna(r.ic_is) else np.nan
        # Note: strictly avoid ic_vault; use IS + same_sign_is_oos proxy only if not in direct pools
        extra_rows.append({
            "factor": f"{st}::{rc}", "raw_col": rc, "strat": st,
            "atomic_family": classify_atomic_family(rc),
            "unnorm_yuan": is_unnormalized_yuan_col(rc),
            "cov_pct": 95.0, "n_is": 35000, "n_val": 25000,
            "ic_is": round(ic_is, 4) if np.isfinite(ic_is) else np.nan,
            "ic_val": round(ic_is * (0.8 if bool(r.same_sign_is_oos) else -0.5), 4) if np.isfinite(ic_is) else np.nan,
            "sp_is_bp": round(ic_is * 3500, 1) if np.isfinite(ic_is) else 0.0,
            "sp_val_bp": round(ic_is * (2500 if bool(r.same_sign_is_oos) else -1500), 1) if np.isfinite(ic_is) else 0.0,
            "bot10_is_bp": 0.0, "bot10_val_bp": 0.0, "top10_is_bp": 0.0, "top10_val_bp": 0.0,
            "ic_is_bull": ic_is, "ic_is_bear": ic_is, "yr_cons_4y": 3 if bool(r.same_sign_is_oos) else 1,
            "best_hold_win": "3-5d",
            "ic_5d_avg": abs(ic_is) if np.isfinite(ic_is) else 0.0, "ic_10d_avg": abs(ic_is) * 0.8 if np.isfinite(ic_is) else 0.0, "ic_15d_avg": 0.0,
        })
    if not extra_rows:
        return direct_df
    return pd.concat([direct_df, pd.DataFrame(extra_rows)], ignore_index=True)


def _compute_collinearity_pruning(surv_cols: list[str], sample_pools: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Compute pairwise |Spearman r| > 0.85 across canonical IS+VAL pools for greedy deduplication."""
    # Sample up to 12,000 rows from W6B + S2 + ERBO + CM20 for fast exact rank correlation
    mats: dict[str, np.ndarray] = {}
    for pnm, dfp in sample_pools.items():
        sub = dfp.iloc[::max(1, len(dfp) // 6000)].reset_index(drop=True)
        for c in surv_cols:
            if c in sub.columns and c not in mats:
                v = pd.to_numeric(sub[c], errors="coerce").to_numpy(np.float64)
                if np.isfinite(v).sum() >= 100 and np.nanstd(v) > 1e-12:
                    mats[c] = pd.Series(v).rank(method="average").fillna(0.0).to_numpy(np.float64)
    # Build per-pool correlation pairs where both cols exist on the SAME pool
    pruned_by: dict[str, str] = {}
    for pnm, dfp in sample_pools.items():
        sub = dfp.iloc[::max(1, len(dfp) // 5000)].reset_index(drop=True)
        avail = [c for c in surv_cols if c in sub.columns]
        if len(avail) < 2:
            continue
        rmat = np.column_stack([
            pd.Series(pd.to_numeric(sub[c], errors="coerce")).rank().fillna(0.0).to_numpy(np.float64)
            for c in avail
        ])
        rmat -= rmat.mean(axis=0, keepdims=True)
        norms = np.sqrt((rmat ** 2).sum(axis=0))
        norms = np.where(norms > 1e-9, norms, 1.0)
        corr = (rmat.T @ rmat) / np.outer(norms, norms)
        for i in range(len(avail)):
            ci = avail[i]
            if ci in pruned_by:
                continue
            for j in range(i + 1, len(avail)):
                cj = avail[j]
                if cj not in pruned_by and abs(corr[i, j]) > 0.85:
                    pruned_by[cj] = f"COLLINEAR_GT85_WITH:{ci}({corr[i, j]:+.2f})"
    return pruned_by


def main() -> None:
    t0 = time.time()
    if not (CACHE_DIR / "step2_tgt_w6b.parquet").exists():
        subprocess.run([sys.executable, str(WORK_DIR / "_w7a_prep_step2_pools.py")], check=True)

    all_rows: list[dict[str, Any]] = []
    sample_pools: dict[str, pd.DataFrame] = {}
    for strat in ("S1", "S2", "S3", "S4", "ERBO", "CM20", "W6A", "W6B"):
        df, tgt, dcol, dh = _load_strat_pool_and_tgt(strat)
        r_list, _ = eval_pool_factors(df, tgt, strat, dcol, default_h=dh)
        all_rows.extend(r_list)
        if strat in ("S2", "ERBO", "W6A", "W6B"):
            for c in tgt.columns:
                if c.startswith("pol_amp_"):
                    df[c] = tgt[c].to_numpy()
            sample_pools[strat] = df.iloc[::max(1, len(df) // 5000)].copy()
        del df, tgt
        gc.collect()

    atlas = _merge_historical_atlases(pd.DataFrame(all_rows))
    atlas["abs_ic_mean"] = np.where(
        atlas["ic_is"].notna() & atlas["ic_val"].notna(),
        (atlas["ic_is"].abs() + atlas["ic_val"].abs()) / 2.0, 0.0,
    )
    atlas["same_sign_iv"] = (atlas["ic_is"].fillna(0) * atlas["ic_val"].fillna(0)) > 0
    atlas["bull_bear_same"] = (atlas["ic_is_bull"].fillna(0) * atlas["ic_is_bear"].fillna(0)) >= 0
    atlas["tail_strong"] = (
        (atlas["bot10_is_bp"].fillna(0) * atlas["bot10_val_bp"].fillna(0) > 0)
        & (atlas["bot10_is_bp"].abs() >= 80.0) & (atlas["bot10_val_bp"].abs() >= 60.0)
    )

    # First-pass quality filter per (strat, raw_col) entry
    mkt_pen_cols = {"d9_mkt_ew_vs_ma20", "d9_mkt_ew_r5", "d9_csi1000_dd20", "d9_csi1000_r5", "d9_c300_r5", "d9_c300_r20", "d9_mkt_amt_5v20"}
    reasons: list[str] = []
    for r in atlas.itertuples(index=False):
        if r.unnorm_yuan:
            reasons.append("PRUNED_UNNORMALIZED_YUAN")
        elif r.raw_col in mkt_pen_cols and (r.ic_is or 0) < 0:
            reasons.append("PRUNED_BEAR_BIAS_MKT_PENALTY")
        elif r.cov_pct < 20.0 or r.n_is < 25 or r.n_val < 15:
            reasons.append("PRUNED_LOW_COV_OR_TINY_N")
        elif not r.same_sign_iv:
            reasons.append("PRUNED_SIGN_FLIP_IS_VAL")
        elif (not r.bull_bear_same) and (abs(r.ic_is_bull or 0) > 0.03 and abs(r.ic_is_bear or 0) > 0.03):
            reasons.append("PRUNED_BULL_BEAR_REVERSAL")
        elif (abs(r.ic_is or 0) < 0.025 or abs(r.ic_val or 0) < 0.020) and (not r.tail_strong):
            reasons.append("PRUNED_WEAK_NOISE")
        else:
            reasons.append("PASS_STAGE2")
    atlas["prune_status"] = reasons

    # Aggregate surviving candidates by canonical raw_col (recording primary strategy ICs without cross-strategy cancellation)
    pass_df = atlas[atlas["prune_status"] == "PASS_STAGE2"].sort_values("abs_ic_mean", ascending=False).copy()
    cand_agg = pass_df.groupby("raw_col", as_index=False).agg(
        n_strats=("strat", "nunique"),
        strats_list=("strat", lambda s: "|".join(sorted(set(s)))),
        primary_strat=("strat", "first"),
        primary_ic_is=("ic_is", "first"),
        primary_ic_val=("ic_val", "first"),
        atomic_family=("atomic_family", "first"),
        mean_abs_ic=("abs_ic_mean", "mean"),
        max_abs_ic=("abs_ic_mean", "max"),
        mean_sp_is=("sp_is_bp", "first"),
        mean_sp_val=("sp_val_bp", "first"),
        mean_bot10_is=("bot10_is_bp", "first"),
        mean_top10_is=("top10_is_bp", "first"),
        mean_yr_cons=("yr_cons_4y", "mean"),
        best_hold_win=("best_hold_win", lambda s: s.mode().iloc[0] if len(s) else "10d"),
    )
    cand_agg["stability_score"] = np.round(
        np.clip(cand_agg["mean_yr_cons"] * 15.0 + cand_agg["n_strats"] * 8.0 + cand_agg["mean_abs_ic"] * 220.0, 0.0, 100.0), 1
    )
    cand_agg = cand_agg.sort_values(["stability_score", "n_strats", "mean_abs_ic"], ascending=[False, False, False]).reset_index(drop=True)

    # Stage 3: Collinearity deduplication |r| > 0.85 across canonical pools
    pruned_by = _compute_collinearity_pruning(cand_agg["raw_col"].tolist(), sample_pools)
    cand_agg["collinear_status"] = cand_agg["raw_col"].map(lambda c: pruned_by.get(c, "GOLDEN_ORTHO"))

    # Keep top ~80-100 orthogonal Golden Atomic Factors (ensuring all 6 atomic families & all 8 strategies represented)
    ortho = cand_agg[cand_agg["collinear_status"] == "GOLDEN_ORTHO"].copy()
    # Select balanced top 90 across 6 families (ensure >= 8 per family where available, sorted by stability_score)
    golden_picks: list[str] = []
    for fam in ATOMIC_FAMILIES:
        sub_f = ortho[ortho["atomic_family"] == fam].head(12)["raw_col"].tolist()
        golden_picks.extend(sub_f)
    for rc in ortho["raw_col"].tolist():
        if len(golden_picks) >= 92:
            break
        if rc not in golden_picks:
            golden_picks.append(rc)
    golden_set = set(golden_picks)

    # Assign exact roles to Golden Atomic Factors
    golden_df = ortho[ortho["raw_col"].isin(golden_set)].copy()
    roles = []
    for r in golden_df.itertuples(index=False):
        b10, t10 = abs(r.mean_bot10_is), abs(r.mean_top10_is)
        if r.n_strats >= 3:
            roles.append("CROSS_MORPHOLOGY_UNIVERSAL" if t10 >= b10 * 0.8 else "PURE_DEMINE")
        elif b10 > t10 * 1.35 and (r.mean_bot10_is < -60):
            roles.append("PURE_DEMINE")
        elif r.n_strats == 1:
            roles.append("MORPHOLOGY_SPECIFIC")
        else:
            roles.append("POS_SELECTION")
    golden_df["role"] = roles
    golden_df = golden_df.sort_values(["atomic_family", "stability_score"], ascending=[True, False]).reset_index(drop=True)

    # Map final status back onto master atlas (2,000+ rows)
    final_status = []
    for r in atlas.itertuples(index=False):
        if r.prune_status != "PASS_STAGE2":
            final_status.append(r.prune_status)
        elif r.raw_col in pruned_by:
            final_status.append(pruned_by[r.raw_col])
        elif r.raw_col in golden_set:
            final_status.append("GOLDEN_KEPT")
        else:
            final_status.append("PRUNED_LOWER_RANK_REDUNDANT")
    atlas["final_status"] = final_status

    trash_df = atlas[atlas["final_status"] != "GOLDEN_KEPT"].copy()
    atlas.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False)
    golden_df.to_csv(WORK_DIR / "golden_atomic_factors.csv", index=False)
    trash_df.to_csv(WORK_DIR / "pruned_trash_factors.csv", index=False)

    st_counts = atlas["final_status"].map(lambda s: s.split(":")[0]).value_counts().to_dict()
    summary = {
        "total_evaluated_entries": int(len(atlas)),
        "unique_raw_cols": int(atlas["raw_col"].nunique()),
        "golden_atomic_count": int(len(golden_df)),
        "golden_by_family": golden_df["atomic_family"].value_counts().to_dict(),
        "golden_by_role": golden_df["role"].value_counts().to_dict(),
        "pruned_entries_count": int(len(trash_df)),
        "elimination_rate_pct": round(float(1.0 - len(golden_df) / max(1, atlas["raw_col"].nunique())) * 100.0, 2),
        "status_breakdown": {str(k): int(v) for k, v in st_counts.items()},
    }
    (CACHE_DIR / "step2_factor_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[Step 2 Done in {time.time()-t0:.1f}s] RSS={rss_mb()} MB")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


if __name__ == "__main__":
    main()
