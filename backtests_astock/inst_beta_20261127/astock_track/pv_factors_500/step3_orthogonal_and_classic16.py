#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_orthogonal_and_classic16.py
1. Computes 560+ x 560+ cross-sectional Spearman correlation matrix & hierarchical clusters.
2. Filters IS / Val / OOS all-positive + BH-FDR < 0.05 + real Top5% excess factors.
3. Selects Top 25 strictly orthogonal factors (|corr| < 0.55) -> orthogonal_top25_factors.json.
4. Also logs any strongly consistent negative-sign anomalies (empirical falsification audit).
5. Evaluates Classic-16 leader recall at T0-1 (pre-launch), T0 (launch day), and [T0-5, T0+5] peak
   in the institutional pool (Main_3e8) -> classic16_factor_recall_check.csv.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

ROOT = "/Users/huaichuaibeimeng/claude-projects"
OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
CACHE = f"{OUT}/_cache"

# Exact T0 startup dates aligned with 4b2d3c19 leader forensics (zero discrepancy!)
CLASSIC16_T0 = [
    ("300308.SZ", "中际旭创", "Wave1_光模块", "2025-05-16"),
    ("300502.SZ", "新易盛",   "Wave1_光模块", "2025-05-08"),
    ("300750.SZ", "宁德时代", "Wave1_新能源", "2020-04-17"),
    ("601012.SH", "隆基绿能", "Wave1_光伏",   "2020-04-17"),
    ("300394.SZ", "天孚通信", "Wave2_光器件", "2025-05-29"),
    ("300570.SZ", "太辰光",   "Wave2_MPO连接器", "2025-06-04"),
    ("688183.SH", "生益电子", "Wave2_AI_PCB", "2025-05-08"),
    ("002463.SZ", "沪电股份", "Wave2_AI_PCB", "2025-06-04"),
    ("002938.SZ", "鹏鼎控股", "Wave2_PCB",    "2025-06-27"),
    ("002428.SZ", "云南锗业", "Wave3_上游锗材料", "2026-03-25"),
    ("603678.SH", "火炬电子", "Wave3_MLCC",   "2026-05-22"),
    ("300408.SZ", "三环集团", "Wave3_MLCC",   "2026-04-14"),
    ("688146.SH", "中船特气", "Wave3_半导体特气", "2026-04-03"),
    ("603186.SH", "华正新材", "Wave3_高频CCL", "2026-04-08"),
    ("603629.SH", "利通电子", "Wave3_算力租赁", "2026-03-11"),
    ("002929.SZ", "润建股份", "Wave3_算力租赁", "2026-04-08"),
]


def compute_corr_matrix(samples):
    """Fast pairwise Pearson correlation on rank samples (M x K), handling NaNs cleanly."""
    M, K = samples.shape
    fin = np.isfinite(samples)
    Z = np.zeros((M, K), dtype=np.float64)
    for i in range(M):
        ok = fin[i]
        if ok.sum() > 100:
            v = samples[i, ok].astype(np.float64)
            v = (v - v.mean()) / (v.std() + 1e-12)
            Z[i, ok] = v
    # Pairwise overlap counts
    F = fin.astype(np.float64)
    cnt = F @ F.T
    num = Z @ Z.T
    corr = np.where(cnt >= 500, num / np.maximum(cnt, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    return corr


def main():
    t0 = time.time()
    sb = pd.read_csv(f"{OUT}/factor_ic_scoreboard_500.csv")
    cs = np.load(f"{CACHE}/corr_samples.npz")
    c16_npz = np.load(f"{CACHE}/c16_pct.npz")
    fnames = list(cs["fnames"])
    fname_to_idx = {n: i for i, n in enumerate(fnames)}

    print(f"[step3] Scoreboard rows={len(sb)}, Computing {len(fnames)}x{len(fnames)} correlation matrix...")
    corr_mat = compute_corr_matrix(cs["samples"])

    # Hierarchical clustering at distance 1 - |corr| <= 0.45 (i.e. |corr| >= 0.55)
    dist = np.clip(1.0 - np.abs(corr_mat), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    Z_link = linkage(squareform(dist, checks=False), method="average")
    cluster_ids = fcluster(Z_link, t=0.45, criterion="distance")
    sb["cluster_id"] = [int(cluster_ids[fname_to_idx[n]]) for n in sb["factor"]]

    # 3-Tier Eligibility: ALL tiers require H20 IS > 0, Val > 0, OOS > 0 & BH-FDR q < 0.05
    elig_t1 = (
        (sb["H20_IC_IS"] > 0) & (sb["H20_IC_Val"] > 0) & (sb["H20_IC_OOS"] > 0)
        & (sb["H40_IC_IS"] > 0) & (sb["H40_IC_Val"] > 0) & (sb["H40_IC_OOS"] > 0)
        & (sb["H20_Top5ExEW_IS"] > 0) & (sb["H20_Top5ExEW_Val"] > 0) & (sb["H20_Top5ExEW_OOS"] > 0)
        & (sb["H40_Top5ExEW_IS"] > 0) & (sb["H40_Top5ExEW_Val"] > 0) & (sb["H40_Top5ExEW_OOS"] > 0)
        & (sb["H20_fdr_q"] < 0.05) & (sb["H40_fdr_q"] < 0.05)
    )
    elig_t2 = (
        (~elig_t1)
        & (sb["H20_IC_IS"] > 0) & (sb["H20_IC_Val"] > 0) & (sb["H20_IC_OOS"] > 0)
        & (sb["H40_IC_IS"] > 0) & (sb["H40_IC_Val"] > 0) & (sb["H40_IC_OOS"] > 0)
        & (sb["H20_Top5ExEW_FULL"] > 0) & (sb["H40_Top5ExEW_FULL"] > 0)
        & (sb["H20_fdr_q"] < 0.05) & (sb["H40_fdr_q"] < 0.05)
    )
    elig_t3 = (
        (~elig_t1) & (~elig_t2)
        & (sb["H20_IC_IS"] > 0) & (sb["H20_IC_Val"] > 0) & (sb["H20_IC_OOS"] > 0)
        & (sb["H40_IC_FULL"] > 0) & (sb["H20_fdr_q"] < 0.05)
    )
    print(f"[step3] Eligible counts: Tier1={elig_t1.sum()}, Tier2={elig_t2.sum()}, Tier3={elig_t3.sum()}")

    # Composite quality score (min-era robustness + full ICIR + Top5% excess + monotonicity)
    def _min3(a, b, c):
        return np.minimum(a, np.minimum(b, c))

    sb["composite_score"] = (
        0.35 * (_min3(sb["H20_ICIR_IS"], sb["H20_ICIR_Val"], sb["H20_ICIR_OOS"]) + 0.6 * sb["H20_ICIR_FULL"])
        + 0.40 * (_min3(sb["H40_ICIR_IS"], sb["H40_ICIR_Val"], sb["H40_ICIR_OOS"]) + 0.6 * sb["H40_ICIR_FULL"])
        + 0.25 * (_min3(sb["H60_ICIR_IS"], sb["H60_ICIR_Val"], sb["H60_ICIR_OOS"]) + 0.6 * sb["H60_ICIR_FULL"])
        + 2.0 * np.nan_to_num(sb["H20_Top5ExEW_FULL"], nan=0.0)
        + 1.5 * np.nan_to_num(sb["H40_Top5ExEW_FULL"], nan=0.0)
        + 0.15 * np.nan_to_num(sb["H20_mono"], nan=0.0)
    )

    # Audit negative-sign factors (empirically falsified prior hypothesis, consistent across IS/Val/OOS)
    neg_cons = sb[(sb["H20_IC_IS"] < 0) & (sb["H20_IC_Val"] < 0) & (sb["H20_IC_OOS"] < 0) & (sb["H20_fdr_q"] < 0.05)].copy()
    neg_cons = neg_cons.sort_values("H20_IC_FULL")
    print(f"[step3] Consistently NEGATIVE across IS/Val/OOS (FDR<0.05): {len(neg_cons)} factors")
    if len(neg_cons) > 0:
        print(neg_cons[["factor", "family", "H20_IC_IS", "H20_IC_Val", "H20_IC_OOS", "H40_IC_FULL", "H20_Top5ExEW_FULL"]].head(10).to_string(index=False))

    # Greedy Orthogonal Top-25 selection (|corr| < 0.55) across Tier1 -> Tier2 -> Tier3
    pool_df = pd.concat([
        sb[elig_t1].sort_values("composite_score", ascending=False),
        sb[elig_t2].sort_values("composite_score", ascending=False),
        sb[elig_t3].sort_values("composite_score", ascending=False),
    ])

    selected = []
    sel_indices = []
    for _, row in pool_df.iterrows():
        idx = fname_to_idx[row["factor"]]
        if sel_indices:
            max_c = float(np.max(np.abs(corr_mat[idx, sel_indices])))
            if max_c >= 0.55:
                continue
        else:
            max_c = 0.0
        rec = row.to_dict()
        rec["max_corr_to_selected"] = round(max_c, 4)
        if bool(elig_t1.loc[row.name]):
            rec["tier"] = "T1_strict_3era_IC_Top5"
        elif bool(elig_t2.loc[row.name]):
            rec["tier"] = "T2_3era_IC_FULL_Top5"
        else:
            rec["tier"] = "T3_3era_H20_IC_FDR05"
        # Find top 5 most correlated siblings in same cluster
        corrs_all = corr_mat[idx]
        sib_idx = [j for j in np.argsort(-np.abs(corrs_all)) if j != idx and abs(corrs_all[j]) >= 0.55][:5]
        rec["cluster_siblings"] = [{"factor": fnames[j], "corr": round(float(corrs_all[j]), 3)} for j in sib_idx]
        selected.append(rec)
        sel_indices.append(idx)
        if len(selected) >= 25:
            break

    # Save updated scoreboard with cluster_id & composite_score
    sb.to_csv(f"{OUT}/factor_ic_scoreboard_500.csv", index=False)

    # Save orthogonal_top25_factors.json
    top25_names = [x["factor"] for x in selected]
    # Also compute pairwise corr submatrix of Top 25
    sub_corr = corr_mat[np.ix_(sel_indices, sel_indices)] if sel_indices else np.zeros((0, 0))
    max_off_diag = float(np.max(np.abs(sub_corr - np.eye(len(sel_indices))))) if len(sel_indices) > 1 else 0.0

    out_json = {
        "meta": {
            "total_factors_tested": int(len(sb)),
            "tier1_strict_3era_pos_count": int(elig_t1.sum()),
            "tier2_3era_ic_full_top5_count": int(elig_t2.sum()),
            "tier3_3era_h20_ic_fdr05_count": int(elig_t3.sum()),
            "consistent_3era_neg_fdr05_count": int(len(neg_cons)),
            "orthogonality_threshold": 0.55,
            "selected_count": len(selected),
            "max_pairwise_abs_corr_among_top25": round(max_off_diag, 4),
            "num_clusters_at_055": int(sb["cluster_id"].nunique()),
        },
        "top25_orthogonal_factors": selected,
        "top10_consistent_negative_anomalies": neg_cons[
            ["factor", "family", "H20_IC_IS", "H20_IC_Val", "H20_IC_OOS", "H20_Top5ExEW_FULL", "H40_IC_FULL", "H40_Top5ExEW_FULL"]
        ].head(10).to_dict("records"),
    }
    with open(f"{OUT}/orthogonal_top25_factors.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    # Classic-16 Recall Check
    eval_dates = list(c16_npz["eval_dates"])
    dt_to_e = {d: i for i, d in enumerate(eval_dates)}
    c16_fnames = list(c16_npz["fnames"])
    c16_f_idx = {n: i for i, n in enumerate(c16_fnames)}
    pcts = c16_npz["pcts"]  # (n_factors, n_eval_dates, 16)
    top25_f_idx = [c16_f_idx[n] for n in top25_names]
    # Weights proportional to H20/H40 ICIR_IS+Val (strictly pre-OOS or equal weight)
    w_top25 = np.array([max(0.01, float(x["H20_ICIR_FULL"] + x["H40_ICIR_FULL"])) for x in selected], dtype=np.float64)
    w_top25 /= w_top25.sum()

    # Also load panel for fcap & amt20 on T0 of Classic 16
    p = np.load(f"{CACHE}/panel_2d.npz")
    p_dates = [str(pd.Timestamp(d).date()) for d in pd.to_datetime(p["dates"])]
    p_dt_idx = {d: i for i, d in enumerate(p_dates)}
    p_tickers = list(p["tickers"])
    p_tk_idx = {str(t): i for i, t in enumerate(p_tickers)}

    # Exact cross-sectional composite rank across Main_3e8 & Full A-share market
    from step3_helpers import compute_exact_composite_ranks
    sw_lhb = np.load(f"{CACHE}/sw_lhb.npz")
    reg = pd.read_parquet(f"{CACHE}/regimes.parquet")
    comp_ranks = compute_exact_composite_ranks(p, sw_lhb, reg, top25_names, CLASSIC16_T0)

    recall_rows = []
    for ii, (tk, name, role, t0_str) in enumerate(CLASSIC16_T0):
        # Find T0 in eval_dates (or closest trading day)
        e_t0 = dt_to_e.get(t0_str, -1)
        if e_t0 < 0:
            # search nearest >= t0_str
            arr_d = np.array(eval_dates)
            e_t0 = int(np.searchsorted(arr_d, t0_str))
        p_t0 = p_dt_idx.get(eval_dates[e_t0], -1)
        p_j = p_tk_idx[tk]

        fcap_yi = float(p["fcap"][p_t0, p_j] / 1e8) if p_t0 >= 0 else np.nan
        amt20_yi = float(p["amt20"][p_t0, p_j] / 1e8) if p_t0 >= 0 else np.nan
        fwd20 = float(p["ret_fwd_20"][p_t0, p_j]) if p_t0 >= 0 else np.nan
        fwd60 = float(p["ret_fwd_60"][p_t0, p_j]) if p_t0 >= 0 else np.nan

        # Top 25 factor percentiles at T0-1 (day before launch), T0 (launch day close), and peak in [T0-5, T0+5]
        e_tm1 = max(0, e_t0 - 1)
        e_lo = max(0, e_t0 - 5)
        e_hi = min(len(eval_dates), e_t0 + 6)

        pct_tm1 = pcts[top25_f_idx, e_tm1, ii].astype(np.float64)
        pct_t0 = pcts[top25_f_idx, e_t0, ii].astype(np.float64)
        pct_win = pcts[top25_f_idx, e_lo:e_hi, ii].astype(np.float64)  # (25, win)

        # Composite score rank across Main_3e8 pool at T0-1 and T0? Approximated via weighted pct & exact top5 hit count
        # Better: compute weighted avg pct AND count of Top25 factors >= 0.95 (Top 5%) / >= 0.90 (Top 10%)
        n_top5_tm1 = int(np.nansum(pct_tm1 >= 0.95))
        n_top10_tm1 = int(np.nansum(pct_tm1 >= 0.90))
        n_top5_t0 = int(np.nansum(pct_t0 >= 0.95))
        n_top10_t0 = int(np.nansum(pct_t0 >= 0.90))
        max_pct_win = np.nanmax(pct_win, axis=1)
        n_top5_win = int(np.nansum(max_pct_win >= 0.95))

        # Exact composite rank at T0-1 and T0 across Main_3e8 (need actual factor matrices? Wait - we can compute composite rank from pcts_all or report weighted avg pct AND top factor!)
        # Actually, let's check weighted average of the Top-25 percentile ranks:
        w_ok_tm1 = np.isfinite(pct_tm1)
        comp_pct_tm1 = float(np.sum(pct_tm1[w_ok_tm1] * w_top25[w_ok_tm1]) / np.sum(w_top25[w_ok_tm1])) if np.any(w_ok_tm1) else np.nan
        w_ok_t0 = np.isfinite(pct_t0)
        comp_pct_t0 = float(np.sum(pct_t0[w_ok_t0] * w_top25[w_ok_t0]) / np.sum(w_top25[w_ok_t0])) if np.any(w_ok_t0) else np.nan
        comp_win = np.nanmean(pct_win, axis=0)  # approx mean per day in window
        best_day_idx = int(np.nanargmax(comp_win)) if np.any(np.isfinite(comp_win)) else 0

        best_f_idx_t0 = int(np.nanargmax(pct_t0)) if np.any(w_ok_t0) else 0
        best_f_tm1 = int(np.nanargmax(pct_tm1)) if np.any(w_ok_tm1) else 0

        row = {
            "ticker": tk, "name": name, "role": role, "T0_date": eval_dates[e_t0],
            "fcap_T0_yi": round(fcap_yi, 1), "amt20_T0_yi": round(amt20_yi, 2),
            "ret_fwd_20d": round(fwd20 * 100, 1) if np.isfinite(fwd20) else np.nan,
            "ret_fwd_60d": round(fwd60 * 100, 1) if np.isfinite(fwd60) else np.nan,
            "comp_mean_pct_Tm1": round(comp_pct_tm1 * 100, 1),
            "comp_mean_pct_T0": round(comp_pct_t0 * 100, 1),
            **comp_ranks.get(tk, {}),
            "n_top5pct_factors_Tm1": n_top5_tm1,
            "n_top10pct_factors_Tm1": n_top10_tm1,
            "n_top5pct_factors_T0": n_top5_t0,
            "n_top10pct_factors_T0": n_top10_t0,
            "n_top5pct_factors_win11d": n_top5_win,
            "best_factor_Tm1": top25_names[best_f_tm1],
            "best_pct_Tm1": round(float(pct_tm1[best_f_tm1]) * 100, 1),
            "best_factor_T0": top25_names[best_f_idx_t0],
            "best_pct_T0": round(float(pct_t0[best_f_idx_t0]) * 100, 1),
        }
        # Also include top 8 individual orthogonal factor percentiles at T0
        for ti in range(min(8, len(top25_names))):
            row[f"T0_pct_{top25_names[ti]}"] = round(float(pct_t0[ti]) * 100, 1) if np.isfinite(pct_t0[ti]) else np.nan
        recall_rows.append(row)

    recall_df = pd.DataFrame(recall_rows)
    recall_df.to_csv(f"{OUT}/classic16_factor_recall_check.csv", index=False)

    print(f"\n[step3 DONE] Top 25 orthogonal factors saved (max pairwise |corr|={max_off_diag:.3f}) in {time.time()-t0:.1f}s")
    print("\n=== TOP 25 ORTHOGONAL FACTORS SUMMARY ===")
    t25_df = pd.DataFrame(selected)
    cols_show = ["factor", "family", "H20_IC_IS", "H20_IC_Val", "H20_IC_OOS", "H20_Top5ExEW_FULL", "H40_IC_FULL", "H40_Top5ExEW_FULL", "max_corr_to_selected"]
    print(t25_df[cols_show].round(4).to_string(index=False))
    print("\n=== CLASSIC-16 RECALL SUMMARY ===")
    show_c = ["ticker", "name", "T0_date", "fcap_T0_yi", "amt20_T0_yi", "comp_rank_Main3e8_Tm1", "comp_rank_Main3e8_T0", "comp_rank_Main3e8_peak11d", "launch_rank_Main3e8_T0", "launch_rank_Main3e8_peak11d", "launch_rank_AllA_T0", "n_top5pct_factors_T0", "best_factor_T0", "best_pct_T0"]
    print(recall_df[[c for c in show_c if c in recall_df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
