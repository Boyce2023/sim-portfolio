#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD051 Step 2: Exhaustive Statistical Scan (6 Strategies x 2 Pools x 4 Windows) + RD030/v20_score Orthogonal Stripping."""

import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd051_self_pattern_memory_6strat_20261127"
FEAT_PQ = f"{OUT_DIR}/rd051_self_pattern_features_pit.parquet"

FEATURES_SCAN = [
    # Family A: ZT Gene & Same-Scene Analogue
    ("A_zt_gene", "hist_zt_n"),
    ("A_zt_gene", "hist_zt_next1d_ret"),
    ("A_zt_gene", "hist_zt_next1d_wr"),
    ("A_zt_gene", "hist_zt_intraday_ret"),
    ("A_zt_gene", "hist_zt_lianban_rate"),
    ("A_zt_gene", "hist_zt_damian_rate"),
    ("A_zt_gene", "hist_zt_last3_ret"),
    ("A_zt_gene", "hist_zt_3y_next1d_ret"),
    ("A_zt_gene", "hist_zt_3y_lianban_rate"),
    ("A_zt_gene", "hist_zt_3y_damian_rate"),
    ("A_zt_gene", "hist_zt_g10_next1d_ret"),
    ("A_zt_gene", "zt_next1d_ret_eb_m5"),
    ("A_zt_gene", "zt_lianban_eb_m5"),
    ("A_zt_gene", "zt_damian_eb_m5"),
    ("A_same_scene", "same_scene_n"),
    ("A_same_scene", "same_scene_t0_intr"),
    ("A_same_scene", "same_scene_t0_red_wr"),
    ("A_same_scene", "same_scene_zt_rate"),
    ("A_same_scene", "same_scene_t1_ret"),
    ("A_same_scene", "same_scene_t1_wr"),
    ("A_same_scene", "same_scene_damian_rate"),
    ("A_same_scene", "same_scene_last3_ret"),
    ("A_same_scene", "same_scene_ret_eb_m3"),
    ("A_same_scene", "same_scene_ret_eb_m5"),
    ("A_same_scene", "same_scene_wr_eb_m3"),
    ("A_same_scene", "same_scene_t0_eb_m3"),
    ("A_same_scene", "same_scene_g10_ret_eb_m3"),
    ("A_pool_self", "hist_pool_self_n"),
    ("A_pool_self", "hist_pool_self_ret"),
    ("A_pool_self", "hist_pool_any_ret"),
    # Family B: KNN-1 & KNN-2 Self Pattern Analogues
    ("B_knn1", "knn1_k5_t0_intr"),
    ("B_knn1", "knn1_k5_t0_red_wr"),
    ("B_knn1", "knn1_k5_t1_ret"),
    ("B_knn1", "knn1_k5_t1_w_ret"),
    ("B_knn1", "knn1_k5_t1_wr"),
    ("B_knn1", "knn1_k5_damian_rate"),
    ("B_knn1", "knn1_k5_ret_eb_m5"),
    ("B_knn1", "knn1_k5_avg_dist"),
    ("B_knn1", "knn1_k10_t1_ret"),
    ("B_knn1", "knn1_k10_t1_wr"),
    ("B_knn2", "knn2_k5_t0_intr"),
    ("B_knn2", "knn2_k5_t0_red_wr"),
    ("B_knn2", "knn2_k5_t1_ret"),
    ("B_knn2", "knn2_k5_t1_w_ret"),
    ("B_knn2", "knn2_k5_t1_wr"),
    ("B_knn2", "knn2_k5_damian_rate"),
    ("B_knn2", "knn2_k5_ret_eb_m3"),
    ("B_knn2", "knn2_k5_wr_eb_m3"),
    ("B_knn2", "knn2_k5_avg_dist"),
]

WINDOWS = [
    ("FULL", "1900-01-01", "2099-12-31"),
    ("IS", "1900-01-01", "2024-12-31"),
    ("OOS", "2025-01-01", "2099-12-31"),
    ("Y2026", "2026-01-01", "2099-12-31"),
]


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    arr = np.asarray([1.0 if (p is None or not np.isfinite(p)) else float(p) for p in pvals])
    order = np.argsort(arr)
    ranked = arr[order] * n / (np.arange(n) + 1.0)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    out = np.empty(n)
    out[order] = q_sorted
    return [round(float(x), 6) for x in out]


def cluster_ols_t(y: np.ndarray, X: np.ndarray, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS beta & Liang-Zeger day-clustered t-stats for y ~ X (first column of X is intercept)."""
    n, k = X.shape
    if n <= k + 5:
        return np.zeros(k), np.zeros(k)
    try:
        XtX_inv = np.linalg.pinv(X.T @ X)
    except Exception:
        return np.zeros(k), np.zeros(k)
    beta = XtX_inv @ (X.T @ y)
    eps = y - X @ beta
    _, g_inv = np.unique(dates, return_inverse=True)
    G = int(g_inv.max()) + 1
    if G < 5:
        return beta, np.zeros(k)
    scores = X * eps[:, None]
    sg = np.zeros((G, k), dtype=np.float64)
    np.add.at(sg, g_inv, scores)
    meat = sg.T @ sg
    scale = (G / max(1, G - 1)) * ((n - 1) / max(1, n - k))
    cov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(1e-18, np.diag(cov)))
    tstat = beta / se
    return beta, tstat


def partial_spearman_and_ols(
    df: pd.DataFrame,
    feat: str,
    target: str,
    controls: list[str],
    within_strat: bool = False,
) -> dict:
    cols = [feat, target, "bd", "strategy"] + controls
    sub = df[cols].dropna().copy()
    n = len(sub)
    if n < 30 or sub[feat].std() < 1e-12 or sub[target].std() < 1e-12:
        return {"n": int(n), "raw_ic": np.nan, "part_ic": np.nan, "beta_bp": np.nan, "t_cluster": np.nan, "p_cluster": np.nan}

    raw_ic = float(stats.spearmanr(sub[feat], sub[target]).statistic)

    # Rank-residualized partial Spearman + raw cluster-robust OLS controlling for controls (+ strategy FE if pooled)
    rx = stats.rankdata(sub[feat].to_numpy(float))
    ry = stats.rankdata(sub[target].to_numpy(float))
    C_list = [np.ones(n)]
    C_raw_list = [np.ones(n)]
    for c in controls:
        cv = sub[c].to_numpy(float)
        C_list.append(stats.rankdata(cv))
        C_raw_list.append((cv - cv.mean()) / max(1e-9, cv.std()))
    if within_strat and sub["strategy"].nunique() > 1:
        dummies = pd.get_dummies(sub["strategy"], drop_first=True, dtype=float).to_numpy()
        for j in range(dummies.shape[1]):
            C_list.append(dummies[:, j])
            C_raw_list.append(dummies[:, j])
    C_rk = np.column_stack(C_list)
    C_rw = np.column_stack(C_raw_list)
    res_x = rx - C_rk @ (np.linalg.pinv(C_rk) @ rx)
    res_y = ry - C_rk @ (np.linalg.pinv(C_rk) @ ry)
    part_ic = float(np.corrcoef(res_x, res_y)[0, 1]) if (np.std(res_x) > 1e-12 and np.std(res_y) > 1e-12) else 0.0

    # Cluster OLS on standardized feature + controls
    f_raw = sub[feat].to_numpy(float)
    f_sd = max(1e-9, float(np.std(f_raw)))
    f_z = (f_raw - float(np.mean(f_raw))) / f_sd
    X_ols = np.column_stack([C_rw, f_z])
    beta, tstat = cluster_ols_t(sub[target].to_numpy(float), X_ols, sub["bd"].to_numpy())
    b_f = float(beta[-1]) * 100.0  # pct per 1 SD
    t_f = float(tstat[-1])
    G = int(sub["bd"].nunique())
    p_f = float(2.0 * stats.t.sf(abs(t_f), df=max(1, G - 1))) if G > 1 else 1.0
    return {
        "n": int(n),
        "raw_ic": round(raw_ic, 4),
        "part_ic": round(part_ic, 4),
        "beta_pct_1sd": round(b_f, 3),
        "t_cluster": round(t_f, 3),
        "p_cluster": round(p_f, 6),
    }


def scan_univariate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pools = [
        ("PASS_OFFICIAL", df[df["is_pass_official"] == 1]),
        ("FULL_BUYABLE", df[df["sim_ok"] == 1]),
        ("ALL_CAND", df),
    ]
    targets = [
        ("t0_intraday_ret", "t0_close_gt_open"),
        ("net_ret_030", None),
    ]
    strats = ["ALL_POOLED", "1to2", "2to3", "3to4", "high", "pry", "20cm"]

    for pool_nm, df_p in pools:
        for st in strats:
            df_s = df_p if st == "ALL_POOLED" else df_p[df_p["strategy"] == st]
            if len(df_s) < 20:
                continue
            for tgt, win_col in targets:
                if pool_nm == "ALL_CAND" and tgt == "net_ret_030":
                    continue  # ALL_CAND only adds untrig 1to2 where net_ret is NaN
                for fam, feat in FEATURES_SCAN:
                    win_stats = {}
                    for wn, sdt, edt in WINDOWS:
                        sub = df_s[df_s["bd"].between(sdt, edt) & df_s[feat].notna() & df_s[tgt].notna()]
                        n = len(sub)
                        if n < 15 or sub[feat].std() < 1e-12 or sub[tgt].std() < 1e-12:
                            win_stats[wn] = {"n": int(n), "ic": np.nan, "p": np.nan, "t": np.nan, "spread_pp": np.nan, "wr_spread_pp": np.nan}
                            continue
                        x = sub[feat].to_numpy(float)
                        y = sub[tgt].to_numpy(float)
                        ic, p_ic = stats.spearmanr(x, y)
                        # Cluster t-stat (with strategy FE if ALL_POOLED)
                        xs = (x - x.mean()) / max(1e-9, x.std())
                        if st == "ALL_POOLED" and sub["strategy"].nunique() > 1:
                            dm = pd.get_dummies(sub["strategy"], drop_first=True, dtype=float).to_numpy()
                            X_m = np.column_stack([np.ones(n), dm, xs])
                        else:
                            X_m = np.column_stack([np.ones(n), xs])
                        _, ts = cluster_ols_t(y, X_m, sub["bd"].to_numpy())
                        t_cl = float(ts[-1])

                        # Top vs Bottom quantile/tertile spread (Q3 vs Q1 if n>=45 else median split)
                        if n >= 60:
                            q_lo, q_hi = np.percentile(x, [25.0, 75.0])
                            m_lo = x <= q_lo
                            m_hi = x >= q_hi
                        else:
                            med = float(np.median(x))
                            m_lo = x <= med
                            m_hi = x > med
                        if m_lo.any() and m_hi.any():
                            spread = (float(np.mean(y[m_hi])) - float(np.mean(y[m_lo]))) * 100.0
                            y_w = sub[win_col].to_numpy(float) if win_col else (y > 0.0).astype(float)
                            wr_sp = (float(np.mean(y_w[m_hi])) - float(np.mean(y_w[m_lo]))) * 100.0
                        else:
                            spread, wr_sp = np.nan, np.nan
                        win_stats[wn] = {
                            "n": int(n),
                            "ic": round(float(ic), 4),
                            "p": round(float(p_ic), 6),
                            "t": round(t_cl, 3),
                            "spread_pp": round(spread, 2) if np.isfinite(spread) else np.nan,
                            "wr_spread_pp": round(wr_sp, 2) if np.isfinite(wr_sp) else np.nan,
                        }

                    fw = win_stats["FULL"]
                    if not np.isfinite(fw["ic"]):
                        continue
                    is_w, oos_w, y26_w = win_stats["IS"], win_stats["OOS"], win_stats["Y2026"]
                    same_sign_is_oos = bool(
                        np.isfinite(is_w["ic"]) and np.isfinite(oos_w["ic"])
                        and (is_w["ic"] * oos_w["ic"] > 0)
                    )
                    rows.append({
                        "pool": pool_nm, "strategy": st, "target": tgt, "family": fam, "feature": feat,
                        "full_n": fw["n"], "full_ic": fw["ic"], "full_p": fw["p"], "full_t": fw["t"],
                        "full_q_spread_pp": fw["spread_pp"], "full_wr_spread_pp": fw["wr_spread_pp"],
                        "is_n": is_w["n"], "is_ic": is_w["ic"], "is_t": is_w["t"], "is_spread_pp": is_w["spread_pp"],
                        "oos_n": oos_w["n"], "oos_ic": oos_w["ic"], "oos_t": oos_w["t"], "oos_spread_pp": oos_w["spread_pp"],
                        "y26_n": y26_w["n"], "y26_ic": y26_w["ic"], "y26_spread_pp": y26_w["spread_pp"],
                        "same_sign_is_oos": same_sign_is_oos,
                    })

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        # Compute BH-FDR per (pool, target) slice
        res_df["bh_fdr_q"] = np.nan
        for (pl, tg), idx in res_df.groupby(["pool", "target"]).groups.items():
            qvals = bh_fdr(res_df.loc[idx, "full_p"].tolist())
            res_df.loc[idx, "bh_fdr_q"] = qvals
    return res_df


def run_three_tier_gene_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compare Good Gene vs New Face vs Scumbag (渣男) across strategies & FULL/IS/OOS."""
    rows = []
    specs = [
        ("same_scene", "same_scene_n", "same_scene_t1_ret", "same_scene_damian_rate", 0.0),
        ("knn2_k5", "knn2_k5_n", "knn2_k5_t1_ret", "knn2_k5_damian_rate", 0.0),
        ("zt_gene_all", "hist_zt_n", "hist_zt_next1d_ret", "hist_zt_damian_rate", 0.0),
    ]
    for pool_nm, df_p in [("PASS_OFFICIAL", df[df["is_pass_official"] == 1]), ("FULL_BUYABLE", df[df["sim_ok"] == 1])]:
        for src_nm, n_col, r_col, dm_col, cut in specs:
            for st in ["ALL_POOLED", "1to2", "2to3", "3to4", "high", "pry", "20cm"]:
                df_s = df_p if st == "ALL_POOLED" else df_p[df_p["strategy"] == st]
                if len(df_s) < 20:
                    continue
                n_v = df_s[n_col].fillna(0).to_numpy(float)
                r_v = df_s[r_col].to_numpy(float)
                dm_v = df_s[dm_col].fillna(0.0).to_numpy(float)
                tier = np.where(
                    n_v == 0,
                    "1_新面孔(n=0)",
                    np.where((r_v > cut) & (dm_v < 0.40), "2_老面孔_好股性", "3_老面孔_渣男股"),
                )
                df_t = df_s.copy()
                df_t["_tier"] = tier
                for wn, sdt, edt in WINDOWS[:3]:
                    sub = df_t[df_t["bd"].between(sdt, edt)]
                    for t_lbl in ("2_老面孔_好股性", "1_新面孔(n=0)", "3_老面孔_渣男股"):
                        g = sub[sub["_tier"] == t_lbl]
                        if len(g) == 0:
                            continue
                        rows.append({
                            "pool": pool_nm, "source": src_nm, "strategy": st, "window": wn, "tier": t_lbl,
                            "n": int(len(g)),
                            "t0_intr_mean_pp": round(float(g["t0_intraday_ret"].mean() * 100.0), 2),
                            "t0_red_wr_pct": round(float(g["t0_close_gt_open"].mean() * 100.0), 2),
                            "t0_zt_rate_pct": round(float(g["t0_is_zt"].mean() * 100.0), 2),
                            "net_ret_mean_pp": round(float(g["net_ret_030"].mean() * 100.0), 2),
                            "net_wr_pct": round(float((g["net_ret_030"] > 0).mean() * 100.0), 2),
                            "damian_actual_pct": round(float(((g["net_ret_030"] < -0.05) | (g["t0_intraday_ret"] < -0.06)).mean() * 100.0), 2),
                            "avg_zt_cnt_1y": round(float(g["oh_zt_cnt_1y"].mean()), 2),
                            "avg_v20_score": round(float(g["v20_score"].mean()), 2),
                        })
    return pd.DataFrame(rows)


def run_quadrant_2x2_rd030(df: pd.DataFrame) -> pd.DataFrame:
    """2x2 Quadrant controlling RD030 oh_zt_cnt_1y (<6 vs >=6) x Gene Quality (Good vs Scumbag), plus New Face."""
    rows = []
    for pool_nm, df_p in [("PASS_OFFICIAL", df[df["is_pass_official"] == 1]), ("FULL_BUYABLE", df[df["sim_ok"] == 1])]:
        for src_nm, n_col, r_col in [
            ("same_scene", "same_scene_n", "same_scene_t1_ret"),
            ("knn2_k5", "knn2_k5_n", "knn2_k5_t1_ret"),
            ("zt_gene", "hist_zt_n", "hist_zt_next1d_ret"),
        ]:
            n_v = df_p[n_col].fillna(0).to_numpy(float)
            r_v = df_p[r_col].to_numpy(float)
            z1y = df_p["oh_zt_cnt_1y"].fillna(0).to_numpy(float)
            freq = np.where(z1y >= 6.0, "HighHot_ZT1y>=6", "LowHot_ZT1y<6")
            qual = np.where(n_v == 0, "NewFace", np.where(r_v > 0.0, "GoodGene", "BadGene"))
            df_q = df_p.copy()
            df_q["quad"] = np.where(n_v == 0, "0_NewFace", pd.Series(freq) + " x " + pd.Series(qual))
            for wn, sdt, edt in WINDOWS[:3]:
                sub = df_q[df_q["bd"].between(sdt, edt)]
                for q_lbl, g in sub.groupby("quad"):
                    rows.append({
                        "pool": pool_nm, "source": src_nm, "window": wn, "quadrant": q_lbl,
                        "n": int(len(g)),
                        "t0_intr_pp": round(float(g["t0_intraday_ret"].mean() * 100.0), 2),
                        "t0_red_wr_pct": round(float(g["t0_close_gt_open"].mean() * 100.0), 2),
                        "net_ret_pp": round(float(g["net_ret_030"].mean() * 100.0), 2),
                        "net_wr_pct": round(float((g["net_ret_030"] > 0).mean() * 100.0), 2),
                        "avg_v20_score": round(float(g["v20_score"].mean()), 2),
                        "avg_zt1y": round(float(g["oh_zt_cnt_1y"].mean()), 2),
                    })
    return pd.DataFrame(rows)


def run_knn_distance_split(df: pd.DataFrame) -> pd.DataFrame:
    """Check whether closer historical KNN matches (lower avg_dist) yield stronger predictive IC/spread."""
    rows = []
    for pool_nm, df_p in [("PASS_OFFICIAL", df[df["is_pass_official"] == 1]), ("FULL_BUYABLE", df[df["sim_ok"] == 1])]:
        for knn_lbl, dist_c, r_c, t0_c in [
            ("KNN1_K5", "knn1_k5_avg_dist", "knn1_k5_t1_ret", "knn1_k5_t0_intr"),
            ("KNN2_K5", "knn2_k5_avg_dist", "knn2_k5_t1_ret", "knn2_k5_t0_intr"),
        ]:
            sub = df_p[df_p[dist_c].notna() & df_p[r_c].notna()].copy()
            if len(sub) < 60:
                continue
            q33, q67 = sub[dist_c].quantile([1 / 3, 2 / 3])
            sub["dist_bin"] = np.where(sub[dist_c] <= q33, "1_Close_Match", np.where(sub[dist_c] <= q67, "2_Mid_Match", "3_Far_Match"))
            for db, g in sub.groupby("dist_bin"):
                ic_t0 = float(stats.spearmanr(g[t0_c], g["t0_intraday_ret"]).statistic)
                ic_net = float(stats.spearmanr(g[r_c], g["net_ret_030"]).statistic)
                hi = g[g[r_c] > g[r_c].median()]
                lo = g[g[r_c] <= g[r_c].median()]
                rows.append({
                    "pool": pool_nm, "knn": knn_lbl, "dist_bin": db, "n": int(len(g)),
                    "avg_dist": round(float(g[dist_c].mean()), 3),
                    "ic_t0_intr": round(ic_t0, 4), "ic_net_ret": round(ic_net, 4),
                    "spread_net_pp": round(float((hi["net_ret_030"].mean() - lo["net_ret_030"].mean()) * 100.0), 2),
                    "wr_spread_pp": round(float(((hi["net_ret_030"] > 0).mean() - (lo["net_ret_030"] > 0).mean()) * 100.0), 2),
                })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print("[Step 2.1] Loading rd051_self_pattern_features_pit.parquet ...", flush=True)
    df = pd.read_parquet(FEAT_PQ)

    print("[Step 2.2] Running exhaustive univariate IC & quantile spread scan ...", flush=True)
    scan_df = scan_univariate(df)
    scan_df.to_csv(f"{OUT_DIR}/rd051_step2_univariate_scan.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved scan CSV ({len(scan_df)} rows)", flush=True)

    print("[Step 2.3] Running orthogonal stripping controlling for v20_score + oh_zt_cnt_1y + oh_zt_cnt_3y ...", flush=True)
    ortho_feats = [
        "hist_zt_next1d_ret", "hist_zt_lianban_rate", "hist_zt_damian_rate", "hist_zt_last3_ret",
        "hist_zt_3y_next1d_ret", "hist_zt_g10_next1d_ret", "zt_next1d_ret_eb_m5", "zt_damian_eb_m5",
        "same_scene_t0_intr", "same_scene_zt_rate", "same_scene_t1_ret", "same_scene_damian_rate",
        "same_scene_ret_eb_m3", "same_scene_g10_ret_eb_m3",
        "hist_pool_self_ret", "hist_pool_any_ret",
        "knn1_k5_t0_intr", "knn1_k5_t1_ret", "knn1_k5_t1_wr", "knn1_k5_damian_rate", "knn1_k5_ret_eb_m5",
        "knn2_k5_t0_intr", "knn2_k5_t1_ret", "knn2_k5_t1_wr", "knn2_k5_damian_rate", "knn2_k5_ret_eb_m3",
    ]
    ortho_rows = []
    ctrls = ["v20_score", "oh_zt_cnt_1y", "oh_zt_cnt_3y"]
    for pool_nm, df_p in [("PASS_OFFICIAL", df[df["is_pass_official"] == 1]), ("FULL_BUYABLE", df[df["sim_ok"] == 1])]:
        for st in ["ALL_POOLED", "1to2", "2to3", "3to4", "high", "pry", "20cm"]:
            df_s = df_p if st == "ALL_POOLED" else df_p[df_p["strategy"] == st]
            if len(df_s) < 30:
                continue
            for wn, sdt, edt in WINDOWS[:3]:
                sub_w = df_s[df_s["bd"].between(sdt, edt)]
                for tgt in ("t0_intraday_ret", "net_ret_030"):
                    for ft in ortho_feats:
                        res = partial_spearman_and_ols(sub_w, ft, tgt, ctrls, within_strat=(st == "ALL_POOLED"))
                        if np.isfinite(res["part_ic"]):
                            ortho_rows.append({"pool": pool_nm, "strategy": st, "window": wn, "target": tgt, "feature": ft, **res})
    ortho_df = pd.DataFrame(ortho_rows)
    ortho_df.to_csv(f"{OUT_DIR}/rd051_step2_orthogonal_controls.csv", index=False, encoding="utf-8-sig")

    print("[Step 2.4] Running 3-tier gene breakdown, 2x2 RD030 quadrant, and KNN distance split ...", flush=True)
    tier_df = run_three_tier_gene_breakdown(df)
    tier_df.to_csv(f"{OUT_DIR}/rd051_step2_gene_tiers.csv", index=False, encoding="utf-8-sig")

    quad_df = run_quadrant_2x2_rd030(df)
    quad_df.to_csv(f"{OUT_DIR}/rd051_step2_rd030_quadrant_2x2.csv", index=False, encoding="utf-8-sig")

    dist_df = run_knn_distance_split(df)
    dist_df.to_csv(f"{OUT_DIR}/rd051_step2_knn_distance_split.csv", index=False, encoding="utf-8-sig")

    # Compact console highlights
    fdr_surv = scan_df[(scan_df["bh_fdr_q"] <= 0.10) & scan_df["same_sign_is_oos"]]
    print(f"  FDR<=0.10 & IS/OOS same-sign survivors: {len(fdr_surv)} / {len(scan_df)}", flush=True)
    if not fdr_surv.empty:
        print(fdr_surv.sort_values("full_p").head(25)[["pool", "strategy", "target", "feature", "full_n", "full_ic", "full_t", "bh_fdr_q", "is_ic", "oos_ic", "y26_ic", "full_q_spread_pp"]].to_string(index=False))

    print("\n  [POOLED Orthogonal Survivors |t_cluster| >= 1.96 on FULL]:")
    op_full = ortho_df[(ortho_df["strategy"] == "ALL_POOLED") & (ortho_df["window"] == "FULL") & (ortho_df["t_cluster"].abs() >= 1.96)]
    if not op_full.empty:
        print(op_full.sort_values("t_cluster", key=lambda s: s.abs(), ascending=False)[["pool", "target", "feature", "n", "raw_ic", "part_ic", "beta_pct_1sd", "t_cluster", "p_cluster"]].to_string(index=False))
    else:
        print("  (Zero pooled features with |t_cluster| >= 1.96 after controlling v20_score + oh_zt_cnt_1y/3y!)")

    print(f"\n[STEP 2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
