#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD050 Step 3: Full Empirical Evaluation of 4-Layer ETF Auction Features across 6 Strategies.
- Evaluates BOTH Official Pass (N=1,158) and All Candidates (N=4,183) across ALL 6 strategies + Pooled.
- Targets: T0 (t0_intraday_ret, t0_close_gt_open, t0_is_zt, t0_high_vs_open) & Live Strategy Net Return (net_ret, win_rate).
- Features: Primary / Hyped / All_Max / All_Mean / Piggyback_Max / Piggyback_Mean (both Absolute & Ex-CSI1000).
- Sub-analyses:
  1) Full IC/t/p table across FULL_5Y, IS(<=2024-12-31), OOS(2025-2026), Y2026
  2) Fixed-bucket & Quantile (Q1..Q5) monotonicity tables
  3) True Primary vs Cross-Sector vs Piggyback decomposition
  4) Orthogonal OLS + Residual IC controlling for (v20_score, open_pct, csi1000_etf_open, strategy FE)
  5) CSRC PIT vs SW PIT vs Biz PIT vs Posthoc SW lookahead check & Pre-2021 fixed ETF universe check
  6) 2x2 Quadrant (Stock Auction x ETF Auction) & Real Case Studies (incl. 600520 三佳科技)
Zero yfinance (D12). Peak RSS < 2.2 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import resource
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd050_etf_auction_6strat_20261127"

STRATS = ["ALL", "1to2", "2to3", "3to4", "high", "pry", "20cm"]
ETF_FEATS = [
    ("primary_etf_open", "主行业ETF绝对竞价"),
    ("primary_etf_open_ex1000", "主行业ETF超额1000"),
    ("hyped_etf_open", "正在炒题材ETF绝对竞价"),
    ("hyped_etf_open_ex1000", "正在炒题材ETF超额1000"),
    ("eff_etf_open", "有效主攻ETF(题材优先回退主业)"),
    ("eff_etf_open_ex1000", "有效主攻ETF超额1000"),
    ("all_etf_max_open", "全概念最强ETF竞价"),
    ("all_etf_max_ex1000", "全概念最强ETF超额1000"),
    ("all_etf_mean_open", "全概念均值ETF竞价"),
    ("all_etf_mean_ex1000", "全概念均值ETF超额1000"),
    ("piggyback_max_open", "纯蹭概念最强ETF竞价"),
    ("piggyback_max_ex1000", "纯蹭概念最强ETF超额1000"),
    ("piggyback_mean_open", "纯蹭概念均值ETF竞价"),
    ("piggyback_mean_ex1000", "纯蹭概念均值ETF超额1000"),
    ("csi1000_etf_open", "宽基中证1000ETF竞价"),
    ("csrc_pit_open", "纯CSRC_PIT主行业ETF"),
    ("sw_pit_open", "纯SW_PIT主行业ETF"),
    ("sw_posthoc_open", "事后末期SW主行业ETF(对照)"),
    ("primary_pre21_open", "固定2021前主行业ETF"),
    ("hyped_pre21_open", "固定2021前题材ETF"),
]
TARGETS = ["t0_intraday_ret", "t0_close_gt_open", "t0_is_zt", "t0_high_vs_open", "net_ret"]


def spearman_stats(x: np.ndarray, y: np.ndarray) -> tuple[int, float, float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 8 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return n, np.nan, np.nan, np.nan
    r, p = stats.spearmanr(x[m], y[m])
    if not np.isfinite(r):
        return n, np.nan, np.nan, np.nan
    r = float(r)
    t_val = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
    return n, round(r, 4), round(t_val, 3), round(float(p), 5)


def ols_hc3(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with HC3 heteroskedasticity-robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    hat = np.sum((X @ XtX_inv) * X, axis=1)
    hat = np.clip(hat, 0.0, 0.99)
    scale = (resid / (1.0 - hat)) ** 2
    meat = (X * scale[:, None]).T @ X
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-24))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=max(1, n - k))
    return beta, t_vals, p_vals


def bucket_metrics(sub: pd.DataFrame, feat: str, mode: str = "fixed") -> list[dict]:
    s = sub[np.isfinite(sub[feat])].copy()
    if len(s) < 15:
        return []
    if mode == "fixed":
        bins = [-9.0, -0.010, 0.0, 0.005, 0.015, 9.0]
        labels = ["<-1.0%", "-1.0%~0%", "0%~+0.5%", "+0.5%~+1.5%", ">=+1.5%"]
        s["bkt"] = pd.cut(s[feat], bins=bins, labels=labels, right=False)
    else:
        try:
            s["bkt"] = pd.qcut(s[feat], q=5, labels=["Q1_最低", "Q2", "Q3", "Q4", "Q5_最高"], duplicates="drop")
        except Exception:
            return []
    rows = []
    for bkt, g in s.groupby("bkt", observed=False):
        if len(g) == 0:
            continue
        nr = g["net_ret"].dropna()
        rows.append({
            "bucket": str(bkt),
            "n": int(len(g)),
            "feat_mean_pct": round(float(g[feat].mean() * 100.0), 3),
            "t0_intraday_pct": round(float(g["t0_intraday_ret"].mean() * 100.0), 2),
            "t0_red_rate_pct": round(float(g["t0_close_gt_open"].mean() * 100.0), 1),
            "t0_zt_rate_pct": round(float(g["t0_is_zt"].mean() * 100.0), 1),
            "t0_high_vs_open_pct": round(float(g["t0_high_vs_open"].mean() * 100.0), 2),
            "n_net_ret": int(len(nr)),
            "net_ret_mean_pct": round(float(nr.mean() * 100.0), 2) if len(nr) else np.nan,
            "net_ret_med_pct": round(float(nr.median() * 100.0), 2) if len(nr) else np.nan,
            "win_rate_pct": round(float((nr > 0).mean() * 100.0), 1) if len(nr) else np.nan,
        })
    return rows


def run_ortho_test(sub: pd.DataFrame, feat: str, target: str, add_strat_fe: bool) -> dict:
    cols = [feat, target, "v20_score", "open_pct", "csi1000_etf_open", "strategy"]
    s = sub[cols].dropna().copy()
    if len(s) < 25:
        return {"n": int(len(s)), "beta": np.nan, "t_hc3": np.nan, "p_hc3": np.nan, "resid_ic": np.nan, "resid_p": np.nan}

    # Standardize within strategy if pooled so v20_score scale differences across strategies don't distort
    if add_strat_fe:
        for col in ["v20_score", "open_pct"]:
            s[col] = s.groupby("strategy")[col].transform(lambda v: (v - v.mean()) / max(1e-9, v.std()))
        dummies = pd.get_dummies(s["strategy"], drop_first=True, dtype=float)
        X_ctrl = pd.concat([pd.Series(1.0, index=s.index, name="const"), s[["v20_score", "open_pct", "csi1000_etf_open"]], dummies], axis=1).to_numpy(float)
    else:
        X_ctrl = np.column_stack([np.ones(len(s)), s["v20_score"].to_numpy(float), s["open_pct"].to_numpy(float), s["csi1000_etf_open"].to_numpy(float)])

    x_f = s[feat].to_numpy(float)
    y = s[target].to_numpy(float)
    X_full = np.column_stack([X_ctrl, x_f])
    beta, t_vals, p_vals = ols_hc3(y, X_full)

    # Residual Spearman IC (Frisch-Waugh)
    rx = x_f - X_ctrl @ (np.linalg.pinv(X_ctrl.T @ X_ctrl) @ (X_ctrl.T @ x_f))
    ry = y - X_ctrl @ (np.linalg.pinv(X_ctrl.T @ X_ctrl) @ (X_ctrl.T @ y))
    _, ric, rt, rp = spearman_stats(rx, ry)

    return {
        "n": int(len(s)),
        "beta_1pct": round(float(beta[-1] * 0.01 * 100.0), 3),  # expected target % change per +1% ETF open
        "t_hc3": round(float(t_vals[-1]), 3),
        "p_hc3": round(float(p_vals[-1]), 5),
        "resid_ic": ric,
        "resid_t": rt,
        "resid_p": rp,
    }


def main():
    t0 = time.time()
    df = pd.read_parquet(f"{OUT_DIR}/pools_with_etf_features.parquet")
    print(f"[Step3] Loaded {len(df)} rows (Official Pass = {df['is_pass_official'].sum()})")

    # 1. Master IC table: pool_scope x strategy x feature x target x window
    ic_rows = []
    windows = [
        ("FULL_5Y", "2020-01-01", "2026-12-31"),
        ("IS_le24", "2020-01-01", "2024-12-31"),
        ("OOS_2526", "2025-01-01", "2026-12-31"),
        ("Y2026", "2026-01-01", "2026-12-31"),
    ]
    for scope, mask_scope in [("PASS_1158", df["is_pass_official"] == 1), ("ALL_4183", np.ones(len(df), dtype=bool))]:
        df_sc = df[mask_scope]
        for st in STRATS:
            df_st = df_sc if st == "ALL" else df_sc[df_sc["strategy"] == st]
            for feat, fdesc in ETF_FEATS:
                for tgt in TARGETS:
                    row = {"scope": scope, "strategy": st, "feature": feat, "feat_desc": fdesc, "target": tgt}
                    for wname, ws, we in windows:
                        sub_w = df_st[(df_st["buy_date"] >= ws) & (df_st["buy_date"] <= we)]
                        n, r, tv, pv = spearman_stats(sub_w[feat].to_numpy(float), sub_w[tgt].to_numpy(float))
                        row[f"{wname}_n"] = n
                        row[f"{wname}_ic"] = r
                        row[f"{wname}_t"] = tv
                        row[f"{wname}_p"] = pv
                    ic_rows.append(row)
    ic_df = pd.DataFrame(ic_rows)
    ic_df.to_csv(f"{OUT_DIR}/rd050_ic_master_table.csv", index=False, encoding="utf-8-sig")

    # 2. Bucket Monotonicity Tables (Fixed + Quantiles) for key features across ALL & per strategy
    bkt_rows = []
    key_feats_bkt = [
        "primary_etf_open", "primary_etf_open_ex1000",
        "hyped_etf_open", "hyped_etf_open_ex1000",
        "all_etf_max_open", "all_etf_mean_open",
        "piggyback_max_open", "piggyback_mean_open",
        "csi1000_etf_open",
    ]
    for scope, mask_scope in [("PASS_1158", df["is_pass_official"] == 1), ("ALL_4183", np.ones(len(df), dtype=bool))]:
        df_sc = df[mask_scope]
        for st in STRATS:
            df_st = df_sc if st == "ALL" else df_sc[df_sc["strategy"] == st]
            for feat in key_feats_bkt:
                for bmode in ("fixed", "quantile"):
                    if st != "ALL" and bmode == "quantile" and len(df_st) < 80:
                        continue
                    for br in bucket_metrics(df_st, feat, mode=bmode):
                        br.update({"scope": scope, "strategy": st, "feature": feat, "bucket_mode": bmode})
                        bkt_rows.append(br)
    bkt_df = pd.DataFrame(bkt_rows)
    bkt_df.to_csv(f"{OUT_DIR}/rd050_bucket_monotonicity.csv", index=False, encoding="utf-8-sig")

    # 3. Orthogonal Regression & Residual IC Table
    ortho_rows = []
    ortho_feats = [
        "primary_etf_open", "primary_etf_open_ex1000",
        "hyped_etf_open", "hyped_etf_open_ex1000",
        "all_etf_max_open", "piggyback_max_open",
    ]
    for scope, mask_scope in [("PASS_1158", df["is_pass_official"] == 1), ("ALL_4183", np.ones(len(df), dtype=bool))]:
        df_sc = df[mask_scope]
        for st in STRATS:
            df_st = df_sc if st == "ALL" else df_sc[df_sc["strategy"] == st]
            for feat in ortho_feats:
                for tgt in ("t0_intraday_ret", "net_ret"):
                    for wname, ws, we in [("FULL_5Y", "2020-01-01", "2026-12-31"), ("IS_le24", "2020-01-01", "2024-12-31"), ("OOS_2526", "2025-01-01", "2026-12-31")]:
                        sub_w = df_st[(df_st["buy_date"] >= ws) & (df_st["buy_date"] <= we)]
                        res = run_ortho_test(sub_w, feat, tgt, add_strat_fe=(st == "ALL"))
                        res.update({"scope": scope, "strategy": st, "feature": feat, "target": tgt, "window": wname})
                        ortho_rows.append(res)
    ortho_df = pd.DataFrame(ortho_rows)
    ortho_df.to_csv(f"{OUT_DIR}/rd050_orthogonal_tests.csv", index=False, encoding="utf-8-sig")

    # 4. Cross-Sector vs Same-Industry + Pure Piggyback Decomposition
    cross_rows = []
    for scope, mask_scope in [("PASS_1158", df["is_pass_official"] == 1), ("ALL_4183", np.ones(len(df), dtype=bool))]:
        df_sc = df[mask_scope]
        for grp_lbl, gmask in [
            ("ALL_WITH_HYPED", df_sc["hyped_etf_open"].notna()),
            ("SAME_EXACT_ETF(主业本尊)", df_sc["is_hyped_eq_primary"] == 1),
            ("DIFF_EXACT_ETF(非同只ETF)", df_sc["is_hyped_eq_primary"] == 0),
            ("SAME_FAMILY(同赛道)", df_sc["is_hyped_fam_eq_primary"] == 1),
            ("TRUE_CROSS_SECTOR(跨界题材)", df_sc["is_hyped_fam_eq_primary"] == 0),
        ]:
            sub_g = df_sc[gmask]
            for feat in ["primary_etf_open", "primary_etf_open_ex1000", "hyped_etf_open", "hyped_etf_open_ex1000", "piggyback_max_open", "piggyback_max_ex1000"]:
                for tgt in ("t0_intraday_ret", "net_ret"):
                    n_f, r_f, t_f, p_f = spearman_stats(sub_g[feat].to_numpy(float), sub_g[tgt].to_numpy(float))
                    sub_is = sub_g[sub_g["buy_date"] <= "2024-12-31"]
                    sub_oos = sub_g[sub_g["buy_date"] >= "2025-01-01"]
                    n_is, r_is, t_is, _ = spearman_stats(sub_is[feat].to_numpy(float), sub_is[tgt].to_numpy(float))
                    n_oos, r_oos, t_oos, _ = spearman_stats(sub_oos[feat].to_numpy(float), sub_oos[tgt].to_numpy(float))
                    cross_rows.append({
                        "scope": scope, "regime": grp_lbl, "feature": feat, "target": tgt,
                        "n_full": n_f, "ic_full": r_f, "t_full": t_f, "p_full": p_f,
                        "n_is": n_is, "ic_is": r_is, "t_is": t_is,
                        "n_oos": n_oos, "ic_oos": r_oos, "t_oos": t_oos,
                    })
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(f"{OUT_DIR}/rd050_cross_sector_vs_piggyback.csv", index=False, encoding="utf-8-sig")

    # 5. 2x2 Quadrant (Stock Auction Open x ETF Auction Open)
    quad_rows = []
    for scope, mask_scope in [("PASS_1158", df["is_pass_official"] == 1), ("ALL_4183", np.ones(len(df), dtype=bool))]:
        df_sc = df[mask_scope]
        for feat in ["primary_etf_open", "hyped_etf_open", "hyped_etf_open_ex1000"]:
            s = df_sc[df_sc[feat].notna()].copy()
            s["stk_dir"] = np.where(s["open_pct"] >= 0, "个股高/平开(>=0%)", "个股低开(<0%)")
            s["etf_dir"] = np.where(s[feat] >= 0, "ETF高/平开(>=0%)", "ETF低开(<0%)")
            for (sd, ed), g in s.groupby(["stk_dir", "etf_dir"]):
                nr = g["net_ret"].dropna()
                quad_rows.append({
                    "scope": scope, "feature": feat, "stock_open_dir": sd, "etf_open_dir": ed,
                    "n": int(len(g)),
                    "t0_intraday_pct": round(float(g["t0_intraday_ret"].mean() * 100), 2),
                    "t0_red_pct": round(float(g["t0_close_gt_open"].mean() * 100), 1),
                    "t0_zt_pct": round(float(g["t0_is_zt"].mean() * 100), 1),
                    "n_net_ret": int(len(nr)),
                    "net_ret_mean_pct": round(float(nr.mean() * 100), 2) if len(nr) else np.nan,
                    "win_rate_pct": round(float((nr > 0).mean() * 100), 1) if len(nr) else np.nan,
                })
    pd.DataFrame(quad_rows).to_csv(f"{OUT_DIR}/rd050_2x2_quadrant.csv", index=False, encoding="utf-8-sig")

    # 6. Case studies: 600520 三佳科技 + 8 representative multi-concept/cross-sector official-pass trades
    c1 = df[df["code"] == "600520"]
    c2 = df[(df["is_pass_official"] == 1) & (df["is_hyped_fam_eq_primary"] == 0) & (df["n_piggyback_etfs"] >= 1) & (df["hyped_etf_open"].notna())]
    # Pick diverse strategies & both winners and losers
    picks = [c1]
    for st in ("3to4", "2to3", "1to2", "high", "20cm", "pry"):
        sub_c = c2[c2["strategy"] == st]
        if not sub_c.empty:
            picks.append(sub_c.sort_values("net_ret", ascending=False).head(1))
            if len(sub_c) > 1:
                picks.append(sub_c.sort_values("net_ret", ascending=True).head(1))
    case_df = pd.concat(picks, ignore_index=True).drop_duplicates(subset=["strategy", "buy_date", "code"])
    case_cols = [
        "strategy", "buy_date", "code", "name", "is_pass_official",
        "csrc_ind", "sw_pit_label", "primary_etf", "primary_etf_name", "primary_etf_open",
        "hyped_label", "hyped_etf", "hyped_etf_name", "hyped_etf_open",
        "piggyback_etfs", "piggyback_max_open", "csi1000_etf_open",
        "open_pct", "t0_intraday_ret", "t0_is_zt", "net_ret",
    ]
    case_df[case_cols].to_csv(f"{OUT_DIR}/rd050_case_studies.csv", index=False, encoding="utf-8-sig")

    # 7. Print compact key summary to stdout (<3KB)
    print("\n=== [SUMMARY 1] Pooled IC (PASS_1158 vs ALL_4183) ===")
    m_all = ic_df[(ic_df["strategy"] == "ALL") & (ic_df["target"].isin(["t0_intraday_ret", "net_ret"])) & (ic_df["feature"].isin([
        "primary_etf_open", "primary_etf_open_ex1000", "hyped_etf_open", "hyped_etf_open_ex1000",
        "all_etf_max_open", "piggyback_max_open", "piggyback_max_ex1000", "csi1000_etf_open",
        "csrc_pit_open", "sw_pit_open", "sw_posthoc_open", "primary_pre21_open", "hyped_pre21_open",
    ]))]
    print(m_all[["scope", "feature", "target", "FULL_5Y_n", "FULL_5Y_ic", "FULL_5Y_t", "IS_le24_ic", "OOS_2526_ic", "Y2026_ic"]].to_string(index=False))

    print("\n=== [SUMMARY 2] Orthogonal Tests (Pooled, controlling v20_score + open_pct + csi1000_open + strat FE) ===")
    print(ortho_df[(ortho_df["strategy"] == "ALL") & (ortho_df["window"].isin(["FULL_5Y", "IS_le24", "OOS_2526"]))].to_string(index=False))

    print("\n=== [SUMMARY 3] True Primary vs Cross-Sector vs Piggyback ===")
    print(cross_df[(cross_df["scope"] == "PASS_1158") & (cross_df["target"].isin(["t0_intraday_ret", "net_ret"]))].to_string(index=False))

    print(f"[Step3 DONE in {time.time()-t0:.1f}s | RSS={round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024),1)}MB]")


if __name__ == "__main__":
    main()
