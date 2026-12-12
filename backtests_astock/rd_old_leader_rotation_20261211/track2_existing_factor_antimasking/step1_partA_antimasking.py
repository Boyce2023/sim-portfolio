#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_partA_antimasking.py — Part A: Residualized anti-masking audit & factor-correlation decomposition."""
from __future__ import annotations

import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"


def norm_cdf_2tail(t_val: float) -> float:
    return float(math.erfc(abs(t_val) / math.sqrt(2.0)))


def ols_clustered(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, target_col: int = 1) -> tuple[float, float, float, float]:
    """Return (beta, se, t_stat, p_val) for target_col using date-clustered sandwich SE."""
    n, k = X.shape
    if n <= k + 2 or len(np.unique(X[:, target_col])) < 2:
        return np.nan, np.nan, np.nan, np.nan
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        beta = xtx_inv @ (X.T @ y)
        resid = y - X @ beta
    except Exception:
        return np.nan, np.nan, np.nan, np.nan

    # Clustered meat: sum_g (X_g' e_g)(X_g' e_g)'
    _, inv_g = np.unique(clusters, return_inverse=True)
    g_cnt = int(inv_g.max()) + 1
    xe = X * resid[:, None]
    scores = np.zeros((g_cnt, k), dtype=np.float64)
    np.add.at(scores, inv_g, xe)
    meat = scores.T @ scores
    scale = (g_cnt / max(1, g_cnt - 1)) * ((n - 1) / max(1, n - k)) if g_cnt > 1 else 1.0
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    var = float(vcov[target_col, target_col])
    if not np.isfinite(var) or var <= 0:
        return float(beta[target_col]), np.nan, np.nan, np.nan
    se = math.sqrt(var)
    t_val = float(beta[target_col] / se)
    return float(beta[target_col]), se, t_val, norm_cdf_2tail(t_val)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan
    xr = pd.Series(x[m]).rank().to_numpy(float)
    yr = pd.Series(y[m]).rank().to_numpy(float)
    if xr.std() < 1e-12 or yr.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(xr, yr)[0, 1])


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan
    xv, yv = x[m].astype(float), y[m].astype(float)
    if xv.std() < 1e-12 or yv.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(xv, yv)[0, 1])


def prepare_strategy_frames(data: dict[str, pd.DataFrame]) -> list[tuple[str, pd.DataFrame, list[str], dict[str, Any]]]:
    """Normalize (score_ctrl, extra_ctrl, bin_lbl, pass_flag, score_no_proxy, atom_cols) per strategy."""
    specs = []

    # 1. 1to2
    d12 = data["1to2"].copy()
    d12["eff_margin"] = np.minimum(d12["s45_margin"].to_numpy(float), d12["sp_score"].to_numpy(float) - 45.0)
    d12["score_bin"] = np.where(d12["pass_s45_base"], "Passing", np.where(d12["eff_margin"] >= -15.0, "NearMiss", "FarBelow"))
    d12["score_ctrl"] = d12["s45_score"].astype(float)
    d12["extra_ctrl"] = d12["sp_score"].astype(float)
    d12["score_no_proxy"] = d12["s45_score"].astype(float) - d12["f_sq_pos_blk"].astype(float) - d12["f_d_ov"].astype(float)
    ac12 = [c for c in d12.columns if c.startswith("f_")] + ["dd20_d0", "pos20_d0", "clean_brk60"]
    specs.append(("1to2", d12, ["old_sw2_leader_180", "old_3b_180"], {"atoms": ac12, "base_filter": pd.Series(True, index=d12.index)}))

    # 2. 2to3
    d23 = data["2to3"].copy()
    d23_ok = d23[d23["bmask"].astype(bool) & (d23["plate_sz"].astype(int) < 15)].copy()
    d23_ok["score_bin"] = np.where(d23_ok["s45_margin"] >= 0.0, "Passing", np.where(d23_ok["s45_margin"] >= -15.0, "NearMiss", "FarBelow"))
    d23_ok["score_ctrl"] = d23_ok["s45_score"].astype(float)
    d23_ok["extra_ctrl"] = 0.0
    d23_ok["score_no_proxy"] = d23_ok["s45_score"].astype(float) - d23_ok["f_P4_3"].astype(float) - d23_ok["f_P2_4"].astype(float)
    ac23 = [c for c in d23_ok.columns if c.startswith("f_")] + ["lock_top10", "plate_sz"]
    specs.append(("2to3", d23_ok, ["old_sw2_leader_180", "old_3b_180"], {"atoms": ac23}))

    # 3. 3to4
    d34 = data["3to4"].copy()
    d34["score_bin"] = np.where(d34["pass_s45_base"], "Passing", np.where(d34["s45_margin"] >= -10.0, "NearMiss", "FarBelow"))
    d34["score_ctrl"] = d34["s45_score"].astype(float)
    d34["extra_ctrl"] = d34["bmask"].astype(float)
    d34["score_no_proxy"] = d34["s45_score"].astype(float) - d34["f_U01_pos20_s45"].astype(float)
    ac34 = [c for c in d34.columns if c.startswith("f_")] + ["pos20_d0", "lock_top10"]
    specs.append(("3to4", d34, ["old_sw2_leader_180", "old_3b_180"], {"atoms": ac34}))

    # 4. 4to5
    d45 = data["4to5"].copy()
    d45["score_bin"] = np.where(d45["pass_s45_base"], "Passing", np.where(d45["s45_margin"] >= -15.0, "NearMiss", "FarBelow"))
    d45["score_ctrl"] = d45["s45_score"].astype(float)
    d45["extra_ctrl"] = 0.0
    d45["score_no_proxy"] = d45["s45_score"].astype(float) - d45["f45_env_plate_3b"].astype(float)
    ac45 = [c for c in d45.columns if c.startswith("f45_")] + ["lock_top10"]
    specs.append(("4to5", d45, ["old_sw2_leader_180", "old_3b_180"], {"atoms": ac45}))

    # 5a. 20cm L4 (S4.5 F061 margin_elig==1 + non-margin gates applied)
    l4 = data["l4"][data["l4"]["net_ret_080"].notna()].copy()
    l4_f061 = l4[l4["gate_s45_non_margin"] & l4["margin_elig_pit"]].copy()
    l4_f061["score_bin"] = np.where(l4_f061["s45_margin"] >= 0.0, "Passing", np.where(l4_f061["s45_margin"] >= -5.0, "NearMiss", "FarBelow"))
    l4_f061["score_ctrl"] = l4_f061["s45_score"].astype(float)
    l4_f061["extra_ctrl"] = 0.0
    zt_sc_l4 = l4_f061["v11_F04_zt60d_ge2"].astype(float) / 6.324420882616706 * 10.0
    l4_f061["score_no_proxy"] = l4_f061["s45_score"].astype(float) - zt_sc_l4 + l4_f061["b1_pen"].astype(float)
    acl4 = ["v11_F01_open_gap", "v11_F02_rfm_le20", "v11_F03_dist3d30_ge10", "v11_F04_zt60d_ge2",
            "v11_F05_sr_s45", "v11_F06_inst_pos", "v11_F07_mkt10_zt", "v11_F08_yz20_s45",
            "v11_F09_monday_pen", "old_p1_d", "b1_pen", "prev_zt_cnt_60d", "b2_trad", "b2_clean", "margin_elig_pit"]
    specs.append(("20cm_L4_F061", l4_f061, ["prior_zt60_ge1", "old_20cm_wave_180", "old_sw2_leader_180"], {"atoms": acl4}))

    # 5b. 20cm L4 Pre-B2 / Pre-F061 Raw (tests whether B2_trad & F061 proxy old_leader)
    l4_pre = l4.copy()
    l4_pre["score_bin"] = np.where(l4_pre["pass_s45_base"], "Passing", np.where(l4_pre["s45_margin"] >= -5.0, "NearMiss", "FarBelow"))
    l4_pre["score_ctrl"] = l4_pre["s45_score"].astype(float)
    l4_pre["extra_ctrl"] = 0.0
    zt_sc_pre = l4_pre["v11_F04_zt60d_ge2"].astype(float) / 6.324420882616706 * 10.0
    l4_pre["score_no_proxy"] = l4_pre["s45_score"].astype(float) - zt_sc_pre + l4_pre["b1_pen"].astype(float)
    specs.append(("20cm_L4_PreB2_Raw", l4_pre, ["prior_zt60_ge1", "old_20cm_wave_180", "old_sw2_leader_180"], {"atoms": acl4}))

    # 6. 20cm L2
    l2 = data["l2"][data["l2"]["gate_s45"] & data["l2"]["net_ret_080"].notna()].copy()
    l2["score_bin"] = np.where(l2["s45_margin"] >= 0.0, "Passing", np.where(l2["s45_margin"] >= -5.0, "NearMiss", "FarBelow"))
    l2["score_ctrl"] = l2["s45_score"].astype(float)
    l2["extra_ctrl"] = 0.0
    l2["score_no_proxy"] = l2["s45_score"].astype(float) - (l2["atom_sc_d_zt60"] + l2["atom_sc_d_w250"]) / 5.979453827899261 * 10.0
    acl2 = [c for c in l2.columns if c.startswith("atom_")] + ["old_d_p1", "old_d_p2", "d_p3a", "prev_zt_cnt_60d", "prev_max_wave_250d", "fund_same_chg", "hn_chg_pct", "brok_orgs90"]
    specs.append(("20cm_L2", l2, ["prior_zt60_ge1", "old_20cm_wave_180", "old_sw2_leader_180"], {"atoms": acl2}))

    # 7. 20cm L1
    l1 = data["l1"][data["l1"]["gate_s45"] & data["l1"]["net_ret_080"].notna()].copy()
    l1["score_bin"] = np.where(l1["s45_margin"] >= 0.0, "Passing", np.where(l1["s45_margin"] >= -5.0, "NearMiss", "FarBelow"))
    l1["score_ctrl"] = l1["s45_score"].astype(float)
    l1["extra_ctrl"] = 0.0
    l1["score_no_proxy"] = l1["s45_score"].astype(float) - l1["atom_a_zt60"].astype(float) / 6.102494720850167 * 10.0
    acl1 = [c for c in l1.columns if c.startswith("atom_")] + ["old_d_p1", "old_d_p2_siph", "prev_zt_cnt_60d"]
    specs.append(("20cm_L1", l1, ["prior_zt60_ge1", "old_20cm_wave_180", "old_sw2_leader_180"], {"atoms": acl1}))

    # 8. s_high_119
    sh = data["shigh_119"][data["shigh_119"]["sim_ok"].astype(bool) & data["shigh_119"]["net_ret_080"].notna()].copy()
    sh["score_bin"] = np.where(sh["pass_s45_base"], "Passing", np.where(sh["s45_score"] >= 76.0, "NearMiss", "FarBelow"))
    sh["score_ctrl"] = sh["s45_score"].astype(float)
    sh["extra_ctrl"] = sh["s45_veto"].astype(float)
    sh["score_no_proxy"] = sh["s45_score"].astype(float) - sh["f_kpl_hist"].astype(float) - sh["f_kpl_theme"].astype(float)
    acsh = [c for c in sh.columns if c.startswith("f_") and c != "f_d1_op"] + ["f_d1_op", "d1_to", "s45_veto"]
    specs.append(("s_high_119", sh, ["old_sw2_leader_180", "old_3b_180"], {"atoms": acsh}))
    return specs


def run_ols_suite(strat: str, df: pd.DataFrame, old_col: str) -> list[dict[str, Any]]:
    rows = []
    subsets = [
        ("ALL", df),
        ("NonTech_CMC", df[df["sector_super"] == "NonTech_CMC"]),
        ("Tech_Mfg", df[df["sector_super"] == "Tech_Mfg"]),
        ("Y21_24", df[df["year_grp"] == "21_24"]),
        ("Y25_26", df[df["year_grp"] != "21_24"]),
    ]
    # Also test restricting to active SW2s (gap_sw2_3b <= 180) on 10cm primary flag
    if old_col == "old_sw2_leader_180":
        subsets.append(("ActiveSW2_ALL", df[df["active_sw2_180"]]))
        subsets.append(("ActiveSW2_NonTech", df[df["active_sw2_180"] & (df["sector_super"] == "NonTech_CMC")]))

    for sub_nm, sub in subsets:
        if len(sub) < 12:
            continue
        for bin_nm in ("ALL_BIN_CTRL", "FarBelow", "NearMiss", "Passing"):
            b = sub if bin_nm == "ALL_BIN_CTRL" else sub[sub["score_bin"] == bin_nm]
            if len(b) < 8:
                continue
            y = b["net_ret_080"].to_numpy(float) * 100.0
            f_old = b[old_col].astype(float).to_numpy()
            n_o, n_f = int((f_old == 1).sum()), int((f_old == 0).sum())
            cl = b["dt"].astype(str).to_numpy()
            sc = b["score_ctrl"].fillna(b["score_ctrl"].median()).to_numpy(float)
            ex = b["extra_ctrl"].fillna(0.0).to_numpy(float)
            snp = b["score_no_proxy"].fillna(b["score_no_proxy"].median()).to_numpy(float)
            m_o, m_f = (float(y[f_old == 1].mean()) if n_o else np.nan), (float(y[f_old == 0].mean()) if n_f else np.nan)
            wr_o = float((y[f_old == 1] > 0).mean() * 100.0) if n_o else np.nan
            wr_f = float((y[f_old == 0] > 0).mean() * 100.0) if n_f else np.nan
            ms_o = float(sc[f_old == 1].mean()) if n_o else np.nan
            ms_f = float(sc[f_old == 0].mean()) if n_f else np.nan

            X_raw = np.column_stack([np.ones(len(b)), f_old])
            b_raw, _, t_raw, p_raw = ols_clustered(y, X_raw, cl, 1)

            cols_x = [np.ones(len(b)), f_old, sc]
            if ex.std() > 1e-8:
                cols_x.append(ex)
            if strat == "1to2" and b["sp_score"].std() > 1e-8:
                cols_x.append(b["sp_score"].to_numpy(float))
            if bin_nm == "ALL_BIN_CTRL":
                cols_x.append((b["score_bin"] == "NearMiss").to_numpy(float))
                cols_x.append((b["score_bin"] == "Passing").to_numpy(float))
            X_res = np.column_stack(cols_x)
            b_res, se_res, t_res, p_res = ols_clustered(y, X_res, cl, 1)

            cols_np = [np.ones(len(b)), f_old, snp]
            if ex.std() > 1e-8:
                cols_np.append(ex)
            X_np = np.column_stack(cols_np)
            b_np, _, t_np, _ = ols_clustered(y, X_np, cl, 1)

            rows.append({
                "strategy": strat, "old_def": old_col, "subset": sub_nm, "score_bin": bin_nm,
                "n_tot": len(b), "n_old": n_o, "n_fresh": n_f,
                "score_old": round(ms_o, 2) if np.isfinite(ms_o) else np.nan,
                "score_fresh": round(ms_f, 2) if np.isfinite(ms_f) else np.nan,
                "ret_old_pp": round(m_o, 3) if np.isfinite(m_o) else np.nan,
                "ret_fresh_pp": round(m_f, 3) if np.isfinite(m_f) else np.nan,
                "wr_old%": round(wr_o, 1) if np.isfinite(wr_o) else np.nan,
                "wr_fresh%": round(wr_f, 1) if np.isfinite(wr_f) else np.nan,
                "raw_diff_pp": round(b_raw, 3) if np.isfinite(b_raw) else np.nan,
                "resid_beta_pp": round(b_res, 3) if np.isfinite(b_res) else np.nan,
                "resid_se_pp": round(se_res, 3) if np.isfinite(se_res) else np.nan,
                "resid_t": round(t_res, 2) if np.isfinite(t_res) else np.nan,
                "resid_p": round(p_res, 4) if np.isfinite(p_res) else np.nan,
                "no_proxy_beta_pp": round(b_np, 3) if np.isfinite(b_np) else np.nan,
                "no_proxy_t": round(t_np, 2) if np.isfinite(t_np) else np.nan,
            })
    return rows


def run_factor_correlations(strat: str, df: pd.DataFrame, atom_cols: list[str]) -> list[dict[str, Any]]:
    rows = []
    y_old = df["old_sw2_leader_180"].to_numpy(float)
    y_3b = df["old_3b_180"].to_numpy(float)
    y_20w = df["old_20cm_wave_180"].to_numpy(float)
    y_zt60 = df["prior_zt60_ge1"].to_numpy(float)
    ret = df["net_ret_080"].to_numpy(float) * 100.0
    for col in sorted(set(atom_cols + ["s45_score", "close_vs_high120", "margin_elig_pit"])):
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        if np.sum(np.isfinite(x)) < 15:
            continue
        m_o = float(np.nanmean(x[y_old == 1])) if (y_old == 1).any() else np.nan
        m_f = float(np.nanmean(x[y_old == 0])) if (y_old == 0).any() else np.nan
        rows.append({
            "strategy": strat, "factor": col,
            "corr_p_old_sw2": round(pearson_corr(x, y_old), 4),
            "corr_s_old_sw2": round(spearman_corr(x, y_old), 4),
            "corr_p_old_3b": round(pearson_corr(x, y_3b), 4),
            "corr_p_old_20wave": round(pearson_corr(x, y_20w), 4),
            "corr_p_prior_zt60": round(pearson_corr(x, y_zt60), 4),
            "corr_p_ret80": round(pearson_corr(x, ret), 4),
            "mean_when_old_sw2": round(m_o, 4) if np.isfinite(m_o) else np.nan,
            "mean_when_fresh": round(m_f, 4) if np.isfinite(m_f) else np.nan,
            "diff_old_minus_fresh": round(m_o - m_f, 4) if (np.isfinite(m_o) and np.isfinite(m_f)) else np.nan,
        })
    return rows


def main() -> None:
    data = pickle.load(open(CACHE_DIR / "all_8strats_raw.pkl", "rb"))
    specs = prepare_strategy_frames(data)
    res_rows, cor_rows = [], []
    for strat, df, old_cols, meta in specs:
        for oc in old_cols:
            res_rows.extend(run_ols_suite(strat, df, oc))
        cor_rows.extend(run_factor_correlations(strat, df, meta["atoms"]))

    res_df = pd.DataFrame(res_rows)
    cor_df = pd.DataFrame(cor_rows)
    res_df.to_csv(OUT_DIR / "partA_residualized_antimasking.csv", index=False)
    cor_df.to_csv(OUT_DIR / "partA_factor_correlations.csv", index=False)
    print(f"[Part A DONE] residualized={len(res_df)} rows, corrs={len(cor_df)} rows")
    # Print compact headline across ALL 8 strategies (ALL_BIN_CTRL + NearMiss + Passing)
    m = (
        ((~res_df["strategy"].str.startswith("20cm")) & (res_df["old_def"] == "old_sw2_leader_180"))
        | (res_df["strategy"].str.startswith("20cm") & (res_df["old_def"] == "prior_zt60_ge1"))
    ) & (res_df["subset"].isin(["ALL", "NonTech_CMC", "Tech_Mfg"])) & (res_df["score_bin"].isin(["ALL_BIN_CTRL", "NearMiss", "Passing"]))
    cols = ["strategy", "old_def", "subset", "score_bin", "n_old", "n_fresh", "ret_old_pp", "ret_fresh_pp", "resid_beta_pp", "resid_t", "resid_p"]
    print(res_df.loc[m, cols].to_string(index=False))


if __name__ == "__main__":
    main()
