#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5_ortho_design.py — Round 5: Vector Correlation Clustering (|r| <= 0.55),
IS Out-of-Fold Ridge Vector Projection vs Expert Orthogonal Scorecard (W3_VecPro).
STRICT LOCK: IS ONLY (2020-08-24 .. 2023-12-31)! Zero VAL, Zero VAULT.
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"

# Exclude features with T+1 lookahead (for EOD scoring) or 2024-2025 schema discontinuity (gb_read/gb_cmt)
EXCLUDE_FROM_EOD = {"alt_gb_read_cs_pct", "alt_gb_cmt_ratio", "d7_gb_3d", "d7_gb_pre15_t", "d7_xq_vs_gb_3d"}


def _eval_bins_is(df_sub: pd.DataFrame, sc_col: str, ret_col: str, bps: int = 30) -> list[dict[str, Any]]:
    c = bps / 10000.0
    qs = np.nanpercentile(df_sub[sc_col].to_numpy(float), [0, 20, 40, 60, 80, 90, 95, 100])
    # Also fixed 0-100 bins if score is 0-100
    rows = []
    for i in range(len(qs) - 1):
        lo, hi = qs[i], qs[i + 1]
        if i == len(qs) - 2:
            m = (df_sub[sc_col] >= lo) & (df_sub[sc_col] <= hi + 1e-9)
        else:
            m = (df_sub[sc_col] >= lo) & (df_sub[sc_col] < hi)
        g = df_sub[m].dropna(subset=[ret_col])
        if len(g) == 0:
            continue
        nr = (1.0 + g[ret_col].to_numpy(float)) * (1.0 - c) - 1.0
        rows.append({
            "q_bin": f"P{int([0,20,40,60,80,90,95][i])}-{int([20,40,60,80,90,95,100][i])}",
            "n": int(len(nr)),
            "mean_pct": round(float(nr.mean() * 100), 2),
            "med_pct": round(float(np.median(nr) * 100), 2),
            "wr_pct": round(float((nr > 0).mean() * 100), 1),
        })
    return rows


def compute_w3_18f_vecpro(df: pd.DataFrame, p: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Expert 18-Factor Cross-Strategy Orthogonal Scorecard (Base = 32, clipped [0, 100]).
    Integrates:
      - Core E2 Wave-2 structure (Dry volume, Headroom release, LSH, Thrust/CLV, Margin, Market ZB, SW2, No-Lhasa, Neg-Earn)
      - D17 Nonlinear Bell Sweet Spot: vec_bell_turn_4p5 (avoids both dead illiquidity & overheated turnover!)
      - D10 V3.3 Golden Filters: v33_clx_mine (-12), v33_dsh120 washout pit, v33_pos180 top exhaustion penalty
      - D15 Anti-Drift Alt Data: alt_xq_crowd_trap (-12), alt_xq_vs_gb_cs_diff, alt_news_5d_cs_pct (-5), alt_cn_net_catalyst (+4)
      - D11 RD051 Self-Memory: rd51_hist_zt_lb_rate (serial monster penalty / fresh face bonus)
      - D12 8-Strat LHB Mines: cs_3to4_day_surf_yz + cs_4to5_quant_sell (-6)
      - D14 Policy/Style: rd35_l1_smb_20d + rd49_r_union
    """
    prm = p or {}
    m_vpk = prm.get("vpk", 1.0)
    m_hr = prm.get("hr10", 1.0)
    m_zb = prm.get("zb", 1.0)
    m_lsh = prm.get("lsh", 1.0)

    def col(nm: str, dflt: float = 0.0) -> np.ndarray:
        return np.nan_to_num(df[nm].to_numpy(dtype=np.float64), nan=dflt) if nm in df.columns else np.full(len(df), dflt)

    # 1. Bell Turnover Sweet Spot (replaces raw <5% linear!)
    turn = col("d6_turn_pct_t", 6.0)
    f01 = np.where((turn >= 2.2) & (turn <= 7.5), 14.0, np.where((turn > 7.5) & (turn <= 10.5), 7.0, np.where(turn < 2.2, 4.0, np.where(turn >= 16.0, -14.0, 0.0))))

    # 2. Dry Volume vs Peak
    vpk = col("d2_vol_ratio_pk", 0.35)
    f02 = np.where(vpk < 0.25 * m_vpk, 10.0, np.where(vpk < 0.40 * m_vpk, 5.0, np.where(vpk >= 0.70 * m_vpk, -10.0, 0.0)))

    # 3. Distance from MA20 + V3.3 Pos180 anti-top
    dma20 = col("d2_dist_ma20", 0.05)
    pos180 = col("v33_pos180", 0.5)
    f03 = np.where(dma20 <= 0.05, 6.0, np.where(dma20 <= 0.12, 3.0, np.where(dma20 >= 0.25, -8.0, 0.0))) + np.where(pos180 <= 0.72, 3.0, np.where(pos180 >= 0.90, -6.0, 0.0))

    # 4. Headroom 10d Release (core load-bearing wall)
    min_h10, h10 = col("d5_min_hr10_wave", 0.2), col("d5_hr10_t", 0.3)
    f04 = np.where((min_h10 <= 0.18) & (h10 >= 0.30 * m_hr), 14.0, np.where((min_h10 <= 0.28) & (h10 >= 0.20 * m_hr), 8.0, np.where(min_h10 > 0.50, -10.0, 0.0)))

    # 5. Re-ignition Thrust + CLV
    r1, clv = col("d2_ret1_t", 0.0), col("d2_clv_t", 0.5)
    f05 = np.where((r1 >= 0.025) & (clv >= 0.55), 8.0, np.where((r1 >= 0.01) & (clv >= 0.50), 4.0, np.where(r1 < -0.01, -7.0, 0.0)))

    # 6. Pullback Lower Shadow Absorption
    lsh_p = col("d2_pull_lsh_mean", 0.2)
    f06 = np.where(lsh_p >= 0.33 * m_lsh, 6.0, np.where(lsh_p < 0.16 * m_lsh, -4.0, 0.0))

    # 7. V3.3 Climax Upper-Shadow Bearish Mine (-12!) + Amp contraction
    clx = col("v33_clx_mine", 0.0)
    amp = col("d2_amp_t", 0.06)
    f07 = np.where(clx > 0.5, -12.0, np.where(amp <= 0.055, 4.0, np.where(amp >= 0.10, -5.0, 0.0)))

    # 8. Margin Balance Lockup + Merged Lock10
    rz = df["d6_rzye_vs_amt"].to_numpy(float)
    f08 = np.where(np.isfinite(rz) & (rz >= 8.0), 4.0, np.where(np.isfinite(rz) & (rz < 2.0), -4.0, 0.0))

    # 9. Market Zhaban + RD35 SMB 20d Style Tailwind
    zb, mew = col("d8_mkt_zhaban_rate_t", 0.25), col("d8_mkt_ew_ret_t", 0.0)
    smb20 = col("rd35_l1_smb_20d", 0.0)
    f09 = np.where((zb <= 0.25 * m_zb) & (mew >= 0.0), 5.0, np.where((zb >= 0.38 * m_zb) | (mew <= -0.01), -8.0, 0.0)) + np.where(smb20 >= 0.02, 3.0, np.where(smb20 <= -0.04, -3.0, 0.0))

    # 10. SW2 Overheat & V3.3 Dsh120 Washout Pit
    sw2ex = col("d4_sw2_ex5_t", 0.0)
    dsh120 = col("v33_dsh120", 30.0)
    f10 = np.where(sw2ex >= 0.05, -5.0, np.where(sw2ex < 0.02, 2.0, 0.0)) + np.where((dsh120 >= 15) & (dsh120 <= 65), 3.0, 0.0)

    # 11. LHB Lhasa + 8-Strat Day-Surfer Youzi / Quant Sell Mines
    lhd, lhm = col("d3_lhb_days_eod", 0.0), col("d3_lhasa_max_eod", 0.0)
    surf, qsell = col("cs_3to4_day_surf_yz", 0.0), col("cs_4to5_quant_sell", 0.0)
    f11 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 4.0, 0.0)) + np.where((surf > 0.5) | (qsell > 0.5), -5.0, 0.0)

    # 12. Alt-Data Anti-Drift Xueqiu Crowd Trap & News Crowding vs Quiet Catalyst
    xq_trap = col("alt_xq_crowd_trap", 0.0)
    xq_gb_div = col("alt_xq_vs_gb_cs_diff", 0.0)
    news_cs = col("alt_news_5d_cs_pct", 0.5)
    cn_cat = col("alt_cn_net_catalyst", 0.0)
    f12 = np.where(xq_trap > 0.5, -12.0, np.where(xq_gb_div >= 0.35, -5.0, 0.0)) + np.where(news_cs >= 0.85, -4.0, 0.0) + np.where(cn_cat >= 1.0, 4.0, 0.0)

    # 13. RD051 Fresh Face vs Habitual Serial Boarder ("老油条" penalty)
    zt_lb = col("rd51_hist_zt_lb_rate", 0.25)
    zt_n = col("rd51_hist_zt_n", 5.0)
    f13 = np.where((zt_n <= 4) | (zt_lb <= 0.15), 4.0, np.where((zt_n >= 15) & (zt_lb >= 0.35), -6.0, 0.0))

    # 14. Earnings Pre-Loss & Top50 PM New-Face & MainOp
    epneg = col("d7_earn_pre_neg_90d", 0.0)
    pm_nf = col("cs_pm50_newface_anti_old", 0.0)
    revp = np.nan_to_num(df["d7_main_rev_pct"].to_numpy(float), nan=0.5)
    f14 = np.where(epneg > 0.5, -8.0, 0.0) + np.where(pm_nf > 0.5, 4.0, np.where(pm_nf < -0.5, -3.0, 0.0)) + np.where(revp >= 0.60, 2.0, 0.0)

    # 15. Structure (10cm) + Peak Amt + Non-Monday
    is20, pkamt, mon = col("is_20", 0.0), col("d1_pk_amt_yi", 5.0), col("cs_weekday_mon", 0.0)
    f15 = np.where(is20 == 0, 4.0, -6.0) + np.where(pkamt >= 8.0, 2.0, 0.0) + np.where(mon > 0.5, -2.0, 0.0)

    comps = [f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14, f15]
    raw_sc = 30.0 + sum(comps)
    sc = pd.Series(np.clip(raw_sc, 0.0, 100.0), index=df.index, name="sc_w3_15p_vecpro")
    comp_df = pd.DataFrame({f"c{k:02d}": c for k, c in enumerate(comps, 1)}, index=df.index)
    return sc, comp_df


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    assert df_is["date"].max() <= "2023-12-31", "IS ONLY LOCK VIOLATION"

    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]

    fa = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")

    # 1. Greedy Orthogonal Selection from 3/3 consistent Liq10 factors (|r| <= 0.55)
    print("\n=== ROUND 5: Orthogonal Vector Clustering (|r| <= 0.55) in IS ===")
    liq_m = ((df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180)).to_numpy()
    sub_liq = df_is[liq_m].copy().reset_index(drop=True)

    cand_fa = fa[(fa["liq10_yr3"] == "3/3") & (~fa["factor"].isin(EXCLUDE_FROM_EOD)) & (~fa["factor"].str.startswith("t1o_"))].copy()
    cand_fa["dual_score"] = cand_fa["liq10_ic_tp12"].abs() * 0.6 + cand_fa["liq10_ic_spl"].abs() * 0.4 + cand_fa["liq10_wr_lift_pp"].abs() * 0.005
    cand_fa = cand_fa.sort_values("dual_score", ascending=False).reset_index(drop=True)

    # Greedy correlation pruning on IS liq10 sample
    top_pool_names = cand_fa["factor"].head(160).tolist()
    X_pool = sub_liq[top_pool_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # Use rank matrix for fast Spearman correlation!
    X_rank = X_pool.rank(pct=True).to_numpy(dtype=np.float32)
    X_rank_c = X_rank - X_rank.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(X_rank_c ** 2, axis=0))
    norms = np.where(norms > 1e-9, norms, 1.0)
    X_unit = X_rank_c / norms[None, :]

    selected_ortho: list[str] = []
    selected_idx: list[int] = []
    for idx_c, nm in enumerate(top_pool_names):
        if not selected_idx:
            selected_ortho.append(nm)
            selected_idx.append(idx_c)
            continue
        corrs = np.abs(X_unit[:, idx_c] @ X_unit[:, selected_idx])
        if float(np.max(corrs)) <= 0.55:
            selected_ortho.append(nm)
            selected_idx.append(idx_c)
        if len(selected_ortho) >= 24:
            break

    print(f"Selected {len(selected_ortho)} strictly orthogonal vectors (|r| <= 0.55):")
    for nm in selected_ortho:
        row = cand_fa[cand_fa["factor"] == nm].iloc[0]
        print(f"  {nm:30s} [{row['dimension']:22s}] ic12={row['liq10_ic_tp12']:+.4f} ic_spl={row['liq10_ic_spl']:+.4f} wr_lift={row['liq10_wr_lift_pp']:+5.2f}pp mean_lift={row['liq10_mean_lift_pp']:+5.2f}pp")

    # 2. Out-of-Fold Ridge Vector Projection inside IS (2020H2+2021 / 2022 / 2023 3-fold CV!)
    X_sel = sub_liq[selected_ortho].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    # Standardize using IS training fold stats ONLY inside CV!
    y12 = (1.0 + sub_liq["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y15 = (1.0 + sub_liq["r4_X_TP15_D7STALL_ret"].to_numpy(float)) * 0.997 - 1.0
    ysp = (1.0 + sub_liq["r4_SPL716D5_ret"].to_numpy(float)) * 0.997 - 1.0
    # Dual target: continuous rank + win indicator
    y_dual = 0.45 * np.clip(y12 * 10.0, -1.5, 2.0) + 0.35 * ((y12 > 0).astype(float) - 0.45) + 0.20 * np.clip(y15 * 10.0, -1.5, 2.0)

    yr_arr = sub_liq["date"].str[:4].to_numpy()
    oof_ridge = np.zeros(len(sub_liq), dtype=np.float64)
    folds = [
        (yr_arr <= "2021", yr_arr <= "2021"),  # wait: proper CV train on other 2 folds!
    ]
    fold_masks = [yr_arr <= "2021", yr_arr == "2022", yr_arr == "2023"]
    alpha = 1500.0
    fold_betas = []
    for f_i in range(3):
        val_m = fold_masks[f_i]
        tr_m = ~val_m
        mu = np.nanmean(X_sel[tr_m], axis=0)
        sd = np.nanstd(X_sel[tr_m], axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        X_tr = np.clip(np.nan_to_num((X_sel[tr_m] - mu) / sd, nan=0.0), -3.0, 3.0)
        X_va = np.clip(np.nan_to_num((X_sel[val_m] - mu) / sd, nan=0.0), -3.0, 3.0)
        ym = np.nanmean(y_dual[tr_m])
        yt = np.nan_to_num(y_dual[tr_m] - ym, nan=0.0)
        beta = np.linalg.solve(X_tr.T @ X_tr + alpha * np.eye(X_tr.shape[1]), X_tr.T @ yt)
        oof_ridge[val_m] = X_va @ beta
        fold_betas.append(beta)

    # Full-IS Ridge weights (only for comparison, while OOF evaluates true generalization inside IS!)
    mu_all = np.nanmean(X_sel, axis=0)
    sd_all = np.where(np.nanstd(X_sel, axis=0) > 1e-8, np.nanstd(X_sel, axis=0), 1.0)
    X_all_z = np.clip(np.nan_to_num((X_sel - mu_all) / sd_all, nan=0.0), -3.0, 3.0)
    beta_is = np.linalg.solve(X_all_z.T @ X_all_z + alpha * np.eye(X_all_z.shape[1]), X_all_z.T @ np.nan_to_num(y_dual - np.nanmean(y_dual), nan=0.0))
    # Map OOF Ridge to 0-100 scale via IS linear scaling
    r_p5, r_p95 = np.percentile(oof_ridge, [5.0, 95.0])
    sub_liq["sc_ridge_oof"] = np.clip((oof_ridge - r_p5) / max(r_p95 - r_p5, 1e-9) * 60.0 + 30.0, 0.0, 100.0)

    # 3. Compute Baseline W2_14F_Pro vs New Expert Orthogonal W3_15P_VecPro
    sub_liq["sc_w2"], _ = compute_w2_14f_pro(sub_liq)
    sub_liq["sc_w3"], comp_w3 = compute_w3_18f_vecpro(sub_liq)
    w3_corr = comp_w3.corr(method="spearman").to_numpy()
    np.fill_diagonal(w3_corr, 0.0)
    max_abs_corr_w3 = float(np.nanmax(np.abs(w3_corr)))
    print(f"\nW3_15P_VecPro 15-pillar max |Spearman corr| in IS = {max_abs_corr_w3:.4f}")

    # Hybrid 50/50 Blend: W3 Expert + OOF Ridge Projection
    sub_liq["sc_hybrid_oof"] = 0.6 * sub_liq["sc_w3"] + 0.4 * sub_liq["sc_ridge_oof"]

    # Compare quantile monotonicity across models on IS Liq10cm (TP12_D5 & TP15_D7 & SPL7_16)
    print("\n=== IS Quantile Monotonicity (Liq10cm, 30 bps, TP12_D5) ===")
    mono_tbl = {}
    for nm_sc in ("sc_w2", "sc_w3", "sc_ridge_oof", "sc_hybrid_oof"):
        bins = _eval_bins_is(sub_liq, nm_sc, "r4_TP12D5_ret", bps=30)
        mono_tbl[nm_sc] = bins
        print(f"  [{nm_sc}]")
        for b in bins:
            print(f"    {b['q_bin']:8s}: n={b['n']:4d} mean={b['mean_pct']:+5.2f}% med={b['med_pct']:+5.2f}% wr={b['wr_pct']:5.1f}%")

    # Compare S1 & S2 portfolio metrics under G16 gate across thresholds & exits in IS!
    g16_m = (sub_liq["d8_mkt_ew_ret_5d"] > -0.03) & (sub_liq["d8_mkt_zhaban_rate_t"] < 0.36)
    print("\n=== IS Portfolio S1/S2 PK (G16 Gate, 30 bps) ===")
    pk_rows = []
    for sc_col, thr in [
        ("sc_w2", 85.0),
        ("sc_w3", 82.0), ("sc_w3", 85.0), ("sc_w3", 88.0),
        ("sc_ridge_oof", 82.0), ("sc_ridge_oof", 85.0), ("sc_ridge_oof", 88.0),
        ("sc_hybrid_oof", 82.0), ("sc_hybrid_oof", 85.0), ("sc_hybrid_oof", 88.0),
    ]:
        pool_t = sub_liq[g16_m & (sub_liq[sc_col] >= thr)]
        for ex_lbl, r_col, e_col in [
            ("TP15D7", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
            ("TP12D5", "r4_TP12D5_ret", "r4_TP12D5_ex"),
            ("BE715D5", "r4_BE715D5_ret", "r4_BE715D5_ex"),
            ("SPL716D5", "r4_SPL716D5_ret", "r4_SPL716D5_ex"),
        ]:
            ev = eval_d15_modern(pool_t, r_col, e_col, sc_col, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            c30 = ev["IS_20_23"]["costs"].get("30bps", {})
            s1, s2 = c30.get("s1", {}), c30.get("s2", {})
            row = {
                "model": f"{sc_col}>={int(thr)}", "exit": ex_lbl,
                "s1_n": s1.get("n", 0), "s1_wr": s1.get("wr_pct", 0), "s1_mean": s1.get("mean_pct", 0),
                "s1_med": s1.get("med_pct", 0), "s1_plr": s1.get("plr", 0), "s1_mult": s1.get("mult", 1),
                "s1_ex3": s1.get("ex3_mult", 1), "s1_mdd": s1.get("mdd_pct", 0),
                "s2_mult": s2.get("mult", 1), "s2_wr": s2.get("wr_pct", 0), "ew_wr": c30.get("ew_wr_pct", 0),
            }
            pk_rows.append(row)
            if ex_lbl in ("TP15D7", "TP12D5", "SPL716D5"):
                print(f"  {row['model']:18s} | {ex_lbl:8s} | S1: n={row['s1_n']:2d} wr={row['s1_wr']:5.1f}% mean={row['s1_mean']:+5.2f}% med={row['s1_med']:+5.2f}% plr={row['s1_plr']:4.2f} mult={row['s1_mult']:6.2f}x ex3={row['s1_ex3']:5.2f}x mdd={row['s1_mdd']:4.1f}%")

    # Save Ridge spec & ledger
    ridge_spec = {
        "features": selected_ortho,
        "mu": [round(float(x), 6) for x in mu_all],
        "sd": [round(float(x), 6) for x in sd_all],
        "beta": [round(float(x), 6) for x in beta_is],
        "r_p5": float(r_p5),
        "r_p95": float(r_p95),
        "alpha": alpha,
    }
    (CACHE_DIR / "ridge_ortho_spec_is.json").write_text(json.dumps(ridge_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 5]
    ledger["rounds"].append({
        "round": 5,
        "name": "Vector Correlation Clustering (|r|<=0.55) + W3 Expert vs OOF Ridge Projection (IS Only)",
        "n_ortho_vectors": len(selected_ortho),
        "selected_ortho_vectors": selected_ortho,
        "w3_max_abs_spearman_is": round(max_abs_corr_w3, 4),
        "monotonicity_is_tp12": mono_tbl,
        "pk_is": pk_rows,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R5 Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
