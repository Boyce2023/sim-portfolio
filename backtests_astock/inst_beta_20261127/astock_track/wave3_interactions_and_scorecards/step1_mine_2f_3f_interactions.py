#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_mine_2f_3f_interactions.py
Task 1: Economic-mechanism-driven 2-factor & 3-factor nonlinear conditional interaction mining (~160 combos).
- Precomputes & caches daily percentile-rank matrices over Main_3e8 & Inst_100Y_3e8 for ~38 elite factors
- Evaluates Base*Launch, Fund*SW2, AntiCrowd*USLag, and Triple-Resonance (Fund x SW2 x PV)
- Computes Synergy = Joint_Ex - max(Single_Ex), Newey-West HAC p-values, Benjamini-Hochberg FDR q-values
- Strict IS (2021-2024), OOS (2025-2026), 5Y (2021-2026), Guardrail (2015-2020).
Peak RSS < 1.8 GB. Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, gc, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import (
    W2B_MMAP, CACHE_DIR, OUT_DIR,
    get_grid_meta, load_factor_2b_grid, bh_fdr, check_mem, rss_mb
)

RANK_DIR = f"{CACHE_DIR}/ranks_main"
os.makedirs(RANK_DIR, exist_ok=True)

# ~38 curated orthogonal elite factors across Wave 2A, Module 1C, Wave 2B, and SW2 Sector
ELITE_FACTORS = {
    # Wave 2A Group A (Base Gate)
    "f8_neg_ivol_60d": "W2A_Base",
    "f4_sweet_700e": "W2A_Base",
    "f4_sweet_200e": "W2A_Base",
    "f2_no_climax_ratio_120d": "W2A_Base",
    "f3_range_contraction_120d": "W2A_Base",
    "f6_ma_tight_std_5_10_20": "W2A_Base",
    "f2_obv_px_div_60d": "W2A_Base",
    "f3_vcp_3stage": "W2A_Base",
    "f7_chip_conc_250d": "W2A_Base",
    # Wave 2A Group B (Launch / Diffusion)
    "f9_l2_diffusion_lag_40d": "W2A_Launch",
    "f9_l2_diffusion_lag_20d": "W2A_Launch",
    "f10_l2_lead_x_follow_10": "W2A_Launch",
    "f2_no_climax_ratio_20d": "W2A_Launch",
    "f3_range_contraction_20d": "W2A_Launch",
    "f2_ret_vol_corr_20d": "W2A_Launch",
    "f2_ret_vol_corr_10d": "W2A_Launch",
    "f9_l2_leader_ret_40d": "W2A_Launch",
    "f10_wave2_ma30_dry_combo": "W2A_Launch",
    # Module 1C & Wave 2B (Fundamentals, Valuation, Quality, Preannounce, Margin)
    "f3_bp_pit": "Fund_Val",
    "f3_cheap_pb_roe_resid": "Fund_Val",
    "f3_gp_yield_pct_3y": "Fund_Val",
    "f3_rev_vs_ps_scissor_a03": "Fund_Val",
    "f3_pick_cheap_ps_resid": "Fund_Val",
    "f3_ocfp_ttm": "Fund_Val",
    "f1_rev_yoy_chg_ytd": "Fund_Growth",
    "f1_rev_q_vs_ttm_accel": "Fund_Growth",
    "f1_dbl_inflect_streak": "Fund_Growth",
    "f1_cl_qoq": "Fund_3Stmt",
    "f1_cl_yoy": "Fund_3Stmt",
    "f1_fcf_to_rev_ttm": "Fund_3Stmt",
    "f2_ocf_ttm_to_np_ttm": "Fund_Qual",
    "f2_pick_peer_washout_52w": "Fund_Qual",
    "f4_pre_implied_ep_a12": "Preann",
    "f4_rzye_to_amt20": "Margin",
    # US Supply Chain Mapping & Anti-Crowding
    "f5_us_lag_scissor_20d": "US_Map",
    "f5_us_lag_scissor_60d": "US_Map",
    "f5_ai_optic_ex20_x_ai": "US_Map",
    "f5_cloud4_capex_yoy_x_lag": "US_Map",
    "f6_anti_crowd_hp": "AntiCrowd",
    "f6_anti_crowd_cnt_qoq": "AntiCrowd",
    # SW2 Small-Beta Sector Signals
    "sw2_sector_score": "SW2_Sector",
    "f6_sw2_combo_x_lag20": "SW2_Sector",
    "f6_sw2_combo_x_stock_peg": "SW2_Sector",
}


def load_or_build_rank_mat(name: str, meta: dict, main_mask: np.ndarray) -> np.ndarray:
    """Compute/load daily percentile rank in (0, 1] over Main_3e8 universe (cached float32)."""
    out_p = f"{RANK_DIR}/{name}.npy"
    if os.path.exists(out_p):
        return np.load(out_p, mmap_mode="r")

    if name == "sw2_sector_score":
        raw = np.load(f"{CACHE_DIR}/sw2_sector_score.npy").astype(np.float32)
    elif name == "f6_anti_crowd_cnt_qoq":
        # Prefer Wave 2B f3_fund_cnt_qoq_raw negated or 1C f6_anti_crowd_cnt_qoq
        raw = load_factor_2b_grid("f6_anti_crowd_cnt_qoq", meta)
    else:
        raw = load_factor_2b_grid(name, meta)

    T_e, N = raw.shape
    rk = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        cols = np.flatnonzero(main_mask[t] & np.isfinite(raw[t]))
        k = len(cols)
        if k >= 15:
            rk[t, cols] = (rankdata(raw[t, cols], method="average") / float(k)).astype(np.float32)
    np.save(out_p, rk)
    del raw, rk
    return np.load(out_p, mmap_mode="r")


def prepare_all_ranks(meta: dict, main_mask: np.ndarray) -> dict[str, str]:
    t0 = time.time()
    paths = {}
    for fn in ELITE_FACTORS:
        _ = load_or_build_rank_mat(fn, meta, main_mask)
        paths[fn] = f"{RANK_DIR}/{fn}.npy"
    gc.collect()
    check_mem("prepare_all_ranks")
    print(f"[step1] Prepared {len(paths)} rank matrices in {time.time()-t0:.1f}s", flush=True)
    return paths


def build_pool_cache(pool_mask: np.ndarray, rf20: np.ndarray, rf40: np.ndarray, csi20: np.ndarray, csi40: np.ndarray):
    T_e = pool_mask.shape[0]
    cache = []
    for t in range(T_e):
        cols = np.flatnonzero(pool_mask[t])
        if len(cols) < 15:
            continue
        y20 = rf20[t, cols].astype(np.float64)
        y40 = rf40[t, cols].astype(np.float64)
        v20 = np.isfinite(y20)
        v40 = np.isfinite(y40)
        d = {"t": t, "cols": cols}
        if v20.sum() >= 15:
            yv = y20[v20]
            ry = rankdata(yv, method="average")
            ry -= ry.mean()
            nrm = np.linalg.norm(ry)
            if nrm > 1e-9:
                d[20] = (v20, yv.astype(np.float32), (ry / nrm).astype(np.float32), float(yv.mean()), float(csi20[t]))
        if v40.sum() >= 15:
            yv = y40[v40]
            ry = rankdata(yv, method="average")
            ry -= ry.mean()
            nrm = np.linalg.norm(ry)
            if nrm > 1e-9:
                d[40] = (v40, yv.astype(np.float32), (ry / nrm).astype(np.float32), float(yv.mean()), float(csi40[t]))
        if 20 in d or 40 in d:
            cache.append(d)
    return cache


def eval_score_on_cache(score_mat: np.ndarray, cache: list, T_e: int) -> dict:
    """Fast daily RankIC, Top5% Excess vs Pool EW, and Top10 Excess vs CSI300 on H=20 & H=40."""
    out = {}
    for H in (20, 40):
        out[H] = {
            "ic": np.full(T_e, np.nan, dtype=np.float32),
            "t5_ew": np.full(T_e, np.nan, dtype=np.float32),
            "t10_300": np.full(T_e, np.nan, dtype=np.float32),
        }

    for item in cache:
        t = item["t"]
        cols = item["cols"]
        x_raw = score_mat[t, cols]
        for H in (20, 40):
            if H not in item:
                continue
            v, yv, ry_u, ym, csi_r = item[H]
            x = x_raw if v.all() else x_raw[v]
            fin = np.isfinite(x)
            nf = int(fin.sum())
            if nf < 15:
                continue
            if nf == len(x):
                rx = rankdata(x, method="average")
                rx_c = rx - rx.mean()
                nx = np.linalg.norm(rx_c)
                if nx > 1e-9:
                    out[H]["ic"][t] = float((rx_c / nx) @ ry_u)
                k5 = max(2, int(np.ceil(nf * 0.05)))
                top5_idx = np.argpartition(x, -k5)[-k5:]
                out[H]["t5_ew"][t] = float(yv[top5_idx].mean() - ym)
                k10 = min(10, max(2, nf // 10))
                top10_idx = np.argpartition(x, -k10)[-k10:]
                if np.isfinite(csi_r):
                    out[H]["t10_300"][t] = float(yv[top10_idx].mean() - csi_r)
            else:
                xv = x[fin]
                yvv = yv[fin]
                rx = rankdata(xv, method="average")
                rx_c = rx - rx.mean()
                ry2 = rankdata(yvv, method="average")
                ry2 -= ry2.mean()
                nx, ny = np.linalg.norm(rx_c), np.linalg.norm(ry2)
                if nx > 1e-9 and ny > 1e-9:
                    out[H]["ic"][t] = float((rx_c @ ry2) / (nx * ny))
                k5 = max(2, int(np.ceil(nf * 0.05)))
                top5_idx = np.argpartition(xv, -k5)[-k5:]
                out[H]["t5_ew"][t] = float(yvv[top5_idx].mean() - float(yvv.mean()))
                k10 = min(10, max(2, nf // 10))
                top10_idx = np.argpartition(xv, -k10)[-k10:]
                if np.isfinite(csi_r):
                    out[H]["t10_300"][t] = float(yvv[top10_idx].mean() - csi_r)
    return out


def nw_hac_pval_1sided(diff: np.ndarray, max_lag: int = 15) -> tuple[float, float]:
    """Newey-West HAC t-stat and 1-sided p-value (H1: mean(diff) > 0)."""
    v = diff[np.isfinite(diff)].astype(np.float64)
    n = len(v)
    if n < 30:
        return np.nan, np.nan
    mu = float(v.mean())
    e = v - mu
    s0 = float(np.dot(e, e) / n)
    var_nw = s0
    for L in range(1, min(max_lag, n // 4) + 1):
        w = 1.0 - L / (max_lag + 1.0)
        cov = float(np.dot(e[L:], e[:-L]) / n)
        var_nw += 2.0 * w * cov
    se = np.sqrt(max(var_nw, 1e-12) / n)
    t_stat = mu / se
    p_val = float(1.0 - norm.cdf(t_stat))
    return float(t_stat), p_val


def build_interaction_specs() -> list[dict]:
    """Curated ~160 high-SNR economically-motivated 2-factor & 3-factor nonlinear hypotheses."""
    specs = []

    def add2(mech, op, a, b, label=None):
        nm = label or f"{mech}__{op}__{a}__X__{b}"
        specs.append({"name": nm, "mechanism": mech, "op": op, "factors": (a, b)})

    def add3(mech, op, a, b, c, label=None):
        nm = label or f"{mech}__{op}__{a}__X__{b}__X__{c}"
        specs.append({"name": nm, "mechanism": mech, "op": op, "factors": (a, b, c)})

    # M1: Wave 2A Base Gate x Wave 2A Launch Trigger (2F) - 36 combinations
    bases_pv = ["f8_neg_ivol_60d", "f4_sweet_700e", "f2_no_climax_ratio_120d",
                "f3_range_contraction_120d", "f6_ma_tight_std_5_10_20", "f7_chip_conc_250d"]
    launch_pv = ["f9_l2_diffusion_lag_40d", "f10_l2_lead_x_follow_10", "f2_ret_vol_corr_20d",
                 "f3_range_contraction_20d", "f10_wave2_ma30_dry_combo", "f9_l2_leader_ret_40d"]
    for a in bases_pv:
        for b in launch_pv:
            add2("M1_PV_BaseXLaunch", "prod", a, b)
    # Plus gated top pairs
    for a, b in [
        ("f8_neg_ivol_60d", "f9_l2_diffusion_lag_40d"),
        ("f2_no_climax_ratio_120d", "f10_l2_lead_x_follow_10"),
        ("f4_sweet_700e", "f2_ret_vol_corr_20d"),
        ("f3_range_contraction_120d", "f10_wave2_ma30_dry_combo"),
        ("f7_chip_conc_250d", "f9_l2_diffusion_lag_40d"),
        ("f6_ma_tight_std_5_10_20", "f2_ret_vol_corr_20d"),
    ]:
        add2("M1_PV_Gate50", "gate50", a, b)

    # M2: Fundamental/Valuation Base x SW2 Small-Beta Sector / Diffusion (2F) - 36 combinations
    fund_anchors = ["f3_gp_yield_pct_3y", "f3_rev_vs_ps_scissor_a03", "f3_bp_pit", "f3_cheap_pb_roe_resid",
                    "f1_cl_qoq", "f1_rev_yoy_chg_ytd", "f1_dbl_inflect_streak", "f2_ocf_ttm_to_np_ttm",
                    "f4_pre_implied_ep_a12"]
    sec_triggers = ["sw2_sector_score", "f9_l2_diffusion_lag_40d", "f10_l2_lead_x_follow_10", "f6_sw2_combo_x_lag20"]
    for a in fund_anchors:
        for b in sec_triggers:
            add2("M2_FundXSubBeta", "prod", a, b)
    for a in ["f3_gp_yield_pct_3y", "f3_rev_vs_ps_scissor_a03", "f1_cl_qoq", "f1_rev_yoy_chg_ytd"]:
        add2("M2_FundGate50XSW2", "gate50", a, "sw2_sector_score")

    # M3: Anti-Crowding x US Supply Chain Mapping Scissor (2F & 3F) - 24 combinations
    us_facs = ["f5_us_lag_scissor_20d", "f5_us_lag_scissor_60d", "f5_ai_optic_ex20_x_ai", "f5_cloud4_capex_yoy_x_lag"]
    anti_facs = ["f6_anti_crowd_hp", "f6_anti_crowd_cnt_qoq", "f4_rzye_to_amt20"]
    for u in us_facs:
        for ac in anti_facs:
            add2("M3_AntiCrowdXUS", "prod", ac, u)
    for u in ["f5_us_lag_scissor_20d", "f5_ai_optic_ex20_x_ai"]:
        for ac in ["f6_anti_crowd_hp", "f6_anti_crowd_cnt_qoq"]:
            for pv in ["f2_ret_vol_corr_20d", "f8_neg_ivol_60d", "f9_l2_diffusion_lag_40d"]:
                add3("M3_AntiCrowdXUSXPV", "prod3", ac, u, pv)

    # M4: Triple Resonance (Fundamental x Sub-Beta Sector x Non-Climax/PV Launch) (3F) - 42 triplets
    triplets = [
        ("f3_gp_yield_pct_3y", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f3_gp_yield_pct_3y", "sw2_sector_score", "f2_no_climax_ratio_120d"),
        ("f3_gp_yield_pct_3y", "sw2_sector_score", "f4_sweet_700e"),
        ("f3_gp_yield_pct_3y", "f9_l2_diffusion_lag_40d", "f8_neg_ivol_60d"),
        ("f3_gp_yield_pct_3y", "f10_l2_lead_x_follow_10", "f2_no_climax_ratio_120d"),
        ("f3_rev_vs_ps_scissor_a03", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f3_rev_vs_ps_scissor_a03", "sw2_sector_score", "f2_ret_vol_corr_20d"),
        ("f3_rev_vs_ps_scissor_a03", "sw2_sector_score", "f2_no_climax_ratio_120d"),
        ("f3_rev_vs_ps_scissor_a03", "f9_l2_diffusion_lag_40d", "f4_sweet_700e"),
        ("f3_rev_vs_ps_scissor_a03", "f6_sw2_combo_x_lag20", "f8_neg_ivol_60d"),
        ("f3_bp_pit", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f3_bp_pit", "sw2_sector_score", "f2_ret_vol_corr_20d"),
        ("f3_bp_pit", "f9_l2_diffusion_lag_40d", "f2_no_climax_ratio_120d"),
        ("f3_cheap_pb_roe_resid", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f3_cheap_pb_roe_resid", "f10_l2_lead_x_follow_10", "f4_sweet_700e"),
        ("f1_cl_qoq", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f1_cl_qoq", "sw2_sector_score", "f2_no_climax_ratio_120d"),
        ("f1_cl_qoq", "f9_l2_diffusion_lag_40d", "f4_sweet_700e"),
        ("f1_cl_qoq", "f10_l2_lead_x_follow_10", "f8_neg_ivol_60d"),
        ("f1_rev_yoy_chg_ytd", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f1_rev_yoy_chg_ytd", "sw2_sector_score", "f2_no_climax_ratio_120d"),
        ("f1_rev_yoy_chg_ytd", "f9_l2_diffusion_lag_40d", "f4_sweet_700e"),
        ("f1_rev_yoy_chg_ytd", "f9_l2_diffusion_lag_40d", "f3_range_contraction_120d"),
        ("f1_dbl_inflect_streak", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f1_dbl_inflect_streak", "f6_sw2_combo_x_lag20", "f2_no_climax_ratio_120d"),
        ("f2_ocf_ttm_to_np_ttm", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f2_ocf_ttm_to_np_ttm", "f9_l2_diffusion_lag_40d", "f6_ma_tight_std_5_10_20"),
        ("f4_pre_implied_ep_a12", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f4_pre_implied_ep_a12", "sw2_sector_score", "f2_no_climax_ratio_120d"),
        ("f5_us_lag_scissor_20d", "sw2_sector_score", "f8_neg_ivol_60d"),
        ("f5_us_lag_scissor_20d", "sw2_sector_score", "f2_no_climax_ratio_120d"),
        ("f5_us_lag_scissor_20d", "sw2_sector_score", "f4_sweet_700e"),
        ("f5_us_lag_scissor_20d", "f9_l2_diffusion_lag_40d", "f8_neg_ivol_60d"),
        ("f5_us_lag_scissor_20d", "f10_l2_lead_x_follow_10", "f4_sweet_700e"),
        ("f3_gp_yield_pct_3y", "f5_us_lag_scissor_20d", "f8_neg_ivol_60d"),
        ("f3_rev_vs_ps_scissor_a03", "f5_us_lag_scissor_20d", "f2_no_climax_ratio_120d"),
        ("f1_cl_qoq", "f5_us_lag_scissor_20d", "f8_neg_ivol_60d"),
        ("f3_gp_yield_pct_3y", "f4_rzye_to_amt20", "f8_neg_ivol_60d"),
        ("f3_rev_vs_ps_scissor_a03", "f4_rzye_to_amt20", "f10_wave2_ma30_dry_combo"),
        ("f1_cl_qoq", "f4_rzye_to_amt20", "f10_wave2_ma30_dry_combo"),
    ]
    for a, b, c in triplets:
        add3("M4_TripleResonance", "prod3", a, b, c)

    # Also test Two-Stage Gate3 (Fund>=0.50 & SW2>=0.60 -> PV) on top 8 triplets
    for a, b, c in triplets[:8]:
        add3("M4_Gate3_50_60", "gate3", a, b, c)

    # M5: Valuation/Quality x Wave2 Pullback / Margin Anchor (2F) - 12 combos
    for a in ["f3_gp_yield_pct_3y", "f3_rev_vs_ps_scissor_a03", "f3_bp_pit", "f1_cl_qoq", "f5_us_lag_scissor_20d", "f4_rzye_to_amt20"]:
        add2("M5_Wave2_Pullback", "prod", a, "f10_wave2_ma30_dry_combo")
        add2("M5_Quality_Margin", "prod", a, "f7_chip_conc_250d")

    return specs


def main():
    t0 = time.time()
    meta = get_grid_meta()
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    d_ev = meta["dates_ev"]
    reg_df = meta["reg_df"]

    m_5y = (d_ev >= "2021-01-01") & (d_ev <= "2026-11-26")
    m_is = (d_ev >= "2021-01-01") & (d_ev <= "2024-12-31")
    m_oos = (d_ev >= "2025-01-01") & (d_ev <= "2026-11-26")
    m_1520 = (d_ev >= "2015-01-05") & (d_ev <= "2020-12-31")
    m_beta = reg_df["is_beta_on"].fillna(0).to_numpy() == 1

    buy = np.load(f"{W2B_MMAP}/raw/buyable_T1.npy")[i0:]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy")[i0:]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy")[i0:]
    main_pool = buy & (amt20 >= 3e8)
    inst_pool = buy & (amt20 >= 3e8) & (fmv >= 100.0)
    del buy, amt20, fmv
    gc.collect()

    rank_paths = prepare_all_ranks(meta, main_pool)

    rf20 = np.load(f"{W2B_MMAP}/raw/ret_fwd_20.npy", mmap_mode="r")[i0:]
    rf40 = np.load(f"{W2B_MMAP}/raw/ret_fwd_40.npy", mmap_mode="r")[i0:]
    bm = np.load(f"{CACHE_DIR}/benchmarks.npz")
    csi20, csi40 = bm["csi300_fwd_20"], bm["csi300_fwd_40"]

    cache_inst = build_pool_cache(inst_pool, rf20, rf40, csi20, csi40)
    cache_main = build_pool_cache(main_pool, rf20, rf40, csi20, csi40)
    del inst_pool, main_pool
    gc.collect()
    check_mem("built caches")

    # 1. Evaluate all constituent single factors first
    print(f"[step1] Evaluating {len(ELITE_FACTORS)} single constituents...", flush=True)
    single_res_inst = {}
    single_res_main = {}
    for fn in ELITE_FACTORS:
        rmat = np.load(rank_paths[fn], mmap_mode="r")
        single_res_inst[fn] = eval_score_on_cache(rmat, cache_inst, T_e)
        single_res_main[fn] = eval_score_on_cache(rmat, cache_main, T_e)
        del rmat
    gc.collect()

    # 2. Evaluate ~160 nonlinear interactions
    specs = build_interaction_specs()
    print(f"[step1] Evaluating {len(specs)} nonlinear 2F/3F interactions...", flush=True)
    rows = []
    for idx, sp in enumerate(specs):
        nm, mech, op, facs = sp["name"], sp["mechanism"], sp["op"], sp["factors"]
        mats = [np.load(rank_paths[f], mmap_mode="r") for f in facs]
        if op == "prod":
            score = (mats[0] * mats[1]).astype(np.float32)
        elif op == "gate50":
            # Conditional gate: factor A >= 0.50 required, ranked by factor B (with small bonus from A)
            score = np.where(mats[0] >= 0.50, mats[1] + 0.25 * mats[0], np.nan).astype(np.float32)
        elif op == "prod3":
            score = (mats[0] * mats[1] * mats[2]).astype(np.float32)
        elif op == "gate3":
            score = np.where((mats[0] >= 0.50) & (mats[1] >= 0.60), mats[2] + 0.15 * mats[0] + 0.15 * mats[1], np.nan).astype(np.float32)
        else:
            raise ValueError(op)
        for m in mats:
            del m

        ri = eval_score_on_cache(score, cache_inst, T_e)
        rm = eval_score_on_cache(score, cache_main, T_e)
        del score

        # Compute Synergy against best constituent at each day t for H=20 and H=40
        rec = {
            "interaction_id": nm,
            "mechanism": mech,
            "op": op,
            "n_factors": len(facs),
            "factors": " x ".join(facs),
        }
        for pool_tag, r_joint, r_sing in [("Inst", ri, single_res_inst), ("Main", rm, single_res_main)]:
            for H in (20, 40):
                j_ic = r_joint[H]["ic"]
                j_t5 = r_joint[H]["t5_ew"]
                j_t10 = r_joint[H]["t10_300"]

                # Best single on 5Y determines reference max constituent (no daily hindsight cherry-pick!)
                best_fn_t5 = max(facs, key=lambda f: float(np.nanmean(r_sing[f][H]["t5_ew"][m_5y])))
                best_fn_ic = max(facs, key=lambda f: float(np.nanmean(r_sing[f][H]["ic"][m_5y])))
                best_fn_t10 = max(facs, key=lambda f: float(np.nanmean(r_sing[f][H]["t10_300"][m_5y])))

                s_t5_best = r_sing[best_fn_t5][H]["t5_ew"]
                s_t10_best = r_sing[best_fn_t10][H]["t10_300"]

                for era_k, em in [("5Y", m_5y), ("5YB", m_5y & m_beta), ("IS", m_is), ("OOS", m_oos), ("15_20", m_1520)]:
                    ic_j = float(np.nanmean(j_ic[em]))
                    ic_max_s = max(float(np.nanmean(r_sing[f][H]["ic"][em])) for f in facs)
                    t5_j = float(np.nanmean(j_t5[em])) * 100.0
                    t5_max_s = max(float(np.nanmean(r_sing[f][H]["t5_ew"][em])) for f in facs) * 100.0
                    t10_j = float(np.nanmean(j_t10[em])) * 100.0
                    t10_max_s = max(float(np.nanmean(r_sing[f][H]["t10_300"][em])) for f in facs) * 100.0

                    rec[f"{pool_tag}_H{H}_{era_k}_IC"] = round(ic_j, 4)
                    rec[f"{pool_tag}_H{H}_{era_k}_SynIC"] = round(ic_j - ic_max_s, 4)
                    rec[f"{pool_tag}_H{H}_{era_k}_Top5Ex_pct"] = round(t5_j, 3)
                    rec[f"{pool_tag}_H{H}_{era_k}_SynTop5_pct"] = round(t5_j - t5_max_s, 3)
                    rec[f"{pool_tag}_H{H}_{era_k}_Top10Ex300_pct"] = round(t10_j, 3)
                    rec[f"{pool_tag}_H{H}_{era_k}_SynTop10_pct"] = round(t10_j - t10_max_s, 3)

                # Newey-West t-stat & p-val for 5Y Top5Ex Synergy vs best constituent
                if pool_tag == "Inst":
                    diff_5y = (j_t5[m_5y] - s_t5_best[m_5y])
                    ts, pv = nw_hac_pval_1sided(diff_5y, max_lag=15)
                    rec[f"Inst_H{H}_5Y_SynTop5_tstat"] = round(ts, 2) if np.isfinite(ts) else np.nan
                    rec[f"Inst_H{H}_5Y_SynTop5_pval"] = pv
                    # Also raw Top5Ex > 0 t-stat
                    _, pv_raw = nw_hac_pval_1sided(j_t5[m_5y], max_lag=15)
                    rec[f"Inst_H{H}_5Y_Top5Ex_pval"] = pv_raw
                    # Top10 synergy pval
                    diff10 = (j_t10[m_5y] - s_t10_best[m_5y])
                    ts10, pv10 = nw_hac_pval_1sided(diff10, max_lag=15)
                    rec[f"Inst_H{H}_5Y_SynTop10_tstat"] = round(ts10, 2) if np.isfinite(ts10) else np.nan
                    rec[f"Inst_H{H}_5Y_SynTop10_pval"] = pv10

        rows.append(rec)
        if (idx + 1) % 30 == 0 or (idx + 1) == len(specs):
            gc.collect()
            print(f"  [{idx+1}/{len(specs)}] RSS={rss_mb():.1f}MB", flush=True)

    df = pd.DataFrame(rows)
    for col_p, col_q in [
        ("Inst_H20_5Y_SynTop5_pval", "Inst_H20_5Y_SynTop5_bh_q"),
        ("Inst_H40_5Y_SynTop5_pval", "Inst_H40_5Y_SynTop5_bh_q"),
        ("Inst_H20_5Y_SynTop10_pval", "Inst_H20_5Y_SynTop10_bh_q"),
        ("Inst_H40_5Y_SynTop10_pval", "Inst_H40_5Y_SynTop10_bh_q"),
    ]:
        df[col_q] = bh_fdr(df[col_p].to_numpy())

    # Composite Synergy Score combining H20 & H40 IS+OOS synergy
    df["dual_oos_synergy_pass"] = (
        (
            ((df["Inst_H20_5Y_SynTop5_bh_q"] < 0.10) & (df["Inst_H20_IS_SynTop5_pct"] > 0.05) & (df["Inst_H20_OOS_SynTop5_pct"] > 0.05))
            | ((df["Inst_H40_5Y_SynTop5_bh_q"] < 0.10) & (df["Inst_H40_IS_SynTop5_pct"] > 0.10) & (df["Inst_H40_OOS_SynTop5_pct"] > 0.10))
        )
        & (df["Inst_H20_15_20_Top5Ex_pct"] > -0.20)
    )

    df["syn_rank_score"] = (
        df["Inst_H20_5Y_SynTop5_pct"].fillna(0)
        + 0.7 * df["Inst_H40_5Y_SynTop5_pct"].fillna(0)
        + 0.5 * df["Inst_H20_OOS_SynTop5_pct"].fillna(0)
        + 0.3 * df["Inst_H40_OOS_SynTop5_pct"].fillna(0)
    )
    df = df.sort_values("syn_rank_score", ascending=False).reset_index(drop=True)
    out_csv = f"{OUT_DIR}/wave3_interaction_top_synergies.csv"
    df.to_csv(out_csv, index=False)

    # Also save single-factor baseline reference table
    s_rows = []
    for fn, grp in ELITE_FACTORS.items():
        r = {"factor": fn, "group": grp}
        for H in (20, 40):
            for era_k, em in [("5Y", m_5y), ("IS", m_is), ("OOS", m_oos), ("15_20", m_1520)]:
                r[f"Inst_H{H}_{era_k}_IC"] = round(float(np.nanmean(single_res_inst[fn][H]["ic"][em])), 4)
                r[f"Inst_H{H}_{era_k}_Top5Ex_pct"] = round(float(np.nanmean(single_res_inst[fn][H]["t5_ew"][em])) * 100.0, 3)
                r[f"Inst_H{H}_{era_k}_Top10Ex300_pct"] = round(float(np.nanmean(single_res_inst[fn][H]["t10_300"][em])) * 100.0, 3)
        s_rows.append(r)
    pd.DataFrame(s_rows).sort_values("Inst_H20_5Y_Top5Ex_pct", ascending=False).to_csv(
        f"{OUT_DIR}/wave3_single_factor_baseline.csv", index=False
    )

    print(f"\n[step1 DONE] Evaluated {len(df)} interactions in {time.time()-t0:.1f}s | BH-pass dual IS+OOS count = {int(df['dual_oos_synergy_pass'].sum())}")
    print("\n=== TOP 18 NONLINEAR 2F/3F INTERACTIONS BY SYNERGY ===")
    cols_p = [
        "interaction_id", "n_factors",
        "Inst_H20_5Y_Top5Ex_pct", "Inst_H20_5Y_SynTop5_pct", "Inst_H20_IS_SynTop5_pct", "Inst_H20_OOS_SynTop5_pct", "Inst_H20_5Y_SynTop5_bh_q",
        "Inst_H40_5Y_Top5Ex_pct", "Inst_H40_5Y_SynTop5_pct", "Inst_H40_OOS_SynTop5_pct", "Inst_H40_5Y_SynTop5_bh_q",
        "Inst_H20_15_20_Top5Ex_pct",
    ]
    print(df.head(18)[cols_p].to_string(index=False))
    check_mem("step1 end")


if __name__ == "__main__":
    main()
