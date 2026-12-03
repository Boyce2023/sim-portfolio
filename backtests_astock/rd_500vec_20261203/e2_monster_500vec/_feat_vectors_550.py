#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_feat_vectors_550.py — Build 580+ Unique Strictly PIT Factor Vectors on Modern Pool (2020-08-24..2026-12-01).
Combines:
  - 299 Baseline factors (D1..D9) from modern_candidates_280f.parquet
  - ~110 Cross-Strategy / V3.3 / RD034/035/049/050/051 / Anti-Drift Alt-Data factors (D10..D15)
  - ~190 Vector Direction (Negative / Bell-Shaped Sweet-Spot / Cross-Sectional Rank) & 2nd/3rd-Order
    Orthogonal Vector Interactions (D16..D19)
Zero yfinance (D12). Zero inst_beta_20261127. Strict `end_cutoff` truncation support.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, SIM, load_price_hub
from _feat_cross_strat import add_antidrift_alt_factors, add_holders_funds_policy_etf_kpl, add_v33_and_matrix_factors

OLD_280_PARQ = SIM / "backtests_astock/rd_10round_20261202/e2_monster_wave2_10r/_cache/modern_candidates_280f.parquet"
OLD_280_DIM = SIM / "backtests_astock/rd_10round_20261202/e2_monster_wave2_10r/_cache/factor_dim_map_280.json"


def _add_vector_transforms_and_interactions(df: pd.DataFrame, dim_map: dict[str, str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """
    Build ~190+ vector direction, nonlinear bell sweet-spot, cross-sectional rank,
    and 2nd/3rd-order orthogonal cross-strategy vector interactions!
    All transforms use fixed domain/IS constants or same-day cross-section ONLY (zero future leakage).
    """
    cols: dict[str, np.ndarray] = {}
    dims: dict[str, str] = {}
    dates_arr = df["date"].to_numpy(dtype=str)

    def put(nm: str, val: Any, dim: str) -> None:
        arr = np.nan_to_num(np.asarray(val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        cols[nm] = arr
        dims[nm] = dim

    def g(col: str, default: float = 0.0) -> np.ndarray:
        if col in cols:
            return cols[col].astype(np.float64)
        if col in df.columns:
            return np.nan_to_num(df[col].to_numpy(dtype=np.float64), nan=default, posinf=default, neginf=default)
        return np.full(len(df), default, dtype=np.float64)

    # 1. D16_vec_reverse: Explicit Negative Direction Vectors (35)
    D_NEG = "D16_vec_reverse"
    neg_targets = [
        "d6_turn_pct_t", "cs_real_turn", "d2_vol_ratio_pk", "d2_dist_ma20", "d2_dist_ma10",
        "d2_amp_t", "d2_amp_ratio", "d3_lhasa_max_eod", "d3_lhasa_mean_eod", "d8_mkt_zhaban_rate_t",
        "d4_sw2_ex5_t", "d4_sw2_r5_t", "d1_one_word_ratio_20", "d2_pull_ush_mean", "d2_ush_t",
        "d2_top_vol_yin", "d2_pull_dt_cnt", "d5_min_hr10_wave", "d5_min_hr30_wave", "d6_amt_t_yi",
        "d6_log_fmv", "cs_real_free_mcap", "d7_earn_pre_neg_90d", "d7_risk_hint_90d", "d7_inquiry_30d",
        "rd49_x_score", "rd49_y_score", "rd49_r_union", "v33_pos180", "v33_pos750",
        "v33_clx_mine", "alt_xq_cs_pct_3d", "alt_gb_cs_pct_3d", "alt_cn_neg_reduce_90d", "cs_fund_crowd_pen",
    ]
    for nm in neg_targets:
        put(f"vec_neg_{nm}", -g(nm, 0.0), D_NEG)

    # 2. D17_vec_bell_sweetspot: Nonlinear Gaussian / L1 Sweet-Spot Vectors (45)
    # Captures "too low bad, too high bad, middle sweetest" (100% causal domain/IS centers)
    D_BELL = "D17_vec_bell_sweetspot"
    bell_specs = [
        ("d6_turn_pct_t", 4.5, 3.0, "turn_4p5"),
        ("d6_turn_pct_t", 7.0, 4.0, "turn_7p0"),
        ("cs_real_turn", 12.0, 8.0, "rturn_12"),
        ("cs_real_turn", 25.0, 15.0, "rturn_25"),
        ("d2_vol_ratio_pk", 0.22, 0.14, "vpk_022"),
        ("d2_vol_ratio_pk", 0.32, 0.18, "vpk_032"),
        ("d2_dist_ma20", 0.03, 0.06, "dma20_003"),
        ("d2_dist_ma10", 0.00, 0.04, "dma10_000"),
        ("d2_dist_ma5", 0.00, 0.03, "dma5_000"),
        ("d2_w_days", 5.0, 2.5, "wdays_5"),
        ("d2_w_days", 7.0, 3.0, "wdays_7"),
        ("d2_pull_dd_pct", -0.14, 0.07, "pdd_14"),
        ("d2_retrace_fib", 0.45, 0.22, "fib_045"),
        ("d2_retrace_fib", 0.35, 0.18, "fib_035"),
        ("d2_ret1_t", 0.032, 0.025, "r1_3p2"),
        ("d2_ret1_t", 0.015, 0.020, "r1_1p5"),
        ("d2_clv_t", 0.78, 0.20, "clv_078"),
        ("d2_amp_t", 0.045, 0.022, "amp_4p5"),
        ("d2_pull_lsh_mean", 0.35, 0.15, "lsh_035"),
        ("d5_hr10_t", 0.32, 0.15, "hr10_032"),
        ("d5_hr30_t", 0.40, 0.20, "hr30_040"),
        ("d5_min_hr10_wave", 0.12, 0.10, "minhr_012"),
        ("d1_wave_gain", 0.55, 0.25, "wgain_055"),
        ("d1_max_streak_pk", 4.0, 1.8, "streak_4"),
        ("d1_pk_amt_yi", 8.0, 6.0, "pkamt_8"),
        ("d6_amt_t_yi", 3.5, 2.5, "amt_3p5"),
        ("cs_real_free_mcap", 25.0, 18.0, "rfmv_25"),
        ("cs_lock10_merged", 55.0, 20.0, "lock_55"),
        ("v33_dsh120", 38.0, 18.0, "dsh120_38"),
        ("v33_dsh120", 25.0, 15.0, "dsh120_25"),
        ("v33_pos180", 0.68, 0.18, "pos180_068"),
        ("v33_pos750", 0.45, 0.22, "pos750_045"),
        ("v33_sw2_dd120", -0.22, 0.10, "sw2dd_22"),
        ("d4_sw2_ex5_t", 0.005, 0.03, "sw2ex_005"),
        ("d4_sw2_rk_r5", 15.0, 12.0, "sw2rk_15"),
        ("d8_mkt_zhaban_rate_t", 0.22, 0.10, "zb_022"),
        ("d8_mkt_zt_tot_t", 65.0, 28.0, "zt_65"),
        ("d8_mkt_ew_ret_5d", 0.015, 0.03, "mew5_1p5"),
        ("rd49_x_score", 15.0, 18.0, "rd49x_15"),
        ("rd49_y_score", 25.0, 18.0, "rd49y_25"),
        ("rd49_r_union", 30.0, 20.0, "rd49u_30"),
        ("alt_xq_cs_pct_3d", 0.45, 0.25, "xqcs_045"),
        ("alt_gb_cs_pct_3d", 0.40, 0.25, "gbcs_040"),
        ("d6_rzye_vs_amt", 10.0, 6.0, "rzrat_10"),
        ("d7_main_rev_pct", 0.75, 0.25, "rev_075"),
    ]
    for col, mu, sig, tag in bell_specs:
        xv = g(col, mu)
        put(f"vec_bell_{tag}", np.exp(-((xv - mu) / sig) ** 2), D_BELL)

    # 3. D18_vec_cs_relative: Same-Day Cross-Sectional Candidate Percentile Ranks (35)
    D_CS = "D18_vec_cs_relative"
    cs_targets = [
        "d6_turn_pct_t", "cs_real_turn", "d2_vol_ratio_pk", "d2_dist_ma20", "d2_ret1_t",
        "d2_clv_t", "d2_amp_t", "d2_pull_lsh_mean", "d2_retrace_fib", "d2_close_vs_pull_vwap",
        "d5_hr10_t", "d5_hr10_released", "d5_min_hr10_wave", "d1_wave_gain", "d1_pk_amt_yi",
        "d6_amt_t_yi", "cs_real_free_mcap", "cs_lock10_merged", "d3_lhasa_max_eod", "d3_org_in_eod",
        "d3_cap_in_eod", "d4_sw2_ex5_t", "d4_kpl_w1_alive_ratio", "v33_dsh120", "v33_pos180",
        "v33_intra_sw2_r20", "v33_sw2_dd120", "rd51_hist_zt_eb_ret", "rd51_self_pull_eb_wr",
        "cs_fh_sweet_qoq", "rd50_prim_etf_ret5", "alt_xq_surge_5v60", "alt_ir_pos_ratio_30d",
        "alt_cn_net_catalyst", "alt_fh_inst_lead_cs_pct",
    ]
    for nm in cs_targets:
        s = pd.Series(g(nm, 0.0), dtype=float)
        rk = s.groupby(dates_arr).rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=np.float32)
        put(f"vec_cs_{nm}", rk, D_CS)

    # 4. D19_vec_ortho_ix23: 75 High-Value Cross-Strategy 2nd-Order & 3rd-Order Vector Products/Ratios
    D_IX = "D19_vec_ortho_ix23"
    turn = np.maximum(g("d6_turn_pct_t", 6.0), 0.5)
    rturn = np.maximum(g("cs_real_turn", 12.0), 0.5)
    vpk = np.maximum(g("d2_vol_ratio_pk", 0.35), 0.05)
    dry_score = np.clip(1.0 - vpk, 0.0, 0.95)
    low_turn_score = 1.0 / (1.0 + turn / 5.0)
    low_rturn_score = 1.0 / (1.0 + rturn / 12.0)
    lock_n = np.clip(g("cs_lock10_merged", 45.0) / 100.0, 0.0, 0.95)
    hr10 = np.clip(g("d5_hr10_t", 0.3), -0.3, 1.5)
    hr_rel = np.clip(g("d5_hr10_released", 0.1), 0.0, 1.0)
    min_hr = g("d5_min_hr10_wave", 0.2)
    abn_press_flag = np.clip((0.28 - min_hr) / 0.28, 0.0, 1.0)
    zb_good = np.clip(1.0 - g("d8_mkt_zhaban_rate_t", 0.3) / 0.5, 0.0, 1.0)
    no_lhasa = np.clip(1.0 - g("d3_lhasa_max_eod", 0.0), 0.0, 1.0)
    no_mon = 1.0 - g("cs_weekday_mon", 0.0)
    is10 = 1.0 - g("is_20", 0.0)
    clv = np.clip(g("d2_clv_t", 0.5), 0.0, 1.0)
    r1 = g("d2_ret1_t", 0.0)
    lsh_p = np.clip(g("d2_pull_lsh_mean", 0.2), 0.0, 0.8)
    rd49_ok = np.clip(1.0 - g("rd49_r_union", 30.0) / 100.0, 0.0, 1.0)
    self_wr = g("rd51_self_pull_eb_wr", 0.4)
    zt_eb = g("rd51_hist_zt_eb_ret", 0.0)
    org_in = (g("d3_org_in_eod", 0.0) > 0).astype(np.float64)
    cap_in = np.log1p(np.maximum(g("d3_cap_in_eod", 0.0), 0.0))
    sw2_wash = np.clip(-g("v33_sw2_dd120", -0.15), 0.0, 0.5)
    sw2_ig = g("v33_sw2_r5_s1", 0.0)
    kpl_p = np.log1p(np.maximum(g("cs_kpl_in20d_clean", 0.0), 0.0))
    xq_low = 1.0 - g("alt_xq_cs_pct_3d", 0.5)
    ir_pos = g("alt_ir_pos_ratio_30d", 0.5)
    cn_cat = np.clip(g("alt_cn_net_catalyst", 0.0), -2.0, 3.0)
    fh_qoq = g("cs_fh_sweet_qoq", 0.5)
    pm_nf = g("cs_pm50_newface_anti_old", 0.0)
    etf_r5 = g("rd50_prim_etf_ret5", 0.0)
    pos180 = g("v33_pos180", 0.5)
    dsh_b = g("vec_bell_dsh120_38", 0.5)
    v_bell = g("vec_bell_turn_4p5", 0.5)
    rfmv = np.maximum(g("cs_real_free_mcap", 30.0), 1.0)
    small_real = 1.0 / (1.0 + rfmv / 30.0)

    ix_defs = [
        # 2nd-order combinations
        ("vec_ix2_dry_x_lock", dry_score * lock_n),
        ("vec_ix2_dry_x_low_rturn", dry_score * low_rturn_score),
        ("vec_ix2_dry_x_lsh_mean", dry_score * lsh_p),
        ("vec_ix2_dry_x_clv", dry_score * clv),
        ("vec_ix2_dry_x_zb_good", dry_score * zb_good),
        ("vec_ix2_dry_x_rd49_ok", dry_score * rd49_ok),
        ("vec_ix2_dry_x_self_wr", dry_score * self_wr),
        ("vec_ix2_dry_x_zt_eb", dry_score * zt_eb),
        ("vec_ix2_dry_x_small_real", dry_score * small_real),
        ("vec_ix2_dry_x_xq_low", dry_score * xq_low),
        ("vec_ix2_dry_x_ir_pos", dry_score * ir_pos),
        ("vec_ix2_dry_x_cn_cat", dry_score * cn_cat),
        ("vec_ix2_dry_x_fh_qoq", dry_score * fh_qoq),
        ("vec_ix2_dry_x_pm_nf", dry_score * pm_nf),
        ("vec_ix2_dry_x_dsh_bell", dry_score * dsh_b),
        ("vec_ix2_dry_x_kpl20", dry_score * kpl_p),
        ("vec_ix2_dry_x_no_mon", dry_score * no_mon),
        ("vec_ix2_press_x_lock", abn_press_flag * hr10 * lock_n),
        ("vec_ix2_press_x_dry", abn_press_flag * hr10 * dry_score),
        ("vec_ix2_press_x_lowturn", abn_press_flag * hr_rel * low_turn_score),
        ("vec_ix2_press_x_org", abn_press_flag * hr10 * (0.3 + org_in)),
        ("vec_ix2_press_x_rd49", hr_rel * rd49_ok),
        ("vec_ix2_press_x_zb", hr_rel * zb_good),
        ("vec_ix2_press_x_no_lhasa", hr10 * no_lhasa),
        ("vec_ix2_lock_x_small_real", lock_n * small_real),
        ("vec_ix2_lock_x_org", lock_n * (0.2 + org_in)),
        ("vec_ix2_lock_x_cap", lock_n * cap_in),
        ("vec_ix2_lock_x_pm_nf", lock_n * (1.0 + pm_nf)),
        ("vec_ix2_lock_x_clv", lock_n * clv),
        ("vec_ix2_v33_wash_x_ig", sw2_wash * sw2_ig),
        ("vec_ix2_v33_wash_x_dry", sw2_wash * dry_score),
        ("vec_ix2_v33_dsh_x_lowpos", dsh_b * (1.0 - np.clip(pos180 - 0.5, 0.0, 0.5))),
        ("vec_ix2_v33_sw2r20_x_turn", g("v33_intra_sw2_r20", 0.5) * low_turn_score),
        ("vec_ix2_v33_vwap_x_dry", np.clip(g("v33_vwap_s20", 0.0), -0.1, 0.2) * dry_score),
        ("vec_ix2_v33_pol_x_rd49", g("v33_score_eod", 0.0) / 100.0 * rd49_ok),
        ("vec_ix2_etf_r5_x_clv", etf_r5 * clv),
        ("vec_ix2_etf_r5_x_dry", etf_r5 * dry_score),
        ("vec_ix2_stk_vs_etf_x_turn", g("rd50_stk_vs_etf_5d", 0.0) * low_turn_score),
        ("vec_ix2_xq_low_x_ir_pos", xq_low * ir_pos),
        ("vec_ix2_xq_low_x_cat", xq_low * cn_cat),
        ("vec_ix2_xq_low_x_kpl", xq_low * kpl_p),
        ("vec_ix2_xq_surge_x_lowturn", g("alt_xq_surge_5v60", 1.0) * low_turn_score),
        ("vec_ix2_fh_inst_x_dry", g("alt_fh_inst_lead_cs_pct", 0.5) * dry_score),
        ("vec_ix2_fh_lead_x_lowturn", g("alt_fh_lead_minus_ret_cs", 0.0) * low_turn_score),
        ("vec_ix2_self_zt_x_self_pull", (0.5 + zt_eb) * self_wr),
        ("vec_ix2_bell_turn_x_bell_fib", v_bell * g("vec_bell_fib_045", 0.5)),
        ("vec_ix2_bell_turn_x_bell_hr10", v_bell * g("vec_bell_hr10_032", 0.5)),
        ("vec_ix2_bell_rturn_x_bell_dsh", g("vec_bell_rturn_12", 0.5) * dsh_b),
        # 3rd-order orthogonal cross-strategy vectors
        ("vec_ix3_press_lock_org_zb", abn_press_flag * hr10 * lock_n * zb_good * (0.5 + org_in)),
        ("vec_ix3_dry_self_nolhasa_nomon", dry_score * self_wr * no_lhasa * no_mon),
        ("vec_ix3_dry_lowturn_lsh_zb", dry_score * low_turn_score * (0.2 + lsh_p) * zb_good),
        ("vec_ix3_dry_rturn_lock_small", dry_score * low_rturn_score * lock_n * small_real),
        ("vec_ix3_v33_wash_sw2lead_dry", (0.1 + sw2_wash) * g("v33_intra_sw2_r20", 0.5) * dry_score),
        ("vec_ix3_stealth_cat_xqlow_turn", (0.5 + cn_cat + ir_pos) * xq_low * low_turn_score),
        ("vec_ix3_10cm_press_dry_rd49", is10 * hr_rel * dry_score * rd49_ok),
        ("vec_ix3_clv_r1_dry_zb", clv * np.clip(r1 + 0.03, 0.0, 0.13) * dry_score * zb_good),
        ("vec_ix3_rebound_press_nolhasa", np.clip(r1 + 0.02, 0.0, 0.12) * hr10 * no_lhasa),
        ("vec_ix3_kpl_warm_hr10_dry", (0.5 + g("cs_kpl_warm_3to7", 0.0)) * hr_rel * dry_score),
        ("vec_ix3_pm50_fhqoq_lock", (0.5 + pm_nf) * fh_qoq * lock_n),
        ("vec_ix3_dsh_pos180_dry_zb", dsh_b * g("vec_bell_pos180_068", 0.5) * dry_score * zb_good),
        ("vec_ix3_vwap_supp_dry_rd49", (1.0 + np.clip(g("d2_close_vs_pull_vwap", 0.0), -0.1, 0.2)) * dry_score * rd49_ok),
        ("vec_ix3_no_surf_no_lhasa_dry", (1.0 - 0.5 * g("cs_3to4_day_surf_yz", 0.0)) * no_lhasa * dry_score),
        ("vec_ix3_anti_clx_anti_xq_dry", (1.0 - g("v33_clx_mine", 0.0)) * xq_low * dry_score),
        ("vec_ix3_pol_rd49_zb_10cm", is10 * rd49_ok * zb_good * (1.0 + g("v33_llm_rescue_5d", 0.0))),
        ("vec_ix3_self_zt_lb_x_dry_x_abn", g("rd51_hist_zt_lb_rate", 0.25) * dry_score * (0.2 + hr10)),
        ("vec_ix3_bell_turn_fib_dsh_zb", v_bell * g("vec_bell_fib_045", 0.5) * dsh_b * zb_good),
        ("vec_ix3_ma20bull_dry_lock", (0.5 + g("v33_ma20_gt_ma60", 0.0)) * dry_score * lock_n),
        ("vec_ix3_seal_fast_dry_10cm", is10 * (1.0 / (1.0 + g("d1_pk_min_seal_min", 60.0) / 30.0)) * dry_score),
        ("vec_ix3_margin_hold_dry_press", np.clip(g("d6_rzye_vs_amt", 0.0) / 10.0, 0.0, 1.5) * dry_score * hr10),
        ("vec_ix3_etf_res_sw2_dry", (0.05 + np.clip(etf_r5, -0.05, 0.15)) * g("v33_intra_sw2_r60", 0.5) * dry_score),
        ("vec_ix3_quiet_media_dry_lock", g("alt_media_quiet_ratio", 0.5) * dry_score * lock_n),
        ("vec_ix3_inst_lead_xq_div_dry", g("alt_fh_inst_lead_cs_pct", 0.5) * xq_low * dry_score),
        ("vec_ix3_amtratio_tight_dry", (1.0 / (1.0 + g("d2_amp_ratio", 0.7))) * low_turn_score * dry_score),
        ("vec_ix3_w1_alive_hr10_turn", g("d4_kpl_w1_alive_ratio", 0.0) * hr10 * low_turn_score),
        ("vec_ix3_all_golden_fusion", dry_score * low_turn_score * lock_n * zb_good * rd49_ok * no_lhasa),
    ]
    for nm, expr in ix_defs:
        put(nm, expr, D_IX)

    return cols, dims


def build_600vec_dataset(use_cache: bool = True, end_cutoff: str = "2026-12-01") -> tuple[pd.DataFrame, dict[str, str], dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    is_full = (end_cutoff >= "2026-12-01")
    out_parq = CACHE_DIR / ("modern_candidates_600f.parquet" if is_full else f"trunc_{end_cutoff}_600f.parquet")
    meta_json = CACHE_DIR / ("factor_meta_600.json" if is_full else f"trunc_{end_cutoff}_meta.json")

    hub = load_price_hub(end_cutoff=end_cutoff)
    d = hub["d"]

    if use_cache and out_parq.exists() and meta_json.exists():
        t0 = time.time()
        df = pd.read_parquet(out_parq)
        dim_map = json.loads(meta_json.read_text(encoding="utf-8"))
        print(f"[600Vec Cache Hit] {len(df)} rows x {len(dim_map)} unique factors in {time.time()-t0:.2f}s.")
        return df, dim_map, hub

    t0 = time.time()
    df = pd.read_parquet(OLD_280_PARQ)
    df = df[df["date"] <= end_cutoff].copy().reset_index(drop=True)
    dim_map: dict[str, str] = json.loads(OLD_280_DIM.read_text(encoding="utf-8"))

    # Remap strictly onto clean hub index by (date, code)
    df["ti_hub"] = df["date"].map(d["d2i"]).astype(np.int32)
    df["j_hub"] = df["code"].map(d["c2j"]).astype(np.int32)
    df["buy_ti_hub"] = df["ti_hub"]
    df["days_listed_hub"] = d["days_listed"][df["ti_hub"].to_numpy(), df["j_hub"].to_numpy()]

    print("[600Vec 1/3] Adding V3.3, RD049, RD051 self-memory & 8-strategy matrix factors...")
    c1, dm1 = add_v33_and_matrix_factors(df, hub, end_cutoff)
    print(f"  -> +{len(c1)} factors")

    print("[600Vec 2/3] Adding merged lockup, Fund QoQ, Top50 PM, KPL clean, Policy/W1B, RD050 ETF & LHB...")
    c2, dm2 = add_holders_funds_policy_etf_kpl(df, hub, end_cutoff)
    print(f"  -> +{len(c2)} factors")

    print("[600Vec 3/3] Adding Anti-Drift Xueqiu/Guba/CNINFO/IR-Denial-Clean/Flash-Heat/Media & 180+ Vector Transforms...")
    c3, dm3 = add_antidrift_alt_factors(df, hub, end_cutoff)
    print(f"  -> +{len(c3)} factors")

    # Merge c1, c2, c3 before vector transforms so transforms can reference them!
    new_blk1 = {**c1, **c2, **c3}
    dup1 = [k for k in new_blk1 if k in df.columns]
    if dup1:
        df = df.drop(columns=dup1)
    df = pd.concat([df, pd.DataFrame(new_blk1, index=df.index)], axis=1)
    dim_map.update(dm1); dim_map.update(dm2); dim_map.update(dm3)

    c4, dm4 = _add_vector_transforms_and_interactions(df, dim_map)
    print(f"  -> +{len(c4)} vector direction/bell/CS/interaction factors")
    dup2 = [k for k in c4 if k in df.columns]
    if dup2:
        df = df.drop(columns=dup2)
    df = pd.concat([df, pd.DataFrame(c4, index=df.index)], axis=1)
    dim_map.update(dm4)

    # Filter dim_map to factors actually present in df
    dim_map = {k: v for k, v in dim_map.items() if k in df.columns}
    df.to_parquet(out_parq, index=False)
    meta_json.write_text(json.dumps(dim_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[600Vec Saved] {len(df)} rows x {len(dim_map)} unique PIT factors -> {out_parq.name} in {time.time()-t0:.1f}s.")
    return df, dim_map, hub


if __name__ == "__main__":
    df_out, dmap, _ = build_600vec_dataset(use_cache=False)
    print("Total unique PIT factors:", len(dmap))
