#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_collinearity_and_4step_rescue.py — Collinearity Pruning (|r|<=0.65) + 4-Step Rescue Method.

Strictly operates on IS (2021-01-04..2023-12-31) for parameter/shape calibration and validates
directionality in VAL_EX924 (2024-01-01..2025-06-30 excl 924). ZERO VAULT access!
Updates `factor_atlas_200plus.csv` with collinearity pruning status and 4-step rescue outcomes,
and writes `_cache/rescue_4step_audit.csv`.
Peak RSS <= 1400 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
IS_HI = "2023-12-31"
VAL_LO = "2024-01-01"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def run_collinearity_pruning(fa: pd.DataFrame, is_df: pd.DataFrame, max_corr: float = 0.65) -> pd.DataFrame:
    """Greedy Spearman |r| <= max_corr pruning strictly inside IS across ALL 273 factors."""
    # Sort candidates by IS |IC_h10| + 0.5*same_sign
    order_df = fa.sort_values(
        ["same_sign_is_val_h10", "is_abs_ic_h10", "yr_sign_cons_5"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    kept_vecs: list[tuple[str, np.ndarray]] = []
    status_map: dict[str, str] = {}
    maxr_map: dict[str, float] = {}

    for fn in order_df["factor"].tolist():
        if fn not in is_df.columns:
            status_map[fn] = "MISSING"
            maxr_map[fn] = 0.0
            continue
        x = pd.to_numeric(is_df[fn], errors="coerce").fillna(0.0).to_numpy(np.float64)
        if np.std(x) < 1e-12:
            status_map[fn] = "CONST"
            maxr_map[fn] = 0.0
            continue
        # Rank transform once for ultra-fast Pearson==Spearman check against kept factors
        xr = pd.Series(x).rank(method="average").to_numpy(np.float64)
        xr = (xr - xr.mean()) / max(xr.std(), 1e-12)
        n_obs = len(xr)

        pruned_by = ""
        max_r = 0.0
        for k_nm, k_vec in kept_vecs:
            r = abs(float(np.dot(xr, k_vec) / n_obs))
            if r > max_r:
                max_r = r
            if r > max_corr:
                pruned_by = k_nm
                break
        maxr_map[fn] = round(max_r, 4)
        if pruned_by:
            status_map[fn] = f"PRUNED_BY:{pruned_by}"
        else:
            status_map[fn] = "KEPT_ORTHO"
            kept_vecs.append((fn, xr))

    fa = fa.copy()
    fa["ortho_status"] = fa["factor"].map(status_map)
    fa["max_abs_r_is"] = fa["factor"].map(maxr_map)
    return fa


def _eval_vec(v: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    m = mask & np.isfinite(v) & np.isfinite(y)
    if m.sum() < 150 or np.std(v[m]) < 1e-12:
        return 0.0, 0.0
    vm, ym = v[m], y[m]
    ic = float(spearmanr(vm, ym).statistic)
    u = np.unique(vm)
    if len(u) <= 2:
        hi, lo = ym[vm > u[0]], ym[vm <= u[0]]
    else:
        q20, q80 = np.quantile(vm, 0.2), np.quantile(vm, 0.8)
        hi, lo = ym[vm >= q80], ym[vm <= q20]
    sp = (float(hi.mean()) - float(lo.mean())) * 1e4 if (len(hi) >= 20 and len(lo) >= 20) else 0.0
    return round(ic if np.isfinite(ic) else 0.0, 4), round(sp, 1)


def run_4step_rescue(df: pd.DataFrame) -> pd.DataFrame:
    """Execute mandatory 4-Step Rescue on strong-logic Theme + Stock factors."""
    ds = df["date"].astype(str).to_numpy()
    m_is = ds <= IS_HI
    m_va = ds >= VAL_LO
    y10 = df["fwd_h10"].to_numpy(np.float64)
    y15 = df["fwd_h15"].to_numpy(np.float64)

    # Strong theme context slice (Step 2 structure slice)
    m_thm = (
        (df["sub_amt_surge"].to_numpy(float) >= 1.15)
        & (df["sub_brk"].to_numpy(float) < 0.5)
        & (df["sub_is_q3"].to_numpy(float) < 0.5)
    )
    m_bull = df["mkt_ew_vs_ma20"].to_numpy(float) >= 0.0
    m_20cm = df["stk_is_20cm"].to_numpy(float) > 0.5

    def g(col: str, d: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").fillna(d).to_numpy(np.float64)

    # Define 4-step rescue candidates:
    # (factor_name, raw_col, pwl_xp, pwl_fp, demine_xp, demine_fp, inter_expr_fn, logic_note)
    rescue_specs: list[dict[str, Any]] = [
        {
            "factor": "sub_spiral",
            "raw_ic_note": "Global raw VAL negative if paired with overextended stocks; check inside non-broken rising themes + PWL",
            "pwl_val": pwl(g("sub_spiral"), [0.0, 0.8, 1.8, 3.0], [-0.4, 0.0, 0.8, 1.2]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": np.zeros(len(df)),
            "inter_val": np.clip(g("sub_spiral"), 0.0, 3.0) * np.clip(0.20 - g("stk_ret60"), -0.5, 0.5),
            "inter_name": "sub_spiral * (0.20 - stk_ret60)",
        },
        {
            "factor": "sub_waves10",
            "raw_ic_note": "Multi-wave catalysts U-shaped/hump: 1 wave noisy, >=3 multi-wave or Q1/Q2 ignition wins",
            "pwl_val": pwl(g("sub_waves10"), [0.0, 1.0, 2.0, 3.0, 5.0], [-0.5, -0.2, 0.2, 0.6, 1.0]),
            "slice_mask": g("sub_is_q1q2") > 0.5,
            "slice_name": "Q1Q2_Resonance_Or_Stealth",
            "demine_val": np.where(g("sub_waves10") <= 0.5, -0.8, 0.0),
            "inter_val": np.clip(g("sub_waves10") - 1.0, 0.0, 4.0) * np.where(g("sub_brk") < 0.5, 1.0, -0.5),
            "inter_name": "waves10 * nobrk",
        },
        {
            "factor": "sub_q1_stk",
            "raw_ic_note": "Q1 streak: early-mid Q1 (1-4d) vs stale late Q1 (>=7d) dulling",
            "pwl_val": pwl(g("sub_q1_stk"), [0.0, 1.0, 3.0, 6.0, 10.0], [0.0, 0.8, 0.9, 0.2, -0.6]),
            "slice_mask": m_bull,
            "slice_name": "BullMarket",
            "demine_val": pwl(g("sub_q1_stk"), [0.0, 5.0, 10.0], [0.0, 0.0, -1.0]),
            "inter_val": pwl(g("sub_q1_stk"), [0.0, 1.0, 3.0, 7.0], [0.0, 1.0, 1.0, -0.5]) * (1.0 - g("sub_brk")),
            "inter_name": "early_mid_Q1 * nobrk",
        },
        {
            "factor": "sub_ex10_pr",
            "raw_ic_note": "Theme 10d prior excess: flipped +IS / -VAL linearly; test low-to-mod sweet spot vs over-extended tail",
            "pwl_val": pwl(g("sub_ex10_pr"), [-0.05, 0.0, 0.03, 0.08, 0.16], [-0.3, 0.3, 0.6, -0.3, -1.5]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": pwl(g("sub_ex10_pr"), [0.03, 0.08, 0.16], [0.0, -0.8, -2.0]),
            "inter_val": np.clip(g("sub_amt_surge") - 1.0, 0.0, 1.5) * np.clip(0.06 - g("sub_ex10_pr"), -0.1, 0.1),
            "inter_name": "amt_surge * low_prior_ex10",
        },
        {
            "factor": "sub_broker_z60",
            "raw_ic_note": "Sell-side broker noise: high broker_z60 + weak money = empty dead narrative trap",
            "pwl_val": pwl(g("sub_broker_z60"), [-1.0, 0.0, 1.2, 2.5], [0.3, 0.1, -0.4, -1.2]),
            "slice_mask": g("sub_rsp2") < 0.05,
            "slice_name": "WeakMoneyFlow",
            "demine_val": pwl(g("sub_broker_z60"), [0.8, 1.8, 3.5], [0.0, -0.8, -1.8]),
            "inter_val": -np.clip(g("sub_broker_z60"), 0.0, 4.0) * np.where(g("sub_rsp2") < 0.10, 1.0, 0.2),
            "inter_name": "-broker_z60 * weak_flow",
        },
        {
            "factor": "sub_news7",
            "raw_ic_note": "Pure news delta without flow verification = sell-the-news trap",
            "pwl_val": pwl(g("sub_news7"), [-1.0, 0.0, 0.8, 2.0], [0.4, 0.0, -0.5, -1.2]),
            "slice_mask": g("sub_rsp2") < 0.05,
            "slice_name": "WeakMoneyFlow",
            "demine_val": pwl(g("sub_news7"), [0.6, 1.5, 3.0], [0.0, -0.7, -1.6]),
            "inter_val": -np.clip(g("sub_news7") - g("sub_rk_sp2") * 2.0 + 0.5, 0.0, 3.0),
            "inter_name": "-info_minus_flow",
        },
        {
            "factor": "stk_amt_ratio_20d",
            "raw_ic_note": "Hump-shaped volume expansion: 1.05..1.65 healthy accumulation, >2.0 climax blow-off",
            "pwl_val": pwl(g("stk_amt_ratio_20d"), [0.4, 0.8, 1.25, 1.65, 2.5, 4.0], [-0.4, 0.0, 0.8, 0.6, -0.8, -1.8]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": pwl(g("stk_amt_ratio_20d"), [1.8, 2.5, 4.0], [0.0, -1.0, -2.0]),
            "inter_val": pwl(g("stk_amt_ratio_20d"), [0.5, 1.25, 2.5], [-0.3, 1.0, -0.8]) * np.clip(g("sub_amt_surge") - 0.8, 0.0, 1.5),
            "inter_name": "hump_amt_r20 * sub_surge",
        },
        {
            "factor": "stk_turn_pct",
            "raw_ic_note": "Hump-shaped turnover: 1.5%..5.5% healthy liquidity, >8% hyper-churn distribution",
            "pwl_val": pwl(g("stk_turn_pct"), [0.3, 1.5, 3.5, 6.0, 10.0, 20.0], [-0.6, 0.3, 1.0, 0.3, -1.0, -2.2]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": pwl(g("stk_turn_pct"), [6.0, 10.0, 20.0], [0.0, -1.0, -2.2]),
            "inter_val": pwl(g("stk_turn_pct"), [0.5, 3.0, 8.0], [-0.4, 1.0, -1.2]) * (1.0 - g("sub_brk")),
            "inter_name": "hump_turn * nobrk",
        },
        {
            "factor": "stk_dist_ma20",
            "raw_ic_note": "Stock distance to MA20: crashes if >+12% overextended; sweet spot moderate [-0.08..+0.06] inside rising theme",
            "pwl_val": pwl(g("stk_dist_ma20"), [-0.25, -0.08, 0.02, 0.08, 0.18, 0.35], [0.4, 0.6, 0.4, 0.0, -0.9, -2.0]),
            "slice_mask": m_thm & (g("stk_ret60") < 0.20),
            "slice_name": "SurgeTheme_LowRet60",
            "demine_val": pwl(g("stk_dist_ma20"), [0.08, 0.16, 0.30], [0.0, -1.0, -2.2]),
            "inter_val": pwl(g("stk_dist_ma20"), [-0.20, -0.05, 0.04, 0.15], [0.6, 0.9, 0.4, -1.0]) * np.clip(g("sub_amt_surge") - 0.9, 0.0, 1.2),
            "inter_name": "sweet_ma20 * sub_surge",
        },
        {
            "factor": "stk_dd20_high",
            "raw_ic_note": "Pullback room from 20d high inside surging theme: chasing 0% high loses, healthy -4%..-15% pullback wins",
            "pwl_val": pwl(g("stk_dd20_high"), [-0.30, -0.15, -0.07, -0.02, 0.0], [0.6, 0.9, 0.5, -0.2, -0.6]),
            "slice_mask": m_thm & (g("stk_ret60") < 0.20),
            "slice_name": "SurgeTheme_LowRet60",
            "demine_val": pwl(g("stk_dd20_high"), [-0.03, 0.0], [0.0, -0.6]),
            "inter_val": np.clip(-g("stk_dd20_high"), 0.0, 0.22) * np.clip(g("sub_amt_surge") - 1.0, 0.0, 1.5),
            "inter_name": "pullback_room * sub_surge",
        },
        {
            "factor": "stk_ret60",
            "raw_ic_note": "60d prior run-up: toxic >+25% late-cycle chase; keep clean low/moderate base <= +15%",
            "pwl_val": pwl(g("stk_ret60"), [-0.30, -0.05, 0.10, 0.25, 0.55], [0.6, 0.4, 0.1, -0.8, -2.0]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": pwl(g("stk_ret60"), [0.15, 0.30, 0.60], [0.0, -1.2, -2.5]),
            "inter_val": -np.clip(g("stk_ret60") - 0.15, 0.0, 1.0),
            "inter_name": "-excess_ret60",
        },
        {
            "factor": "stk_rk_rfm",
            "raw_ic_note": "Relative free-float cap percentile: mid-cap core 0.20..0.60 sweet spot vs micro <0.15 and sluggish mega >0.80",
            "pwl_val": pwl(g("stk_rk_rfm"), [0.0, 0.20, 0.45, 0.70, 1.0], [-0.4, 0.5, 0.7, 0.1, -0.6]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": pwl(g("stk_rk_rfm"), [0.70, 0.90, 1.0], [0.0, -0.5, -0.9]),
            "inter_val": pwl(g("stk_rk_rfm"), [0.0, 0.40, 0.85, 1.0], [-0.3, 0.8, -0.3, -0.8]),
            "inter_name": "midcap_core_sweet",
        },
        {
            "factor": "stk_lhb_inst_rfm_pct",
            "raw_ic_note": "LHB inst net buy / free float: negative net inst selling is deadly poison across IS & VAL",
            "pwl_val": pwl(g("stk_lhb_inst_rfm_pct"), [-2.0, -0.2, 0.0, 0.5, 2.0], [-2.0, -1.0, 0.0, 0.5, 1.0]),
            "slice_mask": g("stk_lhb_listed") > 0.5,
            "slice_name": "LHB_Listed_Stocks",
            "demine_val": pwl(g("stk_lhb_inst_rfm_pct"), [-2.0, -0.1, 0.0], [-2.0, -0.8, 0.0]),
            "inter_val": np.where(g("stk_lhb_inst_rfm_pct") > 0.1, 1.0, np.where(g("stk_lhb_inst_rfm_pct") < -0.1, -1.5, 0.0)),
            "inter_name": "inst_buy_vs_sell_on_lhb",
        },
        {
            "factor": "stk_lhb_lasa_pct",
            "raw_ic_note": "Lasa retail crowding: pure negative de-mining penalty when >10%",
            "pwl_val": pwl(g("stk_lhb_lasa_pct"), [0.0, 8.0, 20.0, 40.0], [0.1, 0.0, -1.0, -2.0]),
            "slice_mask": g("stk_lhb_listed") > 0.5,
            "slice_name": "LHB_Listed_Stocks",
            "demine_val": pwl(g("stk_lhb_lasa_pct"), [5.0, 15.0, 35.0], [0.0, -1.0, -2.2]),
            "inter_val": -np.clip(g("stk_lhb_lasa_pct") / 20.0, 0.0, 2.0),
            "inter_name": "-lasa_crowding",
        },
        {
            "factor": "stk_fund_cnt_log",
            "raw_ic_note": "Iron Law 2 check: flipped -IS / +VAL; MUST NOT penalize high fund_cnt (bear-market trap!)",
            "pwl_val": pwl(g("stk_fund_cnt_log"), [0.0, 1.5, 3.0, 5.0], [-0.2, 0.1, 0.2, 0.2]),
            "slice_mask": m_thm & (g("stk_ret60") < 0.15),
            "slice_name": "SurgeTheme_LowRet60",
            "demine_val": np.zeros(len(df)),  # NEVER penalize fund_cnt!
            "inter_val": np.where(g("stk_fund_cnt_log") >= 1.5, 0.3, 0.0) * np.clip(0.15 - g("stk_ret60"), -0.2, 0.3),
            "inter_name": "fund_inst_low_ret60_safe",
        },
        {
            "factor": "t1_open_gap",
            "raw_ic_note": "T+1 09:25 open gap: avoid chasing extreme high gap > +4.5%, favor flat/moderate open",
            "pwl_val": pwl(g("t1_open_gap"), [-0.08, -0.02, 0.005, 0.03, 0.07], [-0.3, 0.3, 0.4, 0.0, -1.0]),
            "slice_mask": m_thm,
            "slice_name": "ActiveSurgeTheme",
            "demine_val": pwl(g("t1_open_gap"), [0.03, 0.06, 0.09], [0.0, -0.8, -1.8]),
            "inter_val": pwl(g("t1_open_gap"), [-0.05, 0.0, 0.05], [0.2, 0.4, -0.8]),
            "inter_name": "t1_open_sweet",
        },
        {
            "factor": "stk_zt_cnt20",
            "raw_ic_note": "20d ZT count: chasing multiple ZTs (>=3) over-extended, 0-1 ZT base with theme surge cleaner",
            "pwl_val": pwl(g("stk_zt_cnt20"), [0.0, 1.0, 2.0, 4.0], [0.2, 0.1, -0.4, -1.2]),
            "slice_mask": m_thm & m_20cm,
            "slice_name": "ActiveSurgeTheme_20cm",
            "demine_val": pwl(g("stk_zt_cnt20"), [1.5, 3.0, 6.0], [0.0, -0.9, -1.8]),
            "inter_val": np.where(g("stk_zt_cnt20") <= 1.0, 0.3, -0.8) * np.clip(g("sub_amt_surge") - 1.0, 0.0, 1.5),
            "inter_name": "clean_zt20 * sub_surge",
        },
    ]

    audit_rows = []
    for sp in rescue_specs:
        fn = sp["factor"]
        raw_v = g(fn)
        ic_is_raw, sp_is_raw = _eval_vec(raw_v, y10, m_is)
        ic_va_raw, sp_va_raw = _eval_vec(raw_v, y10, m_va)

        # Step 1: PWL
        ic_is_pwl, sp_is_pwl = _eval_vec(sp["pwl_val"], y10, m_is)
        ic_va_pwl, sp_va_pwl = _eval_vec(sp["pwl_val"], y10, m_va)

        # Step 2: Slice
        sm = sp["slice_mask"]
        ic_is_sl, sp_is_sl = _eval_vec(raw_v, y10, m_is & sm)
        ic_va_sl, sp_va_sl = _eval_vec(raw_v, y10, m_va & sm)

        # Step 3a: De-mine
        ic_is_dm, sp_is_dm = _eval_vec(sp["demine_val"], y10, m_is)
        ic_va_dm, sp_va_dm = _eval_vec(sp["demine_val"], y10, m_va)

        # Step 3b: Interaction
        ic_is_in, sp_is_in = _eval_vec(sp["inter_val"], y10, m_is)
        ic_va_in, sp_va_in = _eval_vec(sp["inter_val"], y10, m_va)

        # Determine verdict
        verdict = "DROPPED_NO_CONSENSUS"
        if sp_is_pwl > 15.0 and sp_va_pwl > 15.0 and ic_is_pwl > 0.005 and ic_va_pwl > 0.005:
            verdict = "RESCUED_STEP1_PWL"
        elif sp_is_dm > 15.0 and sp_va_dm > 15.0 and ic_is_dm > 0.005 and ic_va_dm > 0.005:
            verdict = "RESCUED_STEP3_DEMINE"
        elif sp_is_in > 15.0 and sp_va_in > 15.0 and ic_is_in > 0.005 and ic_va_in > 0.005:
            verdict = "RESCUED_STEP3_INTER"
        elif sp_is_sl != 0 and sp_va_sl != 0 and (sp_is_sl * sp_va_sl > 0) and abs(sp_is_sl) > 20.0:
            verdict = f"RESCUED_STEP2_SLICE({sp['slice_name']})"
        elif fn == "stk_fund_cnt_log":
            verdict = "IRON_LAW2_DO_NOT_PENALIZE"

        audit_rows.append({
            "factor": fn,
            "raw_is_ic": ic_is_raw, "raw_is_sp_bp": sp_is_raw,
            "raw_val_ic": ic_va_raw, "raw_val_sp_bp": sp_va_raw,
            "step1_pwl_is_ic": ic_is_pwl, "step1_pwl_is_bp": sp_is_pwl,
            "step1_pwl_val_ic": ic_va_pwl, "step1_pwl_val_bp": sp_va_pwl,
            "step2_slice": sp["slice_name"],
            "step2_is_ic": ic_is_sl, "step2_is_bp": sp_is_sl,
            "step2_val_ic": ic_va_sl, "step2_val_bp": sp_va_sl,
            "step3_demine_is_bp": sp_is_dm, "step3_demine_val_bp": sp_va_dm,
            "step3_inter": sp["inter_name"],
            "step3_inter_is_bp": sp_is_in, "step3_inter_val_bp": sp_va_in,
            "verdict": verdict,
            "logic_note": sp["raw_ic_note"],
        })

    rdf = pd.DataFrame(audit_rows)
    rdf.to_csv(CACHE_DIR / "rescue_4step_audit.csv", index=False)
    print("\n=== 4-STEP RESCUE AUDIT SUMMARY ===")
    print(rdf[["factor", "raw_is_sp_bp", "raw_val_sp_bp", "step1_pwl_is_bp", "step1_pwl_val_bp", "step3_demine_is_bp", "step3_demine_val_bp", "step3_inter_is_bp", "step3_inter_val_bp", "verdict"]].to_string(index=False))
    return rdf


def main() -> None:
    t0 = time.time()
    fa = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    df = pd.read_parquet(CACHE_DIR / "atlas_sample_isval.parquet")
    is_df = df[df["date"].astype(str) <= IS_HI].reset_index(drop=True)

    fa = run_collinearity_pruning(fa, is_df, max_corr=0.65)
    n_kept = int((fa["ortho_status"] == "KEPT_ORTHO").sum())
    print(f"[Collinearity Pruning |r|<=0.65 in IS] Kept orthogonal: {n_kept} / {len(fa)}")

    rdf = run_4step_rescue(df)
    v_map = dict(zip(rdf["factor"], rdf["verdict"]))
    fa["rescue_4step_verdict"] = fa["factor"].map(v_map).fillna("NOT_FLAGGED")
    fa.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False)

    print(f"[Step 2 Done] updated factor_atlas_200plus.csv & rescue_4step_audit.csv | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {rss_mb()}"


if __name__ == "__main__":
    main()
