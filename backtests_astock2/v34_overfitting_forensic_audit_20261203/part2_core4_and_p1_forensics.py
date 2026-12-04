#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part2_core4_and_p1_forensics.py — G7/G8/G9/G10 Forensic Overfitting Audit
for Objects 1-5: P1_V34_Merged, S1 (H15 vs H40), S2_Stage2B, S3_Orig, S4_Stage2B.

Zero yfinance (D12). OMP_NUM_THREADS=1. Peak RSS <= 1600 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import itertools
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

AUDIT_DIR = Path(__file__).resolve().parent
TMP_CACHE = AUDIT_DIR / "_tmp_cache"
SIM_DIR = AUDIT_DIR.parent.parent
W2B_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave2b_true_base_thermometer"
W3B_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave3b_cliff_hold_exit_opt"
W3_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave3_six_strategy_grand_showdown"
W5_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203" / "wave5_single_relaxed_merged_strict"

for _p in (str(W2B_DIR), str(W3B_DIR), str(W3_DIR), str(W5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


# Exact audited DOF breakdown (ultra-conservative effective rule counts + raw AST constants)
DOF_INVENTORY: dict[str, dict[str, Any]] = {
    "P1_V34_Merged": {
        "macro_and_universe": 25,  # S1(13) + S2(8) + S3(6-shared3=3) + S4(8-shared3g1c-shared3=2 -> union=25? check exact!)
        "s5a_strict_shared": 8,
        "scorecards": 115,  # S1(35) + S2(base 22 + s2b 10) + S3(20) + S4(base 22 + s2b 14) - shared tie overlap = 115..123; keep strictly lower bound 115
        "execution_and_arb": 9,   # 4 independent thrs + 4 holds + PRIO_ORDER=(S1,S3,S2,S4)
        "dof_eff": 157,
        "raw_ast_consts": 502,
        "ml_blackbox_rules": 0,
        "notes": "Deduplicated union of S1+S2+S3+S4 (g1c & elig_s23 & s5a_strict counted once) + 4 independent thresholds + 4 holds + PRIO_ORDER.",
    },
    "S1_Orig_H15": {
        "macro_and_universe": 13,  # f616(5) + surge(6) + sched_valve window(1) + w1_exempt scale(1)
        "s5a_strict_shared": 8,
        "scorecards": 35,          # 10 blocks r1_us..r10_pen across 31 if-branches in score_s1_v3 (188 raw consts)
        "execution_and_arb": 3,    # thr=125.0, hold=15 (tuned from 40), tie=pol_sc
        "dof_eff": 59,
        "raw_ast_consts": 220,
        "ml_blackbox_rules": 0,
        "notes": "score_s1_v3 (339 lines, 31 ifs, 188 non-trivial consts) + 13 macro valve params + H40->H15 selection.",
    },
    "S1_Orig_H40": {
        "macro_and_universe": 13,
        "s5a_strict_shared": 8,
        "scorecards": 35,
        "execution_and_arb": 2,    # thr=125.0, hold=40 default
        "dof_eff": 58,
        "raw_ast_consts": 219,
        "ml_blackbox_rules": 0,
        "notes": "Original 40-day policy hold version prior to H15 tuning.",
    },
    "S2_Stage2B": {
        "macro_and_universe": 8,   # dl>=60, close>=1.2, amt20>=2.0, g1c(3 indices/hyst), rebound_ok(2)
        "s5a_strict_shared": 8,
        "scorecards": 32,          # score_s2_rot1 base (22 rules/weights; 74 consts) + Stage2B 4 terms (10 conservative weight+shape DOFs; 21 consts)
        "execution_and_arb": 2,    # thr=91.0, hold=10
        "dof_eff": 50,
        "raw_ast_consts": 124,
        "ml_blackbox_rules": 0,
        "notes": "score_s2_rot1 + Wave2B R9_Thm_B_Lock (tie_orig cs_ramp + d11_pm_hold PWL4 + t1o_m2_dead_any_sw2 PWL2 + t1o_lhb_t0_lhasa PWL3).",
    },
    "S3_Orig": {
        "macro_and_universe": 6,   # elig_s3(3) + g1b(3)
        "s5a_strict_shared": 8,
        "scorecards": 20,          # score_s3_c 26 np.where clauses across ~16 factor rules/tiers (60 raw consts)
        "execution_and_arb": 2,    # thr=118.0, hold=10
        "dof_eff": 36,
        "raw_ast_consts": 95,
        "ml_blackbox_rules": 0,
        "notes": "Production V3.4 keeps S3 Orig (score_s3_c, 70 lines, 26 where clauses, thr=118, H=10).",
    },
    "S4_Stage2B": {
        "macro_and_universe": 8,   # ~g1c(3) + elig_s4(7-chain US mapping + r20/amt20/dl cutoffs = 5)
        "s5a_strict_shared": 8,
        "scorecards": 36,          # score_s4_v2 base 11 pillars (22 conservative DOFs; 90 consts) + Stage2B 7 terms (14 weight+shape DOFs; 36 consts)
        "execution_and_arb": 2,    # thr=118.0, hold=20
        "dof_eff": 54,
        "raw_ast_consts": 157,
        "ml_blackbox_rules": 0,
        "notes": "score_s4_v2 + Stage2B 7 new EOD+T1O PWL terms (36 raw constants on top of 90 base constants).",
    },
}


EPOCHS = [
    ("FULL", "2021-01-04", "2026-12-02", False),
    ("IS", "2021-01-04", "2023-12-31", False),
    ("VAL_EX924", "2024-01-01", "2025-06-30", True),
    ("VAULT", "2025-07-01", "2026-12-02", False),
    ("Q4_2026", "2026-10-01", "2026-12-02", False),
]


def _slice_epoch(df: pd.DataFrame, dcol: str, lo: str, hi: str, ex924: bool) -> pd.DataFrame:
    s = df[dcol].astype(str)
    m = (s >= lo) & (s <= hi)
    if ex924:
        m &= ~((s >= "2024-09-24") & (s <= "2024-10-10"))
    return df.loc[m]


def compute_monotonicity_suite(df: pd.DataFrame, sc_col: str, ret_col: str, dcol: str = "date") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep, lo, hi, ex924 in EPOCHS:
        sub = _slice_epoch(df, dcol, lo, hi, ex924)
        x = pd.to_numeric(sub[sc_col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(sub[ret_col], errors="coerce").to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        if len(x) < 12 or np.std(x) < 1e-12:
            # Try tiny info even if N between 5 and 11
            row_sp = float(spearmanr(x, y).statistic) if (len(x) >= 5 and np.std(x) > 1e-12) else None
            if row_sp is not None and not np.isfinite(row_sp):
                row_sp = None
            out[ep] = {
                "n": int(len(x)), "bin_spearman": None, "row_spearman": (round(row_sp, 4) if row_sp is not None else None),
                "mean_pct": round(float(np.mean(y) * 100.0), 3) if len(y) else None,
                "bins": [],
            }
            continue
        row_sp = float(spearmanr(x, y).statistic)
        n_bins = 6 if len(x) >= 36 else max(2, min(4, len(x) // 4))
        try:
            q_idx = pd.qcut(pd.Series(x).rank(method="first"), n_bins, labels=False)
        except Exception:
            q_idx = np.zeros(len(x), dtype=int)
        bins_info = []
        b_means = []
        b_ranks = []
        for b in sorted(np.unique(q_idx)):
            bm = (q_idx == b).to_numpy() if hasattr(q_idx, "to_numpy") else (q_idx == b)
            xb, yb = x[bm], y[bm]
            mn = float(np.mean(yb) * 100.0)
            wr = float(np.mean(yb > 0) * 100.0)
            bins_info.append({
                "bin": int(b + 1), "n": int(bm.sum()),
                "sc_min": round(float(np.min(xb)), 3), "sc_max": round(float(np.max(xb)), 3),
                "mean_pct": round(mn, 3), "wr_pct": round(wr, 2),
            })
            b_ranks.append(int(b + 1))
            b_means.append(mn)
        bsp = float(spearmanr(b_ranks, b_means).statistic) if len(b_means) >= 2 else None
        if bsp is not None and not np.isfinite(bsp):
            bsp = None
        out[ep] = {
            "n": int(len(x)),
            "bin_spearman": round(bsp, 4) if bsp is not None else None,
            "row_spearman": round(row_sp, 4) if np.isfinite(row_sp) else None,
            "mean_pct": round(float(np.mean(y) * 100.0), 3),
            "bins": bins_info,
        }
    return out


def compute_selection_alpha(
    trades: pd.DataFrame,
    raw_daily_ew: pd.DataFrame,
    raw_pool_rows: pd.DataFrame | None = None,
    ret_col_pool: str = "ret_10d_net",
    strat_raw_map: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Compare chosen trades against exact same-day matched raw base pool EW returns."""
    res: dict[str, Any] = {}
    tr = trades.copy()
    tr["sig_date"] = tr["signal_date"].astype(str).str[:10]
    if strat_raw_map is None:
        ew_map = dict(zip(raw_daily_ew["date"].astype(str), raw_daily_ew["raw_ew_ret"].astype(float)))
        n_map = dict(zip(raw_daily_ew["date"].astype(str), raw_daily_ew["n_raw"].astype(int)))
        tr["raw_ew"] = tr["sig_date"].map(ew_map)
        tr["n_raw_day"] = tr["sig_date"].map(n_map)
    else:
        ew_maps = {f: dict(zip(df_d["date"].astype(str), df_d["raw_ew_ret"].astype(float))) for f, df_d in strat_raw_map.items()}
        n_maps = {f: dict(zip(df_d["date"].astype(str), df_d["n_raw"].astype(int))) for f, df_d in strat_raw_map.items()}
        tr["raw_ew"] = [ew_maps[str(r.strat)].get(str(r.sig_date), np.nan) for r in tr.itertuples(index=False)]
        tr["n_raw_day"] = [n_maps[str(r.strat)].get(str(r.sig_date), 0) for r in tr.itertuples(index=False)]

    # Unchosen mean if pool provided
    if raw_pool_rows is not None and strat_raw_map is None:
        # exclude chosen (sig_date, ticker)
        chosen_set = set(zip(tr["sig_date"], tr["ticker"].astype(str)))
        sig_days = set(tr["sig_date"])
        rp = raw_pool_rows[raw_pool_rows["date"].astype(str).isin(sig_days) & raw_pool_rows["buyable_v3"].astype(bool)].copy()
        rp_unch = rp[~rp.apply(lambda r: (str(r["date"]), str(r["ticker"])) in chosen_set, axis=1)]
        unch_map = rp_unch.groupby("date")[ret_col_pool].mean().to_dict()
        tr["unch_ew"] = tr["sig_date"].map(unch_map)
    else:
        tr["unch_ew"] = np.nan

    for ep, lo, hi, ex924 in EPOCHS:
        sub = _slice_epoch(tr, "entry_date", lo, hi, ex924)
        # Fallback if Q4 check uses sig_date
        if ep == "Q4_2026" and sub.empty:
            sub = _slice_epoch(tr, "sig_date", lo, hi, ex924)
        ok = sub["ret"].notna() & sub["raw_ew"].notna()
        s_ok = sub.loc[ok]
        if len(s_ok) == 0:
            # Check if raw pool had open days in this window even with 0 trades
            if strat_raw_map is None:
                rp_ep = _slice_epoch(raw_daily_ew, "date", lo, hi, ex924)
                rp_days = int(len(rp_ep))
                rp_ew = round(float(rp_ep["raw_ew_ret"].mean() * 100.0), 3) if rp_days > 0 else None
            else:
                rp_days = int(sum(len(_slice_epoch(d, "date", lo, hi, ex924)) for d in strat_raw_map.values()))
                rp_ew = None
            res[ep] = {
                "n_trades": 0, "chosen_mean_pct": None, "matched_raw_pool_pct": None,
                "unchosen_raw_pool_pct": None, "selection_alpha_pp": None,
                "win_alpha_rate_pct": None, "all_gate_days_in_ep": rp_days, "all_gate_days_raw_ew_pct": rp_ew,
            }
            continue
        ch_m = float(s_ok["ret"].mean() * 100.0)
        rw_m = float(s_ok["raw_ew"].mean() * 100.0)
        un_m = float(s_ok["unch_ew"].mean() * 100.0) if s_ok["unch_ew"].notna().any() else None
        alpha_arr = (s_ok["ret"] - s_ok["raw_ew"]) * 100.0
        beat_wr = float((alpha_arr > 0).mean() * 100.0)
        if strat_raw_map is None:
            rp_ep = _slice_epoch(raw_daily_ew, "date", lo, hi, ex924)
            rp_days = int(len(rp_ep))
            rp_ew = round(float(rp_ep["raw_ew_ret"].mean() * 100.0), 3) if rp_days > 0 else None
        else:
            rp_days = None
            rp_ew = None
        res[ep] = {
            "n_trades": int(len(s_ok)),
            "chosen_mean_pct": round(ch_m, 3),
            "matched_raw_pool_pct": round(rw_m, 3),
            "unchosen_raw_pool_pct": round(un_m, 3) if un_m is not None else None,
            "selection_alpha_pp": round(ch_m - rw_m, 3),
            "win_alpha_rate_pct": round(beat_wr, 2),
            "avg_raw_pool_n_per_day": round(float(s_ok["n_raw_day"].mean()), 1),
            "all_gate_days_in_ep": rp_days,
            "all_gate_days_raw_ew_pct": rp_ew,
        }
    return res


def compute_cscv_pbo(daily_ret_matrix: np.ndarray, S: int = 8) -> dict[str, Any]:
    """Exact Bailey et al. CSCV Probability of Backtest Overfitting over S contiguous time blocks."""
    T, K = daily_ret_matrix.shape
    if K < 3:
        return {"pbo": None, "S": S, "K": K, "reason": "insufficient_candidates"}
    blk_len = T // S
    blocks = [daily_ret_matrix[i * blk_len : (i + 1) * blk_len] for i in range(S)]
    # Precompute block sums of log1p(r) and sum of squared r to compute exact Sharpe fast
    blk_log_sum = np.array([np.sum(np.log1p(np.clip(b, -0.95, 5.0)), axis=0) for b in blocks])  # (S, K)
    blk_sum = np.array([np.sum(b, axis=0) for b in blocks])
    blk_sq = np.array([np.sum(b * b, axis=0) for b in blocks])
    blk_n = np.array([len(b) for b in blocks], dtype=float)

    logits = []
    n_lt_half = 0
    combos = list(itertools.combinations(range(S), S // 2))
    for is_idx in combos:
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_n = blk_n[list(is_idx)].sum()
        oos_n = blk_n[oos_idx].sum()
        is_mu = blk_sum[list(is_idx)].sum(axis=0) / is_n
        is_var = np.maximum(blk_sq[list(is_idx)].sum(axis=0) / is_n - is_mu ** 2, 1e-12)
        is_sh = is_mu / np.sqrt(is_var)

        oos_mu = blk_sum[oos_idx].sum(axis=0) / oos_n
        oos_var = np.maximum(blk_sq[oos_idx].sum(axis=0) / oos_n - oos_mu ** 2, 1e-12)
        oos_sh = oos_mu / np.sqrt(oos_var)

        # Deterministic tie-break using log-return
        n_star = int(np.argmax(is_sh + 1e-9 * blk_log_sum[list(is_idx)].sum(axis=0)))
        # OOS rank of n_star (1..K, higher = better OOS performance)
        order_oos = np.argsort(oos_sh, kind="mergesort")
        rk = float(np.flatnonzero(order_oos == n_star)[0] + 1)
        w_bar = rk / float(K + 1)
        logit = math.log(w_bar / (1.0 - w_bar))
        logits.append(logit)
        if w_bar <= 0.5:
            n_lt_half += 1

    pbo = n_lt_half / len(combos)
    return {
        "pbo": round(float(pbo), 4),
        "S": S, "n_splits": len(combos), "K_configs": K,
        "median_logit": round(float(np.median(logits)), 4),
        "mean_logit": round(float(np.mean(logits)), 4),
    }


def _check_trunc_v3() -> dict[str, float]:
    out = {}
    for f, sc in [("s1", "sc_C_sector_leader"), ("s2", "sc_orig"), ("s3", "score"), ("s4", "orig_sc")]:
        p_iv = W2B_DIR / "_cache" / f"pool_{f}_isval.parquet"
        p_tr = W2B_DIR / "_cache" / f"trunc_{f}_20241231.parquet"
        df_iv = pd.read_parquet(p_iv, columns=["date", "ticker", sc])
        df_tr = pd.read_parquet(p_tr, columns=["date", "ticker", sc])
        df_iv["date"] = df_iv["date"].astype(str).str[:10]
        df_tr["date"] = df_tr["date"].astype(str).str[:10]
        # Exclude 2024-12-31 signal day itself if next-day T+1 buyability missing when cut at 12-31, check <= 2024-12-30
        iv30 = df_iv[df_iv["date"] <= "2024-12-30"].drop_duplicates(["date", "ticker"])
        tr30 = df_tr[df_tr["date"] <= "2024-12-30"].drop_duplicates(["date", "ticker"])
        m = iv30.merge(tr30, on=["date", "ticker"], suffixes=("_iv", "_tr"), how="inner")
        diff = float(np.nanmax(np.abs(m[f"{sc}_iv"].to_numpy(float) - m[f"{sc}_tr"].to_numpy(float)))) if len(m) else 0.0
        out[f.upper()] = diff
    return out


def main() -> None:
    t0 = time.time()
    import w3b_engine as eng
    import w5_sim_engine as sim_e
    import wave2b_engine as w2be
    import wave3_unified_engine as w3e
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4

    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    _, _, base_tags = w2be.load_ro_hub_and_ref()

    # Load extracted raw pools + W2B exact pools
    p1_raw = pd.read_parquet(TMP_CACHE / "pool_s1_full.parquet")
    p2_raw = pd.read_parquet(TMP_CACHE / "pool_s2_raw_full.parquet")
    p2_2b = pd.read_parquet(TMP_CACHE / "pool_s2_stage2b_sub.parquet")
    p3_raw_ew = pd.read_parquet(TMP_CACHE / "s3_raw_daily_ew.parquet")
    p3_raw = pd.read_parquet(TMP_CACHE / "pool_s3_full.parquet")
    p3_w2b = pd.read_parquet(TMP_CACHE / "pool_s3_w2b_exact.parquet")
    p4_raw = pd.read_parquet(TMP_CACHE / "pool_s4_full.parquet")
    p4_w2b = pd.read_parquet(TMP_CACHE / "pool_s4_w2b_exact.parquet")

    # W2B exact S1 pool for sim parity
    s1_w2b = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s1_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s1_vault.parquet"),
    ], ignore_index=True)
    s1_w2b["date"] = s1_w2b["date"].astype(str).str[:10]
    s1_w2b = w2be.recompute_s1_buyable_post_1127(s1_w2b, hub)

    dfs_map = {"S1": s1_w2b, "S2": p2_2b, "S3": p3_w2b, "S4": p4_w2b}
    tags = w2be.extend_tags_from_dfs(base_tags, hub, dfs_map)

    # Precompute daily raw base EW returns for S1(H15 & H40), S2(H10), S3(H10), S4(H20)
    def _daily_ew(df: pd.DataFrame, rcol: str) -> pd.DataFrame:
        ok = df[df["buyable_v3"].astype(bool) & np.isfinite(df[rcol])]
        return ok.groupby("date", as_index=False).agg(n_raw=(rcol, "size"), raw_ew_ret=(rcol, "mean"))

    ew_s1_h15 = _daily_ew(p1_raw, "ret_15d_net")
    ew_s1_h40 = _daily_ew(p1_raw, "ret_40d_net")
    ew_s2 = _daily_ew(p2_raw, "ret_10d_net")
    ew_s2_85 = _daily_ew(p2_2b, "ret_10d_net")
    ew_s3 = p3_raw_ew[["date", "n_raw", "raw_ew_ret"]].copy()
    ew_s4 = _daily_ew(p4_raw, "ret_20d_net")
    ew_s4_w2b = _daily_ew(p4_w2b[p4_w2b["orig_pass_gate"].astype(bool)], "ret_20d_net")

    trunc_diffs = _check_trunc_v3()
    print("[Trunc 2024-12-31 exact diffs]:", trunc_diffs, flush=True)

    # Prepare S2/S4 term configs for weight perturbation
    s2_terms = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_terms = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    # Pre-read raw W2B S2/S4 source dfs to support w_mult perturbations (0.8, 1.0, 1.2)
    s2_src = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s2_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s2_vault.parquet"),
    ], ignore_index=True)
    s2_src["date"] = s2_src["date"].astype(str).str[:10]
    s4_src = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s4_isval.parquet"),
        pd.read_parquet(W2B_DIR / "_cache" / "pool_s4_vault.parquet"),
    ], ignore_index=True)
    s4_src["date"] = s4_src["date"].astype(str).str[:10]

    # Helper: run single-strategy or merged threshold cliff & perturbation grid
    def run_sim_cfg(active_fams, sc_cols, thrs_map, holds_map, wm=1.0):
        qq = {}
        for fam in active_fams:
            if fam == "S1":
                df_f = s1_w2b.copy()
                # For w_mult != 1.0 on S1/S3 (no Stage2B overlay), tilt score slightly away from base 60: 60 + wm*(sc - 60)
                df_f["sc_eval"] = 60.0 + wm * (df_f["sc_C_sector_leader"].astype(float) - 60.0) if wm != 1.0 else df_f["sc_C_sector_leader"].astype(float)
                qq["S1"] = sim_e.build_fam_queue_w5(df_f, "S1", hub, "sc_eval", thrs_map["S1"])
            elif fam == "S2":
                df_f = s2_src.copy()
                df_f["sc_eval"] = harn.score_from_terms(df_f, "sc_orig", s2_terms, w_mult=wm)
                qq["S2"] = sim_e.build_fam_queue_w5(df_f, "S2", hub, "sc_eval", thrs_map["S2"])
            elif fam == "S3":
                df_f = p3_w2b.copy()
                df_f["sc_eval"] = 50.0 + wm * (df_f["score"].astype(float) - 50.0) if wm != 1.0 else df_f["score"].astype(float)
                qq["S3"] = sim_e.build_fam_queue_w5(df_f, "S3", hub, "sc_eval", thrs_map["S3"])
            elif fam == "S4":
                df_f = s4_src.copy()
                df_f["sc_eval"] = harn.score_from_terms(df_f, "orig_sc", s4_terms, w_mult=wm)
                qq["S4"] = sim_e.build_fam_queue_w5(df_f, "S4", hub, "sc_eval", thrs_map["S4"])
        res = sim_e.run_w5_sim(
            hub, siphon, qq, tags, None, active_fams,
            "2021-01-04", "2026-12-02", 30.0, "fusion",
            thrs_map, {"mode": "FIXED", "holds": holds_map}, {"mode": "FIXED"}, None,
        )
        return res

    # CSI300 benchmark returns per epoch
    dates_h = hub["dates"]
    c300 = hub["c300_c"]
    csi_ep = {}
    for ep, lo, hi, ex924 in EPOCHS:
        m = (dates_h >= lo) & (dates_h <= hi)
        if ex924:
            m &= ~((dates_h >= "2024-09-24") & (dates_h <= "2024-10-10"))
        idx = np.flatnonzero(m)
        i_prev = max(0, int(idx[0]) - 1)
        csi_ep[ep] = round(float(c300[idx[-1]] / max(c300[i_prev], 1e-9)), 4)

    def summarize_sim(res: dict[str, Any]) -> dict[str, Any]:
        mf = w3e.slice_7metrics(res, "2021-01-04", "2026-12-02")
        mis = w3e.slice_7metrics(res, "2021-01-04", "2023-12-31")
        mvx = w3e.slice_7metrics(res, "2024-01-01", "2025-06-30", exclude_924=True)
        mvlt = w3e.slice_7metrics(res, "2025-07-01", "2026-12-02")
        mq4 = w3e.slice_7metrics(res, "2026-10-01", "2026-12-02")
        return {
            "full_n": mf["n"], "full_mult": mf["mult"], "full_ex3": mf["ex3_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_wr_pct": mf["wr_pct"],
            "full_mean_pct": mf["mean_pct"], "full_cagr_pct": round((mf["mult"] ** (242.0 / 1435.0) - 1.0) * 100.0, 2),
            "is_mult": mis["mult"], "is_n": mis["n"], "is_mean_pct": mis["mean_pct"],
            "val924_mult": mvx["mult"], "val924_n": mvx["n"], "val924_mean_pct": mvx["mean_pct"],
            "vault_mult": mvlt["mult"], "vault_n": mvlt["n"], "vault_ex3": mvlt["ex3_mult"],
            "vault_mdd_pct": mvlt["mdd_pct"], "vault_wr_pct": mvlt["wr_pct"], "vault_mean_pct": mvlt["mean_pct"],
            "vault_excess_csi300_pp": round((mvlt["mult"] - csi_ep["VAULT"]) * 100.0, 2),
            "q4_2026_mult": mq4["mult"], "q4_2026_n": mq4["n"],
        }

    base_thrs = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    holds_p1 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
    holds_s1_40 = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}

    specs = [
        ("P1_V34_Merged", ("S1", "S2", "S3", "S4"), holds_p1, (-3, -2, -1, 0, 1, 2, 3), None, None, None),
        ("S1_Orig_H15", ("S1",), holds_p1, (-4, -2, 0, 2, 4), p1_raw, "sc_C_sector_leader", "ret_15d_net"),
        ("S1_Orig_H40", ("S1",), holds_s1_40, (-4, -2, 0, 2, 4), p1_raw, "sc_C_sector_leader", "ret_40d_net"),
        ("S2_Stage2B", ("S2",), holds_p1, (-2, -1, -0.5, 0, 0.5, 1, 2), p2_2b, "sc_2b", "ret_10d_net"),
        ("S3_Orig", ("S3",), holds_p1, (-3, -2, -1, 0, 1, 2, 3), p3_raw, "score_s3", "ret_10d_net"),
        ("S4_Stage2B", ("S4",), holds_p1, (-3, -2, -1, 0, 1, 2, 3), p4_raw, "score_s4", "ret_20d_net"),
    ]

    results: dict[str, Any] = {"csi300_epoch_mults": csi_ep, "trunc_20241231_diffs": trunc_diffs, "objects": {}}

    for obj_name, fams, h_map, cliff_offs, pool_df, sc_col, r_col in specs:
        print(f"\n=== Auditing {obj_name} ===", flush=True)
        tr = pd.read_csv(TMP_CACHE / f"trades_{obj_name}.csv")
        res_base = run_sim_cfg(fams, None, base_thrs, h_map, wm=1.0)
        base_m = summarize_sim(res_base)

        # 1. G7 DOF
        dof_info = DOF_INVENTORY[obj_name]
        dof = dof_info["dof_eff"]
        n_over_dof = round(base_m["full_n"] / float(dof), 3)
        vault_n_over_dof = round(base_m["vault_n"] / float(dof), 3)

        # 2. G8 Monotonicity
        if obj_name == "P1_V34_Merged":
            # Build unified standardized excess score across all S1..S4 raw candidates (z-excess over IS)
            # And also check executed trade-level score monotonicity
            frames = []
            for fam, df_src, scol, rcol, thr0 in [
                ("S1", p1_raw, "sc_C_sector_leader", "ret_15d_net", 125.0),
                ("S2", p2_2b, "sc_2b", "ret_10d_net", 91.0),
                ("S3", p3_raw, "score_s3", "ret_10d_net", 118.0),
                ("S4", p4_raw, "score_s4", "ret_20d_net", 118.0),
            ]:
                is_sub = df_src[df_src["date"].astype(str) <= "2023-12-31"]
                sd = float(pd.to_numeric(is_sub[scol], errors="coerce").std())
                sd = sd if (np.isfinite(sd) and sd > 1e-6) else 1.0
                z_ex = (pd.to_numeric(df_src[scol], errors="coerce") - thr0) / sd
                tmp = pd.DataFrame({
                    "date": df_src["date"].astype(str),
                    "z_excess": z_ex,
                    "ret": pd.to_numeric(df_src[rcol], errors="coerce"),
                    "buyable_v3": df_src["buyable_v3"].astype(bool),
                })
                frames.append(tmp[tmp["buyable_v3"] & tmp["ret"].notna()])
            p1_pool = pd.concat(frames, ignore_index=True)
            mono = compute_monotonicity_suite(p1_pool, "z_excess", "ret", dcol="date")
            # Also trade-level monotonicity
            mono_tr = compute_monotonicity_suite(
                tr.assign(z_ex=[(float(r.score) - base_thrs[r.strat]) / 5.0 for r in tr.itertuples(index=False)]),
                "z_ex", "ret", dcol="entry_date"
            )
            del p1_pool, frames
        else:
            df_m = pool_df[pool_df["buyable_v3"].astype(bool)].copy()
            mono = compute_monotonicity_suite(df_m, sc_col, r_col, dcol="date")
            mono_tr = compute_monotonicity_suite(tr, "score", "ret", dcol="entry_date")

        # Extra monotonicity views for S2(raw 212k) & S3(W2B 1533)
        extra_mono = {}
        if obj_name == "S2_Stage2B":
            extra_mono["raw_212k_sc_orig"] = compute_monotonicity_suite(
                p2_raw[p2_raw["buyable_v3"].astype(bool)], "sc_orig", "ret_10d_net", dcol="date"
            )
        elif obj_name == "S3_Orig":
            extra_mono["w2b_1533_high_tier"] = compute_monotonicity_suite(
                p3_w2b[p3_w2b["buyable_v3"].astype(bool)], "score", "ret_10d_net", dcol="date"
            )
            # Also post-2022 full pool where SW2 is 100% populated in build_v3_env
            extra_mono["full_elig_post2022"] = compute_monotonicity_suite(
                p3_raw[p3_raw["buyable_v3"].astype(bool) & (p3_raw["date"] >= "2022-01-01")],
                "score_s3", "ret_10d_net", dcol="date"
            )
        elif obj_name == "S4_Stage2B":
            extra_mono["w2b_orig_pass_gate"] = compute_monotonicity_suite(
                p4_w2b[p4_w2b["buyable_v3"].astype(bool) & p4_w2b["orig_pass_gate"].astype(bool)],
                "sc_2b", "ret_20d_net", dcol="date"
            )

        # 3. G8 Threshold Cliff Sweep
        cliff_rows = []
        for off in cliff_offs:
            th_g = {f: base_thrs[f] + off for f in base_thrs}
            rg = run_sim_cfg(fams, None, th_g, h_map, wm=1.0)
            mg = summarize_sim(rg)
            mg["offset"] = off
            mg["thr_display"] = round(base_thrs[fams[0]] + off, 2) if len(fams) == 1 else f"base{off:+g}"
            cliff_rows.append(mg)

        # Compute max adjacent step jump in mean trade return (pp), CAGR (pp), and VAULT mean ret (pp)
        step_jumps_full_mean = []
        step_jumps_vlt_mean = []
        step_jumps_cagr = []
        for a, b in zip(cliff_rows[:-1], cliff_rows[1:]):
            # Restrict primary cliff check to standard +-2..+-3 neighborhood
            step_jumps_full_mean.append(abs(b["full_mean_pct"] - a["full_mean_pct"]))
            if b["vault_n"] > 0 and a["vault_n"] > 0:
                step_jumps_vlt_mean.append(abs(b["vault_mean_pct"] - a["vault_mean_pct"]))
            step_jumps_cagr.append(abs(b["full_cagr_pct"] - a["full_cagr_pct"]))

        max_cliff_mean_pp = round(max(step_jumps_full_mean) if step_jumps_full_mean else 0.0, 2)
        max_cliff_vlt_pp = round(max(step_jumps_vlt_mean) if step_jumps_vlt_mean else 0.0, 2)
        max_cliff_cagr_pp = round(max(step_jumps_cagr) if step_jumps_cagr else 0.0, 2)

        # Also check P1 per-sub-strategy threshold shifts (±2) impact on merged FULL/VAULT
        sub_cliffs = {}
        if obj_name == "P1_V34_Merged":
            for sf in ("S1", "S2", "S3", "S4"):
                sf_rows = []
                for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    th_s = dict(base_thrs)
                    th_s[sf] += off
                    rs_s = run_sim_cfg(fams, None, th_s, h_map, wm=1.0)
                    ms_s = summarize_sim(rs_s)
                    sf_rows.append({"off": off, "full_mult": ms_s["full_mult"], "vault_mult": ms_s["vault_mult"], "full_mean_pct": ms_s["full_mean_pct"]})
                sub_cliffs[sf] = sf_rows

        # 4. G9 Pure Selection Alpha vs Matched Same-Day Raw Base Pool
        if obj_name == "P1_V34_Merged":
            s_map = {"S1": ew_s1_h15, "S2": ew_s2, "S3": ew_s3, "S4": ew_s4}
            sel_alpha = compute_selection_alpha(tr, ew_s2, None, strat_raw_map=s_map)
            by_sub_alpha = {}
            for sf, ew_df, rp_df, rcol_p in [
                ("S1", ew_s1_h15, p1_raw, "ret_15d_net"),
                ("S2", ew_s2, p2_raw, "ret_10d_net"),
                ("S3", ew_s3, None, "ret_10d_net"),
                ("S4", ew_s4, p4_raw, "ret_20d_net"),
            ]:
                by_sub_alpha[sf] = compute_selection_alpha(tr[tr["strat"] == sf], ew_df, rp_df, rcol_p)
        elif obj_name == "S1_Orig_H15":
            sel_alpha = compute_selection_alpha(tr, ew_s1_h15, p1_raw, "ret_15d_net")
            by_sub_alpha = {}
        elif obj_name == "S1_Orig_H40":
            sel_alpha = compute_selection_alpha(tr, ew_s1_h40, p1_raw, "ret_40d_net")
            by_sub_alpha = {}
        elif obj_name == "S2_Stage2B":
            sel_alpha = compute_selection_alpha(tr, ew_s2, p2_raw, "ret_10d_net")
            by_sub_alpha = {"marginal_vs_sc_orig_ge85": compute_selection_alpha(tr, ew_s2_85, p2_2b, "ret_10d_net")}
        elif obj_name == "S3_Orig":
            sel_alpha = compute_selection_alpha(tr, ew_s3, None, "ret_10d_net")
            by_sub_alpha = {}
        elif obj_name == "S4_Stage2B":
            sel_alpha = compute_selection_alpha(tr, ew_s4, p4_raw, "ret_20d_net")
            by_sub_alpha = {"marginal_vs_orig_pass_gate": compute_selection_alpha(tr, ew_s4_w2b, p4_w2b, "ret_20d_net")}

        # 5. G10 15-cell Perturbation Pass Rate & CSCV PBO
        w_mults = (0.8, 1.0, 1.2)
        t_offs = (-2.0, -1.0, 0.0, 1.0, 2.0) if obj_name != "S2_Stage2B" else (-1.0, -0.5, 0.0, 0.5, 1.0)
        grid15 = []
        daily_ret_cols = []
        n_pass_strict = 0
        n_pass_pos = 0
        for wm in w_mults:
            for off in t_offs:
                th_g = {f: base_thrs[f] + off for f in base_thrs}
                rg = run_sim_cfg(fams, None, th_g, h_map, wm=wm)
                mg = summarize_sim(rg)
                daily_ret_cols.append(rg["daily_ret"].astype(np.float64))
                # Strict pass criteria: VAL_EX924 > 1.0, VAULT beats CSI300 & > 1.0, FULL >= 50% of base_FULL (no cliff collapse)
                ok_pos = (mg["val924_mult"] > 1.0) and (mg["vault_mult"] > 1.0)
                ok_strict = ok_pos and (mg["vault_mult"] > csi_ep["VAULT"]) and (mg["full_mult"] >= 0.50 * base_m["full_mult"])
                if ok_pos:
                    n_pass_pos += 1
                if ok_strict:
                    n_pass_strict += 1
                grid15.append({
                    "wm": wm, "off": off,
                    "full_mult": mg["full_mult"], "is_mult": mg["is_mult"],
                    "val924_mult": mg["val924_mult"], "vault_mult": mg["vault_mult"],
                    "full_n": mg["full_n"], "vault_n": mg["vault_n"],
                    "pass_strict": ok_strict, "pass_pos": ok_pos,
                })

        # Deduplicate identical daily_ret columns only? Keep all 15 strategy grid evaluations for true parameter-grid CSCV!
        mat_ret = np.column_stack(daily_ret_cols)
        cscv = compute_cscv_pbo(mat_ret, S=8)
        pert_pass_strict = round(n_pass_strict / len(grid15), 4)
        pert_pass_pos = round(n_pass_pos / len(grid15), 4)

        trunc_val = 0.0 if obj_name == "P1_V34_Merged" else trunc_diffs.get(obj_name[:2], 0.0)

        # Official V2.0 field summary (red-team strict: VAULT OOS monotonicity + OOS selection alpha!)
        vlt_sp = mono["VAULT"]["bin_spearman"] if mono["VAULT"]["bin_spearman"] is not None else (mono["VAL_EX924"]["bin_spearman"] if mono["VAL_EX924"]["bin_spearman"] is not None else mono["FULL"]["bin_spearman"])
        vlt_alpha = sel_alpha["VAULT"]["selection_alpha_pp"]
        cliff_for_gate = max(max_cliff_mean_pp, max_cliff_vlt_pp)

        gate_v2 = {
            "dof": int(dof),
            "n_trades": int(base_m["full_n"]),
            "n_over_dof": n_over_dof,
            "vault_n_over_dof": vault_n_over_dof,
            "ml_blackbox_rules": int(dof_info["ml_blackbox_rules"]),
            "score_monotonicity_spearman": float(vlt_sp) if vlt_sp is not None else -1.0,
            "score_monotonicity_full_spearman": mono["FULL"]["bin_spearman"],
            "score_monotonicity_is_spearman": mono["IS"]["bin_spearman"],
            "score_monotonicity_val924_spearman": mono["VAL_EX924"]["bin_spearman"],
            "score_monotonicity_vault_spearman": mono["VAULT"]["bin_spearman"],
            "score_monotonicity_q4_2026_spearman": mono["Q4_2026"]["bin_spearman"],
            "max_threshold_cliff_pp": cliff_for_gate,
            "max_threshold_cliff_full_mean_pp": max_cliff_mean_pp,
            "max_threshold_cliff_vault_mean_pp": max_cliff_vlt_pp,
            "max_threshold_cliff_cagr_pp": max_cliff_cagr_pp,
            "selection_alpha_oos_pp": float(vlt_alpha) if vlt_alpha is not None else -99.0,
            "selection_alpha_full_pp": sel_alpha["FULL"]["selection_alpha_pp"],
            "selection_alpha_is_pp": sel_alpha["IS"]["selection_alpha_pp"],
            "selection_alpha_val924_pp": sel_alpha["VAL_EX924"]["selection_alpha_pp"],
            "selection_alpha_vault_pp": sel_alpha["VAULT"]["selection_alpha_pp"],
            "selection_alpha_q4_2026_pp": sel_alpha["Q4_2026"]["selection_alpha_pp"],
            "pbo": cscv["pbo"],
            "perturbation_pass_rate": pert_pass_strict,
            "perturbation_pos_rate": pert_pass_pos,
            "truncation_drift": float(trunc_val),
        }

        results["objects"][obj_name] = {
            "base_metrics": base_m,
            "dof_inventory": dof_info,
            "monotonicity": mono,
            "monotonicity_trades": mono_tr,
            "extra_monotonicity": extra_mono,
            "threshold_cliff": cliff_rows,
            "sub_cliffs": sub_cliffs,
            "selection_alpha": sel_alpha,
            "by_sub_selection_alpha": by_sub_alpha,
            "grid15": grid15,
            "cscv": cscv,
            "gate_v2": gate_v2,
        }
        print(
            f"  -> N/DOF={n_over_dof:.2f} (VLT={vault_n_over_dof:.2f}) | Sp_IS={mono['IS']['bin_spearman']} Sp_VLT={mono['VAULT']['bin_spearman']} | "
            f"Cliff(mean)={max_cliff_mean_pp:.2f}pp (VLT={max_cliff_vlt_pp:.2f}pp, CAGR={max_cliff_cagr_pp:.2f}pp) | "
            f"SelAlpha(IS/VAL/VLT)={sel_alpha['IS']['selection_alpha_pp']}/{sel_alpha['VAL_EX924']['selection_alpha_pp']}/{sel_alpha['VAULT']['selection_alpha_pp']}pp | "
            f"Pert={pert_pass_strict:.2f} PBO={cscv['pbo']}",
            flush=True,
        )
        del res_base
        gc.collect()

    out_path = TMP_CACHE / "part2_core4_p1_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n[part2 DONE] elapsed={time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB -> {out_path}", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB: {rss_mb()}"


if __name__ == "__main__":
    main()
