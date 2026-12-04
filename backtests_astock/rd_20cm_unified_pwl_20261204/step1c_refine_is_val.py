#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1c_refine_is_val.py — Strictly IS/VAL check of Branch C viability + Branch A/B nested core refinement."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

PB_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_sector_playbooks_20261204")
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(PB_DIR) not in sys.path:
    sys.path.insert(0, str(PB_DIR))
import _sim_eval_lib as sel  # noqa: E402


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)
    return float(res) if np.ndim(x) == 0 else res


def quick_eval(df_iv: pd.DataFrame, mask: np.ndarray, score: np.ndarray, daily_idx: dict, meta: dict, label: str, hm: str = "simple2") -> None:
    sub = df_iv[mask].copy()
    sub["score"] = score[mask]
    if sub.empty:
        print(f"  {label:32s} | EMPTY")
        return
    cal_iv = [d for d in meta["cal_eval"] if d <= "2024-12-31"]
    csi_iv = meta["csi_r"][: len(cal_iv)]
    res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type="open")
             for c6, dt_s in zip(sub["c6"], sub["dt"])]
    sub["exit_date"] = [x["exit_date"] for x in res_l]
    sub["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
    sub["ret_030"] = [x["net_ret"] for x in res_l]
    sub["mtm_030"] = [x["mtm"] for x in res_l]
    sl = sel.select_single_slot(sub, sort_col="score", buy_hhmm=925)
    ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"][f"{hm}_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
    ei, evl = ev["daily_ew"]["IS"], ev["daily_ew"]["VAL"]
    si, svl = ev["slot"]["IS"], ev["slot"]["VAL"]
    eiv, siv = ev["daily_ew"]["IS_VAL"], ev["slot"]["IS_VAL"]
    print(
        f"  {label:32s} | EW IS(d={ei['n']:3d}):{ei['mean_pct'] or 0:+5.2f}%(sel={ei['sel_alpha_pp'] or 0:+5.2f}) "
        f"VAL(d={evl['n']:3d}):{evl['mean_pct'] or 0:+5.2f}%(sel={evl['sel_alpha_pp'] or 0:+5.2f}) | "
        f"SL IS(n={si['n']:3d}):{si['mean_pct'] or 0:+5.2f}%(ex3={si['ex3_pct'] or 0:+5.2f}) "
        f"VAL(n={svl['n']:2d}):{svl['mean_pct'] or 0:+5.2f}%(ex3={svl['ex3_pct'] or 0:+5.2f}) "
        f"| IV_SL:{siv['nav']:5.2f}x mdd={siv['mdd_pct']:4.1f}%"
    )


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "panel20_enriched.parquet")
    df_iv = df[(df["dt"] <= "2024-12-31") & df["hygiene_std"]].copy().reset_index(drop=True)
    del df
    with open(PB_DIR / "_cache/daily_idx20_full.pkl", "rb") as f:
        daily_idx = pickle.load(f)
    with open(CACHE_DIR / "meta_enriched.pkl", "rb") as f:
        meta = pickle.load(f)

    op = df_iv["open_ret"].to_numpy(float)
    pr1 = df_iv["prev_ret"].fillna(0).to_numpy(float)
    pr5 = df_iv["prev_ret_5d"].fillna(0).to_numpy(float)
    pr20 = df_iv["prev_ret_20d"].fillna(0).to_numpy(float)
    p_sr = df_iv["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df_iv["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    p_zt120 = df_iv["prev_zt_cnt_120d"].fillna(0).to_numpy(float)
    mkt20_zt = df_iv["prev_mkt20_zt"].fillna(0).to_numpy(float)
    mkt20_yz = df_iv["mkt20_yz0925"].fillna(0).to_numpy(float)
    d10_st = df_iv["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df_iv["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df_iv["d10_yizi_open"].fillna(0).to_numpy(float)
    d10_seal_bps = df_iv["d10_seal_mkt_bps"].fillna(0).to_numpy(float)
    d10_rk5 = df_iv["d10_ret5_rk"].fillna(999).to_numpy(float)
    d10_lag = df_iv["d10_lead_lag_5d"].fillna(0).to_numpy(float)
    p_str_cnt = df_iv["plate_0925_strong_cnt_ex"].fillna(0).to_numpy(float)
    p_str_frac = df_iv["plate_0925_strong_frac_ex"].fillna(0).to_numpy(float)
    amt20_bps = df_iv["stk_amt20_mkt_bps"].fillna(0).to_numpy(float)
    amt_vs_ma20 = df_iv["stk_amt_vs_ma20"].fillna(0).to_numpy(float)

    print("=== 1. Branch C deep IS/VAL check (any viable sub-regime?) ===")
    elig_c_base = (df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 3) & (p_zt120 >= 2) & (d10_lag >= 0.10) & (~df_iv["prev_is_zt"].fillna(False).to_numpy(bool))
    for nm, m, hm in [
        ("C_d10>=3_zt120>=2_div[-3,3]", elig_c_base & (op >= -0.03) & (op <= 0.03), "simple2"),
        ("C_d10>=3_zt120>=2_div_t5", elig_c_base & (op >= -0.03) & (op <= 0.03), "t5_close"),
        ("C_d10>=3_zt120>=2_pr1>=4", elig_c_base & (pr1 >= 0.04) & (op >= -0.02) & (op <= 0.05), "simple2"),
        ("C_d10>=3_zt120>=2_res>0.06", elig_c_base & (p_str_frac >= 0.06) & (pr1 >= 0.04) & (op >= -0.02) & (op <= 0.05), "simple2"),
        ("C_d10>=3_zt120>=2_amt_res", elig_c_base & (p_str_cnt >= 3) & (amt_vs_ma20 >= 1.5) & (pr1 >= 0.04) & (op >= -0.02) & (op <= 0.04), "simple2"),
    ]:
        quick_eval(df_iv, m, pr1, daily_idx, meta, nm, hm=hm)

    print("\n=== 2. Branch A & Branch B PWL Refinement & Single-Core Nested Union (IS/VAL) ===")
    # Shared physical base for Branch A
    elig_a = (df_iv["prev_streak"].to_numpy() == 1) & (~df_iv["prev_is_yizi"].fillna(False).to_numpy(bool))
    sc_a = (
        pwl(op, [-0.08, -0.065, -0.045, -0.03, -0.01], [-8.0, 6.0, 12.0, 8.0, -8.0])
        + pwl(p_sr, [0.0, 0.05, 0.10, 0.22], [7.0, 6.0, 1.0, -10.0])
        + pwl(mkt20_yz, [0.0, 0.5, 1.5], [7.0, 5.0, -10.0])
        + pwl(p_zt60, [1.0, 2.0, 4.0], [-8.0, 6.0, 8.0])
        + pwl(mkt20_zt, [0.0, 11.0, 16.0, 24.0], [4.0, 3.0, -3.0, -12.0])
    )

    # Branch B (follow-effect)
    elig_b = (df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (~df_iv["prev_is_zt"].fillna(False).to_numpy(bool))
    sc_b = (
        pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [-2.0, 5.0, 8.0, 9.0])
        + pwl(d10_seal_bps, [0.0, 0.5, 1.5, 3.5], [-4.0, 1.0, 5.0, 7.0])
        + np.where(d10_yz >= 1, 5.0, pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 1.0, 4.0, 5.0]))
        + pwl(p_str_cnt, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 2.0, 7.0, 4.0, 1.0])
        + pwl(p_str_frac, [0.0, 0.04, 0.10, 0.22, 0.35], [-4.0, 2.0, 6.0, 0.0, -8.0])
        + pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 2.0, 7.0, 5.0, 1.0])
        + pwl(d10_rk5, [1.0, 2.0, 3.0, 6.0], [7.0, 5.0, 0.0, -8.0])
        + pwl(op, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 3.0, 6.0, 7.0, 2.0, -14.0])
        + pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, 0.0, 6.0, 6.0, 2.0])
    )

    for ta in (24.0, 26.0, 28.0):
        quick_eval(df_iv, elig_a & (sc_a >= ta), sc_a, daily_idx, meta, f"BranchA_sc>={ta}")
    for tb in (38.0, 39.0, 40.0, 41.0):
        quick_eval(df_iv, elig_b & (sc_b >= tb), sc_b, daily_idx, meta, f"BranchB_sc>={tb}")

    # Test single-core nested max with aligned offsets: (sc_a - ta) vs (sc_b - tb) -> normalized excess over branch threshold!
    # Plus mild resonance bonus (+3.0) if both hit or cross-resonance
    for ta, tb in [(24.0, 39.0), (26.0, 40.0), (26.0, 39.0), (25.0, 40.0)]:
        hit_a = elig_a & (sc_a >= ta)
        hit_b = elig_b & (sc_b >= tb)
        ex_a = np.where(hit_a, sc_a - ta, -1e9)
        ex_b = np.where(hit_b, sc_b - tb, -1e9)
        m_u = hit_a | hit_b
        sc_u = np.maximum(ex_a, ex_b) + np.where(hit_a & hit_b, 3.0, 0.0)
        quick_eval(df_iv, m_u, sc_u, daily_idx, meta, f"Unified_A({ta})_B({tb})")


if __name__ == "__main__":
    main()
