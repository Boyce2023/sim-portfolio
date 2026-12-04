#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1f_clean_14dof_is_val.py — Centered LOO inside Branch A & B, 14-DOF Unified Core & IS/VAL 50x MC check."""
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


def eval_vec(df_iv: pd.DataFrame, mask: np.ndarray, score: np.ndarray, daily_idx: dict, meta: dict, label: str) -> tuple[float, float, float]:
    cal_iv = [d for d in meta["cal_eval"] if d <= "2024-12-31"]
    csi_iv = meta["csi_r"][: len(cal_iv)]
    sub = df_iv[mask].copy()
    sub["score"] = score[mask]
    if sub.empty:
        print(f"  {label:30s} | EMPTY")
        return 0.0, 0.0, 1.0
    rl = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
    sub["exit_date"] = [x["exit_date"] for x in rl]; sub["exit_hhmm"] = [x["exit_hhmm"] for x in rl]
    sub["ret_030"] = [x["net_ret"] for x in rl]; sub["mtm_030"] = [x["mtm"] for x in rl]
    sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
    ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
    eiv, siv = ev["daily_ew"]["IS_VAL"], ev["slot"]["IS_VAL"]
    print(f"  {label:30s} | sig={len(sub):3d} sl={len(sl):3d} | EW_IV={eiv['mean_pct']:+5.2f}%(sel={eiv['sel_alpha_pp']:+5.2f}) | SL_IV={siv['mean_pct']:+5.2f}%(ex3={siv['ex3_pct']:+5.2f},nav={siv['nav']:5.2f}x,mdd={siv['mdd_pct']:4.1f}%)")
    return float(eiv["mean_pct"] or 0), float(siv["mean_pct"] or 0), float(siv["nav"] or 1)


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
    p_sr = df_iv["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df_iv["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    mkt20_yz = df_iv["mkt20_yz0925"].fillna(0).to_numpy(float)
    d10_st = df_iv["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df_iv["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df_iv["d10_yizi_open"].fillna(0).to_numpy(float)
    d10_seal_bps = df_iv["d10_seal_mkt_bps"].fillna(0).to_numpy(float)
    d10_rk5 = df_iv["d10_ret5_rk"].fillna(999).to_numpy(float)
    p_str_cnt = df_iv["plate_0925_strong_cnt_ex"].fillna(0).to_numpy(float)
    p_str_frac = df_iv["plate_0925_strong_frac_ex"].fillna(0).to_numpy(float)
    p_yz_ex = df_iv["plate_0925_yz_cnt_ex"].fillna(0).to_numpy(float)
    amt20_bps = df_iv["stk_amt20_mkt_bps"].fillna(0).to_numpy(float)
    amt_vs_ma20 = df_iv["stk_amt_vs_ma20"].fillna(0).to_numpy(float)
    amt_mkt_bps = df_iv["stk_amt_mkt_bps"].fillna(0).to_numpy(float)

    # Zero-centered Branch B terms (so dropping any term keeps threshold ~ 0)
    b_terms = {
        "d10_st": pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [-4.0, 1.0, 3.0, 4.0]),
        "d10_seal": pwl(d10_seal_bps, [0.0, 0.5, 1.5, 3.5], [-4.0, -1.0, 2.0, 4.0]),
        "d10_op": np.where(d10_yz >= 1, 3.0, pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 0.0, 2.0, 3.0])),
        "p_cnt": pwl(p_str_cnt, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 0.0, 3.0, 1.0, -1.0]),
        "p_frac": pwl(p_str_frac, [0.0, 0.04, 0.10, 0.22, 0.35], [-4.0, 0.0, 3.0, -1.0, -6.0]),
        "pr1": pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 0.0, 4.0, 2.0, -1.0]),
        "rk5": pwl(d10_rk5, [1.0, 2.0, 3.0, 6.0], [3.0, 2.0, -2.0, -8.0]),
        "op": pwl(op, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 0.0, 3.0, 4.0, 0.0, -14.0]),
        "amt20": pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, -1.0, 3.0, 3.0, 0.0]),
    }
    elig_b = df_iv["hygiene_std"].to_numpy(bool) & (df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (~df_iv["prev_is_zt"].fillna(False).to_numpy(bool))
    dem = pwl(mkt20_yz, [0.0, 0.5, 1.5], [0.0, -2.0, -12.0])
    full_b = sum(b_terms.values()) + 0.5 * dem

    print("=== 1. Centered LOO inside Branch B (IS+VAL, matched top ~220 signals) ===")
    # Evaluate base and each drop by taking exact top-N quantile (n=220) in elig_b to prevent threshold shift distortion!
    for drop_k in [None] + list(b_terms.keys()):
        sb = full_b - (b_terms[drop_k] if drop_k else 0.0)
        vals = sb[elig_b]
        thr = float(np.quantile(vals, 1.0 - 220.0 / len(vals)))
        m = elig_b & (sb >= thr)
        eval_vec(df_iv, m, sb + 1e-4 * amt_mkt_bps, daily_idx, meta, f"B_top220_drop_{drop_k or 'NONE'}")

    # Test compact 6-term Branch B (drop weakest/redundant terms) -> 14 total DOF!
    # Wait let's test dropping rk5 and d10_op (or p_frac) at fixed threshold >= 6.0 / >= 7.0
    print("\n=== 2. Compact Unified Core (14 DOF) IS/VAL Check ===")
    # Compact Branch B: d10_st + d10_seal + p_cnt + pr1 + op + amt20 (6 curves, zero-centered!)
    # Wait: what if we keep d10_op inside a single leader spillover score or test 6 vs 7 terms?
    b_compact_6 = b_terms["d10_st"] + b_terms["d10_seal"] + b_terms["p_cnt"] + b_terms["pr1"] + b_terms["op"] + b_terms["amt20"] + 0.5 * dem
    b_compact_7 = b_compact_6 + b_terms["p_frac"]
    b_compact_7b = b_compact_6 + b_terms["d10_op"]
    for nm, sb in [("B6_comp", b_compact_6), ("B7_pfrac", b_compact_7), ("B7_d10op", b_compact_7b)]:
        for thr in (4.0, 6.0, 8.0):
            eval_vec(df_iv, elig_b & (sb >= thr), sb + 1e-4 * amt_mkt_bps, daily_idx, meta, f"{nm}>={thr}")


if __name__ == "__main__":
    main()
