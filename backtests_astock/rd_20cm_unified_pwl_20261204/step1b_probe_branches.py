#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_probe_branches.py — Strictly IS/VAL probe across horizons & pwl() atomic features for Branch A, B, C."""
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


def eval_sub_horizons(sub: pd.DataFrame, daily_idx: dict, meta: dict, label: str) -> None:
    if sub.empty:
        print(f"  {label}: EMPTY")
        return
    cal_iv = [d for d in meta["cal_eval"] if d <= "2024-12-31"]
    csi_iv = meta["csi_r"][: len(cal_iv)]
    print(f"\n--- {label} (n_total={len(sub)}) ---")
    for hm in ("t1_close", "simple2", "t3_close", "ma5_trail"):
        res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type="open")
                 for c6, dt_s in zip(sub["c6"], sub["dt"])]
        s = sub.copy()
        s["exit_date"] = [x["exit_date"] for x in res_l]
        s["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
        s["ret_030"] = [x["net_ret"] for x in res_l]
        s["mtm_030"] = [x["mtm"] for x in res_l]
        sl = sel.select_single_slot(s, sort_col="score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(s, sl, meta["raw_bench_std"][f"{hm}_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        e_is, e_va = ev["daily_ew"]["IS"], ev["daily_ew"]["VAL"]
        s_is, s_va = ev["slot"]["IS"], ev["slot"]["VAL"]
        print(
            f"  {hm:10s} | EW IS(d={e_is['n']:3d}):{e_is['mean_pct'] or 0:+5.2f}%(sel={e_is['sel_alpha_pp'] or 0:+5.2f}) "
            f"VAL(d={e_va['n']:3d}):{e_va['mean_pct'] or 0:+5.2f}%(sel={e_va['sel_alpha_pp'] or 0:+5.2f}) | "
            f"SL IS(n={s_is['n']:3d}):{s_is['mean_pct'] or 0:+5.2f}%(ex3={s_is['ex3_pct'] or 0:+5.2f}) "
            f"VAL(n={s_va['n']:3d}):{s_va['mean_pct'] or 0:+5.2f}%(ex3={s_va['ex3_pct'] or 0:+5.2f})"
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
    p_low = df_iv["prev_low_ret"].fillna(0).to_numpy(float)
    p_sr = df_iv["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df_iv["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    p_zt120 = df_iv["prev_zt_cnt_120d"].fillna(0).to_numpy(float)
    p_big120 = df_iv["prev_big10_cnt_120d"].fillna(0).to_numpy(float)
    mkt20_zt = df_iv["prev_mkt20_zt"].fillna(0).to_numpy(float)
    mkt20_yz = df_iv["mkt20_yz0925"].fillna(0).to_numpy(float)
    d10_st = df_iv["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df_iv["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df_iv["d10_yizi_open"].fillna(0).to_numpy(float)
    d10_seal_bps = df_iv["d10_seal_mkt_bps"].fillna(0).to_numpy(float)
    d10_seal_rfmv = df_iv["d10_seal_rfmv_pct"].fillna(0).to_numpy(float)
    d10_rk5 = df_iv["d10_ret5_rk"].fillna(999).to_numpy(float)
    d10_lag = df_iv["d10_lead_lag_5d"].fillna(0).to_numpy(float)
    p_str_cnt = df_iv["plate_0925_strong_cnt_ex"].fillna(0).to_numpy(float)
    p_str_frac = df_iv["plate_0925_strong_frac_ex"].fillna(0).to_numpy(float)
    amt20_bps = df_iv["stk_amt20_mkt_bps"].fillna(0).to_numpy(float)
    amt_vs_ma20 = df_iv["stk_amt_vs_ma20"].fillna(0).to_numpy(float)
    real_turn = df_iv["prev_real_turn"].fillna(0).to_numpy(float)

    # === 1. Branch A PWL (20cm 首板弱分歧) ===
    elig_a = (df_iv["prev_streak"].to_numpy() == 1) & (~df_iv["prev_is_yizi"].fillna(False).to_numpy(bool))
    raw_a = (
        pwl(op, [-0.09, -0.07, -0.05, -0.03, -0.01, 0.02], [-8.0, 2.0, 12.0, 10.0, 2.0, -10.0])
        + pwl(p_sr, [0.0, 0.05, 0.12, 0.25], [8.0, 7.0, 1.0, -8.0])
        + pwl(mkt20_yz, [0.0, 0.5, 1.5, 3.0], [8.0, 6.0, -4.0, -12.0])
        + pwl(p_zt60, [1.0, 2.0, 4.0], [-8.0, 6.0, 8.0])
        + pwl(mkt20_zt, [0.0, 10.0, 16.0, 25.0], [5.0, 4.0, -2.0, -10.0])
        + pwl(p_low, [-0.15, 0.0, 0.05, 0.15], [4.0, 3.0, -2.0, -5.0])
    )
    for thr in (18.0, 22.0, 26.0, 30.0):
        ma = elig_a & (raw_a >= thr)
        sub = df_iv[ma].copy()
        sub["score"] = raw_a[ma]
        eval_sub_horizons(sub, daily_idx, meta, f"BranchA_pwl>={thr}")

    # === 2. Branch B PWL (游资强跟随 20cm 龙二, non-ZT allowed) ===
    elig_b = (df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (~df_iv["prev_is_zt"].fillna(False).to_numpy(bool))
    # 10cm leader strength: streak + seal_mkt_bps + leader morning open/yizi
    b_leader = (
        pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [0.0, 6.0, 9.0, 10.0])
        + pwl(d10_seal_bps, [0.0, 0.5, 1.5, 4.0], [-4.0, 1.0, 5.0, 7.0])
        + np.where(d10_yz >= 1, 5.0, pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 1.0, 4.0, 5.0]))
    )
    # Plate 09:25 morning breadth resonance (sweet spot: 2-6 strong peers, 5%-18% strong frac; penalize empty OR over-crowded climax)
    b_plate = (
        pwl(p_str_cnt, [0.0, 2.0, 4.0, 8.0, 15.0], [-6.0, 2.0, 7.0, 5.0, 2.0])
        + pwl(p_str_frac, [0.0, 0.04, 0.10, 0.22, 0.40], [-4.0, 2.0, 6.0, 0.0, -8.0])
    )
    # Stock own momentum + healthy divergence open + relative liquidity
    b_stock = (
        pwl(pr1, [0.02, 0.06, 0.09, 0.14, 0.19], [-10.0, 2.0, 7.0, 5.0, 1.0])
        + pwl(d10_rk5, [1.0, 2.0, 3.0, 6.0], [7.0, 5.0, 1.0, -8.0])
        + pwl(op, [-0.06, -0.02, 0.01, 0.045, 0.07, 0.10], [-6.0, 3.0, 6.0, 7.0, 2.0, -12.0])
        + pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, 0.0, 6.0, 6.0, 2.0])
    )
    raw_b = b_leader + b_plate + b_stock
    for thr in (28.0, 32.0, 36.0, 40.0):
        mb = elig_b & (raw_b >= thr)
        sub = df_iv[mb].copy()
        sub["score"] = raw_b[mb]
        eval_sub_horizons(sub, daily_idx, meta, f"BranchB_pwl>={thr}")

    # Also test Branch B with stricter pr1 >= 0.05 & d10_st >= 3 in elig_b vs pure pwl
    elig_b2 = elig_b & (pr1 >= 0.04) & (d10_rk5 <= 4)
    for thr in (30.0, 34.0, 38.0):
        mb = elig_b2 & (raw_b >= thr)
        sub = df_iv[mb].copy()
        sub["score"] = raw_b[mb]
        eval_sub_horizons(sub, daily_idx, meta, f"BranchB2_pwl>={thr}")

    # === 3. Branch C PWL (10cm 身位后 20cm 老妖补涨) ===
    elig_c = (df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (p_zt120 >= 1) & (d10_lag >= 0.05)
    raw_c = (
        pwl(p_zt120, [1.0, 2.0, 4.0, 7.0], [0.0, 4.0, 8.0, 10.0])
        + pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [0.0, 5.0, 6.0, 4.0])
        + pwl(p_str_frac, [0.0, 0.04, 0.10, 0.25], [-4.0, 3.0, 6.0, -4.0])
        + pwl(pr1, [-0.05, 0.02, 0.06, 0.10, 0.16], [-4.0, 1.0, 6.0, 5.0, -4.0])
        + pwl(amt_vs_ma20, [0.5, 1.2, 2.2, 4.0], [-3.0, 3.0, 5.0, -4.0])
        + pwl(d10_lag, [0.05, 0.12, 0.25, 0.50], [-2.0, 4.0, 6.0, 4.0])
        + pwl(op, [-0.05, -0.02, 0.01, 0.04, 0.08], [-4.0, 3.0, 5.0, 2.0, -10.0])
    )
    for thr in (22.0, 26.0, 30.0):
        mc = elig_c & (raw_c >= thr)
        sub = df_iv[mc].copy()
        sub["score"] = raw_c[mc]
        eval_sub_horizons(sub, daily_idx, meta, f"BranchC_pwl>={thr}")


if __name__ == "__main__":
    main()
