#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1g_freeze_candidate_is_val.py — Verify 14-DOF LOO-cleaned Unified PWL Core & IS/VAL 50x MC BEFORE VAULT unbox."""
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


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "panel20_enriched.parquet")
    df_iv = df[(df["dt"] <= "2024-12-31") & df["hygiene_std"]].copy().reset_index(drop=True)
    del df
    with open(PB_DIR / "_cache/daily_idx20_full.pkl", "rb") as f:
        daily_idx = pickle.load(f)
    with open(CACHE_DIR / "meta_enriched.pkl", "rb") as f:
        meta = pickle.load(f)
    cal_iv = [d for d in meta["cal_eval"] if d <= "2024-12-31"]
    csi_iv = meta["csi_r"][: len(cal_iv)]

    op = df_iv["open_ret"].to_numpy(float)
    pr1 = df_iv["prev_ret"].fillna(0).to_numpy(float)
    p_sr = df_iv["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df_iv["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    mkt20_yz = df_iv["mkt20_yz0925"].fillna(0).to_numpy(float)
    d10_st = df_iv["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df_iv["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df_iv["d10_yizi_open"].fillna(0).to_numpy(float)
    d10_rk5 = df_iv["d10_ret5_rk"].fillna(999).to_numpy(float)
    p_str_cnt = df_iv["plate_0925_strong_cnt_ex"].fillna(0).to_numpy(float)
    p_yz_ex = df_iv["plate_0925_yz_cnt_ex"].fillna(0).to_numpy(float)
    amt20_bps = df_iv["stk_amt20_mkt_bps"].fillna(0).to_numpy(float)
    amt_vs_ma20 = df_iv["stk_amt_vs_ma20"].fillna(0).to_numpy(float)
    amt_mkt_bps = df_iv["stk_amt_mkt_bps"].fillna(0).to_numpy(float)

    dem = pwl(mkt20_yz, [0.0, 0.5, 1.5], [0.0, -2.0, -16.0])
    elig_a = df_iv["hygiene_std"].to_numpy(bool) & (df_iv["prev_streak"].to_numpy() == 1) & (~df_iv["prev_is_yizi"].fillna(False).to_numpy(bool))
    raw_a = (
        pwl(op, [-0.085, -0.068, -0.045, -0.030, -0.010], [-10.0, 6.0, 12.0, 8.0, -8.0])
        + pwl(p_sr, [0.0, 0.05, 0.11, 0.22], [7.0, 6.0, 0.0, -10.0])
        + pwl(p_zt60, [1.0, 2.0, 4.0], [-10.0, 6.0, 8.0])
        + dem
    )

    elig_b = df_iv["hygiene_std"].to_numpy(bool) & (df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (~df_iv["prev_is_zt"].fillna(False).to_numpy(bool))
    # 7-term LOO-verified Branch B (d10_st + d10_op/yz + p_cnt + pr1 + op + amt20 + rk5) or 6-term (without rk5)
    b6 = (
        pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [-4.0, 1.0, 3.0, 4.0])
        + np.where(d10_yz >= 1, 3.0, pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 0.0, 2.0, 3.0]))
        + pwl(p_str_cnt, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 0.0, 3.0, 1.0, -1.0])
        + pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 0.0, 4.0, 2.0, -1.0])
        + pwl(op, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 0.0, 3.0, 4.0, 0.0, -14.0])
        + pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, -1.0, 3.0, 3.0, 0.0])
        + 0.5 * dem
    )
    b7 = b6 + pwl(d10_rk5, [1.0, 2.0, 3.0, 6.0], [3.0, 2.0, -2.0, -8.0])

    res_cnt = (
        ((df_iv["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (p_str_cnt >= 2)).astype(np.int32)
        + (p_zt60 >= 2).astype(np.int32)
        + (p_yz_ex >= 1).astype(np.int32)
        + (amt_vs_ma20 >= 1.5).astype(np.int32)
    )
    bonus = res_cnt * 1.5 + 1e-4 * amt_mkt_bps

    def _run(mask: np.ndarray, sc: np.ndarray, lbl: str) -> None:
        sub = df_iv[mask].copy(); sub["score"] = sc[mask]
        rl = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
        sub["exit_date"] = [x["exit_date"] for x in rl]; sub["exit_hhmm"] = [x["exit_hhmm"] for x in rl]
        sub["ret_030"] = [x["net_ret"] for x in rl]; sub["mtm_030"] = [x["mtm"] for x in rl]
        sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        ei, evl = ev["daily_ew"]["IS"], ev["daily_ew"]["VAL"]
        si, svl, siv = ev["slot"]["IS"], ev["slot"]["VAL"], ev["slot"]["IS_VAL"]
        print(f"  {lbl:24s} | sig={len(sub):3d} sl={len(sl):3d} | EW IS={ei['mean_pct']:+5.2f}% VAL={evl['mean_pct']:+5.2f}% | SL IS={si['mean_pct']:+5.2f}%(ex3={si['ex3_pct']:+5.2f}) VAL={svl['mean_pct']:+5.2f}%(ex3={svl['ex3_pct']:+5.2f}) | IV={siv['nav']:5.2f}x mdd={siv['mdd_pct']:4.1f}%")

    print("=== B6 (6 curves) ===")
    for tb in (11.0, 12.0, 13.0, 14.0):
        _run(elig_b & (b6 >= tb), b6 + bonus, f"B6>={tb}")

    print("\n=== B7 (+rk5) ===")
    for tb in (13.0, 14.0, 15.0, 16.0):
        _run(elig_b & (b7 >= tb), b7 + bonus, f"B7>={tb}")

    print("\n=== Unified (A>=18 + B6/B7, offA=4) ===")
    for name, sb, ta, tb, offA in [
        ("U_A18_B6_12_off4", b6, 18.0, 12.0, 4.0),
        ("U_A18_B6_13_off4", b6, 18.0, 13.0, 4.0),
        ("U_A18_B7_14_off4", b7, 18.0, 14.0, 4.0),
        ("U_A18_B7_15_off4", b7, 18.0, 15.0, 4.0),
        ("U_A20_B7_15_off4", b7, 20.0, 15.0, 4.0),
    ]:
        ha = elig_a & (raw_a >= ta); hb = elig_b & (sb >= tb)
        mu = ha | hb
        sc_u = np.maximum(np.where(ha, raw_a - ta + offA, -1e9), np.where(hb, sb - tb, -1e9)) + bonus
        _run(mu, sc_u, name)


if __name__ == "__main__":
    main()
