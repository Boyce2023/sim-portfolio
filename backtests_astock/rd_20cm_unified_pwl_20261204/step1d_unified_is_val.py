#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_unified_is_val.py — Strictly IS/VAL unified pwl() nested optimization, offset alignment & paired exit test (ZERO VAULT!)."""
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


def score_branches(df: pd.DataFrame, mult: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Compute Branch A, B, C continuous pwl() scores + demine + orthogonal resonance + continuous tie-break."""
    m = mult or {}
    op = df["open_ret"].to_numpy(float)
    pr1 = df["prev_ret"].fillna(0).to_numpy(float)
    p_low = df["prev_low_ret"].fillna(0).to_numpy(float)
    p_sr = df["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    p_zt120 = df["prev_zt_cnt_120d"].fillna(0).to_numpy(float)
    mkt20_zt = df["prev_mkt20_zt"].fillna(0).to_numpy(float)
    mkt20_yz = df["mkt20_yz0925"].fillna(0).to_numpy(float)
    d10_st = df["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df["d10_yizi_open"].fillna(0).to_numpy(float)
    d10_seal_bps = df["d10_seal_mkt_bps"].fillna(0).to_numpy(float)
    d10_rk5 = df["d10_ret5_rk"].fillna(999).to_numpy(float)
    d10_lag = df["d10_lead_lag_5d"].fillna(0).to_numpy(float)
    p_str_cnt = df["plate_0925_strong_cnt_ex"].fillna(0).to_numpy(float)
    p_str_frac = df["plate_0925_strong_frac_ex"].fillna(0).to_numpy(float)
    p_yz_ex = df["plate_0925_yz_cnt_ex"].fillna(0).to_numpy(float)
    amt20_bps = df["stk_amt20_mkt_bps"].fillna(0).to_numpy(float)
    amt_vs_ma20 = df["stk_amt_vs_ma20"].fillna(0).to_numpy(float)
    amt_mkt_bps = df["stk_amt_mkt_bps"].fillna(0).to_numpy(float)

    # Shared market-level demine
    demine = (
        pwl(mkt20_yz, [0.0, 0.5 * m.get("yz20", 1.0), 1.5 * m.get("yz20", 1.0)], [0.0, -2.0, -16.0])
        + pwl(mkt20_zt, [10.0, 16.0 * m.get("mkt20", 1.0), 24.0 * m.get("mkt20", 1.0)], [0.0, -4.0, -14.0])
    )

    # Branch A: 20cm first-board weak divergence
    elig_a = df["hygiene_std"].to_numpy(bool) & (df["prev_streak"].to_numpy() == 1) & (~df["prev_is_yizi"].fillna(False).to_numpy(bool))
    op_a_sh = m.get("op_a_sh", 0.0)
    raw_a = (
        pwl(op, [-0.085 + op_a_sh, -0.068 + op_a_sh, -0.045 + op_a_sh, -0.030 + op_a_sh, -0.010 + op_a_sh], [-10.0, 6.0, 12.0, 8.0, -8.0])
        + pwl(p_sr, [0.0, 0.05 * m.get("sr", 1.0), 0.11 * m.get("sr", 1.0), 0.22 * m.get("sr", 1.0)], [7.0, 6.0, 0.0, -10.0])
        + pwl(p_zt60, [1.0, 2.0 * m.get("zt60", 1.0), 4.0 * m.get("zt60", 1.0)], [-10.0, 6.0, 8.0])
        + pwl(p_low, [-0.12, 0.0 * m.get("low_sh", 1.0), 0.05], [3.0, 2.0, -3.0])
    ) + demine

    # Branch B: 20cm strong follow-effect dragon #2 (non-ZT allowed)
    elig_b = df["hygiene_std"].to_numpy(bool) & (df["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (~df["prev_is_zt"].fillna(False).to_numpy(bool))
    op_b_sh = m.get("op_b_sh", 0.0)
    raw_b = (
        pwl(d10_st, [2.0, 3.0 * m.get("d10_st", 1.0), 4.0 * m.get("d10_st", 1.0), 6.0], [-2.0, 5.0, 8.0, 9.0])
        + pwl(d10_seal_bps, [0.0, 0.5 * m.get("seal_bps", 1.0), 1.5 * m.get("seal_bps", 1.0), 3.5], [-4.0, 1.0, 5.0, 7.0])
        + np.where(d10_yz >= 1, 5.0, pwl(d10_op, [-0.04, 0.0 + m.get("d10_op_sh", 0.0), 0.03, 0.07], [-6.0, 1.0, 4.0, 5.0]))
        + pwl(p_str_cnt, [0.0, 2.0 * m.get("p_cnt", 1.0), 4.0 * m.get("p_cnt", 1.0), 9.0, 16.0], [-6.0, 2.0, 7.0, 4.0, 1.0])
        + pwl(p_str_frac, [0.0, 0.04 * m.get("p_frac", 1.0), 0.10 * m.get("p_frac", 1.0), 0.22, 0.35], [-4.0, 2.0, 6.0, 0.0, -8.0])
        + pwl(pr1, [0.03, 0.06 * m.get("pr1", 1.0), 0.09 * m.get("pr1", 1.0), 0.14, 0.19], [-10.0, 2.0, 7.0, 5.0, 1.0])
        + pwl(d10_rk5, [1.0, 2.0 * m.get("rk5", 1.0), 3.0 * m.get("rk5", 1.0), 6.0], [7.0, 5.0, 0.0, -8.0])
        + pwl(op, [-0.05 + op_b_sh, -0.02 + op_b_sh, 0.01 + op_b_sh, 0.045 + op_b_sh, 0.07 + op_b_sh, 0.09 + op_b_sh], [-6.0, 3.0, 6.0, 7.0, 2.0, -14.0])
        + pwl(amt20_bps, [0.0, 1.0 * m.get("amt20", 1.0), 2.5 * m.get("amt20", 1.0), 6.0, 15.0], [-8.0, 0.0, 6.0, 6.0, 2.0])
    ) + 0.5 * demine

    # Branch C: 10cm height -> 20cm old monster catch-up (evaluated inside same pwl framework)
    elig_c = df["hygiene_std"].to_numpy(bool) & (df["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (p_zt120 >= 1) & (d10_lag >= 0.05)
    raw_c = (
        pwl(p_zt120, [1.0, 2.0, 4.0, 7.0], [0.0, 4.0, 8.0, 10.0])
        + pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [0.0, 5.0, 6.0, 4.0])
        + pwl(p_str_frac, [0.0, 0.04, 0.10, 0.25], [-4.0, 3.0, 6.0, -4.0])
        + pwl(pr1, [-0.05, 0.02, 0.06, 0.10, 0.16], [-4.0, 1.0, 6.0, 5.0, -4.0])
        + pwl(amt_vs_ma20, [0.5, 1.2, 2.2, 4.0], [-3.0, 3.0, 5.0, -4.0])
        + pwl(d10_lag, [0.05, 0.12, 0.25, 0.50], [-2.0, 4.0, 6.0, 4.0])
        + pwl(op, [-0.05, -0.02, 0.01, 0.04, 0.08], [-4.0, 3.0, 5.0, 2.0, -10.0])
    ) + 0.5 * demine

    # Orthogonal cross-branch resonance dimensions (0/1, sorting bonus only)
    res_plate_follow = (df["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (p_str_cnt >= 2)
    res_monster_mem = (p_zt60 >= 2)
    res_yz_spill = (p_yz_ex >= 1)
    res_vol_ignite = (amt_vs_ma20 >= 1.5)
    res_cnt = res_plate_follow.astype(np.int32) + res_monster_mem.astype(np.int32) + res_yz_spill.astype(np.int32) + res_vol_ignite.astype(np.int32)

    return {
        "elig_a": elig_a, "raw_a": raw_a,
        "elig_b": elig_b, "raw_b": raw_b,
        "elig_c": elig_c, "raw_c": raw_c,
        "res_cnt": res_cnt,
        "tiebreak": amt_mkt_bps,
    }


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

    sc = score_branches(df_iv)
    thr_a, thr_b = 18.0, 40.0
    hit_a = sc["elig_a"] & (sc["raw_a"] >= thr_a)
    hit_b = sc["elig_b"] & (sc["raw_b"] >= thr_b)

    print("=== Threshold sweep Branch A (IS/VAL) ===")
    for ta in (16.0, 18.0, 20.0, 22.0):
        ha = sc["elig_a"] & (sc["raw_a"] >= ta)
        sub = df_iv[ha].copy()
        sub["score"] = sc["raw_a"][ha] + sc["res_cnt"][ha] * 1.5 + 1e-4 * sc["tiebreak"][ha]
        res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
        sub["exit_date"] = [x["exit_date"] for x in res_l]; sub["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
        sub["ret_030"] = [x["net_ret"] for x in res_l]; sub["mtm_030"] = [x["mtm"] for x in res_l]
        sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        print(f"  A>={ta:4.1f} | n_sig={len(sub):3d} sl={len(sl):3d} | EW IS={ev['daily_ew']['IS']['mean_pct']:+5.2f}% VAL={ev['daily_ew']['VAL']['mean_pct']:+5.2f}% | SL IS={ev['slot']['IS']['mean_pct']:+5.2f}%(ex3={ev['slot']['IS']['ex3_pct']:+5.2f}) VAL={ev['slot']['VAL']['mean_pct']:+5.2f}%(ex3={ev['slot']['VAL']['ex3_pct']:+5.2f}) IV_nav={ev['slot']['IS_VAL']['nav']:.2f}x")

    print("\n=== Threshold sweep Branch B (IS/VAL) ===")
    for tb in (38.0, 39.0, 40.0, 41.0, 42.0):
        hb = sc["elig_b"] & (sc["raw_b"] >= tb)
        sub = df_iv[hb].copy()
        sub["score"] = sc["raw_b"][hb] + sc["res_cnt"][hb] * 1.5 + 1e-4 * sc["tiebreak"][hb]
        res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
        sub["exit_date"] = [x["exit_date"] for x in res_l]; sub["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
        sub["ret_030"] = [x["net_ret"] for x in res_l]; sub["mtm_030"] = [x["mtm"] for x in res_l]
        sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        print(f"  B>={tb:4.1f} | n_sig={len(sub):3d} sl={len(sl):3d} | EW IS={ev['daily_ew']['IS']['mean_pct']:+5.2f}% VAL={ev['daily_ew']['VAL']['mean_pct']:+5.2f}% | SL IS={ev['slot']['IS']['mean_pct']:+5.2f}%(ex3={ev['slot']['IS']['ex3_pct']:+5.2f}) VAL={ev['slot']['VAL']['mean_pct']:+5.2f}%(ex3={ev['slot']['VAL']['ex3_pct']:+5.2f}) IV_nav={ev['slot']['IS_VAL']['nav']:.2f}x")

    print("\n=== Unified Nested Core (A + B) Offset Alignment & Daily Top-1 vs All (IS/VAL) ===")
    for ta, tb, off_a in [(18.0, 40.0, 0.0), (18.0, 40.0, 4.0), (18.0, 40.0, 8.0), (20.0, 40.0, 4.0), (20.0, 41.0, 4.0), (18.0, 41.0, 4.0)]:
        ha = sc["elig_a"] & (sc["raw_a"] >= ta)
        hb = sc["elig_b"] & (sc["raw_b"] >= tb)
        ex_a = np.where(ha, sc["raw_a"] - ta + off_a, -1e9)
        ex_b = np.where(hb, sc["raw_b"] - tb, -1e9)
        mu = ha | hb
        sc_u = np.maximum(ex_a, ex_b) + sc["res_cnt"] * 1.5 + 1e-4 * sc["tiebreak"]
        sub = df_iv[mu].copy()
        sub["score"] = sc_u[mu]
        res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
        sub["exit_date"] = [x["exit_date"] for x in res_l]; sub["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
        sub["ret_030"] = [x["net_ret"] for x in res_l]; sub["mtm_030"] = [x["mtm"] for x in res_l]
        sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        top1 = sub.sort_values(["dt", "score"], ascending=[True, False]).drop_duplicates("dt", keep="first")
        ev_t1 = sel.eval_dual_epochs(top1, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        print(
            f"  A>={ta},B>={tb},offA={off_a} | sl={len(sl):3d} | "
            f"EW_all IS={ev['daily_ew']['IS']['mean_pct']:+5.2f}% VAL={ev['daily_ew']['VAL']['mean_pct']:+5.2f}% | "
            f"EW_top1 IS={ev_t1['daily_ew']['IS']['mean_pct']:+5.2f}% VAL={ev_t1['daily_ew']['VAL']['mean_pct']:+5.2f}% | "
            f"SL IS={ev['slot']['IS']['mean_pct']:+5.2f}% VAL={ev['slot']['VAL']['mean_pct']:+5.2f}%(ex3={ev['slot']['VAL']['ex3_pct']:+5.2f}) IV_nav={ev['slot']['IS_VAL']['nav']:.2f}x mdd={ev['slot']['IS_VAL']['mdd_pct']:.1f}%"
        )


if __name__ == "__main__":
    main()
