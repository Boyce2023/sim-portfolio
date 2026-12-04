#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1e_is_val_ablation_and_exit.py — Strictly IS/VAL LOO ablation to hit tuned_dof<=14, paired exit Δr_i, and 50x MC check BEFORE VAULT unbox."""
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


def build_compact_scores(df: pd.DataFrame, drops: set[str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compact 14-DOF Unified PWL Core:
    Shared demine (2 DOF): mkt20_yz0925, prev_mkt20_zt
    Branch A (4 DOF): open_ret, prev_seal_ratio, prev_zt_cnt_60d, thr_a
    Branch B (6 DOF):
      1. Leader spillover: d10_max_streak + d10_seal_mkt_bps + d10_yizi_open/open_ret (2 DOF: leader_str + d10_seal)
      2. Plate 09:25 resonance: plate_0925_strong_cnt_ex & strong_frac_ex (1 DOF combined or 2 DOF)
      3. Stock momentum + open + liquidity: prev_ret + d10_ret5_rk + open_ret + stk_amt20_mkt_bps + thr_b
    Unified alignment + resonance (2 DOF): off_a, res_bonus
    """
    dr = drops or set()
    op = df["open_ret"].to_numpy(float)
    pr1 = df["prev_ret"].fillna(0).to_numpy(float)
    p_sr = df["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df["prev_zt_cnt_60d"].fillna(0).to_numpy(float)
    mkt20_zt = df["prev_mkt20_zt"].fillna(0).to_numpy(float)
    mkt20_yz = df["mkt20_yz0925"].fillna(0).to_numpy(float)
    d10_st = df["d10_max_streak"].fillna(0).to_numpy(float)
    d10_op = df["d10_open_ret"].fillna(-1).to_numpy(float)
    d10_yz = df["d10_yizi_open"].fillna(0).to_numpy(float)
    d10_seal_bps = df["d10_seal_mkt_bps"].fillna(0).to_numpy(float)
    d10_rk5 = df["d10_ret5_rk"].fillna(999).to_numpy(float)
    p_str_cnt = df["plate_0925_strong_cnt_ex"].fillna(0).to_numpy(float)
    p_str_frac = df["plate_0925_strong_frac_ex"].fillna(0).to_numpy(float)
    p_yz_ex = df["plate_0925_yz_cnt_ex"].fillna(0).to_numpy(float)
    amt20_bps = df["stk_amt20_mkt_bps"].fillna(0).to_numpy(float)
    amt_vs_ma20 = df["stk_amt_vs_ma20"].fillna(0).to_numpy(float)
    amt_mkt_bps = df["stk_amt_mkt_bps"].fillna(0).to_numpy(float)

    demine = np.zeros(len(df), dtype=np.float64)
    if "yz20" not in dr:
        demine += pwl(mkt20_yz, [0.0, 0.5, 1.5], [0.0, -2.0, -16.0])
    if "mkt20" not in dr:
        demine += pwl(mkt20_zt, [10.0, 16.0, 24.0], [0.0, -4.0, -14.0])

    # Branch A
    elig_a = df["hygiene_std"].to_numpy(bool) & (df["prev_streak"].to_numpy() == 1) & (~df["prev_is_yizi"].fillna(False).to_numpy(bool))
    raw_a = np.zeros(len(df), dtype=np.float64) + demine
    if "a_op" not in dr:
        raw_a += pwl(op, [-0.085, -0.068, -0.045, -0.030, -0.010], [-10.0, 6.0, 12.0, 8.0, -8.0])
    if "a_sr" not in dr:
        raw_a += pwl(p_sr, [0.0, 0.05, 0.11, 0.22], [7.0, 6.0, 0.0, -10.0])
    if "a_zt60" not in dr:
        raw_a += pwl(p_zt60, [1.0, 2.0, 4.0], [-10.0, 6.0, 8.0])

    # Branch B (note: combine plate breadth & leader spillover cleanly)
    elig_b = df["hygiene_std"].to_numpy(bool) & (df["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (~df["prev_is_zt"].fillna(False).to_numpy(bool))
    raw_b = np.zeros(len(df), dtype=np.float64) + 0.5 * demine
    if "b_d10st" not in dr:
        raw_b += pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [-2.0, 5.0, 8.0, 9.0])
    if "b_seal" not in dr:
        raw_b += pwl(d10_seal_bps, [0.0, 0.5, 1.5, 3.5], [-4.0, 1.0, 5.0, 7.0])
    if "b_d10op" not in dr:
        raw_b += np.where(d10_yz >= 1, 5.0, pwl(d10_op, [-0.04, 0.0, 0.03, 0.07], [-6.0, 1.0, 4.0, 5.0]))
    if "b_pcnt" not in dr:
        raw_b += pwl(p_str_cnt, [0.0, 2.0, 4.0, 9.0, 16.0], [-6.0, 2.0, 7.0, 4.0, 1.0])
    if "b_pfrac" not in dr:
        raw_b += pwl(p_str_frac, [0.0, 0.04, 0.10, 0.22, 0.35], [-4.0, 2.0, 6.0, 0.0, -8.0])
    if "b_pr1" not in dr:
        raw_b += pwl(pr1, [0.03, 0.06, 0.09, 0.14, 0.19], [-10.0, 2.0, 7.0, 5.0, 1.0])
    if "b_rk5" not in dr:
        raw_b += pwl(d10_rk5, [1.0, 2.0, 3.0, 6.0], [7.0, 5.0, 0.0, -8.0])
    if "b_op" not in dr:
        raw_b += pwl(op, [-0.05, -0.02, 0.01, 0.045, 0.07, 0.09], [-6.0, 3.0, 6.0, 7.0, 2.0, -14.0])
    if "b_amt" not in dr:
        raw_b += pwl(amt20_bps, [0.0, 1.0, 2.5, 6.0, 15.0], [-8.0, 0.0, 6.0, 6.0, 2.0])

    # Orthogonal cross-branch resonance (0/1)
    res_cnt = (
        ((df["kpl180_hit"].to_numpy() == 1) & (d10_st >= 2) & (p_str_cnt >= 2)).astype(np.int32)
        + (p_zt60 >= 2).astype(np.int32)
        + (p_yz_ex >= 1).astype(np.int32)
        + (amt_vs_ma20 >= 1.5).astype(np.int32)
    )
    return elig_a, raw_a, elig_b, raw_b, res_cnt * 1.5 + 1e-4 * amt_mkt_bps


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

    ta, tb, off_a = 18.0, 40.0, 4.0

    # 1. LOO Ablation on each atomic feature (inside IS+VAL!)
    print("=== 1. LOO Ablation on Compact Unified Core (IS+VAL, baseline A>=18, B>=40, offA=4) ===")
    drops_list = [None, "yz20", "mkt20", "a_op", "a_sr", "a_zt60", "b_d10st", "b_seal", "b_d10op", "b_pcnt", "b_pfrac", "b_pr1", "b_rk5", "b_op", "b_amt"]
    for dname in drops_list:
        ea, ra, eb, rb, bonus = build_compact_scores(df_iv, {dname} if dname else None)
        ha = ea & (ra >= ta)
        hb = eb & (rb >= tb)
        mu = ha | hb
        sc_u = np.maximum(np.where(ha, ra - ta + off_a, -1e9), np.where(hb, rb - tb, -1e9)) + bonus
        sub = df_iv[mu].copy()
        sub["score"] = sc_u[mu]
        res_l = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
        sub["exit_date"] = [x["exit_date"] for x in res_l]; sub["exit_hhmm"] = [x["exit_hhmm"] for x in res_l]
        sub["ret_030"] = [x["net_ret"] for x in res_l]; sub["mtm_030"] = [x["mtm"] for x in res_l]
        sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        eiv, siv = ev["daily_ew"]["IS_VAL"], ev["slot"]["IS_VAL"]
        print(f"  drop={str(dname or 'NONE'):10s} | n_sig={len(sub):3d} sl={len(sl):3d} | EW_IV={eiv['mean_pct']:+5.2f}%(sel={eiv['sel_alpha_pp']:+5.2f}) | SL_IV={siv['mean_pct']:+5.2f}%(ex3={siv['ex3_pct']:+5.2f},nav={siv['nav']:5.2f}x,mdd={siv['mdd_pct']:4.1f}%)")

    # 2. Paired Fixed-Signal Exit Comparison (IS+VAL)
    ea, ra, eb, rb, bonus = build_compact_scores(df_iv, None)
    ha = ea & (ra >= ta); hb = eb & (rb >= tb); mu = ha | hb
    sub0 = df_iv[mu].copy()
    print("\n=== 2. Paired Fixed-Signal Exit Comparison (IS+VAL, exact same signals n={}) ===".format(len(sub0)))
    rets_by_mode = {}
    for hm in ("t1_close", "simple2", "t3_close", "ma5_trail"):
        rl = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type="open") for c6, dt_s in zip(sub0["c6"], sub0["dt"])]
        rets_by_mode[hm] = np.array([x["net_ret"] for x in rl])
        s = sub0.copy()
        s["score"] = (np.maximum(np.where(ha, ra - ta + off_a, -1e9), np.where(hb, rb - tb, -1e9)) + bonus)[mu]
        s["exit_date"] = [x["exit_date"] for x in rl]; s["exit_hhmm"] = [x["exit_hhmm"] for x in rl]
        s["ret_030"] = rets_by_mode[hm]; s["mtm_030"] = [x["mtm"] for x in rl]
        sl = sel.select_single_slot(s, "score", buy_hhmm=925)
        ev = sel.eval_dual_epochs(s, sl, meta["raw_bench_std"][f"{hm}_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        print(f"  {hm:10s} | EW_IV={ev['daily_ew']['IS_VAL']['mean_pct']:+5.2f}%(sel={ev['daily_ew']['IS_VAL']['sel_alpha_pp']:+5.2f}) | SL_IV={ev['slot']['IS_VAL']['mean_pct']:+5.2f}%(nav={ev['slot']['IS_VAL']['nav']:5.2f}x)")

    is_m = (sub0["dt"] <= "2023-12-31").to_numpy()
    for alt in ("t1_close", "t3_close", "ma5_trail"):
        delta = rets_by_mode["simple2"] - rets_by_mode[alt]
        chg = np.abs(delta) > 1e-7
        print(f"  Paired delta (simple2 - {alt:9s}): n_chg={int(chg.sum()):3d} | mean={delta.mean()*100:+.3f}pp | IS={delta[is_m].mean()*100:+.3f}pp VAL={delta[~is_m].mean()*100:+.3f}pp | chg_wr={(delta[chg]>0).mean()*100 if chg.any() else 0:5.1f}%")


if __name__ == "__main__":
    main()
