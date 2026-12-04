#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_is_val_freeze_audit.py — Freeze & audit 15-DOF Unified PWL Core strictly on IS+VAL (<=2024-12-31) BEFORE single-shot VAULT unbox."""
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
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _sim_eval_lib as sel  # noqa: E402
from _unified_core import DEFAULT_PARAMS, compute_unified_scores  # noqa: E402


def audit_zero_code6_lottery(df_cand: pd.DataFrame, score_col: str, tiebreak_col: str, date_col: str = "dt") -> dict[str, float]:
    top_scores = df_cand.groupby(date_col)[score_col].transform("max")
    at_top = df_cand[df_cand[score_col] == top_scores].copy()
    tie_days = at_top.groupby(date_col).apply(
        lambda g: len(g) > 1 and g[tiebreak_col].nunique(dropna=False) < len(g),
        include_groups=False,
    )
    tie_rate = float(tie_days.mean()) if len(tie_days) else 0.0
    assert tie_rate <= 0.02, f"CODE6 LOTTERY VIOLATION: tie_rate={tie_rate:.2%}"
    return {"top_tie_day_rate": tie_rate, "n_signal_days": float(len(tie_days))}


def eval_subset(df_iv: pd.DataFrame, mask: np.ndarray, score: np.ndarray, daily_idx: dict, meta: dict, cal_iv: list[str], csi_iv: np.ndarray, hm: str = "simple2") -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    sub = df_iv[mask].copy()
    sub["score"] = score[mask]
    fee_ratio = (1.0 - 0.0080) / (1.0 - 0.0030)
    rl = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type="open") for c6, dt_s in zip(sub["c6"], sub["dt"])]
    sub["exit_date"] = [x["exit_date"] for x in rl]
    sub["exit_hhmm"] = [x["exit_hhmm"] for x in rl]
    sub["ret_030"] = [x["net_ret"] for x in rl]
    sub["ret_080"] = (1.0 + sub["ret_030"].to_numpy(float)) * fee_ratio - 1.0
    sub["mtm_030"] = [x["mtm"] for x in rl]
    sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
    ev30 = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"][f"{hm}_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
    ev80 = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"][f"{hm}_080"], cal_iv, csi_iv, "ret_080", "mtm_030")
    return ev30, ev80, sub, sl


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

    sc = compute_unified_scores(df_iv)
    ev30, ev80, sub, sl = eval_subset(df_iv, sc["hit_u"], sc["sc_rank"], daily_idx, meta, cal_iv, csi_iv, "simple2")
    sub["tiebreak"] = sc["tiebreak"][sc["hit_u"]]
    lot = audit_zero_code6_lottery(sub, "score", "tiebreak", "dt")
    print(f"[IS+VAL Frozen Unified 15-DOF] sig={len(sub)} sl={len(sl)} tie_rate={lot['top_tie_day_rate']:.4f}")
    for ep in ("IS", "VAL", "IS_VAL"):
        e3, s3 = ev30["daily_ew"][ep], ev30["slot"][ep]
        s8 = ev80["slot"][ep]
        print(f"  {ep:6s} | EW={e3['mean_pct']:+5.2f}%(ex3={e3['ex3_pct']:+5.2f},sel={e3['sel_alpha_pp']:+5.2f},nav={e3['nav']:6.2f}x) | SL={s3['mean_pct']:+5.2f}%(ex3={s3['ex3_pct']:+5.2f},80b={s8['mean_pct']:+5.2f}%,nav={s3['nav']:6.2f}x,csi_ex={s3['excess_pp']:+6.1f}pp,mdd={s3['mdd_pct']:4.1f}%)")

    # 50x neutral +-10% joint MC inside IS+VAL
    rng = np.random.default_rng(20261204)
    mc_keys = list(DEFAULT_PARAMS.keys())
    base_nav = float(ev30["slot"]["IS_VAL"]["nav"])
    base_ew_nav = float(ev30["daily_ew"]["IS_VAL"]["nav"])
    csi_nav_iv = float(ev30["slot"]["IS_VAL"]["csi_nav"])

    # Precompute simple2 exit returns for all candidate rows in elig_a | elig_b for ultra-fast MC!
    elig_any = sc["elig_a"] | sc["elig_b"]
    df_cand = df_iv[elig_any].copy().reset_index(drop=True)
    rl_all = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open")
              for c6, dt_s in zip(df_cand["c6"], df_cand["dt"])]
    df_cand["exit_date"] = [x["exit_date"] for x in rl_all]
    df_cand["exit_hhmm"] = [x["exit_hhmm"] for x in rl_all]
    df_cand["ret_030"] = [x["net_ret"] for x in rl_all]
    df_cand["mtm_030"] = [x["mtm"] for x in rl_all]

    sl_navs, ew_navs, sel_alphas, pass_flags = [], [], [], []
    cand_masks = []
    for i in range(50):
        p_jit = {}
        for k in mc_keys:
            v = DEFAULT_PARAMS[k]
            f = float(rng.uniform(0.90, 1.10))
            p_jit[k] = v * f if v != 0 else 0.0
        # Ensure strict pwl monotonicity on b_op & a_op_center
        p_jit["a_op_halfw"] = max(0.010, abs(p_jit["a_op_halfw"]))
        sc_i = compute_unified_scores(df_cand, p_jit)
        hi = sc_i["hit_u"]
        sub_i = df_cand[hi].copy()
        sub_i["score"] = sc_i["sc_rank"][hi]
        sl_i = sel.select_single_slot(sub_i, "score", buy_hhmm=925)
        ev_i = sel.eval_dual_epochs(sub_i, sl_i, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
        s_iv = ev_i["slot"]["IS_VAL"]
        e_iv = ev_i["daily_ew"]["IS_VAL"]
        sl_navs.append(float(s_iv["nav"]))
        ew_navs.append(float(e_iv["nav"]))
        sel_alphas.append(float(e_iv["sel_alpha_pp"] or 0.0))
        ok = (s_iv["nav"] > csi_nav_iv) and ((e_iv["sel_alpha_pp"] or 0.0) > 0.0)
        pass_flags.append(ok)
        if i < 12:
            cand_masks.append((f"mc_{i}", hi))

    pbo_res = sel.compute_cscv_pbo_is(df_cand, cal_iv, cand_masks, ret_col="ret_030", n_groups=8)
    print(f"\n[IS+VAL 50x Joint +-10% MC]")
    print(f"  SL NAV median={np.median(sl_navs):.2f}x (retention={np.median(sl_navs)/base_nav:.1%}, min={np.min(sl_navs):.2f}x, max={np.max(sl_navs):.2f}x)")
    print(f"  EW NAV median={np.median(ew_navs):.2f}x (retention={np.median(ew_navs)/base_ew_nav:.1%})")
    print(f"  Beating CSI300 & pos sel_alpha: {sum(pass_flags)}/50 ({np.mean(pass_flags):.1%}) | IS CSCV PBO={pbo_res['pbo']:.4f}")

    # Threshold cliff check (on thr_a, thr_b, off_a)
    cliffs = []
    for k, grid in [("thr_a", [16.5, 18.0, 19.5]), ("thr_b", [12.5, 14.0, 15.5]), ("off_a", [2.5, 4.0, 5.5])]:
        vals = []
        for g in grid:
            sc_g = compute_unified_scores(df_cand, {k: g})
            hg = sc_g["hit_u"]
            sg = df_cand[hg].copy(); sg["score"] = sc_g["sc_rank"][hg]
            sl_g = sel.select_single_slot(sg, "score", buy_hhmm=925)
            ev_g = sel.eval_dual_epochs(sg, sl_g, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
            vals.append(float(ev_g["daily_ew"]["IS_VAL"]["mean_pct"] or 0.0))
        cliffs.append(max(abs(vals[1] - vals[0]), abs(vals[2] - vals[1])))
        print(f"  Cliff {k} {grid}: EW_IV={[round(x,2) for x in vals]} | max_step={cliffs[-1]:.2f}pp")
    print(f"  Max threshold cliff = {max(cliffs):.2f}pp (limit <= 2.50pp)")


if __name__ == "__main__":
    main()
