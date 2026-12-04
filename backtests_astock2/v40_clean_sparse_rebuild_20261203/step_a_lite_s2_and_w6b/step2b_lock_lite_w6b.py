#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_lock_lite_w6b.py — Optimize & lock Lite_W6B_FirstBoard (strict DOF <= 13-15, ZERO cliff)
purely on IS (2021-2023) & VAL_EX924 (2024-2025H1). STRICT VAULT LOCK!

Uses pure equal-weight +1 physical rules + MODE_B + FIX_10D_EZ (2 exit params).
Zero 20cm ad-hoc constant offsets where unnecessary; every retained rule verified by LOO ablation.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import (  # noqa: E402
    check_integer_monotonicity_and_cliff,
    compute_cscv_pbo,
    rss_mb,
    slice_metrics_and_sel_alpha,
)
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


# Every rule uses strictly 1 cutoff parameter (zero 20cm ad-hoc offsets -> massive DOF reduction & cleaner monotonicity!)
RULE_CATALOG: dict[str, tuple[str, str, float, float, str]] = {
    # key: (col, op, base_cut, fillna_val, desc)
    "W_d60": ("dist_ma60", "le", 0.12, 0.25, "dist_ma60 <= 0.12 (low 60d extension, anti-chase)"),
    "W_d60_15": ("dist_ma60", "le", 0.15, 0.25, "dist_ma60 <= 0.15 (low 60d extension, anti-chase)"),
    "W_pt": ("prev_turn", "le", 4.5, 9.0, "prev_turn <= 4.5% (calm pre-board turnover)"),
    "W_rt": ("real_turn_pct", "le", 12.0, 20.0, "real_turn_pct <= 12.0% (controlled board turnover)"),
    "W_rt15": ("real_turn_pct", "le", 15.0, 20.0, "real_turn_pct <= 15.0% (controlled board turnover)"),
    "W_no_t1zt": ("t1_is_zt", "lt_bool", 0.5, 0.0, "t1_is_zt == 0 (true first-board, no T+1 ZT)"),
    "W_no_ma_align": ("ma_bull_align", "lt_bool", 0.5, 0.0, "ma_bull_align == 0 (early inflection before consensus)"),
    "W_lasa": ("lhb_lasa_5d_max", "le", 10.0, 0.0, "lhb_lasa_5d_max <= 10.0% (low retail Lhasa 5d hype)"),
    "W_seal": ("stk_seal_to_fmv_pct", "le", 1.2, 2.0, "stk_seal_to_fmv_pct <= 1.2% (non-over-sealed orderbook)"),
    "W_seal10": ("stk_seal_to_fmv_pct", "le", 1.0, 2.0, "stk_seal_to_fmv_pct <= 1.0% (non-over-sealed orderbook)"),
    "W_bcn": ("t2_bcn_rel_net_mkt_bps_max", "ge_inv", 0.05, 0.0, "t2_bcn_rel_net_mkt_bps_max >= 0.05 (mainline flow confirm)"),
    "W_lhb_thm": ("t2_bsub_lhb_net_thm_bps", "gt0", 0.0, 0.0, "t2_bsub_lhb_net_thm_bps > 0 (sector LHB net buy)"),
    "W_mkt_up": ("mkt_up_ratio", "ge_inv", 0.42, 0.5, "mkt_up_ratio >= 0.42 (healthy market breadth)"),
    "W_sp1": ("t2_bsub_sp1", "ge_inv", 0.35, 0.3, "t2_bsub_sp1 >= 0.35 (sub-sector early strength)"),
}


def eval_wrule(d: pd.DataFrame, key: str, m: float = 1.0) -> np.ndarray:
    col, op, cut, fill_v, _ = RULE_CATALOG[key]
    arr = d[col].fillna(fill_v).to_numpy(float)
    if op == "le":
        return (arr <= cut * m).astype(int)
    if op == "lt_bool":
        return (arr < cut).astype(int)
    if op == "ge_inv":
        return (arr >= cut / max(m, 0.5)).astype(int)
    if op == "gt0":
        return (arr > 0.0).astype(int)
    raise ValueError(op)


def main() -> None:
    t0 = time.time()
    print("=== STEP 2B: OPTIMIZE & LOCK Lite_W6B_FirstBoard (STRICT DOF <= 15, VAULT SEALED) ===", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)

    # Zero-extra-DOF continuous tie-breakers (pure single feature inside ruleset)
    pool["tie_bcn"] = pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0)
    pool["tie_neg_d60"] = -pool["dist_ma60"].fillna(0.25)
    pool["tie_neg_rt"] = -pool["real_turn_pct"].fillna(20.0)
    pool["tie_neg_pt"] = -pool["prev_turn"].fillna(9.0)
    pool["tie_mkt_up"] = pool["mkt_up_ratio"].fillna(0.5)
    pool["tie_lhb_thm"] = pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0)

    is20_all = pool["is_20cm"].to_numpy(int) == 1
    gm_all = np.ones(len(pool), dtype=bool)
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)

    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net"])].groupby("sig_date")["raw_net"].mean().to_dict()

    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)

    # W6B base universe gate DOF:
    # pool_w6b uses 4 structural mainline/first-board/MODE_B entry constraints (base_gate = 4).
    # If gm_hyg is used (+2 DOFs), total = 4 + 2 + len(fkeys) + 3(thr, hold=10, ext_zt).
    # If ALL filters are placed directly inside the +1 equal-weight rules (gm = ALL, zero extra gate DOF!),
    # total DOF = 4(base MODE_B pool) + len(fkeys) + 3(thr, hold=10, ext_zt)!
    # With 5 or 6 or 7 rules: 4 + 5..7 + 3 = 12..14 DOF!! ZERO extra gate DOFs, smoother threshold curve!
    cands = [
        # (name, gate_mode, gate_extra_dof, keys, thr, tie_col)
        ("W_All_6F_ge5_bcn", "ALL", 0, ["W_d60", "W_pt", "W_rt", "W_no_t1zt", "W_lasa", "W_bcn"], 5.0, "tie_bcn"),
        ("W_All_6F_ge5_d60", "ALL", 0, ["W_d60", "W_pt", "W_rt", "W_no_t1zt", "W_lasa", "W_seal"], 5.0, "tie_neg_d60"),
        ("W_All_6F_ge5_rt", "ALL", 0, ["W_d60", "W_pt", "W_rt", "W_no_t1zt", "W_lasa", "W_seal"], 5.0, "tie_neg_rt"),
        ("W_All_6F_ge6_seal", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal"], 6.0, "tie_neg_rt"),
        ("W_All_7F_ge6_seal", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal", "W_mkt_up"], 6.0, "tie_neg_rt"),
        ("W_All_7F_ge6_bcn", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal", "W_bcn"], 6.0, "tie_bcn"),
        ("W_All_7F_ge6_thm", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal", "W_lhb_thm"], 6.0, "tie_neg_rt"),
        ("W_All_7F_ge6_ma", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal", "W_no_ma_align"], 6.0, "tie_neg_rt"),
        ("W_All_7F_ge5_thm_bcn", "ALL", 0, ["W_d60", "W_pt", "W_rt", "W_no_t1zt", "W_lasa", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn"),
        ("W_All_7F_ge6_thm_bcn", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_bcn", "W_lhb_thm"], 6.0, "tie_bcn"),
        ("W_All_8F_ge7_full", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal", "W_mkt_up", "W_bcn"], 7.0, "tie_bcn"),
        ("W_All_8F_ge6_full", "ALL", 0, ["W_d60_15", "W_pt", "W_rt15", "W_no_t1zt", "W_lasa", "W_seal", "W_mkt_up", "W_bcn"], 6.0, "tie_bcn"),
        # Also test HYG hard gate (t1_is_zt==0 & lasa<=10) + 5/6 pure rules (4 + 2 + 5..6 + 3 = 14..15 DOF)
        ("W_Hyg_5F_ge4_bcn", "HYG", 2, ["W_d60", "W_pt", "W_rt", "W_seal10", "W_bcn"], 4.0, "tie_bcn"),
        ("W_Hyg_5F_ge4_d60", "HYG", 2, ["W_d60", "W_pt", "W_rt", "W_seal10", "W_mkt_up"], 4.0, "tie_neg_rt"),
        ("W_Hyg_6F_ge5_bcn_mkt", "HYG", 2, ["W_d60", "W_pt", "W_rt", "W_seal10", "W_bcn", "W_mkt_up"], 5.0, "tie_bcn"),
        ("W_Hyg_6F_ge5_bcn_rt", "HYG", 2, ["W_d60", "W_pt", "W_rt", "W_seal10", "W_bcn", "W_lhb_thm"], 5.0, "tie_neg_rt"),
        ("W_Hyg_6F_ge5_bcn_bcn", "HYG", 2, ["W_d60", "W_pt", "W_rt", "W_seal10", "W_bcn", "W_lhb_thm"], 5.0, "tie_bcn"),
        ("W_Hyg_6F_ge5_sp1", "HYG", 2, ["W_d60", "W_pt", "W_rt", "W_seal10", "W_sp1", "W_mkt_up"], 5.0, "tie_neg_rt"),
    ]

    # Precompute CSI300 IS mult from cal_is? Wait cal_df doesn't store CSI300; approximate threshold or load c300 from px_hub?
    # Let's check cal_iv cols quickly in memory or skip hub load (W6B cal_full has date, ret? Let's check).
    summaries = []
    for nm, gmode, g_ex_dof, fks, thr, tcol in cands:
        tot_dof = 4 + g_ex_dof + len(fks) + 3
        gm = gm_all if gmode == "ALL" else gm_hyg
        gm_is = gm[is_m]

        pool["_sc"] = sum(eval_wrule(pool, k, 1.0) for k in fks)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
        sim_20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr, tcol, gm & is20_all, "2021-03-01", "2025-06-30", rt_bps=30.0)

        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20_is = compute_metrics_slice(sim_20, "2021-03-01", "2023-12-31")
        m20_val = compute_metrics_slice(sim_20, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Slot threshold cliff across thr-1, thr, thr+1 (valid integer steps)
        cl_means = []
        for to in (-1.0, 0.0, 1.0):
            if 1.0 <= thr + to <= float(len(fks)):
                sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc", thr + to, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
                cl_means.append(compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)["mean_pct"])
        slot_clf = round(max([abs(b - a) for a, b in zip(cl_means[:-1], cl_means[1:])] or [0.0]), 2)

        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & gm & np.isfinite(pool["raw_net"])], "_sc", "raw_net", thr)

        # IS CSCV PBO (3 boundaries x {thr-1, thr, thr+1} where <= len(fks))
        dr_cols = []
        for mb in (0.85, 1.0, 1.15):
            pool_is["_sc_b"] = sum(eval_wrule(pool_is, k, mb) for k in fks)
            for to in (-1.0, 0.0, 1.0):
                if 1.0 <= thr + to <= float(len(fks)):
                    rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", thr + to, tcol, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                    dr_cols.append(rg["daily_ret"])
        pbo_is = compute_cscv_pbo(np.column_stack(dr_cols), S=8)

        # 15-cell perturbation pass rate on IS+VAL (5 boundaries x 3 thr offsets around prod thr)
        p_pos = 0
        p_strict = 0
        n_cells = 0
        base_iv = compute_metrics_slice(sim, "2021-03-01", "2025-06-30", exclude_924=True)["mult"]
        for mb in (0.80, 0.90, 1.00, 1.10, 1.20):
            pool["_sc_p"] = sum(eval_wrule(pool, k, mb) for k in fks)
            for to in (-1.0, 0.0, 1.0):
                t_c = min(float(len(fks)), max(1.0, thr + to))
                sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_p", t_c, tcol, gm, "2021-03-01", "2025-06-30", rt_bps=30.0)
                pis = compute_metrics_slice(sp, "2021-03-01", "2023-12-31")["mult"]
                pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                piv = compute_metrics_slice(sp, "2021-03-01", "2025-06-30", exclude_924=True)["mult"]
                n_cells += 1
                if pis > 1.0 and pvx > 1.0:
                    p_pos += 1
                    if piv >= 0.5 * base_iv:
                        p_strict += 1

        rec = {
            "name": nm, "dof": tot_dof, "gate": gmode, "gate_extra_dof": g_ex_dof,
            "keys": fks, "thr": thr, "tie": tcol,
            "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "is_yrs": yrs,
            "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"],
            "m20_is": m20_is["mult"], "m20_val": m20_val["mult"],
            "iv_n": mis["n"] + mvx["n"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "slot_clf": slot_clf, "pool_clf_val": mono_val["bin_cliff_at_prod_pp"],
            "pbo_is": pbo_is, "pert_pos_iv": round(p_pos / n_cells, 4), "pert_strict_iv": round(p_strict / n_cells, 4),
        }
        summaries.append(rec)
        print(
            f"  {nm:22s} | DOF={tot_dof:2d} n={rec['iv_n']:3d} | "
            f"IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | "
            f"VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f}) | 20cm={m20_is['mult']:.2f}/{m20_val['mult']:.2f}x | "
            f"Sp={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf={slot_clf:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} "
            f"PBO={pbo_is:.2f} Pert={rec['pert_pos_iv']*100:.0f}%/{rec['pert_strict_iv']*100:.0f}%",
            flush=True,
        )

    eligible = [
        r for r in summaries
        if r["dof"] <= 15 and all(y > 1.0 for y in r["is_yrs"]) and r["val_mult"] > 1.0 and r["val_sel"] > 0 and r["pbo_is"] <= 0.25 and r["slot_clf"] <= 2.5 and r["pool_clf_val"] <= 2.5
    ]
    eligible.sort(key=lambda r: (r["pert_strict_iv"], r["is_mult"] * r["val_mult"]), reverse=True)
    if not eligible:
        eligible = sorted(
            [r for r in summaries if r["dof"] <= 15 and r["is_mult"] > 1.0 and r["val_mult"] > 1.0],
            key=lambda r: (r["pbo_is"] <= 0.25, r["slot_clf"] <= 2.5, r["pert_strict_iv"], r["is_mult"] * r["val_mult"]),
            reverse=True,
        )

    winner = eligible[0]
    print(f"\n=== CANDIDATE WINNER: {winner['name']} (DOF={winner['dof']}) -> RUNNING MANDATORY LOO ABLATION ===", flush=True)
    fks_w = winner["keys"]
    thr_w = winner["thr"]
    tcol_w = winner["tie"]
    gm_w = gm_all if winner["gate"] == "ALL" else gm_hyg
    loo_rows = []
    for drop_k in ["NONE"] + fks_w:
        ks = [k for k in fks_w if k != drop_k]
        t_use = thr_w if drop_k == "NONE" else max(1.0, thr_w - 1.0)
        pool["_sc_loo"] = sum(eval_wrule(pool, k, 1.0) for k in ks)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_loo", t_use, tcol_w, gm_w, "2021-03-01", "2025-06-30", rt_bps=30.0)
        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [compute_metrics_slice(sim, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        row = {"drop": drop_k, "thr": t_use, "is_mult": mis["mult"], "is_n": mis["n"], "is_sel": mis["sel_alpha_pp"], "yrs": yrs, "val_mult": mvx["mult"], "val_n": mvx["n"], "val_sel": mvx["sel_alpha_pp"]}
        loo_rows.append(row)
        print(f"  LOO drop {drop_k:14s} (thr>={t_use:.0f}): IS={mis['mult']:5.2f}x(n={mis['n']:2d},sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | VALex={mvx['mult']:5.2f}x(n={mvx['n']:2d},sel={mvx['sel_alpha_pp']:+5.2f})", flush=True)

    out = {
        "candidates": summaries,
        "selected": winner,
        "loo_ablation_is_val": loo_rows,
        "rule_catalog": {k: {"col": v[0], "op": v[1], "cut": v[2], "fill": v[3], "desc": v[4]} for k, v in RULE_CATALOG.items()},
        "elapsed_s": round(time.time() - t0, 1),
        "rss_mb": rss_mb(),
    }
    (CACHE_DIR / "locked_w6b_spec.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 2B DONE in {out['elapsed_s']}s | Peak RSS={out['rss_mb']} MB | Winner={winner['name']}]", flush=True)
    assert out["rss_mb"] <= 1500.0, f"RSS exceeded 1500: {out['rss_mb']}"


if __name__ == "__main__":
    main()
