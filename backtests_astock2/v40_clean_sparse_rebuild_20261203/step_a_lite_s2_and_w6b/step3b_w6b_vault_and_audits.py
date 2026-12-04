#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_w6b_vault_and_audits.py — Single-shot VAULT (2025/07-2026/12) blind unboxing
and complete physical parity / truncation / raw price / 12m anchor / 20cm slice audits
for Lite_W6B_FirstBoard (V2: tight physical linear caps, zero 20cm ad-hoc offset).

Locked spec (ZERO post-VAULT retuning):
  W_V2_B10_5F_t73:
    Hygiene hard gate (2 DOFs): (t1_is_zt < 0.5) & (lhb_lasa_5d_max <= 10.0)
    5 equal-weight (+20 each -> 0..100) linear [0, 1] primitives (5 DOFs, ZERO 20cm boost!):
      1. P_d60  = clip(1.0 - dist_ma60 / 0.22, 0, 1)
      2. P_pt   = clip(1.0 - prev_turn / 6.0, 0, 1)
      3. P_rt   = clip(1.0 - real_turn_pct / 16.0, 0, 1)
      4. P_seal = clip(1.0 - stk_seal_to_fmv_pct / 2.0, 0, 1)
      5. P_lhb  = clip(0.5 + t2_bsub_lhb_net_thm_bps / 4.0, 0, 1)
    Threshold: score >= 73.0; Tiebreaker: score itself (0 extra DOF);
    Entry/Exit (3 DOFs): MODE_B (T+2 09:25) + FIXED_10D_EZ (30bps RT standard).
    Strict DOF = 3 (base pool) + 2 (hyg) + 0 (bscale) + 5 (primitives) + 3 (thr, hold=10, ext_zt) = 13.

Zero yfinance (D12). Peak RSS <= 1500 MB.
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
from _wave6b_r10_audits import audit_trades_against_raw_parquet  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


KEYS = ["P_d60", "P_pt", "P_rt", "P_seal", "P_lhb"]


def build_w6b_parts(d: pd.DataFrame, bs: float = 1.0) -> dict[str, np.ndarray]:
    sc20 = np.where(d["is_20cm"].to_numpy(int) == 1, bs, 1.0)
    d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) / sc20
    pt = d["prev_turn"].fillna(4.0).to_numpy(float) / sc20
    rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / sc20
    seal = d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float)
    lhb = d["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float)
    return {
        "P_d60": np.clip(1.0 - d60 / 0.22, 0.0, 1.0),
        "P_pt": np.clip(1.0 - pt / 6.0, 0.0, 1.0),
        "P_rt": np.clip(1.0 - rt / 16.0, 0.0, 1.0),
        "P_seal": np.clip(1.0 - seal / 2.0, 0.0, 1.0),
        "P_lhb": np.clip(0.5 + lhb / 4.0, 0.0, 1.0),
    }


def score_w6b(parts: dict[str, np.ndarray], keys: list[str] = KEYS, m: float = 1.0) -> np.ndarray:
    if abs(m - 1.0) < 1e-12:
        return (100.0 / len(keys)) * sum(parts[k] for k in keys)
    return (100.0 / len(keys)) * sum(np.clip(parts[k] ** (1.0 / m), 0.0, 1.0) for k in keys)


def enrich_slice(sim: dict[str, Any], raw_ew_map: dict[str, float], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    m = slice_metrics_and_sel_alpha(sim, raw_ew_map, lo, hi, exclude_924=exclude_924)
    dates = sim["dates"]
    mask = (dates >= lo) & (dates <= hi)
    if exclude_924:
        mask &= ~((dates >= "2024-09-24") & (dates <= "2024-10-10"))
    n_days = int(mask.sum())
    yrs = max(n_days / 242.0, 1e-6)
    cagr = (m["mult"] ** (1.0 / yrs) - 1.0) * 100.0 if (n_days > 0 and m["mult"] > 0) else 0.0
    c3 = sim["c300"]
    c3_r = np.zeros(len(dates), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    c3_sub = c3_r[mask].copy()
    if lo == str(dates[0]) and len(c3_sub) > 0:
        c3_sub[0] = 0.0
    c3_mult = float(np.prod(1.0 + c3_sub)) if n_days > 0 else 1.0
    m["cagr_pct"] = round(cagr, 2)
    m["c300_mult"] = round(c3_mult, 4)
    m["excess_c300_mult"] = round(m["mult"] / max(c3_mult, 1e-6), 4)
    return m


def compute_ex3_metrics(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    base = compute_metrics_slice(res, lo, hi, exclude_924=exclude_924)
    tr = res["trades"]
    if tr.empty:
        return {"base_mult": 1.0, "mult_ex3": 1.0, "top3_rets_pct": [], "n_rem": 0}
    tm = (tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)
    if exclude_924:
        tm &= ~((tr["entry_date"] >= "2024-09-24") & (tr["entry_date"] <= "2024-10-10"))
    sub = tr.loc[tm].copy()
    if len(sub) <= 3:
        return {"base_mult": base["mult"], "mult_ex3": 1.0, "top3_rets_pct": [], "n_rem": 0}
    top3_idx = sub["ret"].nlargest(3).index
    rem = sub.drop(index=top3_idx)
    mult_ex3 = float(np.prod(1.0 + rem["ret"].to_numpy(float)))
    return {
        "base_mult": base["mult"],
        "mult_ex3": round(mult_ex3, 4),
        "top3_rets_pct": [round(float(x) * 100.0, 2) for x in sub.loc[top3_idx, "ret"].tolist()],
        "n_rem": int(len(rem)),
    }


def run_w6b_truncation_audit(full_pool: pd.DataFrame, full_sim: dict[str, Any]) -> dict[str, Any]:
    print("  [W6B Truncation Audit] Running against pool_trunc2024 + fwd_trunc2024 + cal_trunc2024...", flush=True)
    pt = pd.read_parquet(W6B_DIR / "_cache/pool_trunc2024.parquet")
    ft = pd.read_parquet(W6B_DIR / "_cache/fwd_trunc2024.parquet")
    ct = pd.read_parquet(W6B_DIR / "_cache/cal_trunc2024.parquet")

    parts_t = build_w6b_parts(pt, 1.0)
    pt["_sc"] = score_w6b(parts_t, KEYS, 1.0)
    gm_t = (pt["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pt["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    oc_t = precompute_swing_outcomes(pt, ft, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})

    # Score diff on overlapping rows <= 2024-12-31
    sub_f = full_pool[full_pool["sig_date"].astype(str) <= "2024-12-31"][["sig_date", "ticker", "_sc"]].copy()
    sub_t = pt[["sig_date", "ticker", "_sc"]].copy()
    sub_f["sig_date"] = sub_f["sig_date"].astype(str).str[:10]
    sub_t["sig_date"] = sub_t["sig_date"].astype(str).str[:10]
    m_cmp = sub_f.merge(sub_t, on=["sig_date", "ticker"], suffixes=("_f", "_t"))
    max_sc_diff = float(np.max(np.abs(m_cmp["_sc_f"].to_numpy(float) - m_cmp["_sc_t"].to_numpy(float))))

    sim_t = run_single_slot_wave6b(pt, ft, oc_t, ct, "_sc", 73.0, "_sc", gm_t, "2021-03-01", "2024-12-31", rt_bps=30.0)
    n_t = len(sim_t["dates"])
    diff_vec = np.abs(sim_t["daily_ret"] - full_sim["daily_ret"][:n_t])
    max_dr_diff = float(np.max(diff_vec))
    # Last 8 trading days (2024-12-20..2024-12-31) cannot complete 10d exit in trunc2024 store; check up to 2024-12-19
    pre_m = sim_t["dates"] <= "2024-12-19"
    max_dr_diff_pre_cutoff = float(np.max(diff_vec[pre_m])) if pre_m.any() else 0.0

    tr_t = sim_t["trades"]
    tr_f = full_sim["trades"]
    tr_f_closed = tr_f[tr_f["exit_date"].astype(str) <= "2024-12-31"].reset_index(drop=True)
    tr_t_closed = tr_t[tr_t["exit_date"].astype(str) <= "2024-12-31"].reset_index(drop=True)
    if (not tr_t.empty) and str(tr_t.iloc[-1]["exit_reason"]) in ("EOD_FORCE_EXIT", "HOLDING_OPEN_EOD"):
        tr_t_closed = tr_t.iloc[:-1].reset_index(drop=True)
    closed_match = (len(tr_t_closed) == len(tr_f_closed)) and bool((tr_t_closed["code"].astype(str) == tr_f_closed["code"].astype(str)).all() and (tr_t_closed["entry_date"].astype(str) == tr_f_closed["entry_date"].astype(str)).all())
    print(f"  [W6B Truncation] max_score_diff={max_sc_diff:.2e}, pre_1219_dr_diff={max_dr_diff_pre_cutoff:.2e}, tail10d_diff={max_dr_diff:.2e}, closed_trades_match={closed_match} ({len(tr_t_closed)}/{len(tr_f_closed)})", flush=True)
    del pt, ft, ct, oc_t; gc.collect()
    return {
        "max_score_diff": max_sc_diff,
        "max_daily_ret_diff_pre_20241219": max_dr_diff_pre_cutoff,
        "max_daily_ret_diff_tail_10d_window": max_dr_diff,
        "closed_trades_match": closed_match,
        "n_closed_trunc": int(len(tr_t_closed)),
        "pass": (max_sc_diff < 1e-12 and max_dr_diff_pre_cutoff < 1e-12 and closed_match),
    }


def main() -> None:
    t0 = time.time()
    print("=== STEP 3B: W6B BLIND VAULT UNBOXING & FULL AUDITS ===", flush=True)
    p_iv = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    p_v = pd.read_parquet(W6B_DIR / "_cache/pool_vault.parquet")
    f_iv = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    f_v = pd.read_parquet(W6B_DIR / "_cache/fwd_vault.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")

    pool = pd.concat([p_iv, p_v], ignore_index=True)
    fwd = pd.concat([f_iv, f_v], ignore_index=True)
    del p_iv, p_v, f_iv, f_v; gc.collect()

    max_date = str(cal_df["date"].astype(str).max())
    print(f"Full W6B pool rows={len(pool):,}, cal max_date={max_date} | RSS={rss_mb()} MB", flush=True)

    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net_ez"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net_ez"])].groupby("sig_date")["raw_net_ez"].mean().to_dict()

    parts = build_w6b_parts(pool, 1.0)
    pool["_sc"] = score_w6b(parts, KEYS, 1.0)
    pool["_sc_dec"] = np.floor(pool["_sc"] / 10.0)
    is20_all = pool["is_20cm"].to_numpy(int) == 1
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)
    gm_20 = gm_hyg & is20_all

    THR = 73.0
    sim_full = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc", THR, "_sc", gm_hyg, "2021-03-01", max_date, rt_bps=30.0)
    sim_20 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc", THR, "_sc", gm_20, "2021-03-01", max_date, rt_bps=30.0)
    sim_80 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc", THR, "_sc", gm_hyg, "2021-03-01", max_date, rt_bps=80.0)
    sim_110 = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc", THR, "_sc", gm_hyg, "2021-03-01", max_date, rt_bps=110.0)

    slices = {
        "FULL": ("2021-03-01", max_date, False),
        "FULL_EX924": ("2021-03-01", max_date, True),
        "IS": ("2021-03-01", "2023-12-31", False),
        "VAL_ALL": ("2024-01-01", "2025-06-30", False),
        "VAL_EX924": ("2024-01-01", "2025-06-30", True),
        "VAULT": ("2025-07-01", max_date, False),
        "OOS_ALL": ("2024-01-01", max_date, False),
        "OOS_EX924": ("2024-01-01", max_date, True),
        "Q4_2026": ("2026-10-01", max_date, False),
        "Y2021": ("2021-03-01", "2021-12-31", False),
        "Y2022": ("2022-01-01", "2022-12-31", False),
        "Y2023": ("2023-01-01", "2023-12-31", False),
        "Y2024_ALL": ("2024-01-01", "2024-12-31", False),
        "Y2024_EX924": ("2024-01-01", "2024-12-31", True),
        "Y2025": ("2025-01-01", "2025-12-31", False),
        "Y2026": ("2026-01-01", max_date, False),
    }

    res_all, res_20 = {}, {}
    print("\n  --- W6B ALL (10cm + 20cm) Slice Performance (30bps RT) ---")
    for k, (lo, hi, ex9) in slices.items():
        m = enrich_slice(sim_full, ew_map, lo, hi, exclude_924=ex9)
        m20 = enrich_slice(sim_20, ew_map, lo, hi, exclude_924=ex9)
        res_all[k] = m
        res_20[k] = m20
        print(f"    {k:12s}: ALL={m['mult']:6.3f}x(n={m['n']:2d},sel={str(m['sel_alpha_pp']):>6s},c300ex={m['excess_c300_mult']:5.3f}x,mdd={m['mdd_pct']:5.1f}%) | 20CM={m20['mult']:5.3f}x(n={m20['n']:2d})", flush=True)

    stress = {
        "FULL_80bps": enrich_slice(sim_80, ew_map, "2021-03-01", max_date, False),
        "OOS_EX924_80bps": enrich_slice(sim_80, ew_map, "2024-01-01", max_date, True),
        "VAULT_80bps": enrich_slice(sim_80, ew_map, "2025-07-01", max_date, False),
        "FULL_110bps_swap30": enrich_slice(sim_110, ew_map, "2021-03-01", max_date, False),
        "OOS_EX924_110bps_swap30": enrich_slice(sim_110, ew_map, "2024-01-01", max_date, True),
        "VAULT_110bps_swap30": enrich_slice(sim_110, ew_map, "2025-07-01", max_date, False),
    }
    print(f"  [Stress] 80bps FULL={stress['FULL_80bps']['mult']:.3f}x VAULT={stress['VAULT_80bps']['mult']:.3f}x | 110bps(80+swap30) FULL={stress['FULL_110bps_swap30']['mult']:.3f}x VAULT={stress['VAULT_110bps_swap30']['mult']:.3f}x", flush=True)

    ex3_full = compute_ex3_metrics(sim_full, "2021-03-01", max_date, False)
    ex3_oos = compute_ex3_metrics(sim_full, "2024-01-01", max_date, True)
    print(f"  [Ex3 Audit] FULL={ex3_full['mult_ex3']:.3f}x (top3={ex3_full['top3_rets_pct']}) | OOS_ex924={ex3_oos['mult_ex3']:.3f}x", flush=True)

    # Monotonicity & Cliff
    sd_s = pool["sig_date"].astype(str)
    m_is = (sd_s <= "2023-12-31") & gm_hyg & np.isfinite(pool["raw_net_ez"])
    m_oos = (sd_s >= "2024-01-01") & (~((sd_s >= "2024-09-24") & (sd_s <= "2024-10-10"))) & gm_hyg & np.isfinite(pool["raw_net_ez"])
    m_full = (~((sd_s >= "2024-09-24") & (sd_s <= "2024-10-10"))) & gm_hyg & np.isfinite(pool["raw_net_ez"])
    mono_is = check_integer_monotonicity_and_cliff(pool[m_is], "_sc_dec", "raw_net_ez", 7.0)
    mono_oos = check_integer_monotonicity_and_cliff(pool[m_oos], "_sc_dec", "raw_net_ez", 7.0)
    mono_full = check_integer_monotonicity_and_cliff(pool[m_full], "_sc_dec", "raw_net_ez", 7.0)

    cl_m = []
    for to in (-2.0, 0.0, 2.0):
        sr = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc", THR + to, "_sc", gm_hyg, "2021-03-01", max_date, rt_bps=30.0, exclude_924=True)
        cl_m.append(compute_metrics_slice(sr, "2021-03-01", max_date, exclude_924=True)["mean_pct"])
    slot_cliff_pp = round(max(abs(cl_m[1] - cl_m[0]), abs(cl_m[2] - cl_m[1])), 2)
    max_cliff_pp = max(slot_cliff_pp, mono_full["bin_cliff_at_prod_pp"])
    print(f"  [Monotonicity & Cliff] Sp(IS/OOS/FULL)={mono_is['bin_spearman']:+.2f}/{mono_oos['bin_spearman']:+.2f}/{mono_full['bin_spearman']:+.2f} | Cliff(slot/pool_full)={slot_cliff_pp:.2f}/{mono_full['bin_cliff_at_prod_pp']:.2f}", flush=True)

    # FULL-period 15-cell Perturbation Pass Rate & CSCV PBO (IS + FULL)
    is_bool = (sd_s <= "2023-12-31").to_numpy(bool)
    pool_is = pool.loc[is_bool].reset_index(drop=True)
    fwd_is = fwd.loc[is_bool].reset_index(drop=True)
    oc_is = oc_ez.loc[is_bool].reset_index(drop=True)
    cal_is = cal_df[cal_df["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)
    gm_is = gm_hyg[is_bool]
    parts_is = build_w6b_parts(pool_is, 1.0)

    c300_vlt = res_all["VAULT"]["c300_mult"]
    base_full_mult = res_all["FULL"]["mult"]
    pos, strict = 0, 0
    dr_is, dr_full = [], []
    for mb in (0.85, 0.925, 1.00, 1.075, 1.15):
        pool["_sc_p"] = score_w6b(parts, KEYS, mb)
        pool_is["_sc_p"] = score_w6b(parts_is, KEYS, mb)
        for to in (-2.0, 0.0, 2.0):
            sp = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc_p", THR + to, "_sc_p", gm_hyg, "2021-03-01", max_date, rt_bps=30.0)
            pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
            pvlt = compute_metrics_slice(sp, "2025-07-01", max_date, exclude_924=False)["mult"]
            pfull = compute_metrics_slice(sp, "2021-03-01", max_date, exclude_924=False)["mult"]
            ok_p = (pvx > 1.0 and pvlt > 1.0)
            ok_s = (ok_p and pvlt > c300_vlt and pfull >= 0.5 * base_full_mult)
            pos += int(ok_p)
            strict += int(ok_s)
            if mb in (0.925, 1.00, 1.075):
                dr_full.append(sp["daily_ret"])
                rg_is = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_p", THR + to, "_sc_p", gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                dr_is.append(rg_is["daily_ret"])

    pbo_is = compute_cscv_pbo(np.column_stack(dr_is), S=8)
    pbo_full = compute_cscv_pbo(np.column_stack(dr_full), S=8)
    print(f"  [Pert & PBO] Pert15_FULL pos={pos}/15 ({pos/15*100:.1f}%), strict={strict}/15 ({strict/15*100:.1f}%) | PBO(IS/FULL)={pbo_is:.4f}/{pbo_full:.4f}", flush=True)

    # Full-period LOO ablation
    print("  --- Full-Period LOO Ablation (FULL + IS + VAL_EX924 + VAULT) ---")
    loo_full = []
    for dk in ["NONE"] + KEYS:
        ks = [k for k in KEYS if k != dk]
        pool["_sc_l"] = score_w6b(parts, ks, 1.0)
        sl = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc_l", THR, "_sc_l", gm_hyg, "2021-03-01", max_date, rt_bps=30.0)
        lf = slice_metrics_and_sel_alpha(sl, ew_map, "2021-03-01", max_date, False)
        li = slice_metrics_and_sel_alpha(sl, ew_map, "2021-03-01", "2023-12-31", False)
        lvx = slice_metrics_and_sel_alpha(sl, ew_map, "2024-01-01", "2025-06-30", True)
        lvlt = slice_metrics_and_sel_alpha(sl, ew_map, "2025-07-01", max_date, False)
        lo = slice_metrics_and_sel_alpha(sl, ew_map, "2024-01-01", max_date, True)
        loo_full.append({"drop": dk, "full_mult": lf["mult"], "is_mult": li["mult"], "val_mult": lvx["mult"], "vault_mult": lvlt["mult"], "oos_sel_pp": lo["sel_alpha_pp"]})
        print(f"    drop {dk:8s}: FULL={lf['mult']:5.2f}x | IS={li['mult']:5.2f}x | VALex={lvx['mult']:5.2f}x | VAULT={lvlt['mult']:5.2f}x | OOS_sel={lo['sel_alpha_pp']:+5.2f}pp", flush=True)

    # 2025 All 12 Monthly Reset Anchors
    anchors_12m = []
    for mo in range(1, 13):
        st = f"2025-{mo:02d}-01"
        sa = run_single_slot_wave6b(pool, fwd, oc_ez, cal_df, "_sc", THR, "_sc", gm_hyg, st, max_date, rt_bps=30.0)
        ma = enrich_slice(sa, ew_map, st, max_date, False)
        anchors_12m.append({"start": st, "end": max_date, "mult": ma["mult"], "cagr_pct": ma["cagr_pct"], "mdd_pct": ma["mdd_pct"], "n": ma["n"], "c300_excess_mult": ma["excess_c300_mult"]})
    print("  [2025 12m Anchors] mults:", [f"{a['start'][5:7]}:{a['mult']:.2f}x" for a in anchors_12m], flush=True)

    # Truncation <= 2024-12-31 Audit
    trunc_audit = run_w6b_truncation_audit(pool, sim_full)

    # Raw a_daily.parquet Trade-by-Trade Audit
    tr_best = sim_full["trades"].copy()
    tr_best.to_csv(WORK_DIR / "lite_w6b_trades.csv", index=False)
    raw_audit = audit_trades_against_raw_parquet(tr_best, "Lite_W6B_FirstBoard")
    print(f"  [Raw Parquet Audit] checked={raw_audit['n_trades']} st={raw_audit['st']} susp={raw_audit['susp']} same_day={raw_audit['same_day']} max_px_err={raw_audit['max_rel_px_err']:.2e} max_ret_err={raw_audit['max_ret_err']:.2e}", flush=True)

    # Export clean daily signal table (< 15 MB) for Wave 9B merge
    cal_dates = cal_df["date"].astype(str).str[:10].to_numpy()
    sig_ti = fwd["sig_ti"].to_numpy(int)
    buy_h = np.where(oc_ez["ok"].to_numpy(bool), oc_ez["buy_h"].fillna(2).to_numpy(int), 2)
    ex_h = np.where(oc_ez["ok"].to_numpy(bool), oc_ez["ex_h"].fillna(12).to_numpy(int), 12)
    ent_dt = np.where(oc_ez["ok"].to_numpy(bool), cal_dates[np.clip(sig_ti + buy_h, 0, len(cal_dates) - 1)], "")
    ex_dt = np.where(oc_ez["ok"].to_numpy(bool), cal_dates[np.clip(sig_ti + ex_h, 0, len(cal_dates) - 1)], "")
    sig_df = pd.DataFrame({
        "sig_date": pool["sig_date"].astype(str).str[:10],
        "entry_date": ent_dt,
        "exit_date": ex_dt,
        "code": pool["ticker"].astype(str).str[:6].str.zfill(6),
        "ticker": pool["ticker"].astype(str),
        "name": pool["name"].astype(str),
        "is_20cm": pool["is_20cm"].astype(np.int8),
        "hyg_pass": gm_hyg.astype(np.int8),
        "score": pool["_sc"].astype(np.float32),
        "pass_flag": (gm_hyg & (pool["_sc"].to_numpy(float) >= THR)).astype(np.int8),
        "tie_score": pool["_sc"].astype(np.float32),
        "g_ret_ez": oc_ez["g_ret"].astype(np.float32),
        "raw_net_ez": pool["raw_net_ez"].astype(np.float32),
        "ok_ez": oc_ez["ok"].astype(bool),
    })
    sig_df["raw_ew_net_ez"] = sig_df["sig_date"].map(ew_map).astype(np.float32)
    sig_pq = WORK_DIR / "lite_w6b_signals.parquet"
    sig_df.to_parquet(sig_pq, index=False, compression="zstd")
    sig_mb = round(sig_pq.stat().st_size / 1e6, 2)
    print(f"  [Signals Saved] {sig_pq.name}: {len(sig_df):,} rows, size={sig_mb} MB", flush=True)
    assert sig_mb < 15.0, f"lite_w6b_signals.parquet too large: {sig_mb} MB"

    n_full = res_all["FULL"]["n"]
    dof = 13
    summary = {
        "strategy": "Lite_W6B_FirstBoard",
        "spec_id": "W_V2_B10_5F_t73",
        "dof": dof,
        "n_trades_full": n_full,
        "n_over_dof": round(n_full / dof, 2),
        "dof_inventory": {
            "base_pool": 3,
            "hygiene_gate": 2,
            "board_scale": 0,
            "linear_primitives": 5,
            "thresholds_and_exits": 3,
            "ml_blackbox_rules": 0,
            "total": dof,
            "details": [
                "first_board_t0 + mainline_t2 + mode_b_t1_survival (3)",
                "t1_is_zt < 0.5 & lhb_lasa_5d_max <= 10.0 (2)",
                "zero 20cm ad-hoc offset (0)",
                "5 equal-weight (+20 each -> 0..100) clipped linear primitives: dist_ma60/0.22, prev_turn/6.0, real_turn/16.0, seal/2.0, 0.5+lhb_net_thm/4.0 (5)",
                "threshold score>=73.0, tie=score (0 extra DOF), hold=FIXED_10D_EZ (3)",
            ],
        },
        "invalidation_rule": "Halt if trailing 30-trade OOS selection alpha vs matched pool EW < 0.0pp, OR 252d net excess vs CSI300 < 0.0pp, OR 5-fold CSCV PBO > 0.25.",
        "slices_all": res_all,
        "slices_20cm": res_20,
        "stress": stress,
        "ex3": {"FULL": ex3_full, "OOS_EX924": ex3_oos},
        "monotonicity": {"IS": mono_is, "OOS_EX924": mono_oos, "FULL_EX924": mono_full},
        "cliff_pp": {"slot_full_ex924": slot_cliff_pp, "pool_full_ex924": mono_full["bin_cliff_at_prod_pp"], "max_cliff_pp": max_cliff_pp},
        "perturbation": {"pos": pos, "pos_rate": round(pos / 15.0, 4), "strict": strict, "strict_rate": round(strict / 15.0, 4)},
        "cscv_pbo": {"is_9grid": pbo_is, "full_9grid": pbo_full},
        "loo_ablation_full": loo_full,
        "anchors_2025_12m": anchors_12m,
        "truncation_2024": trunc_audit,
        "raw_parquet_audit": raw_audit,
        "signals_size_mb": sig_mb,
        "rss_mb": rss_mb(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (CACHE_DIR / "w6b_full_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[Step 3B DONE in {summary['elapsed_s']}s | Peak RSS={summary['rss_mb']} MB]", flush=True)
    assert summary["rss_mb"] <= 1500.0, f"Peak RSS exceeded 1500: {summary['rss_mb']}"


if __name__ == "__main__":
    main()
