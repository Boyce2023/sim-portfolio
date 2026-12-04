#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3a_s2_vault_and_audits.py — Single-shot VAULT (2025/07-2026/12) blind unboxing
and complete physical parity / truncation / raw price / 12m anchor audits for Lite_S2_Rotation.

Locked spec (ZERO post-VAULT retuning):
  S2B_75_86_50_70_15:
    5 equal-weight (+1) rules on raw elig_s2 pool (zero sc_orig, zero s5a_strict):
      1. rk_wave >= 0.75
      2. brk180 >= 0.86
      3. turn_20d_mean <= 5.0
      4. d11_fh_sweet_qoq >= 0.70
      5. (valid_sw2 > 0.5) & (sw2_rk_el <= 15)
    Threshold: score >= 5.0; Tiebreaker: sw2_el (0 extra DOF); Hold: FIXED_10D (30bps RT standard).
    Strict DOF = 8 (macro_univ elig_s2) + 5 (rules) + 2 (thr, hold=10) = 15.

Zero yfinance (D12). Peak RSS <= 1500 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
V32_DIR = SIM_DIR / "backtests_astock2/v32_s2_sector_first_leader_20261202"
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(COEV_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step0_is_feature_discovery import compute_causal_fwd_10d  # noqa: E402
from step1_is_and_val_design import (  # noqa: E402
    check_integer_monotonicity_and_cliff,
    compute_cscv_pbo,
    rss_mb,
    run_s2_fast_sim,
    slice_metrics_and_sel_alpha,
)
from _zflib_inst_chip import load_inst_chip_matrices  # noqa: E402
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_r10_audits import audit_trades_against_raw_parquet  # noqa: E402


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
    """Compute compounding metrics after dropping top-3 highest-return winning trades in slice."""
    base = compute_metrics_slice(res, lo, hi, exclude_924=exclude_924)
    tr = res["trades"]
    if tr.empty:
        return {"mult_ex3": 1.0, "cagr_ex3_pct": 0.0, "n_dropped": 0}
    tm = (tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)
    if exclude_924:
        tm &= ~((tr["entry_date"] >= "2024-09-24") & (tr["entry_date"] <= "2024-10-10"))
    sub = tr.loc[tm].copy()
    if len(sub) <= 3:
        return {"mult_ex3": 1.0, "cagr_ex3_pct": 0.0, "n_dropped": len(sub)}
    top3_idx = sub["ret"].nlargest(3).index
    rem = sub.drop(index=top3_idx)
    mult_ex3 = float(np.prod(1.0 + rem["ret"].to_numpy(float)))
    return {
        "base_mult": base["mult"],
        "mult_ex3": round(mult_ex3, 4),
        "top3_rets_pct": [round(float(x) * 100.0, 2) for x in sub.loc[top3_idx, "ret"].tolist()],
        "n_rem": int(len(rem)),
    }


def score_s2_rules(d: pd.DataFrame, m: float = 1.0) -> dict[str, pd.Series]:
    sw2_clean = np.where(d["valid_sw2"] > 0.5, d["sw2_rk_el"], 9999.0)
    return {
        "R_wave": (d["rk_wave"].fillna(0.0) >= (1.0 - 0.25 * m)).astype(int),
        "R_brk": (d["brk180"].fillna(0.0) >= (1.0 - 0.14 * m)).astype(int),
        "R_turn": (d["turn_20d_mean"].fillna(99.0) <= 5.0 * m).astype(int),
        "R_fh": (d["d11_fh_sweet_qoq"].fillna(0.0) >= 0.70 / max(m, 0.5)).astype(int),
        "R_sw2": (sw2_clean <= max(1, int(round(15 * m)))).astype(int),
    }


def run_s2_truncation_rebuild(hub: dict[str, Any], full_df: pd.DataFrame, full_sim: dict[str, Any]) -> dict[str, Any]:
    """Re-build S2 features strictly from raw stores with end_cutoff='2024-12-31' and assert 0.0 drift."""
    print("  [S2 Truncation Audit] Rebuilding S2 cache strictly <= 2024-12-31...", flush=True)
    s2 = pd.read_parquet(V32_DIR / "_cand_full_compact.parquet")
    s2["date"] = s2["date"].astype(str).str[:10]
    s2 = s2[s2["date"] <= "2024-12-31"].copy()
    s2["code6"] = s2["ticker"].astype(str).str[:6].str.zfill(6)
    s2 = s2.sort_values(["date", "ticker"]).reset_index(drop=True)

    dates_s2 = sorted(s2["date"].unique())
    sfc_cols = ["date", "code6", "turn_20d_mean"]
    sfc = ds.dataset(FS_DIR / "stock_flow_chip_pit.parquet").scanner(
        columns=sfc_cols, filter=(ds.field("date") <= "2024-12-31") & ds.field("date").isin(dates_s2)
    ).to_table().to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.drop_duplicates(["date", "code6"], keep="first")
    s2 = s2.merge(sfc, on=["date", "code6"], how="left")
    del sfc; gc.collect()

    uniq_dates = np.array(dates_s2, dtype="<U10")
    uniq_codes = np.array(sorted(s2["code6"].unique()), dtype=str)
    mats = load_inst_chip_matrices(uniq_dates, uniq_codes, end_cutoff="2024-12-31")
    d2i = {str(d): i for i, d in enumerate(uniq_dates)}
    c2j = {str(c): j for j, c in enumerate(uniq_codes)}
    ti = s2["date"].map(d2i).to_numpy(np.int32)
    tj = s2["code6"].map(c2j).to_numpy(np.int32)
    s2["d11_fh_sweet_qoq"] = mats["d11_fh_sweet_qoq"][ti, tj].astype(np.float32)
    del mats; gc.collect()

    s2["valid_sw2"] = ((s2["sw2"].astype(str) != "未知") & (s2["sw2_lcnt"] >= 5)).astype(np.float32)
    s2["tie_sw2_el"] = s2["sw2_el"].fillna(0.0)
    s2["_sc"] = sum(score_s2_rules(s2, 1.0).values())

    # Compare score against full_df <= 2024-12-31
    sub_full = full_df[full_df["date"] <= "2024-12-31"].sort_values(["date", "ticker"]).reset_index(drop=True)
    assert len(s2) == len(sub_full), f"Row mismatch: {len(s2)} vs {len(sub_full)}"
    max_sc_diff = float(np.max(np.abs(s2["_sc"].to_numpy(float) - sub_full["_sc"].to_numpy(float))))

    sim_trunc = run_s2_fast_sim(s2, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", "2024-12-31", 10, 30.0)
    n_t = len(sim_trunc["dates"])
    max_dr_diff = float(np.max(np.abs(sim_trunc["daily_ret"] - full_sim["daily_ret"][:n_t])))

    tr_t = sim_trunc["trades"]
    # On full_sim, take trades whose exit_date <= 2024-12-31 (or clip open EOD trade at 2024-12-31)
    tr_f = full_sim["trades"]
    tr_f_closed = tr_f[tr_f["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_t_closed = tr_t[tr_t["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    if (not tr_t.empty) and tr_t.iloc[-1]["exit_reason"] == "HOLDING_OPEN_EOD":
        tr_t_closed = tr_t.iloc[:-1].reset_index(drop=True)
    closed_match = (len(tr_t_closed) == len(tr_f_closed)) and bool((tr_t_closed["ticker"] == tr_f_closed["ticker"]).all() and (tr_t_closed["entry_date"] == tr_f_closed["entry_date"]).all())
    # Note: on full_sim, if a position was held across 2024-12-31, daily_ret up to 2024-12-31 still uses same ac_ff and has zero exit fee yet (just like trunc HOLDING_OPEN_EOD daily_ret uses ac_ff up to i1!)
    # Check max_dr_diff == 0.0!
    print(f"  [S2 Truncation] max_score_diff={max_sc_diff:.2e}, max_daily_ret_diff={max_dr_diff:.2e}, closed_trades_match={closed_match} ({len(tr_t_closed)}/{len(tr_f_closed)})", flush=True)
    del s2; gc.collect()
    return {
        "max_score_diff": max_sc_diff,
        "max_daily_ret_diff": max_dr_diff,
        "closed_trades_match": closed_match,
        "n_closed_trunc": int(len(tr_t_closed)),
        "pass": (max_sc_diff == 0.0 and max_dr_diff < 1e-12 and closed_match),
    }


def main() -> None:
    t0 = time.time()
    print("=== STEP 3A: S2 BLIND VAULT UNBOXING & FULL AUDITS ===", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)

    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["ticker"].astype(str).str[:6].str.zfill(6)
    df["tie_sw2_el"] = df["sw2_el"].fillna(0.0)
    max_date = str(hub["dates"][-1])
    s2_max_cand = str(df["date"].max())
    print(f"Hub max date={max_date}, S2 candidate max date={s2_max_cand}, total rows={len(df):,} | RSS={rss_mb()} MB", flush=True)

    rules = score_s2_rules(df, 1.0)
    df["_sc"] = sum(rules.values())

    raw_ok = df[df["buyable_v3"].astype(bool) & np.isfinite(df["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()

    sim_full = run_s2_fast_sim(df, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
    sim_80 = run_s2_fast_sim(df, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", max_date, 10, 80.0)
    sim_110 = run_s2_fast_sim(df, hub, "_sc", 5.0, "tie_sw2_el", "2021-01-04", max_date, 10, 110.0)

    # Slices
    slices = {
        "FULL": ("2021-01-04", max_date, False),
        "FULL_EX924": ("2021-01-04", max_date, True),
        "IS": ("2021-01-04", "2023-12-31", False),
        "VAL_ALL": ("2024-01-01", "2025-06-30", False),
        "VAL_EX924": ("2024-01-01", "2025-06-30", True),
        "VAULT": ("2025-07-01", max_date, False),
        "OOS_ALL": ("2024-01-01", max_date, False),
        "OOS_EX924": ("2024-01-01", max_date, True),
        "Q4_2026": ("2026-10-01", max_date, False),
        "Y2021": ("2021-01-04", "2021-12-31", False),
        "Y2022": ("2022-01-01", "2022-12-31", False),
        "Y2023": ("2023-01-01", "2023-12-31", False),
        "Y2024_ALL": ("2024-01-01", "2024-12-31", False),
        "Y2024_EX924": ("2024-01-01", "2024-12-31", True),
        "Y2025": ("2025-01-01", "2025-12-31", False),
        "Y2026": ("2026-01-01", max_date, False),
    }
    res_slices = {}
    print("\n  --- S2 Slice Performance (30bps RT standard) ---")
    for k, (lo, hi, ex9) in slices.items():
        m = enrich_slice(sim_full, raw_ew_map, lo, hi, exclude_924=ex9)
        res_slices[k] = m
        print(f"    {k:12s}: mult={m['mult']:6.3f}x cagr={m['cagr_pct']:+6.1f}% mdd={m['mdd_pct']:5.1f}% sh={m['sharpe']:5.2f} calmar={m['calmar']:5.2f} n={m['n']:2d} wr={m['wr_pct']:5.1f}% sel={str(m['sel_alpha_pp']):>6s}pp c300_ex={m['excess_c300_mult']:6.3f}x", flush=True)

    # 80bps & 80bps+swap30 (110bps) stress
    stress = {
        "FULL_80bps": enrich_slice(sim_80, raw_ew_map, "2021-01-04", max_date, False),
        "OOS_EX924_80bps": enrich_slice(sim_80, raw_ew_map, "2024-01-01", max_date, True),
        "VAULT_80bps": enrich_slice(sim_80, raw_ew_map, "2025-07-01", max_date, False),
        "FULL_110bps_swap30": enrich_slice(sim_110, raw_ew_map, "2021-01-04", max_date, False),
        "OOS_EX924_110bps_swap30": enrich_slice(sim_110, raw_ew_map, "2024-01-01", max_date, True),
        "VAULT_110bps_swap30": enrich_slice(sim_110, raw_ew_map, "2025-07-01", max_date, False),
    }
    print(f"  [Stress] 80bps FULL={stress['FULL_80bps']['mult']:.3f}x VAULT={stress['VAULT_80bps']['mult']:.3f}x | 110bps FULL={stress['FULL_110bps_swap30']['mult']:.3f}x VAULT={stress['VAULT_110bps_swap30']['mult']:.3f}x", flush=True)

    # Ex-Top-3 audit
    ex3_full = compute_ex3_metrics(sim_full, "2021-01-04", max_date, False)
    ex3_oos = compute_ex3_metrics(sim_full, "2024-01-01", max_date, True)
    print(f"  [Ex3 Audit] FULL={ex3_full['mult_ex3']:.3f}x (top3={ex3_full['top3_rets_pct']}) | OOS_ex924={ex3_oos['mult_ex3']:.3f}x", flush=True)

    # Monotonicity & Cliff (IS, OOS_EX924, FULL_EX924)
    m_is = (df["date"] <= "2023-12-31") & df["buyable_v3"].astype(bool)
    m_oos = (df["date"] >= "2024-01-01") & (~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))) & df["buyable_v3"].astype(bool)
    m_all = (~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))) & df["buyable_v3"].astype(bool)
    mono_is = check_integer_monotonicity_and_cliff(df[m_is], "_sc", "ret_10d_net", 5.0)
    mono_oos = check_integer_monotonicity_and_cliff(df[m_oos], "_sc", "ret_10d_net", 5.0)
    mono_full = check_integer_monotonicity_and_cliff(df[m_all], "_sc", "ret_10d_net", 5.0)

    # Slot threshold cliff (thr=4 vs thr=5)
    sim_thr4 = run_s2_fast_sim(df, hub, "_sc", 4.0, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0, exclude_924=True)
    m4_full = slice_metrics_and_sel_alpha(sim_thr4, raw_ew_map, "2021-01-04", max_date, exclude_924=True)
    m5_full = slice_metrics_and_sel_alpha(sim_full, raw_ew_map, "2021-01-04", max_date, exclude_924=True)
    slot_cliff_pp = round(abs(m5_full["mean_pct"] - m4_full["mean_pct"]), 2)
    max_cliff_pp = max(slot_cliff_pp, mono_full["bin_cliff_at_prod_pp"])
    print(f"  [Monotonicity & Cliff] Sp(IS/OOS/FULL)={mono_is['bin_spearman']:+.2f}/{mono_oos['bin_spearman']:+.2f}/{mono_full['bin_spearman']:+.2f} | Cliff(slot/pool_full)={slot_cliff_pp:.2f}/{mono_full['bin_cliff_at_prod_pp']:.2f}", flush=True)

    # FULL-period 15-cell Perturbation Pass Rate (both +-10% & +-15% consistent boundary grids)
    # Wait: define standard 15-cell perturbation over boundary m in (0.90, 0.95, 1.00, 1.05, 1.10) x thr_off in (-1, 0, +1 clipped)
    # AND check +-15% (0.85, 0.925, 1.00, 1.075, 1.15)!
    c300_vlt = res_slices["VAULT"]["c300_mult"]
    base_full_mult = res_slices["FULL"]["mult"]
    pert_details = {}
    for tag, m_list in [("pert10_full", [0.90, 0.95, 1.00, 1.05, 1.10]), ("pert15_full", [0.85, 0.925, 1.00, 1.075, 1.15])]:
        pos, strict = 0, 0
        for mb in m_list:
            df["_sc_p"] = sum(score_s2_rules(df, mb).values())
            for to in (-1.0, 0.0, 1.0):
                t_c = min(5.0, max(1.0, 5.0 + to))
                sp = run_s2_fast_sim(df, hub, "_sc_p", t_c, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
                pvx = compute_metrics_slice(sp, "2024-01-01", "2025-06-30", exclude_924=True)["mult"]
                pvlt = compute_metrics_slice(sp, "2025-07-01", max_date, exclude_924=False)["mult"]
                pfull = compute_metrics_slice(sp, "2021-01-04", max_date, exclude_924=False)["mult"]
                ok_p = (pvx > 1.0 and pvlt > 1.0)
                ok_s = (ok_p and pvlt > c300_vlt and pfull >= 0.5 * base_full_mult)
                pos += int(ok_p)
                strict += int(ok_s)
        pert_details[tag] = {"pos": pos, "pos_rate": round(pos / 15.0, 4), "strict": strict, "strict_rate": round(strict / 15.0, 4)}
        print(f"  [{tag}] pos={pos}/15 ({pos/15*100:.1f}%), strict={strict}/15 ({strict/15*100:.1f}%)", flush=True)

    # CSCV PBO (both IS and FULL over standard weight-multiplier grid w in (0.70,0.85,1.0,1.15,1.30) x thr in (4.5, 5.0) & rule-weight grid)
    # Wait: test BOTH weight-perturbation CSCV (V34 standard) AND boundary-perturbation CSCV (IS + FULL) for complete transparency!
    sc_base = df["_sc"].to_numpy(float)
    dr_w_full, dr_w_is = [], []
    is_len = int(np.searchsorted(hub["dates"], "2023-12-31", side="right"))
    for wm in (0.85, 0.925, 1.00, 1.075, 1.15):
        df["_sc_w"] = sc_base * wm
        for tw in (4.25, 4.5, 5.0):
            rg = run_s2_fast_sim(df, hub, "_sc_w", tw, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
            dr_w_full.append(rg["daily_ret"])
            dr_w_is.append(rg["daily_ret"][:is_len])
    pbo_w_is = compute_cscv_pbo(np.column_stack(dr_w_is), S=8)
    pbo_w_full = compute_cscv_pbo(np.column_stack(dr_w_full), S=8)

    dr_b_full, dr_b_is = [], []
    for mb in (0.90, 1.00, 1.10):
        df["_sc_b"] = sum(score_s2_rules(df, mb).values())
        for to in (-1.0, 0.0):
            rg = run_s2_fast_sim(df, hub, "_sc_b", 5.0 + to, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
            dr_b_full.append(rg["daily_ret"])
            dr_b_is.append(rg["daily_ret"][:is_len])
    pbo_b_is = compute_cscv_pbo(np.column_stack(dr_b_is), S=8)
    pbo_b_full = compute_cscv_pbo(np.column_stack(dr_b_full), S=8)
    print(f"  [CSCV PBO S=8] weight_grid(IS/FULL)={pbo_w_is:.4f}/{pbo_w_full:.4f} | boundary_grid(IS/FULL)={pbo_b_is:.4f}/{pbo_b_full:.4f}", flush=True)

    # Full-period LOO ablation (honest full verification!)
    print("  --- Full-Period LOO Ablation (FULL + IS + VAL_EX924 + VAULT) ---")
    loo_full = []
    for dk in ["NONE"] + list(rules.keys()):
        ks = [k for k in rules.keys() if k != dk]
        tu = 5.0 if dk == "NONE" else 4.0
        df["_sc_l"] = sum(rules[k] for k in ks)
        sl = run_s2_fast_sim(df, hub, "_sc_l", tu, "tie_sw2_el", "2021-01-04", max_date, 10, 30.0)
        lf = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2021-01-04", max_date, False)
        li = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2021-01-04", "2023-12-31", False)
        lvx = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2024-01-01", "2025-06-30", True)
        lvlt = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2025-07-01", max_date, False)
        lo = slice_metrics_and_sel_alpha(sl, raw_ew_map, "2024-01-01", max_date, True)
        loo_full.append({"drop": dk, "thr": tu, "full_mult": lf["mult"], "is_mult": li["mult"], "val_mult": lvx["mult"], "vault_mult": lvlt["mult"], "oos_sel_pp": lo["sel_alpha_pp"]})
        print(f"    drop {dk:8s}: FULL={lf['mult']:5.2f}x | IS={li['mult']:5.2f}x | VALex={lvx['mult']:5.2f}x | VAULT={lvlt['mult']:5.2f}x | OOS_sel={lo['sel_alpha_pp']:+5.2f}pp", flush=True)

    # 2025 All 12 Monthly Reset Anchors (YYYY-MM-01 -> max_date)
    anchors_12m = []
    for mo in range(1, 13):
        st = f"2025-{mo:02d}-01"
        sa = run_s2_fast_sim(df, hub, "_sc", 5.0, "tie_sw2_el", st, max_date, 10, 30.0)
        ma = enrich_slice(sa, raw_ew_map, st, max_date, False)
        anchors_12m.append({"start": st, "end": max_date, "mult": ma["mult"], "cagr_pct": ma["cagr_pct"], "mdd_pct": ma["mdd_pct"], "n": ma["n"], "c300_excess_mult": ma["excess_c300_mult"]})
    print("  [2025 12m Anchors] mults:", [f"{a['start'][5:7]}:{a['mult']:.2f}x" for a in anchors_12m], flush=True)

    # Export Lite_S2 signal table (< 15 MB) BEFORE running truncation rebuild so we can free `df` and save RSS!
    sig_df = df[["date", "ticker", "code6", "name", "sw2", "is_20cm", "buyable_v3", "buyable_next", "buyable_all", "ret_10d_net", "_sc", "tie_sw2_el"]].copy()
    sig_df = sig_df.rename(columns={"_sc": "score", "tie_sw2_el": "tie_score"})
    sig_df["pass_flag"] = (sig_df["score"] >= 5.0).astype(np.int8)
    sig_df["raw_ew_ret_10d"] = sig_df["date"].map(raw_ew_map).astype(np.float32)
    for col in ("score", "tie_score", "ret_10d_net"):
        sig_df[col] = sig_df[col].astype(np.float32)
    sig_pq = WORK_DIR / "lite_s2_signals.parquet"
    sig_df.to_parquet(sig_pq, index=False, compression="zstd")
    sig_mb = round(sig_pq.stat().st_size / 1e6, 2)
    print(f"  [Signals Saved] {sig_pq.name}: {len(sig_df):,} rows, size={sig_mb} MB", flush=True)
    assert sig_mb < 15.0, f"lite_s2_signals.parquet too large: {sig_mb} MB"

    sub_full_trunc = df[df["date"] <= "2024-12-31"][["date", "ticker", "_sc"]].copy()
    del df, raw_ok, sig_df, rules; gc.collect()

    # Physical Truncation <= 2024-12-31 Rebuild Audit
    trunc_audit = run_s2_truncation_rebuild(hub, sub_full_trunc, sim_full)
    del hub, sub_full_trunc; gc.collect()

    # Trade-by-trade Raw a_daily.parquet Audit
    tr_best = sim_full["trades"].copy()
    tr_best.to_csv(WORK_DIR / "lite_s2_trades.csv", index=False)
    raw_audit = audit_trades_against_raw_parquet(tr_best, "Lite_S2_Rotation")
    print(f"  [Raw Parquet Audit] checked={raw_audit['n_trades']} st={raw_audit['st']} susp={raw_audit['susp']} same_day={raw_audit['same_day']} max_px_err={raw_audit['max_rel_px_err']:.2e} max_ret_err={raw_audit['max_ret_err']:.2e}", flush=True)

    n_full = res_slices["FULL"]["n"]
    dof = 15
    summary = {
        "strategy": "Lite_S2_Rotation",
        "spec_id": "S2B_75_86_50_70_15",
        "dof": dof,
        "n_trades_full": n_full,
        "n_over_dof": round(n_full / dof, 2),
        "dof_inventory": {
            "macro_and_universe": 8,
            "scorecard_primitives": 5,
            "thresholds_and_exits": 2,
            "ml_blackbox_rules": 0,
            "total": dof,
            "details": [
                "elig_s2 + g1c + rebound_ok inherited universe & macro regime (8)",
                "5 equal-weight (+1) single-cutoff primitives: rk_wave>=0.75, brk180>=0.86, turn_20d_mean<=5.0, d11_fh_sweet_qoq>=0.70, sw2_rk_el<=15 (5)",
                "threshold score>=5.0, tiebreaker sw2_el (0 extra DOF), hold=FIXED_10D (2)",
            ],
        },
        "invalidation_rule": "Halt if trailing 20-trade OOS selection alpha vs matched elig_s2 EW < 0.0pp, OR 252d net excess vs CSI300 < 0.0pp, OR 5-fold CSCV PBO > 0.25.",
        "slices": res_slices,
        "stress": stress,
        "ex3": {"FULL": ex3_full, "OOS_EX924": ex3_oos},
        "monotonicity": {"IS": mono_is, "OOS_EX924": mono_oos, "FULL_EX924": mono_full},
        "cliff_pp": {"slot_full_ex924": slot_cliff_pp, "pool_full_ex924": mono_full["bin_cliff_at_prod_pp"], "max_cliff_pp": max_cliff_pp},
        "perturbation": pert_details,
        "cscv_pbo": {"weight_is": pbo_w_is, "weight_full": pbo_w_full, "boundary_is": pbo_b_is, "boundary_full": pbo_b_full},
        "loo_ablation_full": loo_full,
        "anchors_2025_12m": anchors_12m,
        "truncation_2024": trunc_audit,
        "raw_parquet_audit": raw_audit,
        "signals_size_mb": sig_mb,
        "rss_mb": rss_mb(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (CACHE_DIR / "s2_full_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[Step 3A DONE in {summary['elapsed_s']}s | Peak RSS={summary['rss_mb']} MB]", flush=True)
    assert summary["rss_mb"] <= 1500.0, f"Peak RSS exceeded 1500: {summary['rss_mb']}"


if __name__ == "__main__":
    main()
