#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_causal_slump_audit.py
Step 1:
  1. Exact timeline & baseline alignment across V23.0 (5Y: 2021-11-16..2026-11-16, T=1212),
     daily_v22_v3_complement, and V3.2 (6Y: 2021-01-04..2026-11-27, T=1430 & common 5Y slice).
  2. Synchronous roll20[t] <= 0% vs strictly causal T-1 lagged roll20[t-1] <= 0% (and +2%/+5%/15d/30d).
     Detailed spell-by-spell table (dates, length, IS/OOS, CSI300, V23, V3.2 Mode B/A & S1-S4).
  3. Anatomy of V23.0 slump/chop periods across Bear Crash vs Non-Bear/Slow-Bull market regimes.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_slump_regime_switch_20261202"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPT_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
COMP_PARQ = SIM / "backtests_astock/v22_cross_v3_fusion_20261201/data/daily_v22_v3_complement.parquet"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
BD_FULL = Path("/tmp/v3_refine_bundle_full")

sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
import _v32_sim_engine as vs  # noqa: E402


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def calc_mdd(dr: np.ndarray) -> float:
    if len(dr) == 0:
        return 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.r_[1.0, cv])
    return round(float(np.min(np.r_[1.0, cv] / np.maximum(pk, 1e-12) - 1.0)) * 100.0, 2)


def extract_spells(mask: np.ndarray, dates: list[str], dr_v23: np.ndarray, dr_c3: np.ndarray,
                   dr_v32_b: np.ndarray, dr_v32_a: np.ndarray, c3_above_ma60_prev: np.ndarray,
                   v23_busy: np.ndarray) -> list[dict]:
    spells = []
    T = len(mask)
    i = 0
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            sl = slice(i, j)
            is_oos = dates[i] >= "2025-01-01"
            r_v23 = (float(np.prod(1.0 + dr_v23[sl])) - 1.0) * 100.0
            r_c3 = (float(np.prod(1.0 + dr_c3[sl])) - 1.0) * 100.0
            r_v3b = (float(np.prod(1.0 + dr_v32_b[sl])) - 1.0) * 100.0
            r_v3a = (float(np.prod(1.0 + dr_v32_a[sl])) - 1.0) * 100.0
            spells.append({
                "spell_id": len(spells) + 1,
                "split": "OOS" if is_oos else "IS",
                "start": dates[i],
                "end": dates[j - 1],
                "days": int(j - i),
                "v23_busy_days": int(v23_busy[sl].sum()),
                "c3_above_ma60_pct": round(float(c3_above_ma60_prev[sl].mean() * 100.0), 1),
                "csi300_pct": round(r_c3, 2),
                "v23_pct": round(r_v23, 2),
                "v32_modeB_pct": round(r_v3b, 2),
                "v32_modeA_pct": round(r_v3a, 2),
                "v32B_minus_v23_pp": round(r_v3b - r_v23, 2),
            })
            i = j
        else:
            i += 1
    return spells


def main() -> None:
    t0 = time.time()
    # 1. Load V23 & complement timeline
    cb = pd.read_parquet(ADAPT_CACHE / "cal_benchmarks.parquet")
    cb["d"] = cb["date"].astype(str).str[:10]
    cal = cb["d"].tolist()
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    dr_v23 = np.load(ADAPT_CACHE / "dr_v23.npy")
    dr_v22 = np.load(ADAPT_CACHE / "dr_v22.npy")
    tr_v23 = pd.read_parquet(ADAPT_CACHE / "v23_trades.parquet")
    dc = pd.read_parquet(COMP_PARQ)
    dc["d"] = dc["date"].astype(str).str[:10]
    assert dc["d"].tolist() == cal, "Calendar mismatch between complement and cal_benchmarks"

    v23_busy = np.zeros(T, dtype=bool)
    for r in tr_v23.itertuples(index=False):
        v23_busy[int(r.bi) : int(r.ei) + 1] = True

    dr_c3 = cb["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    dr_c1k = cb["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64)

    # 2. Load V3.2 context and compute exact daily series on V3.2 native (6Y) and aligned 5Y
    ctx = vs.load_v32_context(NF_FULL, BD_FULL)
    v3_dates = [str(d) for d in ctx["env"].dates]
    v3_d2t = {d: i for i, d in enumerate(v3_dates)}
    align_idx = np.array([v3_d2t[d] for d in cal], dtype=np.int32)

    v3_configs = [
        ("V32_PROD_B", vs.V32_SPEC, "PURE_TIME_NO_SL", "P_S1_S3_S2_S4"),
        ("V32_PROD_A", vs.V32_SPEC, "PEAK_IN_WINDOW", "P_S1_S3_S2_S4"),
        ("S1_B", {"S1": vs.V32_SPEC["S1"]}, "PURE_TIME_NO_SL", "P_S1_S3_S2_S4"),
        ("S2_B", {"S2": vs.V32_SPEC["S2"]}, "PURE_TIME_NO_SL", "P_S1_S3_S2_S4"),
        ("S3_B", {"S3": vs.V32_SPEC["S3"]}, "PURE_TIME_NO_SL", "P_S1_S3_S2_S4"),
        ("S4_B", {"S4": vs.V32_SPEC["S4"]}, "PURE_TIME_NO_SL", "P_S1_S3_S2_S4"),
        ("S234_B", {k: vs.V32_SPEC[k] for k in ("S2", "S3", "S4")}, "PURE_TIME_NO_SL", "P_S1_S3_S2_S4"),
    ]
    v3_streams_5y = {}
    v3_summary = {}
    for nm, spec, md, arb in v3_configs:
        res_v3, ev_v3 = vs.sim_v32(ctx, strat_spec=spec, mode=md, arbiter_mode=arb, yield_rule="R2", swap_fams=(), s5a_mode="skip")
        dr_native = res_v3["daily_ret"]
        dr_5y = dr_native[align_idx].copy()
        dr_5y[0] = 0.0
        v3_streams_5y[nm] = dr_5y
        # Compare 6Y native vs 5Y common window
        is_m = np.array([d <= "2024-12-31" for d in cal])
        oos_m = np.array([d >= "2025-01-01" for d in cal])
        v3_summary[nm] = {
            "native_6y_T": len(v3_dates),
            "native_6y_range": f"{v3_dates[0]}..{v3_dates[-1]}",
            "native_IS_mult": ev_v3["IS"]["mult"],
            "native_OOS_mult": ev_v3["OOS"]["mult"],
            "native_5Y_22_26_mult": ev_v3["5Y"]["mult"],
            "native_full6y_mult": round(float(np.prod(1.0 + dr_native)), 3),
            "common5y_T": T,
            "common5y_range": f"{cal[0]}..{cal[-1]}",
            "common5y_IS_mult": round(float(np.prod(1.0 + dr_5y[is_m])), 3),
            "common5y_OOS_mult": round(float(np.prod(1.0 + dr_5y[oos_m])), 3),
            "common5y_full_mult": round(float(np.prod(1.0 + dr_5y)), 3),
            "common5y_mdd": calc_mdd(dr_5y),
        }

    del ctx
    gc.collect()

    dr_v32_b = v3_streams_5y["V32_PROD_B"]
    dr_v32_a = v3_streams_5y["V32_PROD_A"]

    # 3. Compute rolling metrics on V23.0 & V22.0
    nav23 = np.cumprod(1.0 + dr_v23)
    nav22 = np.cumprod(1.0 + dr_v22)
    r20_sync = np.full(T, np.nan)
    r20_sync[20:] = nav23[20:] / nav23[:-20] - 1.0
    r20_lag1 = np.full(T, np.nan)
    r20_lag1[21:] = r20_sync[20:-1]

    r15_sync = np.full(T, np.nan)
    r15_sync[15:] = nav23[15:] / nav23[:-15] - 1.0
    r15_lag1 = np.full(T, np.nan)
    r15_lag1[16:] = r15_sync[15:-1]

    r30_sync = np.full(T, np.nan)
    r30_sync[30:] = nav23[30:] / nav23[:-30] - 1.0
    r30_lag1 = np.full(T, np.nan)
    r30_lag1[31:] = r30_sync[30:-1]

    # Rolling 20/30d peak drawdown of V23 (at T-1 close)
    nav23_s = pd.Series(nav23)
    dd20_eod = (nav23_s / nav23_s.rolling(20, min_periods=1).max() - 1.0).to_numpy()
    dd20_lag1 = np.r_[0.0, dd20_eod[:-1]]
    dd30_eod = (nav23_s / nav23_s.rolling(30, min_periods=1).max() - 1.0).to_numpy()
    dd30_lag1 = np.r_[0.0, dd30_eod[:-1]]

    # Market features (strictly T-1 close!)
    c3_c = dc["csi300_close"].to_numpy(float)
    c3_ma60 = dc["csi300_ma60"].to_numpy(float)
    cyb_c = dc["chinext_close"].to_numpy(float)
    cyb_ma60 = dc["cyb_ma60"].to_numpy(float)
    c1k_c = dc["csi1000_close"].to_numpy(float)
    c1k_ma60 = dc["c1000_ma60"].to_numpy(float)

    c3_above_ma60_eod = c3_c >= c3_ma60
    c3_above_ma60_prev = np.r_[False, c3_above_ma60_eod[:-1]]
    cyb_above_ma60_prev = np.r_[False, (cyb_c >= cyb_ma60)[:-1]]
    c1k_above_ma60_prev = np.r_[False, (c1k_c >= c1k_ma60)[:-1]]

    c3_r20_eod = (pd.Series(c3_c) / pd.Series(c3_c).shift(20) - 1.0).to_numpy()
    c3_r20_prev = np.r_[np.nan, c3_r20_eod[:-1]]
    c3_r60_eod = (pd.Series(c3_c) / pd.Series(c3_c).shift(60) - 1.0).to_numpy()
    c3_r60_prev = np.r_[np.nan, c3_r60_eod[:-1]]

    # Ecosystem features (strictly T-1 close!)
    max_streak_eod = dc["max_zt_streak"].to_numpy(float)
    b3_eod = dc["b3plus_cnt"].to_numpy(float)
    brk_eod = dc["broken_rate"].to_numpy(float)
    zt_eod = dc["zt_cnt"].to_numpy(float)

    max_streak_5d_prev = pd.Series(max_streak_eod).rolling(5, min_periods=1).max().shift(1).to_numpy()
    b3_5d_mean_prev = pd.Series(b3_eod).rolling(5, min_periods=1).mean().shift(1).to_numpy()
    brk_5d_mean_prev = pd.Series(brk_eod).rolling(5, min_periods=1).mean().shift(1).to_numpy()
    zt_5d_mean_prev = pd.Series(zt_eod).rolling(5, min_periods=1).mean().shift(1).to_numpy()

    is_mask = np.array([d <= "2024-12-31" for d in cal])
    oos_mask = np.array([d >= "2025-01-01" for d in cal])

    # Compare synchronous vs causal T-1 roll20 <= 0% (and +2%, +5%, 15d, 30d)
    masks_compare = {
        "SYNC_r20_le_0": (r20_sync <= 0.0),
        "CAUSAL_T1_r20_le_0": (r20_lag1 <= 0.0),
        "CAUSAL_T1_r20_le_2pct": (r20_lag1 <= 0.02),
        "CAUSAL_T1_r20_le_5pct": (r20_lag1 <= 0.05),
        "CAUSAL_T1_r15_le_0": (r15_lag1 <= 0.0),
        "CAUSAL_T1_r30_le_0": (r30_lag1 <= 0.0),
        "CAUSAL_T1_dd20_le_m8": (dd20_lag1 <= -0.08),
        "CAUSAL_T1_dd30_le_m10": (dd30_lag1 <= -0.10),
        "CAUSAL_T1_streak5max_le_4": (max_streak_5d_prev <= 4.0),
        "CAUSAL_T1_b3mean5_le_10": (b3_5d_mean_prev <= 10.0),
        "CAUSAL_T1_r20_le_0_AND_NONBEAR_MA60": (r20_lag1 <= 0.0) & (c3_above_ma60_prev | c1k_above_ma60_prev | cyb_above_ma60_prev),
        "CAUSAL_T1_r20_le_0_AND_BEAR": (r20_lag1 <= 0.0) & (~(c3_above_ma60_prev | c1k_above_ma60_prev | cyb_above_ma60_prev)),
        "CAUSAL_T1_r20_le_0_AND_C3R20_gt_m5": (r20_lag1 <= 0.0) & (c3_r20_prev > -0.05),
        "CAUSAL_T1_r20_le_0_AND_C3R20_le_m5": (r20_lag1 <= 0.0) & (c3_r20_prev <= -0.05),
    }

    comp_rows = []
    spell_store = {}
    for mname, m in masks_compare.items():
        m_clean = np.nan_to_num(m, nan=False).astype(bool)
        spells = extract_spells(m_clean, cal, dr_v23, dr_c3, dr_v32_b, dr_v32_a, c3_above_ma60_prev, v23_busy)
        spell_store[mname] = spells
        n_is = int((m_clean & is_mask).sum())
        n_oos = int((m_clean & oos_mask).sum())
        n_sp_is = sum(1 for s in spells if s["split"] == "IS")
        n_sp_oos = sum(1 for s in spells if s["split"] == "OOS")

        def _agg(sub_m: np.ndarray) -> dict:
            nd = int(sub_m.sum())
            if nd == 0:
                return {"days": 0, "c3_pct": 0.0, "v23_pct": 0.0, "v32b_pct": 0.0, "v32a_pct": 0.0, "s1_pct": 0.0, "s2_pct": 0.0, "s3_pct": 0.0, "s4_pct": 0.0}
            return {
                "days": nd,
                "c3_pct": round((float(np.prod(1.0 + dr_c3[sub_m])) - 1.0) * 100.0, 2),
                "v23_pct": round((float(np.prod(1.0 + dr_v23[sub_m])) - 1.0) * 100.0, 2),
                "v32b_pct": round((float(np.prod(1.0 + dr_v32_b[sub_m])) - 1.0) * 100.0, 2),
                "v32a_pct": round((float(np.prod(1.0 + dr_v32_a[sub_m])) - 1.0) * 100.0, 2),
                "s1_pct": round((float(np.prod(1.0 + v3_streams_5y["S1_B"][sub_m])) - 1.0) * 100.0, 2),
                "s2_pct": round((float(np.prod(1.0 + v3_streams_5y["S2_B"][sub_m])) - 1.0) * 100.0, 2),
                "s3_pct": round((float(np.prod(1.0 + v3_streams_5y["S3_B"][sub_m])) - 1.0) * 100.0, 2),
                "s4_pct": round((float(np.prod(1.0 + v3_streams_5y["S4_B"][sub_m])) - 1.0) * 100.0, 2),
            }

        a_all = _agg(m_clean)
        a_is = _agg(m_clean & is_mask)
        a_oos = _agg(m_clean & oos_mask)
        comp_rows.append({
            "mask": mname,
            "days_5y": a_all["days"], "spells_5y": len(spells),
            "avg_spell": round(a_all["days"] / max(len(spells), 1), 1),
            "days_is": n_is, "sp_is": n_sp_is,
            "days_oos": n_oos, "sp_oos": n_sp_oos,
            "c3_5y": a_all["c3_pct"], "v23_5y": a_all["v23_pct"], "v32b_5y": a_all["v32b_pct"], "v32a_5y": a_all["v32a_pct"],
            "v23_is": a_is["v23_pct"], "v32b_is": a_is["v32b_pct"],
            "v23_oos": a_oos["v23_pct"], "v32b_oos": a_oos["v32b_pct"],
            "s1_5y": a_all["s1_pct"], "s2_5y": a_all["s2_pct"], "s3_5y": a_all["s3_pct"], "s4_5y": a_all["s4_pct"],
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "step1_slump_regime_anatomy.csv", index=False)

    # Save exact spells of SYNC_r20_le_0 and CAUSAL_T1_r20_le_0
    pd.DataFrame(spell_store["SYNC_r20_le_0"]).to_csv(OUT_DIR / "step1_spells_sync_r20_le0.csv", index=False)
    pd.DataFrame(spell_store["CAUSAL_T1_r20_le_0"]).to_csv(OUT_DIR / "step1_spells_causal_t1_r20_le0.csv", index=False)

    # Dissect Bear vs Non-Bear matrix across multiple slump definitions
    non_bear_gates = {
        "ANY_IDX_MA60": c3_above_ma60_prev | c1k_above_ma60_prev | cyb_above_ma60_prev,
        "C3_MA60": c3_above_ma60_prev,
        "C1K_MA60": c1k_above_ma60_prev,
        "NOT_CRASH_R20_M5_R60_M10": (np.nan_to_num(c3_r20_prev, nan=0.0) > -0.05) & (np.nan_to_num(c3_r60_prev, nan=0.0) > -0.10),
        "C3_OR_C1K_NOT_BEAR_R20_M4": (c3_above_ma60_prev | c1k_above_ma60_prev) & (np.nan_to_num(c3_r20_prev, nan=0.0) > -0.04),
    }
    slump_defs = {
        "r20_le_0": np.nan_to_num(r20_lag1 <= 0.0, nan=False),
        "r20_le_2pct": np.nan_to_num(r20_lag1 <= 0.02, nan=False),
        "r15_le_0": np.nan_to_num(r15_lag1 <= 0.0, nan=False),
        "r30_le_0": np.nan_to_num(r30_lag1 <= 0.0, nan=False),
        "dd20_le_m8": np.nan_to_num(dd20_lag1 <= -0.08, nan=False),
        "streak5max_le_4": np.nan_to_num(max_streak_5d_prev <= 4.0, nan=False),
        "b3mean5_le_8": np.nan_to_num(b3_5d_mean_prev <= 8.0, nan=False),
        "eco_or_r20_le_0": np.nan_to_num(r20_lag1 <= 0.0, nan=False) | np.nan_to_num(max_streak_5d_prev <= 4.0, nan=False),
    }
    matrix_rows = []
    for s_nm, sm in slump_defs.items():
        for g_nm, gm in non_bear_gates.items():
            for reg_lbl, rm in [("NON_BEAR", sm & gm), ("BEAR_REJECTED", sm & (~gm))]:
                nd = int(rm.sum())
                n_is = int((rm & is_mask).sum())
                n_oos = int((rm & oos_mask).sum())
                v23_r = (float(np.prod(1.0 + dr_v23[rm])) - 1.0) * 100.0 if nd else 0.0
                v3b_r = (float(np.prod(1.0 + dr_v32_b[rm])) - 1.0) * 100.0 if nd else 0.0
                c3_r = (float(np.prod(1.0 + dr_c3[rm])) - 1.0) * 100.0 if nd else 0.0
                v23_is = (float(np.prod(1.0 + dr_v23[rm & is_mask])) - 1.0) * 100.0 if n_is else 0.0
                v3b_is = (float(np.prod(1.0 + dr_v32_b[rm & is_mask])) - 1.0) * 100.0 if n_is else 0.0
                v23_oos = (float(np.prod(1.0 + dr_v23[rm & oos_mask])) - 1.0) * 100.0 if n_oos else 0.0
                v3b_oos = (float(np.prod(1.0 + dr_v32_b[rm & oos_mask])) - 1.0) * 100.0 if n_oos else 0.0
                matrix_rows.append({
                    "slump": s_nm, "gate": g_nm, "regime": reg_lbl,
                    "days": nd, "is_d": n_is, "oos_d": n_oos,
                    "c3_pct": round(c3_r, 1), "v23_pct": round(v23_r, 1), "v32B_pct": round(v3b_r, 1),
                    "spread_is_pp": round(v3b_is - v23_is, 1), "spread_oos_pp": round(v3b_oos - v23_oos, 1),
                    "spread_5y_pp": round(v3b_r - v23_r, 1),
                })
    pd.DataFrame(matrix_rows).to_csv(OUT_DIR / "step1_slump_x_market_matrix.csv", index=False)

    # Also check V23 trades that overlap with CAUSAL_T1_r20_le_0 vs SYNC_r20_le_0
    tr_overlap = []
    m_sync = np.nan_to_num(r20_sync <= 0.0, nan=False)
    m_lag1 = np.nan_to_num(r20_lag1 <= 0.0, nan=False)
    for r in tr_v23.itertuples(index=False):
        bi = int(r.bi)
        if m_sync[bi] or m_lag1[bi]:
            tr_overlap.append({
                "tid": int(r.tid), "strategy": str(r.strategy), "code": str(r.code6), "name": str(r.name),
                "buy_date": str(r.buy_date), "exit_date": str(r.exit_date),
                "net_ret_pct": round(float(r.net_ret) * 100.0, 2),
                "sync_r20_buy": bool(m_sync[bi]), "causal_t1_buy": bool(m_lag1[bi]),
                "c3_above_ma60_prev": bool(c3_above_ma60_prev[bi]),
                "any_ma60_prev": bool(c3_above_ma60_prev[bi] or c1k_above_ma60_prev[bi] or cyb_above_ma60_prev[bi]),
            })
    pd.DataFrame(tr_overlap).to_csv(OUT_DIR / "step1_v23_trades_in_r20_le0.csv", index=False)

    out_json = {
        "elapsed_sec": round(time.time() - t0, 1),
        "rss_mb": peak_rss_mb(),
        "timelines": {
            "v23_5y": {"start": cal[0], "end": cal[-1], "T": T, "IS_days": int(is_mask.sum()), "OOS_days": int(oos_mask.sum()),
                       "nav_5y": round(float(nav23[-1]), 2), "is_mult": round(float(np.prod(1+dr_v23[is_m])), 2),
                       "oos_mult": round(float(np.prod(1+dr_v23[oos_m])), 2), "mdd_5y": calc_mdd(dr_v23)},
            "v32_summary": v3_summary,
        },
    }
    (OUT_DIR / "step1_summary.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== [Step 1] V3.2 Native 6Y vs Common 5Y Alignment ===", flush=True)
    for nm, d in v3_summary.items():
        print(f"  {nm:12s} | 6Y({d['native_6y_range']}) IS={d['native_IS_mult']}x OOS={d['native_OOS_mult']}x Full={d['native_full6y_mult']}x | 5Y({d['common5y_range']}) IS={d['common5y_IS_mult']}x OOS={d['common5y_OOS_mult']}x Full={d['common5y_full_mult']}x MDD={d['common5y_mdd']}%")

    print("\n=== [Step 1] Sync vs Causal T-1 Lagged Slump Windows ===", flush=True)
    print(comp_df[["mask", "days_5y", "spells_5y", "avg_spell", "days_is", "sp_is", "days_oos", "sp_oos", "c3_5y", "v23_5y", "v32b_5y", "v23_is", "v32b_is", "v23_oos", "v32b_oos"]].to_string(index=False))

    print("\n=== [Step 1] Causal T-1 roll20 <= 0% Exact Spells ===", flush=True)
    print(pd.DataFrame(spell_store["CAUSAL_T1_r20_le_0"]).to_string(index=False))

    print("\n=== [Step 1] Sync roll20 <= 0% Exact Spells ===", flush=True)
    print(pd.DataFrame(spell_store["SYNC_r20_le_0"]).to_string(index=False))

    print("\n=== [Step 1] Bear vs Non-Bear Split (r20<=0, dd20<=-8%, eco) ===", flush=True)
    mdf = pd.DataFrame(matrix_rows)
    print(mdf[mdf["slump"].isin(["r20_le_0", "r20_le_2pct", "dd20_le_m8", "streak5max_le_4", "eco_or_r20_le_0"]) & mdf["gate"].isin(["ANY_IDX_MA60", "C3_MA60", "NOT_CRASH_R20_M5_R60_M10"])].to_string(index=False))


if __name__ == "__main__":
    main()
