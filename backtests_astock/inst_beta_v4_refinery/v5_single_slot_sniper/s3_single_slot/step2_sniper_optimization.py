#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_sniper_optimization.py
Step 2 of V5 S3 Single-Slot Sniper:
  - Strictly optimizes exit mechanics, macro gate, hard fundamental/vol/PM quality gates,
    score selectivity threshold, and parsimonious 2-5 gold factor cores on IS (2016..2023 ONLY)!
  - Then blindly evaluates the IS-locked top candidates on OOS (2024..2026) and Near-5Y (2022..2026).
  - Enforces: 1-slot 100% full position, NO -10%/-12%/-15% mechanical stop-loss, 3-5 trades/yr target.

Memory-isolated two-phase execution -> peak RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_s3_engine as v5  # noqa: E402
import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import S3PanelStore  # noqa: E402
from s3_pit_hygiene import assert_rss_budget  # noqa: E402

V5_DIR = v5.V5_DIR
SIG_PARQ = V5_DIR / "_cache_v5_s3_signals.parquet"
TMP_NPZ = V5_DIR / "_tmp_step2_bull.npz"


SCORE_COLS = [
    "r_amt20",
    "p_l0_bull", "p_w2a_ballast", "p_tri_g3b", "p_ath", "p_crack_shield", "p_pair_s70_g33",
    "sf_a4_sfcf16", "sf_a4_sfcf33", "sf_a4_lowvol_fcf", "sf_a4_ebit_ev",
    "sf_a5_dist_ath", "sf_a5_lowvol_up", "sf_a3_crack_shield", "sf_a3_pm_anti_crowd",
    "sf_a6_ev_gp_ord", "sf_a7_pm_early_gp", "sf_b7_s69_lowvol", "sf_b1_glb33_uscn",
    "sf_b5_m77_br_brk", "sf_b6_s01_pm3_5", "rk_lowvol60", "rk_nisc", "rk_gmq", "rk_ocf_ni",
]

GATE_COLS = [
    "ks_hygiene_4", "ks_hard_full", "ks_hard_fund",
    "gm_q_qoq", "gm_q", "neg_inv_scissors", "inv_minus_rev_yoy", "ocf_to_ni_ttm",
    "dnp_q_yoy", "rev_q_yoy", "vol_60d", "peTTM_pit", "psTTM_pit",
    "top50_pm_cnt", "top50_pm_wt_chg_pp", "is_fresh_face_pit",
    "w8_old_king_trap_flag", "preann_bad_exit_flag", "amt20_yi",
]


def phase_prep() -> None:
    t0 = time.time()
    need = ["date", "ticker", "is_bull_align_20_60_120"] + SCORE_COLS + GATE_COLS
    need = list(dict.fromkeys(need))
    sig = pd.read_parquet(SIG_PARQ, columns=need)
    sig = sig[sig["is_bull_align_20_60_120"].astype(bool)].sort_values(["date", "ticker"]).reset_index(drop=True)

    dates_s = sig["date"].astype(str).to_numpy(dtype="U10")
    u_tickers, u_tids = np.unique(sig["ticker"].astype(str).to_numpy(dtype=object), return_inverse=True)
    u_tickers_arr = u_tickers.astype("U12")
    u_tids = u_tids.astype(np.int32)

    save_dict: dict[str, np.ndarray] = {
        "dates_s": dates_s,
        "u_tickers": u_tickers_arr,
        "u_tids": u_tids,
    }
    for c in SCORE_COLS + GATE_COLS:
        arr = sig[c].to_numpy()
        save_dict[c] = arr.astype(bool) if arr.dtype == bool else arr.astype(np.float32)

    np.savez(TMP_NPZ, **save_dict)
    del sig, save_dict
    pa.default_memory_pool().release_unused()
    gc.collect()
    rss = assert_rss_budget(tag="step2_prep")
    print(f"[Step 2 Prep] Saved bull rows={len(dates_s)} | RSS={rss:.1f} MB ({time.time()-t0:.1f}s)", flush=True)


def _fast_by_day(
    d_idx_arr: np.ndarray,
    t_idx_arr: np.ndarray,
    mask: np.ndarray,
    scores: np.ndarray,
    score_min: float = 0.0,
    top_k: int = 15,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    m = mask & (d_idx_arr >= 0) & (t_idx_arr >= 0)
    if score_min > 0.0:
        m = m & (scores >= score_min)
    if not m.any():
        return {}
    da = d_idx_arr[m]
    ta = t_idx_arr[m]
    sa = scores[m].astype(np.float64)
    order = np.lexsort((ta, -sa, da))
    da, ta, sa = da[order], ta[order], sa[order]
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    chg = np.flatnonzero(da[1:] != da[:-1]) + 1
    for a, b in zip(np.concatenate([[0], chg]), np.concatenate([chg, [len(da)]])):
        e = min(b, a + top_k)
        out[int(da[a])] = (ta[a:e], sa[a:e])
    return out


def _fmt(sm: dict, tag: str, extra: dict | None = None) -> dict:
    f10, fis, foo, f5 = sm["Full_10Y"], sm["IS_16_23"], sm["OOS_24_26"], sm["Near_5Y"]
    yrs = sm["years"]
    row = {
        "stage": tag,
        "config_id": sm["config_id"],
        "n_10y": f10["n_trades"], "wr_10y": f10["wr_pct"], "cagr_10y": f10["cagr_30bps_pct"], "mdd_10y": f10["mdd_30bps_pct"], "cal_10y": f10["calmar_30bps"],
        "n_is": fis["n_trades"], "wr_is": fis["wr_pct"], "pl_is": fis["pl_ratio"], "cagr_is": fis["cagr_30bps_pct"], "ret_is": fis["ret_30bps_pct"], "ex_is": fis["excess_30bps_pct"], "mdd_is": fis["mdd_30bps_pct"], "cal_is": fis["calmar_30bps"],
        "n_oos": foo["n_trades"], "wr_oos": foo["wr_pct"], "pl_oos": foo["pl_ratio"], "cagr_oos": foo["cagr_30bps_pct"], "ex_oos": foo["excess_30bps_pct"], "mdd_oos": foo["mdd_30bps_pct"],
        "n_5y": f5["n_trades"], "wr_5y": f5["wr_pct"], "pl_5y": f5["pl_ratio"], "ret_5y": f5["ret_30bps_pct"], "ex_5y": f5["excess_30bps_pct"], "mdd_5y": f5["mdd_30bps_pct"], "exp_5y": f5["avg_exp_pct"], "ret80_5y": f5["ret_80bps_pct"],
        "min_yr_wr_5y": sm["min_annual_wr_5y"], "pos_ex_5y": sm["pos_excess_years_5y"],
    }
    for y in range(2022, 2027):
        yd = yrs[str(y)]
        row[f"n_{y}"] = yd["n_trades"]
        row[f"wr_{y}"] = yd["wr_pct"]
        row[f"ret_{y}"] = yd["ret_30bps_pct"]
        row[f"ex_{y}"] = yd["excess_30bps_pct"]
    if extra:
        row.update(extra)
    return row


def phase_run() -> None:
    t0 = time.time()
    npz = np.load(TMP_NPZ)
    store = S3PanelStore.from_parquet(cols_override=v5.V5_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)

    dates_ev_s = store.dates_ev.astype(str)
    t_is_end = int(np.searchsorted(dates_ev_s, "2023-12-31", side="right"))

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    u_tickers = npz["u_tickers"]
    u_to_store = np.array([tkr_to_tid.get(str(t), -1) for t in u_tickers], dtype=np.int32)
    t_idx_arr = u_to_store[npz["u_tids"]]
    d_idx_arr = pd.Series(npz["dates_s"].astype(str)).map(store.date_to_idx).fillna(-1).to_numpy(dtype=np.int32)

    # Pre-load arrays
    A = {c: npz[c].astype(np.float64) if npz[c].dtype != bool else npz[c] for c in SCORE_COLS + GATE_COLS}
    npz.close()
    gc.collect()

    # Macro vectors (all binary 0/1 so every entry is 100% single-slot full position!)
    cx = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    c300 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    c1k = (mdf["gw_w8_csi1000_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    cx_or_300 = np.where((cx > 0.5) | (c300 > 0.5), 1.0, 0.0)
    cx_or_1k = np.where((cx > 0.5) | (c1k > 0.5), 1.0, 0.0)

    macros = {
        "CX_V05":      np.where((cx > 0.5) & (valves["std"] >= 0.5), 1.0, 0.0),
        "CX300_V05":   np.where((cx_or_300 > 0.5) & (valves["std"] >= 0.5), 1.0, 0.0),
        "CX300_V10":   np.where((cx_or_300 > 0.5) & (valves["std"] >= 0.99), 1.0, 0.0),
        "CX1K_V05":    np.where((cx_or_1k > 0.5) & (valves["std"] >= 0.5), 1.0, 0.0),
        "W10A_GE05":   np.where(valves["std"] >= 0.5, 1.0, 0.0),
    }

    # Base hygiene masks
    m_hyg4 = ~A["ks_hygiene_4"]
    m_ks12 = ~A["ks_hard_full"]
    m_fund_ks = ~A["ks_hard_fund"]

    # Hard first-principles fundamental + low-vol quality gates (anti-300770 trap!)
    gm_ok0 = np.isnan(A["gm_q_qoq"]) | (A["gm_q_qoq"] >= -0.005)
    gm_pos = A["gm_q_qoq"] >= 0.0
    nisc_ok = np.isnan(A["neg_inv_scissors"]) | (A["neg_inv_scissors"] >= -0.05)
    ocf_ok5 = np.isnan(A["ocf_to_ni_ttm"]) | (A["ocf_to_ni_ttm"] >= 0.50)
    dnp_pos = np.isnan(A["dnp_q_yoy"]) | (A["dnp_q_yoy"] > 0.0)
    no_ok_trap = (A["w8_old_king_trap_flag"] < 0.5) & (A["preann_bad_exit_flag"] < 0.5)
    vol_le45 = A["vol_60d"] <= 0.45
    vol_le50 = A["vol_60d"] <= 0.50
    pm_1_10 = (A["top50_pm_cnt"] >= 1.0) & (A["top50_pm_cnt"] <= 10.0)
    pm_le10 = A["top50_pm_cnt"] <= 10.0
    pe_ok = (A["peTTM_pit"] > 0.0) & (A["peTTM_pit"] <= 60.0)

    gates = {
        "G0_HYG4":          m_hyg4,
        "G1_KS12":          m_ks12,
        "G2_CLEAN_NO_PM":   m_hyg4 & gm_ok0 & nisc_ok & ocf_ok5 & dnp_pos & no_ok_trap & vol_le45 & pe_ok,
        "G3_CLEAN_PM_LE10": m_hyg4 & gm_ok0 & nisc_ok & ocf_ok5 & dnp_pos & no_ok_trap & vol_le45 & pm_le10 & pe_ok,
        "G4_CLEAN_PM1_10":  m_hyg4 & gm_ok0 & nisc_ok & ocf_ok5 & dnp_pos & no_ok_trap & vol_le50 & pm_1_10 & pe_ok,
        "G5_STRICT_INF":    m_hyg4 & gm_pos & nisc_ok & ocf_ok5 & (A["dnp_q_yoy"] > 0.05) & no_ok_trap & vol_le45 & pe_ok,
        "G6_KS12_CLEAN":    m_ks12 & gm_ok0 & nisc_ok & ocf_ok5 & dnp_pos & no_ok_trap & vol_le45 & pe_ok,
    }

    # Parsimonious 2-to-5 Factor Cores (ZERO 15-factor bloat!)
    r_amt = A["r_amt20"]
    cores = {
        # 1. Pure Ballast vs Minimal 2-3F FCF/LowVol cores
        "C_BALLAST":              A["p_w2a_ballast"] + 1e-6 * r_amt,
        "C_2F_LOWVOL_SFCF33":     0.50 * A["sf_a4_lowvol_fcf"] + 0.50 * A["sf_a4_sfcf33"] + 1e-6 * r_amt,
        "C_2F_BALLAST_TRIG3B":    0.50 * A["p_w2a_ballast"] + 0.50 * A["p_tri_g3b"] + 1e-6 * r_amt,
        "C_3F_FCF_TRIG3B_ATH":    0.45 * A["p_w2a_ballast"] + 0.35 * A["p_tri_g3b"] + 0.20 * A["sf_a5_dist_ath"] + 1e-6 * r_amt,
        "C_3F_LVFCF_TRIG3B_SHLD": 0.40 * A["sf_a4_lowvol_fcf"] + 0.35 * A["p_tri_g3b"] + 0.25 * A["sf_a3_crack_shield"] + 1e-6 * r_amt,
        "C_3F_SFCF33_LVFCF_ATH":  0.40 * A["sf_a4_sfcf33"] + 0.40 * A["sf_a4_lowvol_fcf"] + 0.20 * A["sf_a5_dist_ath"] + 1e-6 * r_amt,
        "C_4F_SFCF_LV_ATH_GLB":   0.35 * A["sf_a4_sfcf33"] + 0.25 * A["sf_a4_lowvol_fcf"] + 0.20 * A["sf_a5_dist_ath"] + 0.20 * A["sf_b1_glb33_uscn"] + 1e-6 * r_amt,
        "C_4F_BAL_LV_ATH_GLB":    0.40 * A["p_w2a_ballast"] + 0.20 * A["sf_a5_dist_ath"] + 0.20 * A["sf_a3_crack_shield"] + 0.20 * A["sf_b1_glb33_uscn"] + 1e-6 * r_amt,
        "C_3F_SFCF16_LV60_TRIG":  0.35 * A["sf_a4_sfcf16"] + 0.35 * A["rk_lowvol60"] + 0.30 * A["p_tri_g3b"] + 1e-6 * r_amt,
        "C_3F_SFCF33_S69_SHLD":   0.40 * A["sf_a4_sfcf33"] + 0.35 * A["sf_b7_s69_lowvol"] + 0.25 * A["sf_a3_crack_shield"] + 1e-6 * r_amt,
        "C_3F_RAW_LV_FCF_NISC":   0.40 * A["rk_lowvol60"] + 0.40 * A["sf_a4_sfcf33"] + 0.20 * A["rk_nisc"] + 1e-6 * r_amt,
        "C_3F_BAL_PMGP_SHLD":     0.50 * A["p_w2a_ballast"] + 0.25 * A["sf_a7_pm_early_gp"] + 0.25 * A["sf_a3_crack_shield"] + 1e-6 * r_amt,
    }

    # =========================================================================
    # STAGE 2A: IS-ONLY (<= 2023-12-31) Exit + Macro + Hold Tuning on 3 Anchor Cores
    # =========================================================================
    exit_profiles = [
        ("E_H180_MA30P35",        dict(max_hold_days=180, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=999.0, trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.02)),
        ("E_H150_MA30P35_DD20P40",dict(max_hold_days=150, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40,  trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.02)),
        ("E_H120_MA30P35_DD20P40",dict(max_hold_days=120, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40,  trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.02)),
        ("E_H120_MA30P35_DD18P35",dict(max_hold_days=120, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.35,  trail_dd_pct=0.18, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.35, gm_crack_thresh=-0.02)),
        ("E_H120_MA30P35_MA60P35",dict(max_hold_days=120, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=999.0, trail_dd_pct=0.20, ma60_unlock_peak_gain=0.35,  crowd_gain_thresh=0.40, gm_crack_thresh=-0.02)),
        ("E_H100_MA30P35_DD20P40",dict(max_hold_days=100, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40,  trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.02)),
        ("E_H120_GM4PP_DD20P40",  dict(max_hold_days=120, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40,  trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04)),
        ("E_H150_GM4PP_DD22P45",  dict(max_hold_days=150, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.45,  trail_dd_pct=0.22, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04)),
        ("E_H90_MA30P30_DD18P35", dict(max_hold_days=90,  hv_ma30_unlock_peak_gain=0.30, trail_dd_unlock_peak_gain=0.35,  trail_dd_pct=0.18, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.35, gm_crack_thresh=-0.02)),
    ]

    rows_2a = []
    anchor_cores = ["C_BALLAST", "C_2F_BALLAST_TRIG3B", "C_3F_SFCF33_LVFCF_ATH", "C_4F_BAL_LV_ATH_GLB"]
    for cname in anchor_cores:
        bd = _fast_by_day(d_idx_arr, t_idx_arr, gates["G2_CLEAN_NO_PM"], cores[cname])
        for mname, wv in macros.items():
            if mname not in ("CX_V05", "CX300_V05", "W10A_GE05"):
                continue
            for ename, ep in exit_profiles:
                cid = f"{cname}__{mname}__{ename}"
                cfg = v5.V5Config(
                    config_id=cid, enable_early_stop=False,
                    crowding_exit_mode="FULL_EXIT", entry_weight_vec=wv, **ep,
                )
                l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=t_is_end)
                sm_is = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid, max_t=t_is_end)
                fis = sm_is["IS_16_23"]
                y22, y23 = sm_is["years"]["2022"], sm_is["years"]["2023"]
                # IS composite score: reward high IS WR, Calmar, CAGR, 2022/2023 WR, and trade count 24..42 (~3-5/yr over 8y)
                n_is = fis["n_trades"]
                wr_is = fis["wr_pct"] or 0.0
                cagr_is = fis["cagr_30bps_pct"]
                cal_is = fis["calmar_30bps"]
                wr22 = y22["wr_pct"] or 0.0
                wr23 = y23["wr_pct"] or 0.0
                freq_pen = 0.0 if (20 <= n_is <= 44) else -15.0
                obj = (wr_is - 60.0) * 1.5 + cagr_is * 0.8 + cal_is * 12.0 + 0.3 * (wr22 + wr23 - 100.0) + freq_pen
                rows_2a.append({
                    "cid": cid, "core": cname, "macro": mname, "exit": ename,
                    "n_is": n_is, "wr_is": wr_is, "pl_is": fis["pl_ratio"],
                    "cagr_is": cagr_is, "mdd_is": fis["mdd_30bps_pct"], "cal_is": cal_is,
                    "n_22": y22["n_trades"], "wr_22": wr22, "ret_22": y22["ret_30bps_pct"],
                    "n_23": y23["n_trades"], "wr_23": wr23, "ret_23": y23["ret_30bps_pct"],
                    "is_obj": round(obj, 2),
                })

    df_2a = pd.DataFrame(rows_2a).sort_values("is_obj", ascending=False).reset_index(drop=True)
    df_2a.to_csv(V5_DIR / "step2a_is_exit_macro_grid.csv", index=False)
    print("=== STAGE 2A TOP 12 (IS <= 2023 LOCK ONLY) ===")
    print(df_2a.head(12)[["cid", "n_is", "wr_is", "cagr_is", "mdd_is", "cal_is", "n_22", "wr_22", "n_23", "wr_23", "is_obj"]].to_string(index=False), flush=True)

    # =========================================================================
    # STAGE 2B: IS-ONLY (<= 2023-12-31) Core x Gate x Score Threshold x Cooldown
    # =========================================================================
    # Take top 3 (macro, exit) pairs from 2A purely by IS score
    top_me = df_2a[["macro", "exit"]].drop_duplicates().head(3).to_records(index=False).tolist()
    ep_map = dict(exit_profiles)

    rows_2b = []
    for cname, sc_vec in cores.items():
        for gname, gmask in gates.items():
            # Compute causal quantile score cutoffs strictly inside IS (no lookahead!)
            vals_is = sc_vec[gmask & (d_idx_arr < t_is_end)]
            if len(vals_is) < 100:
                continue
            s_min_list = [0.0, round(float(np.quantile(vals_is, 0.50)), 4), round(float(np.quantile(vals_is, 0.70)), 4), round(float(np.quantile(vals_is, 0.85)), 4)]
            for smin in s_min_list:
                bd = _fast_by_day(d_idx_arr, t_idx_arr, gmask, sc_vec, score_min=smin)
                if len(bd) < 50:
                    continue
                for mname, ename in top_me:
                    wv = macros[mname]
                    ep = ep_map[ename]
                    for cd in (0, 5):
                        cid = f"{cname}__{gname}__S{smin:.2f}__{mname}__{ename}__CD{cd}"
                        cfg = v5.V5Config(
                            config_id=cid, cooldown_days=cd, enable_early_stop=False,
                            crowding_exit_mode="FULL_EXIT", entry_weight_vec=wv, **ep,
                        )
                        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=t_is_end)
                        sm_is = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid, max_t=t_is_end)
                        fis = sm_is["IS_16_23"]
                        n_is = fis["n_trades"]
                        if n_is < 16 or n_is > 48:
                            continue
                        wr_is = fis["wr_pct"] or 0.0
                        cagr_is = fis["cagr_30bps_pct"]
                        cal_is = fis["calmar_30bps"]
                        y22, y23 = sm_is["years"]["2022"], sm_is["years"]["2023"]
                        wr22 = y22["wr_pct"] if y22["wr_pct"] is not None else 0.0
                        wr23 = y23["wr_pct"] if y23["wr_pct"] is not None else 0.0
                        # Strict IS objective prioritizing WR >= 75%, strong CAGR, 2022/2023 WR, and 3-5/yr freq
                        freq_bonus = 5.0 if (24 <= n_is <= 40) else 0.0
                        bear_pen = -20.0 if (min(wr22, wr23) < 50.0) else 0.0
                        obj = (wr_is - 65.0) * 1.8 + cagr_is * 0.9 + cal_is * 12.0 + 0.25 * (wr22 + wr23 - 100.0) + freq_bonus + bear_pen
                        rows_2b.append({
                            "cid": cid, "core": cname, "gate": gname, "s_min": smin,
                            "macro": mname, "exit": ename, "cd": cd,
                            "n_is": n_is, "wr_is": wr_is, "pl_is": fis["pl_ratio"],
                            "cagr_is": cagr_is, "mdd_is": fis["mdd_30bps_pct"], "cal_is": cal_is,
                            "n_22": y22["n_trades"], "wr_22": wr22, "ret_22": y22["ret_30bps_pct"],
                            "n_23": y23["n_trades"], "wr_23": wr23, "ret_23": y23["ret_30bps_pct"],
                            "is_obj": round(obj, 2),
                        })

    df_2b = pd.DataFrame(rows_2b).sort_values("is_obj", ascending=False).reset_index(drop=True)
    df_2b.to_csv(V5_DIR / "step2b_is_core_gate_leaderboard.csv", index=False)
    print(f"\n=== STAGE 2B TOP 20 (IS <= 2023 LOCKED, total evaluated={len(df_2b)}) ===")
    print(df_2b.head(20)[["cid", "n_is", "wr_is", "cagr_is", "mdd_is", "cal_is", "n_22", "wr_22", "n_23", "wr_23", "is_obj"]].to_string(index=False), flush=True)

    # =========================================================================
    # STAGE 2C: BLIND OOS (2024..2026) & 5Y (2022..2026) CHECK ON IS-LOCKED TOP 15
    # =========================================================================
    # Pick diverse top candidates from distinct cores locked on IS
    seen_cores = set()
    pick_rows = []
    for r in df_2b.itertuples(index=False):
        if len(pick_rows) < 10 or (r.core not in seen_cores and len(pick_rows) < 20):
            pick_rows.append(r)
            seen_cores.add(r.core)
        if len(pick_rows) >= 20:
            break

    full_rows = []
    print("\n=== STAGE 2C: BLIND FULL 10Y + OOS (2024-2026) + NEAR 5Y (2022-2026) ===")
    for r in pick_rows:
        bd = _fast_by_day(d_idx_arr, t_idx_arr, gates[r.gate], cores[r.core], score_min=float(r.s_min))
        cfg = v5.V5Config(
            config_id=r.cid, cooldown_days=int(r.cd), enable_early_stop=False,
            crowding_exit_mode="FULL_EXIT", entry_weight_vec=macros[r.macro], **ep_map[r.exit],
        )
        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=None)
        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, r.cid, max_t=None)
        full_rows.append(_fmt(sm, "STAGE_2C_OOS", {"core": r.core, "gate": r.gate, "s_min": r.s_min, "macro": r.macro, "exit": r.exit, "cd": r.cd, "is_obj": r.is_obj}))
        f5, foo, fis = sm["Near_5Y"], sm["OOS_24_26"], sm["IS_16_23"]
        yr_str = " | ".join(f"{str(y)[2:]}:{sm['years'][str(y)]['n_trades']}t/{sm['years'][str(y)]['wr_pct']}%/{sm['years'][str(y)]['ret_30bps_pct']:+.0f}%" for y in range(2022, 2027))
        print(f"{r.core:22s} {r.gate:15s} S{r.s_min:.2f} {r.exit:21s} CD{r.cd} | IS:{fis['wr_pct']:4.1f}%/{fis['cagr_30bps_pct']:4.1f}% | OOS:{foo['wr_pct']:4.1f}%/{foo['cagr_30bps_pct']:4.1f}% | 5Y:n={f5['n_trades']:2d} wr={f5['wr_pct']:4.1f}% ret={f5['ret_30bps_pct']:5.1f}% mdd={f5['mdd_30bps_pct']:5.1f}% | {yr_str}", flush=True)

    df_2c = pd.DataFrame(full_rows)
    df_2c.to_csv(V5_DIR / "step2c_oos_blind_eval.csv", index=False)
    TMP_NPZ.unlink(missing_ok=True)
    rss = assert_rss_budget(tag="step2_run")
    print(f"\n[Step 2 Complete] RSS={rss:.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "prep", "run"])
    args = ap.parse_args()
    if args.phase == "prep":
        phase_prep()
    elif args.phase == "run":
        phase_run()
    else:
        for ph in ("prep", "run"):
            subprocess.run(["nice", "-n", "10", sys.executable, __file__, "--phase", ph], check=True)


if __name__ == "__main__":
    main()
