#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_refinement_is_wf.py
Refined Step 2 for V5 S3 Single-Slot Sniper:
  - Focuses strictly on pure first-principles, non-overfitted 2-4 factor gold cores
    (FCF/EV, Earnings Yield, LowVol sweet/ballast, Cash-Cow ROIC/Growth, ATH breakout, Shield/PM).
  - Solves the two critical findings from Step 1/2:
    1) Replace hair-trigger -2pp GM QoQ crack with -4pp GM crack so normal quarterly noise doesn't whip-saw exits.
    2) Test balanced macro breadth (`CX_V05`, `CX300_V05`, `CX1K_V05`, `ANY3_V05`, `AB60_2_V05`, `W10A_GE06`)
       and hold horizons (`H = 55, 65, 75, 85, 100`) + anti-value-trap gates (`vol_60d` sweet band, positive growth/GM)
       + daily Rank-1 conviction thresholds (`S = 0.0, 0.88, 0.92, 0.95`) strictly inside IS (2016..2023 ONLY)!
  - Then blindly evaluates IS-locked top candidates on OOS (2024..2026) and Near-5Y (2022..2026).

Two-phase execution (`--phase prep` / `--phase run`) -> peak RSS < 1.6 GB.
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
TMP_NPZ = V5_DIR / "_tmp_step2r_bull.npz"

SCORE_COLS = [
    "r_amt20",
    "p_w2a_ballast",
    "sf_a4_sfcf16", "sf_a4_sfcf33", "sf_a4_sfcf40", "sf_a4_lowvol_fcf", "sf_a4_ebit_ev",
    "sf_a5_dist_ath", "sf_a5_lowvol_up", "sf_a5_fresh_brk",
    "sf_a3_crack_shield", "sf_a3_pm_anti_crowd", "sf_a6_ev_gp_ord", "sf_a7_pm_early_gp",
    "sf_b5_m77_br_brk", "sf_b6_s01_pm3_5", "rk_lowvol60", "rk_nisc", "rk_gmq", "rk_pm_fp",
]

GATE_COLS = [
    "ks_hygiene_4", "ks_hard_full",
    "gm_q_qoq", "gm_q", "neg_inv_scissors", "ocf_to_ni_ttm",
    "dnp_q_yoy", "rev_q_yoy", "vol_60d", "peTTM_pit",
    "top50_pm_cnt", "w8_old_king_trap_flag", "preann_bad_exit_flag",
]


def phase_prep() -> None:
    t0 = time.time()
    need = list(dict.fromkeys(["date", "ticker", "is_bull_align_20_60_120"] + SCORE_COLS + GATE_COLS))
    sig = pd.read_parquet(SIG_PARQ, columns=need)
    sig = sig[sig["is_bull_align_20_60_120"].astype(bool)].sort_values(["date", "ticker"]).reset_index(drop=True)

    u_tickers, u_tids = np.unique(sig["ticker"].astype(str).to_numpy(dtype=object), return_inverse=True)
    save_dict: dict[str, np.ndarray] = {
        "dates_s": sig["date"].astype(str).to_numpy(dtype="U10"),
        "u_tickers": u_tickers.astype("U12"),
        "u_tids": u_tids.astype(np.int32),
    }
    for c in SCORE_COLS + GATE_COLS:
        arr = sig[c].to_numpy()
        save_dict[c] = arr.astype(bool) if arr.dtype == bool else arr.astype(np.float32)

    np.savez(TMP_NPZ, **save_dict)
    del sig, save_dict
    pa.default_memory_pool().release_unused()
    gc.collect()
    rss = assert_rss_budget(tag="step2r_prep")
    print(f"[Step 2R Prep] rows={len(u_tids)} | RSS={rss:.1f} MB ({time.time()-t0:.1f}s)", flush=True)


def _fast_by_day(
    d_idx_arr: np.ndarray,
    t_idx_arr: np.ndarray,
    mask: np.ndarray,
    scores: np.ndarray,
    score_min: float = 0.0,
    top_k: int = 12,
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
    u_to_store = np.array([tkr_to_tid.get(str(t), -1) for t in npz["u_tickers"]], dtype=np.int32)
    t_idx_arr = u_to_store[npz["u_tids"]]
    d_idx_arr = pd.Series(npz["dates_s"].astype(str)).map(store.date_to_idx).fillna(-1).to_numpy(dtype=np.int32)
    A = {c: npz[c].astype(np.float64) if npz[c].dtype != bool else npz[c] for c in SCORE_COLS + GATE_COLS}
    npz.close()
    gc.collect()

    # 1. Macro vectors (100% binary 0/1 single-slot)
    cx = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    c300 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    c1k = (mdf["gw_w8_csi1000_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    ab60_2 = (mdf["dmp_n_idx_ab60"].fillna(0) >= 2).to_numpy(dtype=np.float64)
    v05 = valves["std"] >= 0.5
    v06 = valves["std"] >= 0.6

    macros = {
        "CX_V05":     np.where((cx > 0.5) & v05, 1.0, 0.0),
        "CX300_V05":  np.where(((cx > 0.5) | (c300 > 0.5)) & v05, 1.0, 0.0),
        "CX1K_V05":   np.where(((cx > 0.5) | (c1k > 0.5)) & v05, 1.0, 0.0),
        "ANY3_V05":   np.where(((cx > 0.5) | (c300 > 0.5) | (c1k > 0.5)) & v05, 1.0, 0.0),
        "AB60_2_V05": np.where((ab60_2 > 0.5) & v05, 1.0, 0.0),
        "W10A_GE06":  np.where(v06, 1.0, 0.0),
    }

    # 2. Pure First-Principles Quality Gates (100% industry-neutral!)
    m_hyg4 = ~A["ks_hygiene_4"]
    m_ks12 = ~A["ks_hard_full"]
    gm_ok = np.isnan(A["gm_q_qoq"]) | (A["gm_q_qoq"] >= -0.01)
    gm_fin_pos = np.isfinite(A["gm_q"]) & (A["gm_q"] > 0.05)  # natural exclusion of banks/blank GM without naming industries!
    nisc_ok = np.isnan(A["neg_inv_scissors"]) | (A["neg_inv_scissors"] >= -0.05)
    ocf_ok5 = np.isnan(A["ocf_to_ni_ttm"]) | (A["ocf_to_ni_ttm"] >= 0.50)
    dnp_pos = np.isnan(A["dnp_q_yoy"]) | (A["dnp_q_yoy"] > 0.0)
    rev_pos = np.isnan(A["rev_q_yoy"]) | (A["rev_q_yoy"] > 0.0)
    no_trap = (A["w8_old_king_trap_flag"] < 0.5) & (A["preann_bad_exit_flag"] < 0.5)
    vol_sweet = (A["vol_60d"] >= 0.16) & (A["vol_60d"] <= 0.45)  # exclude sleepy <0.16 bond-proxies & wild >0.45 bubbles
    vol_le45 = A["vol_60d"] <= 0.45
    pe_ok = (A["peTTM_pit"] > 5.0) & (A["peTTM_pit"] <= 55.0)
    pm_le10 = A["top50_pm_cnt"] <= 10.0

    gates = {
        "G1_KS12":          m_ks12,
        "G2_KS12_GROW":     m_ks12 & gm_ok & gm_fin_pos & nisc_ok & ocf_ok5 & dnp_pos & rev_pos & no_trap & vol_le45 & pe_ok,
        "G3_KS12_SWEETV":   m_ks12 & gm_ok & gm_fin_pos & nisc_ok & ocf_ok5 & dnp_pos & no_trap & vol_sweet & pe_ok & pm_le10,
        "G4_HYG4_SWEETV":   m_hyg4 & gm_ok & gm_fin_pos & nisc_ok & ocf_ok5 & dnp_pos & no_trap & vol_sweet & pe_ok & pm_le10,
    }

    # 3. Pure Parsimonious Gold Factor Cores (2 to 4 factors, ZERO nl10y/g3b IS-curve bells!)
    r_amt = A["r_amt20"]
    cores = {
        "C2_LVFCF_SFCF33":         0.50 * A["sf_a4_lowvol_fcf"] + 0.50 * A["sf_a4_sfcf33"] + 1e-6 * r_amt,
        "C2_LVFCF_SFCF16":         0.50 * A["sf_a4_lowvol_fcf"] + 0.50 * A["sf_a4_sfcf16"] + 1e-6 * r_amt,
        "C2_SFCF33_SFCF16":        0.50 * A["sf_a4_sfcf33"] + 0.50 * A["sf_a4_sfcf16"] + 1e-6 * r_amt,
        "C3_LVFCF_SFCF33_ATH":     0.40 * A["sf_a4_lowvol_fcf"] + 0.40 * A["sf_a4_sfcf33"] + 0.20 * A["sf_a5_dist_ath"] + 1e-6 * r_amt,
        "C3_LVFCF_SFCF33_PMFP":    0.40 * A["sf_a4_lowvol_fcf"] + 0.40 * A["sf_a4_sfcf33"] + 0.20 * A["rk_pm_fp"] + 1e-6 * r_amt,
        "C3_LVFCF_SFCF33_SFCF16":  0.35 * A["sf_a4_lowvol_fcf"] + 0.35 * A["sf_a4_sfcf33"] + 0.30 * A["sf_a4_sfcf16"] + 1e-6 * r_amt,
        "C3_LVFCF_SFCF33_EVGP":    0.40 * A["sf_a4_lowvol_fcf"] + 0.40 * A["sf_a4_sfcf33"] + 0.20 * A["sf_a6_ev_gp_ord"] + 1e-6 * r_amt,
        "C4_LVFCF_33_16_ATH":      0.30 * A["sf_a4_lowvol_fcf"] + 0.30 * A["sf_a4_sfcf33"] + 0.20 * A["sf_a4_sfcf16"] + 0.20 * A["sf_a5_dist_ath"] + 1e-6 * r_amt,
        "C4_LVFCF_33_ATH_PM":      0.35 * A["sf_a4_lowvol_fcf"] + 0.35 * A["sf_a4_sfcf33"] + 0.15 * A["sf_a5_dist_ath"] + 0.15 * A["rk_pm_fp"] + 1e-6 * r_amt,
        "C3_BAL_SFCF33_ATH":       0.40 * A["p_w2a_ballast"] + 0.40 * A["sf_a4_sfcf33"] + 0.20 * A["sf_a5_dist_ath"] + 1e-6 * r_amt,
        "C2_BAL_ATH":              0.70 * A["p_w2a_ballast"] + 0.30 * A["sf_a5_dist_ath"] + 1e-6 * r_amt,
        "C3_BAL_EVGP_PM":          0.55 * A["p_w2a_ballast"] + 0.25 * A["sf_a6_ev_gp_ord"] + 0.20 * A["rk_pm_fp"] + 1e-6 * r_amt,
    }

    # 4. Exit profiles (NO -10/-12/-15 stop! Test GM4PP vs GM2PP & Hold 55/65/75/85/100)
    exits = {
        "E_H55_GM4_MA30P30_DD18P35": dict(max_hold_days=55,  hv_ma30_unlock_peak_gain=0.30, trail_dd_unlock_peak_gain=0.35, trail_dd_pct=0.18, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.35, gm_crack_thresh=-0.04),
        "E_H65_GM4_MA30P30_DD18P35": dict(max_hold_days=65,  hv_ma30_unlock_peak_gain=0.30, trail_dd_unlock_peak_gain=0.35, trail_dd_pct=0.18, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.35, gm_crack_thresh=-0.04),
        "E_H75_GM4_MA30P35_DD20P40": dict(max_hold_days=75,  hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04),
        "E_H90_GM4_MA30P35_DD20P40": dict(max_hold_days=90,  hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04),
        "E_H100_GM2_MA30P35_DD20P40":dict(max_hold_days=100, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, ma60_unlock_peak_gain=999.0, crowd_gain_thresh=0.40, gm_crack_thresh=-0.02),
    }

    # =========================================================================
    # STAGE 2R-A: Macro x Exit x Gate scan strictly on IS (<= 2023) on 3 cores
    # =========================================================================
    rows_a = []
    for cname in ("C2_LVFCF_SFCF33", "C3_LVFCF_SFCF33_SFCF16", "C3_LVFCF_SFCF33_ATH"):
        sc_vec = cores[cname]
        for gname in ("G1_KS12", "G3_KS12_SWEETV"):
            bd = _fast_by_day(d_idx_arr, t_idx_arr, gates[gname], sc_vec)
            for mname, wv in macros.items():
                for ename, ep in exits.items():
                    cid = f"{cname}__{gname}__{mname}__{ename}"
                    cfg = v5.V5Config(config_id=cid, enable_early_stop=False, crowding_exit_mode="FULL_EXIT", entry_weight_vec=wv, **ep)
                    l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=t_is_end)
                    sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid, max_t=t_is_end)
                    fis = sm["IS_16_23"]
                    n_is = fis["n_trades"]
                    wr_is = fis["wr_pct"] or 0.0
                    cagr_is = fis["cagr_30bps_pct"]
                    cal_is = fis["calmar_30bps"]
                    y22, y23 = sm["years"]["2022"], sm["years"]["2023"]
                    wr22 = y22["wr_pct"] if y22["wr_pct"] is not None else 0.0
                    wr23 = y23["wr_pct"] if y23["wr_pct"] is not None else 0.0
                    yrs_is = [sm["years"][str(y)]["wr_pct"] for y in range(2016, 2024) if sm["years"][str(y)]["n_trades"] > 0]
                    min_is_yr_wr = min(yrs_is) if yrs_is else 0.0
                    # Strict IS sniper objective: reward 22-40 trades in 8Y (~2.8-5.0/yr), WR>=70%, high Calmar & CAGR, no zero-WR bear year
                    freq_pen = 0.0 if (20 <= n_is <= 42) else (-15.0 if n_is < 20 else -10.0)
                    obj = (wr_is - 65.0) * 1.8 + cagr_is * 0.9 + cal_is * 14.0 + 0.25 * (wr22 + wr23 - 120.0) + 0.15 * min_is_yr_wr + freq_pen
                    rows_a.append({
                        "cid": cid, "core": cname, "gate": gname, "macro": mname, "exit": ename,
                        "n_is": n_is, "wr_is": wr_is, "pl_is": fis["pl_ratio"],
                        "cagr_is": cagr_is, "mdd_is": fis["mdd_30bps_pct"], "cal_is": cal_is,
                        "min_is_yr_wr": min_is_yr_wr,
                        "n_22": y22["n_trades"], "wr_22": wr22, "ret_22": y22["ret_30bps_pct"],
                        "n_23": y23["n_trades"], "wr_23": wr23, "ret_23": y23["ret_30bps_pct"],
                        "is_obj": round(obj, 2),
                    })

    df_a = pd.DataFrame(rows_a).sort_values("is_obj", ascending=False).reset_index(drop=True)
    df_a.to_csv(V5_DIR / "step2r_a_is_macro_exit.csv", index=False)
    print("=== STEP 2R-A TOP 15 (IS <= 2023 ONLY) ===")
    print(df_a.head(15)[["cid", "n_is", "wr_is", "pl_is", "cagr_is", "mdd_is", "cal_is", "n_22", "wr_22", "n_23", "wr_23", "is_obj"]].to_string(index=False), flush=True)

    # =========================================================================
    # STAGE 2R-B: All 12 pure cores x 4 gates x top 4 (macro, exit) pairs x Rank1 conviction cutoff (IS only)
    # =========================================================================
    # Always include top 4 distinct (macro, exit) from 2R-A plus top CX_V05 / AB60_2_V05 / CX300_V05 if not in top 4
    top_me = df_a[["macro", "exit"]].drop_duplicates().head(4).to_records(index=False).tolist()
    for extra_m in ("CX_V05", "AB60_2_V05", "CX300_V05"):
        sub_m = df_a[df_a["macro"] == extra_m]
        if not sub_m.empty:
            pair = (extra_m, sub_m.iloc[0]["exit"])
            if pair not in top_me:
                top_me.append(pair)

    rows_b = []
    # Precompute daily indices in IS for causal Rank-1 max score quantiles
    is_bull_mask = d_idx_arr < t_is_end
    for cname, sc_vec in cores.items():
        for gname, gmask in gates.items():
            # Causal IS daily rank-1 max score quantiles (p0=0, p15, p30)
            m_is = gmask & is_bull_mask & (d_idx_arr >= 0)
            if int(m_is.sum()) < 200:
                continue
            tmp_df = pd.DataFrame({"d": d_idx_arr[m_is], "s": sc_vec[m_is]})
            dmax_is = tmp_df.groupby("d")["s"].max().to_numpy()
            s_mins = [0.0, round(float(np.quantile(dmax_is, 0.20)), 4), round(float(np.quantile(dmax_is, 0.35)), 4)]
            for smin in s_mins:
                bd = _fast_by_day(d_idx_arr, t_idx_arr, gmask, sc_vec, score_min=smin)
                if len(bd) < 50:
                    continue
                for mname, ename in top_me:
                    wv = macros[mname]
                    ep = exits[ename]
                    for cd in (0, 5):
                        cid = f"{cname}__{gname}__S{smin:.3f}__{mname}__{ename}__CD{cd}"
                        cfg = v5.V5Config(
                            config_id=cid, cooldown_days=cd, enable_early_stop=False,
                            crowding_exit_mode="FULL_EXIT", entry_weight_vec=wv, **ep,
                        )
                        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=t_is_end)
                        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid, max_t=t_is_end)
                        fis = sm["IS_16_23"]
                        n_is = fis["n_trades"]
                        if n_is < 16 or n_is > 48:
                            continue
                        wr_is = fis["wr_pct"] or 0.0
                        cagr_is = fis["cagr_30bps_pct"]
                        cal_is = fis["calmar_30bps"]
                        y22, y23 = sm["years"]["2022"], sm["years"]["2023"]
                        wr22 = y22["wr_pct"] if y22["wr_pct"] is not None else 0.0
                        wr23 = y23["wr_pct"] if y23["wr_pct"] is not None else 0.0
                        # Reward sweet 24-40 trades (3-5/yr over 8y), strong IS WR, strong Calmar, 22/23 WR
                        freq_bonus = 8.0 if (24 <= n_is <= 40) else (2.0 if 20 <= n_is < 24 else -5.0)
                        bear_pen = -15.0 if min(wr22, wr23) < 50.0 else 0.0
                        obj = (wr_is - 65.0) * 1.8 + cagr_is * 0.9 + cal_is * 14.0 + 0.25 * (wr22 + wr23 - 120.0) + freq_bonus + bear_pen
                        rows_b.append({
                            "cid": cid, "core": cname, "gate": gname, "s_min": smin,
                            "macro": mname, "exit": ename, "cd": cd,
                            "n_is": n_is, "wr_is": wr_is, "pl_is": fis["pl_ratio"],
                            "cagr_is": cagr_is, "mdd_is": fis["mdd_30bps_pct"], "cal_is": cal_is,
                            "n_22": y22["n_trades"], "wr_22": wr22, "ret_22": y22["ret_30bps_pct"],
                            "n_23": y23["n_trades"], "wr_23": wr23, "ret_23": y23["ret_30bps_pct"],
                            "is_obj": round(obj, 2),
                        })

    df_b = pd.DataFrame(rows_b).sort_values("is_obj", ascending=False).reset_index(drop=True)
    df_b.to_csv(V5_DIR / "step2r_b_is_leaderboard.csv", index=False)
    print(f"\n=== STEP 2R-B TOP 20 (IS <= 2023 ONLY, total={len(df_b)}) ===")
    print(df_b.head(20)[["cid", "n_is", "wr_is", "pl_is", "cagr_is", "mdd_is", "cal_is", "n_22", "wr_22", "n_23", "wr_23", "is_obj"]].to_string(index=False), flush=True)

    # =========================================================================
    # STAGE 2R-C: Blind OOS (2024..2026) & Near-5Y (2022..2026) on Top IS Picks
    # =========================================================================
    pick_rows = []
    seen_key = set()
    # Pick top 12 overall + top 1 from each distinct (core, macro) in top 60 + top with 24<=n_is<=40
    for r in df_b.itertuples(index=False):
        k = (r.core, r.macro, r.gate)
        if len(pick_rows) < 10 or (k not in seen_key and len(pick_rows) < 25):
            pick_rows.append(r)
            seen_key.add(k)
        if len(pick_rows) >= 25:
            break
    # Also ensure best 24<=n_is<=40 candidates across distinct macros are included
    df_35 = df_b[(df_b["n_is"] >= 24) & (df_b["n_is"] <= 40)]
    seen_35 = {(r.core, r.macro, r.gate) for r in pick_rows}
    for r in df_35.head(30).itertuples(index=False):
        k = (r.core, r.macro, r.gate)
        if k not in seen_35:
            pick_rows.append(r)
            seen_35.add(k)
        if len(pick_rows) >= 35:
            break

    full_rows = []
    print("\n=== STEP 2R-C: BLIND FULL 10Y + OOS (2024-2026) + NEAR 5Y (2022-2026) ===")
    for r in pick_rows:
        bd = _fast_by_day(d_idx_arr, t_idx_arr, gates[r.gate], cores[r.core], score_min=float(r.s_min))
        cfg = v5.V5Config(
            config_id=r.cid, cooldown_days=int(r.cd), enable_early_stop=False,
            crowding_exit_mode="FULL_EXIT", entry_weight_vec=macros[r.macro], **exits[r.exit],
        )
        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=None)
        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, r.cid, max_t=None)
        full_rows.append(_fmt(sm, "STEP2R_C_OOS", {"core": r.core, "gate": r.gate, "s_min": r.s_min, "macro": r.macro, "exit": r.exit, "cd": r.cd, "is_obj": r.is_obj}))
        f5, foo, fis = sm["Near_5Y"], sm["OOS_24_26"], sm["IS_16_23"]
        yr_str = " | ".join(f"{str(y)[2:]}:{sm['years'][str(y)]['n_trades']}t/{sm['years'][str(y)]['wr_pct']}%/{sm['years'][str(y)]['ret_30bps_pct']:+.0f}%" for y in range(2022, 2027))
        print(f"{r.core:20s} {r.gate:14s} {r.macro:10s} S{r.s_min:.2f} {r.exit[:10]:10s} | IS:n={fis['n_trades']:2d} {fis['wr_pct']:4.1f}%/{fis['cagr_30bps_pct']:4.1f}% | OOS:{foo['wr_pct']:4.1f}%/{foo['cagr_30bps_pct']:4.1f}% | 5Y:n={f5['n_trades']:2d} wr={f5['wr_pct']:4.1f}% ret={f5['ret_30bps_pct']:5.1f}% mdd={f5['mdd_30bps_pct']:5.1f}% | {yr_str}", flush=True)

    pd.DataFrame(full_rows).to_csv(V5_DIR / "step2r_c_oos_blind_eval.csv", index=False)
    TMP_NPZ.unlink(missing_ok=True)
    rss = assert_rss_budget(tag="step2r_run")
    print(f"\n[Step 2R Complete] RSS={rss:.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)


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
