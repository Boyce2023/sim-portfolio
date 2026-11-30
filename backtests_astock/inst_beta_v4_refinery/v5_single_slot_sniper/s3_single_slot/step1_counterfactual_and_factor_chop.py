#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_counterfactual_and_factor_chop.py
Step 1 & 1.5 of V5 S3 Single-Slot Sniper:
  1. Counterfactual ablation removing -12% mechanical stop-loss and testing pure buy-side exits.
  2. Buwen's "Big Knife Factor Chopping" (大刀砍因子极简裸奔消融):
     - Minimalist 1-factor naked baselines (pure first-principles raw & steel factors)
     - V4 Pillar Leave-One-Out (LOO) ablation showing which factors hurt 5Y/annual WR
     - Clean 2-4 factor naked combos.

Memory-isolated two-phase flow: builds compact candidate dicts from signal parquet, frees signal
parquet completely, THEN loads S3PanelStore -> peak RSS < 1.45 GB (well below 1.8 GB cap).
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
import pickle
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


def _fmt_row(res: dict, tag: str) -> dict:
    f10 = res["Full_10Y"]
    fis = res["IS_16_23"]
    foo = res["OOS_24_26"]
    f5y = res["Near_5Y"]
    yrs = res["years"]
    row = {
        "group": tag,
        "config_id": res["config_id"],
        "n_10y": f10["n_trades"],
        "wr_10y": f10["wr_pct"],
        "cagr_10y": f10["cagr_30bps_pct"],
        "mdd_10y": f10["mdd_30bps_pct"],
        "calmar_10y": f10["calmar_30bps"],
        "n_is": fis["n_trades"],
        "wr_is": fis["wr_pct"],
        "cagr_is": fis["cagr_30bps_pct"],
        "ex_is": fis["excess_30bps_pct"],
        "n_oos": foo["n_trades"],
        "wr_oos": foo["wr_pct"],
        "cagr_oos": foo["cagr_30bps_pct"],
        "ex_oos": foo["excess_30bps_pct"],
        "n_5y": f5y["n_trades"],
        "wr_5y": f5y["wr_pct"],
        "pl_5y": f5y["pl_ratio"],
        "ret_5y": f5y["ret_30bps_pct"],
        "ex_5y": f5y["excess_30bps_pct"],
        "mdd_5y": f5y["mdd_30bps_pct"],
        "exp_5y": f5y["avg_exp_pct"],
        "ret80_5y": f5y["ret_80bps_pct"],
        "min_yr_wr_5y": res["min_annual_wr_5y"],
        "pos_ex_yrs_5y": res["pos_excess_years_5y"],
    }
    for y in range(2022, 2027):
        yd = yrs[str(y)]
        row[f"n_{y}"] = yd["n_trades"]
        row[f"wr_{y}"] = yd["wr_pct"]
        row[f"ret_{y}"] = yd["ret_30bps_pct"]
        row[f"ex_{y}"] = yd["excess_30bps_pct"]
    return row


def _build_compact_ranked_map(
    dates_s: np.ndarray,
    u_tids: np.ndarray,
    mask: np.ndarray,
    scores: np.ndarray,
    top_k_per_day: int = 30,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build compact per-date top-K `(u_tid, score)` dict (< 1 MB per config) before Store loads."""
    d_sub = dates_s[mask]
    t_sub = u_tids[mask]
    s_sub = scores[mask].astype(np.float64)
    if len(d_sub) == 0:
        return {}
    order = np.lexsort((t_sub, -s_sub, d_sub))
    d_sub, t_sub, s_sub = d_sub[order], t_sub[order], s_sub[order]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    chg = np.flatnonzero(d_sub[1:] != d_sub[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(d_sub)]])
    for a, b in zip(starts, ends):
        e = min(b, a + top_k_per_day) if top_k_per_day > 0 else b
        out[str(d_sub[a])] = (t_sub[a:e].copy(), s_sub[a:e].copy())
    return out


def _translate_to_store_by_day(
    compact_map: dict[str, tuple[np.ndarray, np.ndarray]],
    u_to_store_tid: np.ndarray,
    date_to_idx: dict[str, int],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ds, (ut, sc) in compact_map.items():
        di = date_to_idx.get(ds, -1)
        if di < 0:
            continue
        st = u_to_store_tid[ut]
        ok = st >= 0
        if ok.any():
            by_day[di] = (st[ok], sc[ok])
    return by_day


def phase_prep() -> None:
    t0 = time.time()
    assert SIG_PARQ.exists(), f"Missing {SIG_PARQ}"
    need_sig_cols = [
        "date", "ticker", "is_bull_align_20_60_120", "ks_hygiene_4", "ks_hard_full", "r_amt20",
        "p_l0_bull", "p_ath", "p_crack_shield", "p_pair_s70_g33",
        "p_w2a_inflect", "p_w2a_ballast", "p_w2a_sweet", "p_w2b_core10y", "p_nl_bell10y", "p_syn_pair3",
        "p_tri_g3a", "p_tri_g3b", "p_tri_twp",
        "rk_dh250", "rk_dh120", "rk_nisc", "rk_gmq", "rk_pm_fp", "rk_ocf_ni", "rk_lowvol60", "rk_washout",
        "sf_a5_dist_ath", "sf_a5_fresh_brk", "sf_a5_lowvol_up", "sf_a1_tri_inflect", "sf_a1_pre_health",
        "sf_a3_crack_shield", "sf_a3_pm_anti_crowd", "sf_a3_nw44_wave2", "sf_a4_sfcf16", "sf_a4_sfcf33",
        "sf_a4_sfcf40", "sf_a4_lowvol_fcf", "sf_a6_ev_gp_ord", "sf_a7_gm_peg1", "sf_a7_pm_early_gp",
        "sf_a2_vol60_sweet", "sf_a2_dual_sweet", "sf_b7_s70_quad", "sf_b7_s69_lowvol", "sf_b1_glb33_uscn",
        "sf_b5_m77_br_brk", "sf_b6_s01_pm3_5", "sf_b6_s33_lockup", "sf_nl01_vol120",
    ]
    sig_df = pd.read_parquet(SIG_PARQ, columns=need_sig_cols)
    dates_s = sig_df["date"].astype(str).to_numpy(dtype=object)
    u_tickers, u_tids = np.unique(sig_df["ticker"].astype(str).to_numpy(dtype=object), return_inverse=True)
    u_tids = u_tids.astype(np.int32)

    m_bull = sig_df["is_bull_align_20_60_120"].to_numpy(dtype=bool)
    m_hyg4 = m_bull & (~sig_df["ks_hygiene_4"].to_numpy(dtype=bool))
    m_ks12 = m_bull & (~sig_df["ks_hard_full"].to_numpy(dtype=bool))
    r_amt = sig_df["r_amt20"].to_numpy(dtype=np.float64)

    def _arr(col: str) -> np.ndarray:
        return sig_df[col].to_numpy(dtype=np.float64)

    sc_rail_a = 0.70 * _arr("p_l0_bull") + 0.15 * _arr("p_ath") + 0.15 * _arr("p_crack_shield") + 1e-6 * r_amt
    sc_rail_b = 0.55 * _arr("p_l0_bull") + 0.15 * _arr("p_ath") + 0.15 * _arr("p_crack_shield") + 0.15 * _arr("p_pair_s70_g33") + 1e-6 * r_amt
    sc_v4_blend = 0.5 * sc_rail_a + 0.5 * sc_rail_b

    compact_maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        "V4_BLEND_HYG4": _build_compact_ranked_map(dates_s, u_tids, m_hyg4, sc_v4_blend, top_k_per_day=30),
        "V4_BLEND_KS12": _build_compact_ranked_map(dates_s, u_tids, m_ks12, sc_v4_blend, top_k_per_day=30),
    }

    factor_defs: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("V4_RAIL_A_ONLY",   "B1_V4_LOO", m_hyg4, sc_rail_a),
        ("V4_RAIL_B_ONLY",   "B1_V4_LOO", m_hyg4, sc_rail_b),
        ("V4_RAIL_B_KS12",   "B1_V4_LOO", m_ks12, sc_rail_b),
        ("LOO_DROP_L0",      "B1_V4_LOO", m_hyg4, 0.33 * _arr("p_ath") + 0.33 * _arr("p_crack_shield") + 0.34 * _arr("p_pair_s70_g33")),
        ("LOO_DROP_ATH",     "B1_V4_LOO", m_hyg4, 0.70 * _arr("p_l0_bull") + 0.15 * _arr("p_crack_shield") + 0.15 * _arr("p_pair_s70_g33")),
        ("LOO_DROP_SHIELD",  "B1_V4_LOO", m_hyg4, 0.70 * _arr("p_l0_bull") + 0.15 * _arr("p_ath") + 0.15 * _arr("p_pair_s70_g33")),
        ("LOO_DROP_PAIR",    "B1_V4_LOO", m_hyg4, sc_rail_a),
    ]
    for pname in ["p_l0_bull", "p_ath", "p_crack_shield", "p_pair_s70_g33", "p_w2a_inflect", "p_w2a_ballast", "p_w2a_sweet", "p_w2b_core10y", "p_nl_bell10y", "p_syn_pair3", "p_tri_g3a", "p_tri_g3b", "p_tri_twp"]:
        factor_defs.append((f"SOLO_{pname}", "B1_V4_SOLO", m_hyg4, _arr(pname)))

    naked_singles = [
        ("NK_RAW_DH250",         _arr("rk_dh250")),
        ("NK_RAW_DH120",         _arr("rk_dh120")),
        ("NK_RAW_TREND_AVG",     0.5 * _arr("rk_dh250") + 0.5 * _arr("rk_dh120")),
        ("NK_RAW_NISC",          _arr("rk_nisc")),
        ("NK_RAW_GMQ",           _arr("rk_gmq")),
        ("NK_RAW_FUND_2",        0.5 * _arr("rk_nisc") + 0.5 * _arr("rk_gmq")),
        ("NK_RAW_PM_FP",         _arr("rk_pm_fp")),
        ("NK_RAW_OCF",           _arr("rk_ocf_ni")),
        ("NK_RAW_LOWVOL",        _arr("rk_lowvol60")),
        ("NK_RAW_WASHOUT",       _arr("rk_washout")),
        ("NK_SF_A5_DIST_ATH",    _arr("sf_a5_dist_ath")),
        ("NK_SF_A5_FRESH_BRK",   _arr("sf_a5_fresh_brk")),
        ("NK_SF_A5_LOWVOL_UP",   _arr("sf_a5_lowvol_up")),
        ("NK_SF_A1_TRI_INFLECT", _arr("sf_a1_tri_inflect")),
        ("NK_SF_A1_PRE_HEALTH",  _arr("sf_a1_pre_health")),
        ("NK_SF_A3_CRACK_SHLD",  _arr("sf_a3_crack_shield")),
        ("NK_SF_A3_ANTI_CRD",    _arr("sf_a3_pm_anti_crowd")),
        ("NK_SF_A3_WAVE2",       _arr("sf_a3_nw44_wave2")),
        ("NK_SF_A4_SFCF16",      _arr("sf_a4_sfcf16")),
        ("NK_SF_A4_SFCF33",      _arr("sf_a4_sfcf33")),
        ("NK_SF_A4_SFCF40",      _arr("sf_a4_sfcf40")),
        ("NK_SF_A4_LOWVOL_FCF",  _arr("sf_a4_lowvol_fcf")),
        ("NK_SF_A6_EV_GP_ORD",   _arr("sf_a6_ev_gp_ord")),
        ("NK_SF_A7_GM_PEG1",     _arr("sf_a7_gm_peg1")),
        ("NK_SF_A7_PM_EARLY_GP", _arr("sf_a7_pm_early_gp")),
        ("NK_SF_A2_VOL60_SWT",   _arr("sf_a2_vol60_sweet")),
        ("NK_SF_A2_DUAL_SWT",    _arr("sf_a2_dual_sweet")),
        ("NK_SF_B7_S70_QUAD",    _arr("sf_b7_s70_quad")),
        ("NK_SF_B7_S69_LOWVOL",  _arr("sf_b7_s69_lowvol")),
        ("NK_SF_B1_GLB33",       _arr("sf_b1_glb33_uscn")),
        ("NK_SF_B5_M77_BRK",     _arr("sf_b5_m77_br_brk")),
        ("NK_SF_B6_PM3_5",       _arr("sf_b6_s01_pm3_5")),
        ("NK_SF_B6_LOCKUP",      _arr("sf_b6_s33_lockup")),
        ("NK_SF_NL01_VOL120",    _arr("sf_nl01_vol120")),
    ]
    for cid, scv in naked_singles:
        factor_defs.append((cid, "B2_NAKED_1F", m_hyg4, scv))

    combos = [
        ("C2_TREND_FUND2",   m_hyg4, 0.5 * (0.5 * _arr("rk_dh250") + 0.5 * _arr("rk_dh120")) + 0.5 * (0.5 * _arr("rk_nisc") + 0.5 * _arr("rk_gmq"))),
        ("C3_TREND_FUND_PM", m_hyg4, (_arr("rk_dh250") + _arr("rk_dh120")) / 6.0 + (_arr("rk_nisc") + _arr("rk_gmq")) / 6.0 + _arr("rk_pm_fp") / 3.0),
        ("C3_ATH_SHLD_GLB",  m_hyg4, (_arr("sf_a5_dist_ath") + _arr("sf_a3_crack_shield") + _arr("sf_b1_glb33_uscn")) / 3.0),
        ("C3_L0_ATH_SHLD",   m_hyg4, 0.5 * _arr("p_l0_bull") + 0.25 * _arr("sf_a5_dist_ath") + 0.25 * _arr("sf_a3_crack_shield")),
        ("C3_L0_SFCF16_SHLD",m_hyg4, 0.5 * _arr("p_l0_bull") + 0.25 * _arr("sf_a4_sfcf16") + 0.25 * _arr("sf_a3_crack_shield")),
        ("C3_L0_PM_GP_FCF",  m_hyg4, 0.4 * _arr("p_l0_bull") + 0.3 * _arr("sf_a7_pm_early_gp") + 0.3 * _arr("sf_a4_sfcf16")),
        ("C3_FUND_PM_LOWV",  m_hyg4, (_arr("rk_nisc") + _arr("rk_gmq")) * 0.2 + _arr("rk_pm_fp") * 0.3 + _arr("sf_a5_lowvol_up") * 0.3),
        ("C2_SFCF16_GLB33",  m_hyg4, 0.5 * _arr("sf_a4_sfcf16") + 0.5 * _arr("sf_b1_glb33_uscn")),
        ("C2_B7S70_A7PMGP",  m_hyg4, 0.5 * _arr("sf_b7_s70_quad") + 0.5 * _arr("sf_a7_pm_early_gp")),
        ("C3_L0_GLB33_SHLD", m_hyg4, 0.5 * _arr("p_l0_bull") + 0.25 * _arr("sf_b1_glb33_uscn") + 0.25 * _arr("sf_a3_crack_shield")),
    ]
    for cid, mk, scv in combos:
        factor_defs.append((cid, "B3_COMBO", mk, scv))

    meta_tags = {}
    for cid, tag, mk, scv in factor_defs:
        compact_maps[cid] = _build_compact_ranked_map(dates_s, u_tids, mk, scv + 1e-6 * r_amt, top_k_per_day=30)
        meta_tags[cid] = tag

    tmp_pkl = V5_DIR / "_tmp_step1_maps.pkl"
    with open(tmp_pkl, "wb") as f:
        pickle.dump({"u_tickers": u_tickers, "compact_maps": compact_maps, "meta_tags": meta_tags}, f)
    rss = assert_rss_budget(tag="step1_prep")
    print(f"[Phase 1 Prep] Saved {len(compact_maps)} maps | RSS={rss:.1f} MB ({time.time()-t0:.1f}s)", flush=True)


def phase_run() -> None:
    t0 = time.time()
    tmp_pkl = V5_DIR / "_tmp_step1_maps.pkl"
    with open(tmp_pkl, "rb") as f:
        pkg = pickle.load(f)
    u_tickers = pkg["u_tickers"]
    compact_maps = pkg["compact_maps"]
    meta_tags = pkg["meta_tags"]

    store = S3PanelStore.from_parquet(cols_override=v5.V5_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    u_to_store_tid = np.array([tkr_to_tid.get(str(t), -1) for t in u_tickers], dtype=np.int32)

    cx = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5).to_numpy(dtype=np.float64)
    w_bin_ge05 = np.where((cx > 0.5) & (valves["std"] >= 0.5), 1.0, 0.0)
    w_bin_eq10 = np.where((cx > 0.5) & (valves["std"] >= 0.99), 1.0, 0.0)
    w_cx_only = cx.copy()

    bd_v4_hyg4 = _translate_to_store_by_day(compact_maps["V4_BLEND_HYG4"], u_to_store_tid, store.date_to_idx)
    bd_v4_ks12 = _translate_to_store_by_day(compact_maps["V4_BLEND_KS12"], u_to_store_tid, store.date_to_idx)

    rows = []
    cf_specs = [
        ("CF1_1SLOT_E6_WITH_12STOP", bd_v4_hyg4, v5.V5Config(
            config_id="CF1_1SLOT_E6_WITH_12STOP",
            enable_early_stop=True, early_stop_pct=0.12,
            hv_ma30_unlock_peak_gain=-999.0, crowding_exit_mode="TRIM_50",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF2_1SLOT_NO_12STOP_ONLY", bd_v4_hyg4, v5.V5Config(
            config_id="CF2_1SLOT_NO_12STOP_ONLY",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=-999.0, crowding_exit_mode="TRIM_50",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF3_1SLOT_NO12_GATE_MA30_P35", bd_v4_hyg4, v5.V5Config(
            config_id="CF3_1SLOT_NO12_GATE_MA30_P35",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, crowding_exit_mode="TRIM_50",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF4_1SLOT_BUYSIDE_FULL_P35", bd_v4_hyg4, v5.V5Config(
            config_id="CF4_1SLOT_BUYSIDE_FULL_P35",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, crowding_exit_mode="FULL_EXIT",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF5_1SLOT_TRAIL_DD20_P40", bd_v4_hyg4, v5.V5Config(
            config_id="CF5_1SLOT_TRAIL_DD20_P40",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20,
            crowding_exit_mode="FULL_EXIT", crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF6_1SLOT_MA60_LOCK_P35", bd_v4_hyg4, v5.V5Config(
            config_id="CF6_1SLOT_MA60_LOCK_P35",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, ma60_unlock_peak_gain=0.35,
            crowding_exit_mode="FULL_EXIT", crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF7_1SLOT_PURE_FUND_H180", bd_v4_hyg4, v5.V5Config(
            config_id="CF7_1SLOT_PURE_FUND_H180",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=999.0, ma60_unlock_peak_gain=999.0,
            crowding_exit_mode="FULL_EXIT", crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF8_1SLOT_PURE_FUND_H240", bd_v4_hyg4, v5.V5Config(
            config_id="CF8_1SLOT_PURE_FUND_H240",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=999.0, ma60_unlock_peak_gain=999.0,
            crowding_exit_mode="FULL_EXIT", crowd_gain_thresh=0.40, max_hold_days=240, entry_weight_vec=w_bin_ge05,
        )),
        ("CF9_1SLOT_GM4PP_CROWD35_P35", bd_v4_hyg4, v5.V5Config(
            config_id="CF9_1SLOT_GM4PP_CROWD35_P35",
            enable_early_stop=False, gm_crack_thresh=-0.04,
            hv_ma30_unlock_peak_gain=0.35, crowding_exit_mode="FULL_EXIT",
            crowd_gain_thresh=0.35, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF10_1SLOT_KS12_BUYSIDE", bd_v4_ks12, v5.V5Config(
            config_id="CF10_1SLOT_KS12_BUYSIDE",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, crowding_exit_mode="FULL_EXIT",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_ge05,
        )),
        ("CF11_1SLOT_W10A_EQ10", bd_v4_hyg4, v5.V5Config(
            config_id="CF11_1SLOT_W10A_EQ10",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, crowding_exit_mode="FULL_EXIT",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_bin_eq10,
        )),
        ("CF12_1SLOT_CX_ONLY_NOVALVE", bd_v4_hyg4, v5.V5Config(
            config_id="CF12_1SLOT_CX_ONLY_NOVALVE",
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35, crowding_exit_mode="FULL_EXIT",
            crowd_gain_thresh=0.40, max_hold_days=180, entry_weight_vec=w_cx_only,
        )),
    ]

    for cid, bd, cfg in cf_specs:
        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg)
        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid)
        rows.append(_fmt_row(sm, "PART_A_EXIT_CF"))

    for cid, tag in meta_tags.items():
        bd = _translate_to_store_by_day(compact_maps[cid], u_to_store_tid, store.date_to_idx)
        cfg = v5.V5Config(
            config_id=cid,
            enable_early_stop=False,
            hv_ma30_unlock_peak_gain=0.35,
            crowding_exit_mode="FULL_EXIT",
            crowd_gain_thresh=0.40,
            max_hold_days=180,
            entry_weight_vec=w_bin_ge05,
        )
        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg)
        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid)
        rows.append(_fmt_row(sm, tag))

    df_out = pd.DataFrame(rows)
    df_out.to_csv(V5_DIR / "step1_counterfactual_and_factor_chop.csv", index=False)
    tmp_pkl.unlink(missing_ok=True)
    rss = assert_rss_budget(tag="step1_run")
    print(f"[Step 1 Complete] Saved {len(df_out)} rows | RSS={rss:.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)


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
