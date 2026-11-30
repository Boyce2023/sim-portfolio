#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
InstBeta V4 S3 Dual-Species Frontier Challenger (`a2_s3_frontier_challenger`)
Complete reproducible pipeline:
  1. Isolated PIT Pool & Disjoint Factor Rank Cache (`--phase pool-worker`)
  2. Pre-Registered 10Y Dual-Species & Asymmetric Regime Grid (`--phase run-grid`)
  3. Champion Export (Router + Gatekeeper compatible) & +/-20% Plateau + Rolling WF 2020->2026 (`--phase export-and-audit`)
  4. Independent Subprocess 2024-12-31 Hard Truncation Proof (`--phase trunc-proof` / `--phase trunc-worker`)
  5. Full 9-Gate Red-Team Gatekeeper + 6-Module Double Audit Verdict (`--phase all`)

Zero akshare, zero yfinance, SQLite ?mode=ro, close / qfq_factor, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True

CHALLENGER_DIR = Path(__file__).resolve().parent
S3_DIR = CHALLENGER_DIR.parent
REFINERY_DIR = S3_DIR.parent
W1_DIR = S3_DIR / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_DIR / "w567a_entry_exit_macro_grid"
SHARED_AUDIT_DIR = REFINERY_DIR / "shared_audit_engine"

for _p in (str(CHALLENGER_DIR), str(W1_DIR), str(W567A_DIR), str(SHARED_AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2_pool_sim as a2  # noqa: E402
import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore  # noqa: E402
from s3_pit_hygiene import assert_no_forbidden_imports, assert_rss_budget  # noqa: E402
import s3_final_redteam_gatekeeper as gk  # noqa: E402
import v4_universal_double_audit as da  # noqa: E402

assert_no_forbidden_imports()

TRUNC_CUTOFF = "2024-12-31"
G_FACTORS_B = [
    "a1_pre_anti_decel_health", "a7_a1a6_gm_turn_x_peg1", "a6_g2_minus_ps_spread",
    "a3_pm_anti_crowd_decay", "b1_glb_33_corr60_us_cn", "b5_m67_wp_pct3y_x_bkt_rs",
]
G_FACTORS_C = G_FACTORS_B + ["b7_s69_nl10y_x_r90_lowvol", "b5_m53_cx_bull_x_amt_sweet_x_r60"]
B_FACTORS_E = [
    "a4_sfcf40_all_weather_ballast", "a4_div_clean_non_cyc_peak", "a4_sw2_rev_share",
    "a6_ev_gp_order_adj", "b5_m74_rd029_s2_x_bkt_rs", "b7_s70_nl10y_x_is_quad_bell",
    "b6_s33_lockup_trend_vs_crowd", "a3_nw44_wave2_cont_soft",
]
B_FACTORS_D = [
    "a4_sfcf40_all_weather_ballast", "a4_div_clean_non_cyc_peak", "a4_sw2_rev_share",
    "a6_ev_gp_order_adj", "b5_m51_amt_bell_continuous_x_trend", "b7_s70_nl10y_x_is_quad_bell",
    "a3_nw44_wave2_cont_soft",
]


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def rss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0), 1)


def ensure_pool_cache(cache_dir: Path, cutoff_date: str | None = None) -> pd.DataFrame:
    pool_pq = cache_dir / "a2_pool_cache.parquet"
    if not pool_pq.exists():
        cmd = [
            "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
            "--phase", "pool-worker", "--cache-dir", str(cache_dir),
        ]
        if cutoff_date:
            cmd.extend(["--cutoff-date", cutoff_date])
        proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"pool-worker failed:\n{proc.stdout}\n{proc.stderr}")
        if proc.stdout.strip():
            print(proc.stdout.strip())
    return pd.read_parquet(pool_pq)


def compute_species_scores(
    sig_df: pd.DataFrame,
    g_mode: str = "G_B",
    b_mode: str = "B_E",
    w_dh_g: float = 0.20,
    w_nf_g: float = 0.08,
    pen_15yi_g: float = 0.15,
    w_dh_b: float = 0.15,
    w_nw23_b: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal Growth/NewFace & Ballast/Wave2/FCF scores directly from per-date normalized ranks."""
    def rk(col: str) -> np.ndarray:
        k = f"rk_{col}" if f"rk_{col}" in sig_df.columns else col
        return sig_df[k].to_numpy(dtype=np.float64)

    def mrk(cols: list[str]) -> np.ndarray:
        return np.mean([rk(c) for c in cols], axis=0)

    amt20 = sig_df["amt20_yi"].to_numpy(dtype=np.float64)
    pm_cnt = sig_df["top50_pm_cnt"].fillna(0.0).to_numpy(dtype=np.float64)
    ff = sig_df["is_fresh_face_pit"].fillna(0.0).to_numpy(dtype=np.float64)
    dd2y = sig_df["dd_2y_recent"].to_numpy(dtype=np.float64)
    dh250 = rk("dh250")

    nf_tilt = (
        w_nf_g * (((pm_cnt >= 1.0) & (pm_cnt <= 5.0)).astype(np.float64) + 0.5 * (ff > 0.5))
        - pen_15yi_g * (amt20 >= 15.0).astype(np.float64)
        - 0.10 * (pm_cnt >= 12.0).astype(np.float64)
    )
    if g_mode == "G_C":
        g_sc = mrk(G_FACTORS_C) + nf_tilt
    else:
        g_sc = (1.0 - w_dh_g) * mrk(G_FACTORS_B) + w_dh_g * dh250 + nf_tilt

    w2_tilt = (
        w_nw23_b * (rk("s3nw23") - 0.5)
        + 0.06 * ((dd2y >= 0.15) & (dd2y < 0.45)).astype(np.float64)
        - 0.12 * (dd2y >= 0.50).astype(np.float64)
    )
    if b_mode == "B_D":
        b_sc = mrk(B_FACTORS_D) + w_dh_b * dh250 + w2_tilt
    else:
        b_sc = mrk(B_FACTORS_E) + w_dh_b * dh250 + w2_tilt
    return g_sc, b_sc


def build_macro_gates(mdf: pd.DataFrame, valves: dict[str, np.ndarray], chx_ma_pair: tuple[int, int] | None = None, cutoff_date: str | None = None) -> dict[str, np.ndarray]:
    """Build strictly causal macro gates (row T_ent in mdf already holds EOD T values)."""
    if chx_ma_pair is None:
        chx_t1 = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    else:
        f_ma, s_ma = chx_ma_pair
        m_chx = pd.read_parquet(W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet", columns=["date", "dmp__chinext_close"])
        if cutoff_date:
            m_chx = m_chx[m_chx["date"] <= cutoff_date]
        c = m_chx.set_index("date").reindex(mdf["date"])["dmp__chinext_close"].astype(np.float64)
        chx_t1 = ((c > c.rolling(f_ma, min_periods=max(5, f_ma // 2)).mean()) & (c > c.rolling(s_ma, min_periods=max(10, s_ma // 2)).mean())).fillna(0).to_numpy(np.float64)

    c300_ab60_t1 = (mdf["dmp_csi300_ab60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    c300_bull_t1 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0).to_numpy(np.float64) > 0.5).astype(np.float64)
    w10a = valves["std"]

    return {
        "SYM_CHX_W10A": np.minimum(chx_t1, w10a),
        "SYM_CHX_NOVALVE": chx_t1,
        "ASYM_C3BULL_EQ1_HALF": np.where(chx_t1 > 0.5, w10a, np.where((c300_bull_t1 > 0.5) & (w10a >= 0.99), 0.5, 0.0)),
        "ASYM_C3BULL_EQ1_FULL": np.where(chx_t1 > 0.5, w10a, np.where((c300_bull_t1 > 0.5) & (w10a >= 0.99), 1.0, 0.0)),
        "ASYM_C3AB60_HALF": np.where(chx_t1 > 0.5, w10a, np.where((c300_ab60_t1 > 0.5) & (w10a >= 0.5), 0.5, 0.0)),
        "ALL_OPEN_NO_GATE": np.ones_like(w10a),
    }


def eval_full_row(
    store: S3PanelStore,
    legs_df: pd.DataFrame,
    diags_df: pd.DataFrame,
    nav30_df: pd.DataFrame,
    csi_ret: np.ndarray,
    config_id: str,
    group_tag: str,
) -> dict[str, Any]:
    base = wc.evaluate_ledger(store, legs_df, diags_df, nav30_df, csi_ret, config_id, group_tag, has_special_entries=False)
    dates = store.dates_ev.astype(str)
    r = nav30_df["ret"].to_numpy(np.float64)
    exp = nav30_df["exposure"].to_numpy(np.float64)

    era_pos = 0
    for idx_e, (_, d0, d1) in enumerate(da.SIX_ERAS, start=1):
        we = wc._window_stats(dates, r, csi_ret, exp, d0, d1)
        base[f"era{idx_e}_ret"] = we["ret_pct"]
        base[f"era{idx_e}_ex"] = we["excess_cagr_pct"]
        if we["excess_cagr_pct"] > 0:
            era_pos += 1
    base["era_pos_6"] = era_pos

    if legs_df.empty:
        base["non_tmt_pct"] = 100.0
        base["tmt_pct"] = 0.0
        base["g_trades"] = 0
        base["b_trades"] = 0
    else:
        par = legs_df.drop_duplicates("parent_trade_id")
        is_tmt = par["sw1"].isin(["电子", "计算机", "通信", "传媒"])
        base["tmt_pct"] = round(float(is_tmt.mean() * 100.0), 1)
        base["non_tmt_pct"] = round(100.0 - base["tmt_pct"], 1)
        if "species" in par.columns:
            base["g_trades"] = int((par["species"] == "GROWTH_NEWFACE").sum())
            base["b_trades"] = int((par["species"] == "BALLAST_WAVE2_FCF").sum())
        else:
            base["g_trades"] = int(len(par))
            base["b_trades"] = 0
    return base


def get_grid_specs() -> list[dict[str, Any]]:
    """Pre-registered IS-locked experiment specs across single-species, dual mixes, asymmetric gates & KS."""
    return [
        # Anchor
        {"cid": "ANCHOR_W567A_REC_SKELETON", "grp": "0_ANCHOR", "mode": "W567A", "mg": 5, "mb": 0, "ga": 0.20, "ba": 0.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        # Pure Growth (5 slots)
        {"cid": "PURE_G_SYM_HYG4", "grp": "1_PURE_GROWTH", "g": "G_B", "b": "B_E", "mg": 5, "mb": 0, "ga": 0.20, "ba": 0.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "PURE_G_SYM_KS12", "grp": "1_PURE_GROWTH", "g": "G_B", "b": "B_E", "mg": 5, "mb": 0, "ga": 0.20, "ba": 0.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "FULL_PIT"},
        {"cid": "PURE_G_SYM_KSNONE", "grp": "1_PURE_GROWTH", "g": "G_B", "b": "B_E", "mg": 5, "mb": 0, "ga": 0.20, "ba": 0.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "NONE"},
        {"cid": "PURE_GC_SYM_HYG4", "grp": "1_PURE_GROWTH", "g": "G_C", "b": "B_E", "mg": 5, "mb": 0, "ga": 0.20, "ba": 0.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        # Pure Ballast (5 slots) + Sym vs Asym
        {"cid": "PURE_B_SYM_HYG4", "grp": "2_PURE_BALLAST", "g": "G_B", "b": "B_E", "mg": 0, "mb": 5, "ga": 0.0, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "PURE_B_SYM_KS12", "grp": "2_PURE_BALLAST", "g": "G_B", "b": "B_E", "mg": 0, "mb": 5, "ga": 0.0, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "FULL_PIT"},
        {"cid": "PURE_B_SYM_KSNONE", "grp": "2_PURE_BALLAST", "g": "G_B", "b": "B_E", "mg": 0, "mb": 5, "ga": 0.0, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "NONE"},
        {"cid": "PURE_B_ASYM_C3BULL_HALF", "grp": "2_PURE_BALLAST", "g": "G_B", "b": "B_E", "mg": 0, "mb": 5, "ga": 0.0, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_HALF", "ks": "HYGIENE_4"},
        {"cid": "PURE_B_ASYM_C3BULL_FULL", "grp": "2_PURE_BALLAST", "g": "G_B", "b": "B_E", "mg": 0, "mb": 5, "ga": 0.0, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_FULL", "ks": "HYGIENE_4"},
        {"cid": "PURE_B_ASYM_C3AB60_HALF", "grp": "2_PURE_BALLAST", "g": "G_B", "b": "B_E", "mg": 0, "mb": 5, "ga": 0.0, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3AB60_HALF", "ks": "HYGIENE_4"},
        # Dual-Species Symmetric (G & B both ChiNext > MA20&60 + W10A)
        {"cid": "DUAL_3G3B_50_50_SYM_HYG4", "grp": "3_DUAL_SYM", "g": "G_B", "b": "B_E", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "DUAL_2G2B_50_50_SYM_HYG4", "grp": "3_DUAL_SYM", "g": "G_B", "b": "B_E", "mg": 2, "mb": 2, "ga": 0.25, "ba": 0.25, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "DUAL_3G2B_60_40_SYM_HYG4", "grp": "3_DUAL_SYM", "g": "G_B", "b": "B_E", "mg": 3, "mb": 2, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "DUAL_2G3B_40_60_SYM_HYG4", "grp": "3_DUAL_SYM", "g": "G_B", "b": "B_E", "mg": 2, "mb": 3, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "DUAL_GC_BE_3G3B_50_50_SYM", "grp": "3_DUAL_SYM", "g": "G_C", "b": "B_E", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "DUAL_GC_BE_2G3B_40_60_SYM", "grp": "3_DUAL_SYM", "g": "G_C", "b": "B_E", "mg": 2, "mb": 3, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        {"cid": "DUAL_GB_BD_3G3B_50_50_SYM", "grp": "3_DUAL_SYM", "g": "G_B", "b": "B_D", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "HYGIENE_4"},
        # Dual-Species Asymmetric (G=ChiNext>MA20&60+W10A, B=+CSI300 regime)
        {"cid": "DUAL_3G3B_50_50_ASYM_C3B_H", "grp": "4_DUAL_ASYM", "g": "G_B", "b": "B_E", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_HALF", "ks": "HYGIENE_4"},
        {"cid": "DUAL_3G2B_60_40_ASYM_C3B_H", "grp": "4_DUAL_ASYM", "g": "G_B", "b": "B_E", "mg": 3, "mb": 2, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_HALF", "ks": "HYGIENE_4"},
        {"cid": "DUAL_2G3B_40_60_ASYM_C3B_H", "grp": "4_DUAL_ASYM", "g": "G_B", "b": "B_E", "mg": 2, "mb": 3, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_HALF", "ks": "HYGIENE_4"},
        {"cid": "DUAL_3G2B_60_40_ASYM_C3B_F", "grp": "4_DUAL_ASYM", "g": "G_B", "b": "B_E", "mg": 3, "mb": 2, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_FULL", "ks": "HYGIENE_4"},
        {"cid": "DUAL_3G2B_60_40_ASYM_AB60_H", "grp": "4_DUAL_ASYM", "g": "G_B", "b": "B_E", "mg": 3, "mb": 2, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3AB60_HALF", "ks": "HYGIENE_4"},
        # KS Ablations & Valve Ablations on Dual Core
        {"cid": "DUAL_3G3B_50_50_SYM_KS12", "grp": "5_KS_ABLATION", "g": "G_B", "b": "B_E", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "FULL_PIT"},
        {"cid": "DUAL_3G3B_50_50_SYM_KSNONE", "grp": "5_KS_ABLATION", "g": "G_B", "b": "B_E", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_W10A", "bw": "SYM_CHX_W10A", "ks": "NONE"},
        {"cid": "DUAL_3G2B_60_40_ASYM_KS12", "grp": "5_KS_ABLATION", "g": "G_B", "b": "B_E", "mg": 3, "mb": 2, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_HALF", "ks": "FULL_PIT"},
        {"cid": "DUAL_3G2B_60_40_ASYM_KSNONE", "grp": "5_KS_ABLATION", "g": "G_B", "b": "B_E", "mg": 3, "mb": 2, "ga": 0.20, "ba": 0.20, "gw": "SYM_CHX_W10A", "bw": "ASYM_C3BULL_EQ1_HALF", "ks": "NONE"},
        {"cid": "DUAL_3G3B_50_50_NOVALVE", "grp": "5_KS_ABLATION", "g": "G_B", "b": "B_E", "mg": 3, "mb": 3, "ga": 1.0/6.0, "ba": 1.0/6.0, "gw": "SYM_CHX_NOVALVE", "bw": "SYM_CHX_NOVALVE", "ks": "HYGIENE_4"},
    ]


def run_single_spec(
    sig_df: pd.DataFrame,
    store: S3PanelStore,
    gates: dict[str, np.ndarray],
    spec: dict[str, Any],
    e6_cfg: E6Config | None = None,
    sweet_lo: float = -0.02,
    sweet_hi_10: float = 0.02,
    sweet_hi_20: float = 0.04,
    score_kw: dict[str, float] | None = None,
    bd_cache: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = e6_cfg or E6Config(mode="E6_STAGED_V4", max_hold_days=120, enable_ma60_floor=False, one_way_bps=30.0)
    ks_m = spec["ks"]
    if spec.get("mode") == "W567A":
        key_w = ("W567A", ks_m)
        if bd_cache is not None and key_w in bd_cache:
            bd_g = bd_cache[key_w]
        else:
            bd_g = a2.build_by_day_from_scores(sig_df, store, sig_df["score_w567a"].to_numpy(np.float64), ks_mode=ks_m)
            if bd_cache is not None:
                bd_cache[key_w] = bd_g
        bd_b = None
    else:
        gm, bm = spec["g"], spec["b"]
        skw = score_kw or {}
        cache_tag = tuple(sorted(skw.items())) if skw else ()
        kg = ("G", gm, ks_m, cache_tag)
        kb = ("B", bm, ks_m, cache_tag)
        if bd_cache is not None and kg in bd_cache and kb in bd_cache:
            bd_g, bd_b = bd_cache[kg], bd_cache[kb]
        else:
            g_sc, b_sc = compute_species_scores(sig_df, g_mode=gm, b_mode=bm, **skw)
            bd_g = a2.build_by_day_from_scores(sig_df, store, g_sc, ks_mode=ks_m)
            bd_b = a2.build_by_day_from_scores(sig_df, store, b_sc, ks_mode=ks_m)
            if bd_cache is not None:
                bd_cache[kg] = bd_g
                bd_cache[kb] = bd_b

    pol = a2.DualSpeciesPolicy(
        config_id=spec["cid"],
        e6_cfg=cfg,
        entry_mode="OPEN_SWEET",
        sweet_lo=sweet_lo,
        sweet_hi_10cm=sweet_hi_10,
        sweet_hi_20cm=sweet_hi_20,
        max_g_slots=spec["mg"],
        max_b_slots=spec["mb"],
        g_slot_alloc=spec["ga"],
        b_slot_alloc=spec["ba"],
        max_sw2_cap=1,
        max_super_cap=0,
        g_ks_mode=ks_m,
        b_ks_mode=ks_m,
        g_entry_weight_vec=gates[spec["gw"]],
        b_entry_weight_vec=gates[spec["bw"]],
    )
    return a2.simulate_dual_species_portfolio(
        store,
        bd_g if spec["mg"] > 0 else None,
        bd_b if spec["mb"] > 0 else None,
        pol,
    )


def phase_run_grid() -> pd.DataFrame:
    t0 = time.perf_counter()
    cache_dir = CHALLENGER_DIR / "_cache_full"
    sig_df = ensure_pool_cache(cache_dir, cutoff_date=None)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    gates = build_macro_gates(mdf, valves, cutoff_date=None)
    print(f"[GRID] Loaded full store ({len(store.dates_ev)} days), sig={len(sig_df)} | RSS={rss_mb():.1f} MB")

    bd_cache: dict = {}
    rows: list[dict] = []
    for sp in get_grid_specs():
        legs, diags, nav = run_single_spec(sig_df, store, gates, sp, bd_cache=bd_cache)
        row = eval_full_row(store, legs, diags, nav, csi_ret, sp["cid"], sp["grp"])
        rows.append(row)
        print(
            f"  {sp['cid']:30s} | 10Y={row['y10_cagr']:+5.2f}% MDD={row['y10_mdd']:+6.2f}% Cal={row['y10_calmar']:.3f} Sh={row['y10_sharpe']:.3f} | "
            f"IS={row['is_cagr']:+5.2f}({row['is_calmar']:.3f}) OOS24={row['oos24_cagr']:+5.2f}({row['oos24_calmar']:.3f}) "
            f"OOS25={row['oos25_cagr']:+5.2f} | 80b={row['bps80_10y_cagr']:+5.2f} ex2={row['ex_top2_10y_cagr']:+5.2f} | "
            f"Era+={row['era_pos_6']}/6 nTMT={row['non_tmt_pct']:.1f}% WR={row['wr_pct']:.1f}%"
        )

    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(CHALLENGER_DIR / "a2_s3_frontier_grid.csv", index=False)
    print(f"[GRID] Saved a2_s3_frontier_grid.csv ({len(grid_df)} configs) in {time.perf_counter()-t0:.1f}s | Peak RSS={rss_mb():.1f} MB")
    return grid_df


def phase_plateau_worker(champ_id: str) -> None:
    """Compute +/-20% plateau grid, valve ablation NAVs, and WF candidate trajectories in one isolated worker."""
    specs = {s["cid"]: s for s in get_grid_specs()}
    champ_spec = specs[champ_id]
    sig_df = ensure_pool_cache(CHALLENGER_DIR / "_cache_full", cutoff_date=None)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    gates_base = build_macro_gates(mdf, valves, cutoff_date=None)

    bd_cache: dict = {}
    p_rows: list[dict] = []

    def _rec_pt(pname: str, legs, diags, nav) -> None:
        m = eval_full_row(store, legs, diags, nav, csi_ret, pname, "PLATEAU")
        tot_ret_10y = (float(nav["nav"].iloc[-1]) - 1.0) * 100.0 if not nav.empty else 0.0
        p_ok = (m["y10_calmar"] > 0.70) and (m["oos24_ex_cagr"] > 0.0) and (m["is_calmar"] > 0.65)
        p_rows.append({
            "param_name": pname,
            "ret_pct": round(tot_ret_10y, 2),
            "y10_cagr": m["y10_cagr"],
            "y10_calmar": m["y10_calmar"],
            "is_calmar": m["is_calmar"],
            "oos24_calmar": m["oos24_calmar"],
            "oos_excess": m["oos24_ex_cagr"],
            "wr_pct": m["wr_pct"],
            "pass": bool(p_ok),
        })

    l0, d0, n0 = run_single_spec(sig_df, store, gates_base, champ_spec, bd_cache=bd_cache)
    _rec_pt("CENTER_LOCKED", l0, d0, n0)

    for pname, kw in [
        ("early_stop_0.096_m20", {"early_stop_pct": 0.096}),
        ("early_stop_0.144_p20", {"early_stop_pct": 0.144}),
        ("max_hold_96_m20", {"max_hold_days": 96}),
        ("max_hold_144_p20", {"max_hold_days": 144}),
        ("trim_thresh_0.32_m20", {"trim_gain_thresh": 0.32}),
        ("trim_thresh_0.48_p20", {"trim_gain_thresh": 0.48}),
    ]:
        ec = E6Config(
            mode="E6_STAGED_V4", enable_ma60_floor=False, one_way_bps=30.0,
            max_hold_days=kw.get("max_hold_days", 120),
            early_stop_pct=kw.get("early_stop_pct", 0.12),
            trim_gain_thresh=kw.get("trim_gain_thresh", 0.40),
        )
        l, d, n = run_single_spec(sig_df, store, gates_base, champ_spec, e6_cfg=ec, bd_cache=bd_cache)
        _rec_pt(pname, l, d, n)

    for pname, lo, h10, h20 in [
        ("sweet_open_tight_m20", -0.016, 0.016, 0.032),
        ("sweet_open_wide_p20", -0.024, 0.024, 0.048),
    ]:
        l, d, n = run_single_spec(sig_df, store, gates_base, champ_spec, sweet_lo=lo, sweet_hi_10=h10, sweet_hi_20=h20, bd_cache=bd_cache)
        _rec_pt(pname, l, d, n)

    for pname, skw in [
        ("w_dh_b_0.12_m20", {"w_dh_b": 0.12}),
        ("w_dh_b_0.18_p20", {"w_dh_b": 0.18}),
        ("w_dh_g_0.16_m20", {"w_dh_g": 0.16}),
        ("w_dh_g_0.24_p20", {"w_dh_g": 0.24}),
        ("w_nf_pen_m20", {"w_nf_g": 0.064, "pen_15yi_g": 0.12}),
        ("w_nf_pen_p20", {"w_nf_g": 0.096, "pen_15yi_g": 0.18}),
        ("w_nw23_0.08_m20", {"w_nw23_b": 0.08}),
        ("w_nw23_0.12_p20", {"w_nw23_b": 0.12}),
    ]:
        l, d, n = run_single_spec(sig_df, store, gates_base, champ_spec, score_kw=skw, bd_cache=bd_cache)
        _rec_pt(pname, l, d, n)

    for pname, mg_p, mb_p, ga_p, ba_p in [
        ("mix_60_40_3G2B", 3, 2, 0.20, 0.20),
        ("mix_40_60_2G3B", 2, 3, 0.20, 0.20),
    ]:
        sp_m = {**champ_spec, "mg": mg_p, "mb": mb_p, "ga": ga_p, "ba": ba_p}
        l, d, n = run_single_spec(sig_df, store, gates_base, sp_m, bd_cache=bd_cache)
        _rec_pt(pname, l, d, n)

    for pname, ma_pair in [("chx_ma_16_48_m20", (16, 48)), ("chx_ma_24_72_p20", (24, 72))]:
        g_ma = build_macro_gates(mdf, valves, chx_ma_pair=ma_pair, cutoff_date=None)
        l, d, n = run_single_spec(sig_df, store, g_ma, champ_spec, bd_cache=bd_cache)
        _rec_pt(pname, l, d, n)

    plat_df = pd.DataFrame(p_rows)
    plat_df.to_csv(CHALLENGER_DIR / "a2_s3_plateau_20pct.csv", index=False)

    sp_nov = {**champ_spec, "cid": "NO_VALVE", "gw": "SYM_CHX_NOVALVE", "bw": "SYM_CHX_NOVALVE"}
    _, _, n_nov = run_single_spec(sig_df, store, gates_base, sp_nov, bd_cache=bd_cache)
    v_df = pd.DataFrame({"date": n0["date"].values, "with_ret": n0["ret"].values, "no_ret": n_nov["ret"].values, "csi_ret": csi_ret})
    v_df.to_parquet(CHALLENGER_DIR / "_tmp_valve_navs.parquet", index=False)

    # Precompute daily returns & parent trade entries/returns for 4 discrete low-DOF WF candidates
    wf_cands = [
        ("WF_3G3B_ASYM", 3, 3, 1.0 / 6.0, 1.0 / 6.0, "SYM_CHX_W10A", "ASYM_C3BULL_EQ1_HALF"),
        ("WF_3G3B_SYM", 3, 3, 1.0 / 6.0, 1.0 / 6.0, "SYM_CHX_W10A", "SYM_CHX_W10A"),
        ("WF_3G2B_SYM", 3, 2, 0.20, 0.20, "SYM_CHX_W10A", "SYM_CHX_W10A"),
        ("WF_3G2B_ASYM", 3, 2, 0.20, 0.20, "SYM_CHX_W10A", "ASYM_C3BULL_EQ1_HALF"),
    ]
    wf_nav_rows = {"date": store.dates_ev.astype(str), "csi_ret": csi_ret}
    wf_trd_list = []
    for cname, mg, mb, ga, ba, gw, bw in wf_cands:
        sp_c = {**champ_spec, "cid": cname, "mg": mg, "mb": mb, "ga": ga, "ba": ba, "gw": gw, "bw": bw}
        _, d_c, n_c = run_single_spec(sig_df, store, gates_base, sp_c, bd_cache=bd_cache)
        wf_nav_rows[cname] = n_c["ret"].to_numpy(np.float64)
        if not d_c.empty:
            sub_d = d_c[["entry_date", "blended_ret"]].copy()
            sub_d["cname"] = cname
            wf_trd_list.append(sub_d)
    pd.DataFrame(wf_nav_rows).to_parquet(CHALLENGER_DIR / "_tmp_wf_navs.parquet", index=False)
    pd.concat(wf_trd_list, ignore_index=True).to_parquet(CHALLENGER_DIR / "_tmp_wf_diags.parquet", index=False)
    print(f"[PlateauWorker] n_pts={len(plat_df)} pass={int(plat_df['pass'].sum())}/{len(plat_df)} RSS={rss_mb()} MB")


def phase_wf_fit_worker(cutoff_date: str, champ_id: str, out_json: Path) -> None:
    """Strictly causal WF fold selection using ONLY data <= cutoff_date."""
    specs = {s["cid"]: s for s in get_grid_specs()}
    champ_spec = specs[champ_id]
    sig_full = ensure_pool_cache(CHALLENGER_DIR / "_cache_full", cutoff_date=None)
    sig_tr = sig_full[sig_full["date"] <= cutoff_date].copy()
    del sig_full
    gc.collect()
    st_tr = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=cutoff_date)
    m_tr, c_tr, v_tr = wc.load_macro_and_benchmark(st_tr.dates_ev, cutoff_date=cutoff_date)
    g_tr = build_macro_gates(m_tr, v_tr, cutoff_date=cutoff_date)
    wf_cands = [
        ("WF_3G3B_ASYM", 3, 3, 1.0 / 6.0, 1.0 / 6.0, "SYM_CHX_W10A", "ASYM_C3BULL_EQ1_HALF"),
        ("WF_3G3B_SYM", 3, 3, 1.0 / 6.0, 1.0 / 6.0, "SYM_CHX_W10A", "SYM_CHX_W10A"),
        ("WF_3G2B_SYM", 3, 2, 0.20, 0.20, "SYM_CHX_W10A", "SYM_CHX_W10A"),
        ("WF_3G2B_ASYM", 3, 2, 0.20, 0.20, "SYM_CHX_W10A", "ASYM_C3BULL_EQ1_HALF"),
    ]
    bd_c: dict = {}
    best_cal, best_cfg = -1e9, wf_cands[0]
    d_tr = st_tr.dates_ev.astype(str)
    for cname, mg, mb, ga, ba, gw, bw in wf_cands:
        sp_c = {**champ_spec, "cid": cname, "mg": mg, "mb": mb, "ga": ga, "ba": ba, "gw": gw, "bw": bw}
        _, _, n_tr = run_single_spec(sig_tr, st_tr, g_tr, sp_c, bd_cache=bd_c)
        ws = wc._window_stats(d_tr, n_tr["ret"].to_numpy(np.float64), c_tr, n_tr["exposure"].to_numpy(np.float64), "2016-01-01", cutoff_date)
        if ws["calmar"] > best_cal:
            best_cal = ws["calmar"]
            best_cfg = (cname, mg, mb, ga, ba, gw, bw)
    out = {"selected": best_cfg[0], "mg": best_cfg[1], "mb": best_cfg[2], "train_calmar": best_cal, "mu_star": round(float(best_cfg[1]) / float(best_cfg[1] + best_cfg[2]), 4), "rss_mb": rss_mb()}
    out_json.write_text(json.dumps(out), encoding="utf-8")


def phase_trunc_pool_worker(tdir: Path) -> None:
    a2.build_a2_pool_and_cache(tdir, cutoff_date=TRUNC_CUTOFF)


def phase_trunc_sim_worker(tdir: Path, out_json: Path, champ_spec: dict[str, Any]) -> None:
    sig_t = pd.read_parquet(tdir / "a2_pool_cache.parquet")
    store_t = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=TRUNC_CUTOFF)
    mdf_t, _, v_t = wc.load_macro_and_benchmark(store_t.dates_ev, cutoff_date=TRUNC_CUTOFF)
    gates_t = build_macro_gates(mdf_t, v_t, cutoff_date=TRUNC_CUTOFF)
    legs_t, _, nav_t = run_single_spec(sig_t, store_t, gates_t, champ_spec)
    legs_t.to_csv(CHALLENGER_DIR / "_tmp_trunc_trades.csv", index=False)
    nav_t.to_parquet(CHALLENGER_DIR / "_tmp_trunc_nav.parquet", index=False)
    out_json.write_text(json.dumps({
        "cutoff": TRUNC_CUTOFF,
        "n_legs": int(len(legs_t)),
        "n_nav_days": int(len(nav_t)),
        "peak_rss_mb": rss_mb(),
    }, indent=2), encoding="utf-8")


def run_trunc_proof(full_legs: pd.DataFrame, nav_pq_path: Path, champ_spec: dict[str, Any]) -> dict:
    meta_out = CHALLENGER_DIR / "_tmp_trunc_meta.json"
    with tempfile.TemporaryDirectory(prefix="a2_s3_trunc_") as td:
        for ph in ("trunc-pool-worker", "trunc-sim-worker"):
            cmd = [
                "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
                "--phase", ph, "--cache-dir", td, "--champ-id", champ_spec["cid"], "--out-json", str(meta_out),
            ]
            proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"{ph} failed:\n{proc.stdout}\n{proc.stderr}")

    t_legs = pd.read_csv(CHALLENGER_DIR / "_tmp_trunc_trades.csv")
    full_nav = pd.read_parquet(nav_pq_path)
    t_nav = pd.read_parquet(CHALLENGER_DIR / "_tmp_trunc_nav.parquet")
    meta_t = json.loads(meta_out.read_text(encoding="utf-8"))

    # Strict binary float64 comparison pre-boundary (< TRUNC_CUTOFF avoids EOD_OPEN forced liquidation of carried positions on 2024-12-31)
    f_nav_pre = full_nav[full_nav["date"] < TRUNC_CUTOFF].sort_values("date").reset_index(drop=True)
    t_nav_pre = t_nav[t_nav["date"] < TRUNC_CUTOFF].sort_values("date").reset_index(drop=True)
    assert len(f_nav_pre) == len(t_nav_pre) and (f_nav_pre["date"].values == t_nav_pre["date"].values).all()
    max_nav_diff = float(np.max(np.abs(f_nav_pre["nav"].to_numpy(np.float64) - t_nav_pre["nav"].to_numpy(np.float64))))
    max_ret_diff = float(np.max(np.abs(f_nav_pre["ret"].to_numpy(np.float64) - t_nav_pre["ret"].to_numpy(np.float64))))

    # Entry decisions strictly <= TRUNC_CUTOFF
    f_ent = full_legs[full_legs["entry_date"] <= TRUNC_CUTOFF][["signal_date", "entry_date", "ticker"]].drop_duplicates().sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    t_ent = t_legs[t_legs["entry_date"] <= TRUNC_CUTOFF][["signal_date", "entry_date", "ticker"]].drop_duplicates().sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    entry_mismatch = 0 if f_ent.equals(t_ent) else abs(len(f_ent) - len(t_ent)) + 1

    # Completed legs strictly < TRUNC_CUTOFF
    f_done = full_legs[full_legs["exit_date"] < TRUNC_CUTOFF].sort_values(["exit_date", "entry_date", "ticker", "leg_type"]).reset_index(drop=True)
    t_done = t_legs[t_legs["exit_date"] < TRUNC_CUTOFF].sort_values(["exit_date", "entry_date", "ticker", "leg_type"]).reset_index(drop=True)
    if len(f_done) != len(t_done):
        trade_mismatch = abs(len(f_done) - len(t_done))
    else:
        mm_str = sum(int((f_done[c].astype(str).values != t_done[c].astype(str).values).sum()) for c in ("signal_date", "entry_date", "exit_date", "ticker", "leg_type", "reason"))
        mm_flt = sum(int((np.abs(f_done[c].to_numpy(np.float64) - t_done[c].to_numpy(np.float64)) > 1e-12).sum()) for c in ("alloc_frac", "ret", "entry_px", "exit_px"))
        trade_mismatch = mm_str + mm_flt

    proof = {
        "strategy": "S3_MainTrendLeader_A2_DualSpecies_Frontier",
        "config_id": champ_spec["cid"],
        "cutoff_date": TRUNC_CUTOFF,
        "status": "PASS" if (max(max_nav_diff, max_ret_diff) == 0.0 and entry_mismatch == 0 and trade_mismatch == 0) else "FAIL",
        "max_abs_diff": max(max_nav_diff, max_ret_diff),
        "max_nav_diff": max_nav_diff,
        "max_ret_diff": max_ret_diff,
        "entry_mismatches": int(entry_mismatch),
        "trade_mismatches": int(trade_mismatch),
        "n_pre_entries_full": int(len(f_ent)),
        "n_pre_entries_trunc": int(len(t_ent)),
        "n_completed_legs_full": int(len(f_done)),
        "n_completed_legs_trunc": int(len(t_done)),
        "n_nav_days_compared": int(len(f_nav_pre)),
        "trunc_worker_peak_rss_mb": meta_t.get("peak_rss_mb"),
    }
    (CHALLENGER_DIR / "trunc_20241231_proof_s3_a2_frontier.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    for fn in ("_tmp_trunc_trades.csv", "_tmp_trunc_nav.parquet", "_tmp_trunc_meta.json"):
        p = CHALLENGER_DIR / fn
        if p.exists():
            p.unlink()
    return proof


def phase_gatekeeper_worker(champ_id: str, out_json: Path) -> None:
    trades_path = CHALLENGER_DIR / "a2_s3_frontier_trades_10y.csv"
    nav_pq = CHALLENGER_DIR / "a2_s3_frontier_daily_nav.parquet"
    nav_df = pd.read_parquet(nav_pq)
    nav_csv_tmp = CHALLENGER_DIR / "_tmp_gk_nav.csv"
    nav_df[["date", "ret", "nav", "exposure"]].to_csv(nav_csv_tmp, index=False)
    del nav_df
    gc.collect()
    trunc_json_path = CHALLENGER_DIR / "trunc_20241231_proof_s3_a2_frontier.json"
    with tempfile.TemporaryDirectory(prefix="a2_gk_") as td:
        gk_res = gk.run_s3_redteam_gatekeeper(
            trades_csv=trades_path,
            nav_csv=nav_csv_tmp,
            out_dir=Path(td),
            config_id=champ_id,
            trunc_proof_json=trunc_json_path,
            base_bps=30.0,
        )
    if nav_csv_tmp.exists():
        nav_csv_tmp.unlink()
    gk_res["gatekeeper_worker_peak_rss_mb"] = rss_mb()
    out_json.write_text(json.dumps(gk_res, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def phase_double_audit_worker(champ_id: str, out_json: Path) -> None:
    trades_path = CHALLENGER_DIR / "a2_s3_frontier_trades_10y.csv"
    nav_pq = CHALLENGER_DIR / "a2_s3_frontier_daily_nav.parquet"
    legs = pd.read_csv(trades_path)
    nav_out = pd.read_parquet(nav_pq)
    plat_df = pd.read_csv(CHALLENGER_DIR / "a2_s3_plateau_20pct.csv")
    v_df = pd.read_parquet(CHALLENGER_DIR / "_tmp_valve_navs.parquet")
    wf_navs = pd.read_parquet(CHALLENGER_DIR / "_tmp_wf_navs.parquet")
    wf_diags = pd.read_parquet(CHALLENGER_DIR / "_tmp_wf_diags.parquet")

    # Build DataFrame in S1 w2b_ablation schema so audit_parameter_plateau reads exact status="PASS"/"FAIL" (avoids Python keyword 'pass' in itertuples!)
    plat_da_rows = []
    for _, r in plat_df.iterrows():
        rec_t = "ANCHOR" if r["param_name"] == "CENTER_LOCKED" else "PLATEAU"
        plat_da_rows.append({
            "record_type": rec_t,
            "target_id": champ_id,
            "component": r["param_name"],
            "Full10Y_ret": r["ret_pct"],
            "Full10Y_wr": r["wr_pct"],
            "OOS2426_ret": r["oos_excess"],
            "status": "PASS" if bool(r["pass"]) else "FAIL",
        })
    plat_da_df = pd.DataFrame(plat_da_rows)

    valve_navs = {
        "with_valve": v_df[["date", "with_ret"]].rename(columns={"with_ret": "ret"}),
        "no_valve": v_df[["date", "no_ret"]].rename(columns={"no_ret": "ret"}),
    }

    wf_dates = wf_navs["date"].astype(str).to_numpy()
    wf_csi = wf_navs["csi_ret"].to_numpy(np.float64)

    def _fit_fn(train_end_yr: int, ctx: dict) -> dict:
        cut = ctx["_strict_train_cutoff"]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_j = Path(tf.name)
        cmd = [
            "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
            "--phase", "wf-fit-worker", "--cutoff-date", cut, "--champ-id", champ_id, "--out-json", str(tmp_j),
        ]
        proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"wf-fit-worker failed:\n{proc.stdout}\n{proc.stderr}")
        res = json.loads(tmp_j.read_text(encoding="utf-8"))
        tmp_j.unlink()
        return res

    def _eval_fn(yr: int, params: dict, ctx: dict) -> dict:
        cname = params["selected"]
        m_yr = (wf_dates >= f"{yr}-01-01") & (wf_dates <= f"{yr}-12-31")
        pr = wf_navs[cname].to_numpy(np.float64)[m_yr]
        cr = wf_csi[m_yr]
        d_sub = wf_diags[(wf_diags["cname"] == cname) & (wf_diags["entry_date"] >= f"{yr}-01-01") & (wf_diags["entry_date"] <= f"{yr}-12-31")]
        n_trd = int(len(d_sub))
        wr = float((d_sub["blended_ret"] > 0).mean() * 100.0) if n_trd > 0 else 0.0
        return {"daily_ret": pr, "csi300_ret": cr, "n_trades": n_trd, "wr_pct": round(wr, 2)}

    wf_spec = {"years": [2020, 2021, 2022, 2023, 2024, 2025, 2026], "fit_fn": _fit_fn, "eval_fn": _eval_fn, "context": {}}
    trunc_json_path = CHALLENGER_DIR / "trunc_20241231_proof_s3_a2_frontier.json"
    da_res = da.run_double_audit(
        trades_df=legs,
        config_id=champ_id,
        daily_nav_df=nav_out[["date", "nav", "ret"]].copy(),
        param_grid_df=plat_da_df,
        valve_ablation_navs=valve_navs,
        wf_spec=wf_spec,
        trunc_proof_json=trunc_json_path,
        base_bps=30,
        strategy_scope="s3",
        run_kill_switch_check=True,
    )
    payload = {
        "da_res": da_res,
        "plateau_20pct_summary": {
            "n_points": int(len(plat_df)),
            "pass_rate_pct": round(float(plat_df["pass"].mean() * 100.0), 1),
            "min_y10_cagr": float(plat_df["y10_cagr"].min()),
            "min_y10_calmar": float(plat_df["y10_calmar"].min()),
            "min_oos24_excess": float(plat_df["oos_excess"].min()),
        },
        "double_audit_worker_peak_rss_mb": rss_mb(),
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def export_champion_and_audit(champ_id: str) -> dict[str, Any]:
    specs = {s["cid"]: s for s in get_grid_specs()}
    champ_spec = specs[champ_id]
    sig_df = ensure_pool_cache(CHALLENGER_DIR / "_cache_full", cutoff_date=None)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    gates = build_macro_gates(mdf, valves, cutoff_date=None)

    legs, diags, nav = run_single_spec(sig_df, store, gates, champ_spec)
    nav_out = nav.copy()
    nav_out["port_ret"] = nav_out["ret"]
    nav_out["csi300_ret"] = csi_ret
    nav_out["csi300_nav"] = np.cumprod(1.0 + csi_ret)

    trades_path = CHALLENGER_DIR / "a2_s3_frontier_trades_10y.csv"
    nav_pq_path = CHALLENGER_DIR / "a2_s3_frontier_daily_nav.parquet"
    legs.to_csv(trades_path, index=False)
    nav_out.to_parquet(nav_pq_path, index=False)
    end_nav = float(nav_out["nav"].iloc[-1])

    del sig_df, store, mdf, valves, gates, diags, nav, nav_out
    pa.default_memory_pool().release_unused()
    gc.collect()

    print(f"[EXPORT] Exported {champ_id}: legs={len(legs)}, nav_days={len(csi_ret)}, end_nav={end_nav:.3f}")
    trunc_proof = run_trunc_proof(legs, nav_pq_path, champ_spec)

    gk_tmp = CHALLENGER_DIR / "_tmp_gk_res.json"
    da_tmp = CHALLENGER_DIR / "_tmp_da_res.json"
    plat_cmd = [
        "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
        "--phase", "plateau-worker", "--champ-id", champ_id,
    ]
    p_plat = subprocess.run(plat_cmd, env=_sub_env(), capture_output=True, text=True)
    if p_plat.returncode != 0:
        raise RuntimeError(f"plateau-worker failed:\n{p_plat.stdout}\n{p_plat.stderr}")
    if p_plat.stdout.strip():
        print(p_plat.stdout.strip())

    for ph, out_p in [("gatekeeper-worker", gk_tmp), ("double-audit-worker", da_tmp)]:
        cmd = [
            "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
            "--phase", ph, "--champ-id", champ_id, "--out-json", str(out_p),
        ]
        proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{ph} failed:\n{proc.stdout}\n{proc.stderr}")
        if proc.stdout.strip():
            print(proc.stdout.strip())

    gk_res = json.loads(gk_tmp.read_text(encoding="utf-8"))
    da_payload = json.loads(da_tmp.read_text(encoding="utf-8"))
    for p_clean in (gk_tmp, da_tmp, CHALLENGER_DIR / "_tmp_valve_navs.parquet", CHALLENGER_DIR / "_tmp_wf_navs.parquet", CHALLENGER_DIR / "_tmp_wf_diags.parquet"):
        if p_clean.exists():
            p_clean.unlink()

    da_res = da_payload["da_res"]
    verdict = {
        "strategy": "S3_MainTrendLeader_A2_DualSpecies_Frontier",
        "champion_config_id": champ_id,
        "gatekeeper_9_gates": gk_res,
        "v4_universal_double_audit_full_6mod": da_res,
        "truncation_proof_20241231": trunc_proof,
        "plateau_20pct_summary": da_payload["plateau_20pct_summary"],
        "process_peak_rss_mb": {
            "export_main_mb": rss_mb(),
            "trunc_worker_mb": trunc_proof.get("trunc_worker_peak_rss_mb"),
            "gatekeeper_worker_mb": gk_res.get("gatekeeper_worker_peak_rss_mb"),
            "double_audit_worker_mb": da_payload.get("double_audit_worker_peak_rss_mb"),
        },
    }
    verdict_path = CHALLENGER_DIR / "a2_s3_frontier_redteam_verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(
        f"[AUDIT] Gatekeeper 9-gates={gk_res.get('n_gates_passed')}/{gk_res.get('n_gates_total')} "
        f"(infra={gk_res.get('all_infra_gates_passed')}, strat={gk_res.get('all_strategy_gates_passed')}) | "
        f"DoubleAudit={da_res.get('overall_verdict')} (block={len(da_res.get('block_reasons', []))}, warn={len(da_res.get('warn_reasons', []))}) | "
        f"Trunc={trunc_proof['status']} (diff={trunc_proof['max_abs_diff']:.2e}) | RSS_list={verdict['process_peak_rss_mb']}"
    )
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", default="all",
        choices=["pool-worker", "run-grid", "export-and-audit", "trunc-pool-worker", "trunc-sim-worker", "plateau-worker", "wf-fit-worker", "gatekeeper-worker", "double-audit-worker", "all"],
    )
    parser.add_argument("--cache-dir", default=str(CHALLENGER_DIR / "_cache_full"))
    parser.add_argument("--cutoff-date", default=None)
    parser.add_argument("--champ-id", default="DUAL_3G3B_50_50_ASYM_C3B_H")
    parser.add_argument("--out-json", default=str(CHALLENGER_DIR / "_tmp_trunc_meta.json"))
    args = parser.parse_args()

    specs = {s["cid"]: s for s in get_grid_specs()}
    if args.phase == "pool-worker":
        meta = a2.build_a2_pool_and_cache(Path(args.cache_dir), cutoff_date=args.cutoff_date)
        print(f"[PoolWorker] cutoff={meta['cutoff_date']} rows={meta['n_pool_rows']} RSS={meta['pool_worker_peak_rss_mb']} MB")
        return
    if args.phase == "trunc-pool-worker":
        phase_trunc_pool_worker(Path(args.cache_dir))
        return
    if args.phase == "trunc-sim-worker":
        phase_trunc_sim_worker(Path(args.cache_dir), Path(args.out_json), specs[args.champ_id])
        return
    if args.phase == "plateau-worker":
        phase_plateau_worker(args.champ_id)
        return
    if args.phase == "wf-fit-worker":
        phase_wf_fit_worker(args.cutoff_date, args.champ_id, Path(args.out_json))
        return
    if args.phase == "gatekeeper-worker":
        phase_gatekeeper_worker(args.champ_id, Path(args.out_json))
        return
    if args.phase == "double-audit-worker":
        phase_double_audit_worker(args.champ_id, Path(args.out_json))
        return
    if args.phase == "run-grid":
        phase_run_grid()
        return
    if args.phase == "export-and-audit":
        export_champion_and_audit(args.champ_id)
        return
    if args.phase == "all":
        phase_run_grid()
        export_champion_and_audit(args.champ_id)


if __name__ == "__main__":
    main()
