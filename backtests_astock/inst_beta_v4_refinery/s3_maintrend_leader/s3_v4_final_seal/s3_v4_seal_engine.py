#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_v4_seal_engine.py
V4-S3-STAGE8_GRAND_SEAL Unified Simulation Engine & 100% Neutral Pillar Cache.

Integrates:
  - L0: Exact W567A Champion Skeleton (ChiNext > MA20 & > MA60 + Wave 10A entry-only 1.0/0.5/0.0 +
        E6_STAGED_V4 no-MA60-floor H=120 + 09:25 OPEN_SWEET + 5 slots / SW2<=1 / NoSwap + KS_HYGIENE_4)
  - L1: W2A Neutral Steel Pillars (Inflection/Order Valuation + Supply-Tight/FCF Ballast + Inverted-U Sweet)
  - L2: W2B Neutral Steel Pillars (10Y Global/Macro/AntiCrowd/Nonlinear + 2021+ Heat/Broker/Concept)
  - L3: Step 1 IS-Locked Pair/Triple Synergies & 10Y Nonlinear Inverted-U Bell
  - L4: Single-Track vs Dual-Rail Balanced Architecture (Rail A Growth MainTrend x Rail B Supply-Tight/FCF Ballast)
  - Exact daily MTM NAV builder matching `v4_universal_double_audit.build_daily_mtm_series` (<= 1e-5 diff)

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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

import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S3_ROOT = REFINERY / "s3_maintrend_leader"
W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_ROOT / "w567a_entry_exit_macro_grid"
SEAL_DIR = S3_ROOT / "s3_v4_final_seal"
W2A_DIR = S3_ROOT / "_cache/w2a_top60_factors"
W2B_DIR = S3_ROOT / "_cache/w2b_top60_factors"
NL_DIR = REFINERY / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"
SHARED_AUDIT_DIR = REFINERY / "shared_audit_engine"

for p_ins in (str(W1_DIR), str(W567A_DIR), str(SHARED_AUDIT_DIR)):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from s3_pit_hygiene import assert_no_forbidden_imports, assert_rss_budget  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore, _calc_leg_ret, _find_next_bar  # noqa: E402
import w567a_core as wc  # noqa: E402
import pit_kill_switch_v4 as ks4  # noqa: E402

assert_no_forbidden_imports()

KS_HYGIENE_4 = frozenset({"KS_00_IS_ST_PIT", "KS_00_AUDIT_NON_STD", "KS_00_PREANN_NR_TEXT", "KS_11"})

SIX_ERAS = [
    ("Era1_16_17", "2016-01-04", "2017-12-31"),
    ("Era2_19_20", "2019-01-02", "2020-12-31"),
    ("Era3_21",    "2021-01-04", "2021-12-31"),
    ("Era4_22",    "2022-01-04", "2022-12-31"),
    ("Era5_23",    "2023-01-03", "2023-12-31"),
    ("Era6_24_26", "2024-01-02", "2026-12-31"),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _nl_file(prefix: str) -> Path:
    hits = sorted(NL_DIR.glob(f"{prefix}_*.npy"))
    assert len(hits) == 1, f"NL prefix {prefix} matched {hits}"
    return hits[0]


# Strictly 100% industry/board-neutral V4 linear pillars (selected solely by IS Step 1 audit)
S3_PILLAR_DEFS: dict[str, list[tuple[Path, float, int, str]]] = {
    # L1a: W2A Growth Inflection, Order-Adjusted Valuation & New-Face PM Momentum (10y_full)
    "p_w2a_inflect": [
        (W2A_DIR / "a7_a2_anti_overheat_x_all.npy",     0.24, +1, "10y_full"),
        (W2A_DIR / "a6_ev_gp_order_adj.npy",           0.22, +1, "10y_full"),
        (W2A_DIR / "a7_a1a6_gm_turn_x_peg1.npy",       0.18, +1, "10y_full"),
        (W2A_DIR / "a6_g2_minus_ps_spread.npy",        0.14, +1, "10y_full"),
        (W2A_DIR / "a1_pre_anti_decel_health.npy",     0.12, +1, "10y_full"),
        (W2A_DIR / "a7_a1a3_pm_early_x_gp_yoy.npy",    0.10, +1, "10y_full"),
    ],
    # L1b: W2A Supply-Tight / FCF / Dividend / Low-Vol Trend Ballast (10y_full)
    "p_w2a_ballast": [
        (W2A_DIR / "a4_sfcf21_div_low_vol.npy",        0.24, +1, "10y_full"),
        (W2A_DIR / "a4_low_vol_fcf_ev.npy",            0.20, +1, "10y_full"),
        (W2A_DIR / "a4_sfcf34_fcf_plus_div_yield.npy", 0.18, +1, "10y_full"),
        (W2A_DIR / "a4_sfcf33_low_pe_fcf_dual.npy",    0.14, +1, "10y_full"),
        (W2A_DIR / "a5_low_vol_uptrend_qual.npy",      0.14, +1, "10y_full"),
        (W2A_DIR / "a4_ebit_proxy_to_ev.npy",          0.10, +1, "10y_full"),
    ],
    # L1c: W2A Inverted-U Sweet Zone & New-Face / Non-Chase Breakout (10y_full)
    "p_w2a_sweet": [
        (W2A_DIR / "a2_phys_vol60_25_45_sweet.npy",    0.26, +1, "10y_full"),
        (W2A_DIR / "a2_phys_fmv_200_1200_inst.npy",    0.22, +1, "10y_full"),
        (W2A_DIR / "a5_fresh_breakout_no_chase.npy",   0.20, +1, "10y_full"),
        (W2A_DIR / "a3_pm_anti_crowd_decay.npy",       0.18, +1, "10y_full"),
        (W2A_DIR / "a2_phys_dual_sweet_anti_overheat.npy", 0.14, +1, "10y_full"),
    ],
    # L2a: W2B 10Y Full-History Neutral Core (B1 Global + B5 Macro-Stock + B6 AntiCrowd + B7 Bell)
    "p_w2b_core10y": [
        (W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy",  0.25, +1, "10y_full"),
        (W2B_DIR / "b7_s69_nl10y_x_r90_lowvol.npy",    0.22, +1, "10y_full"),
        (W2B_DIR / "b5_m77_br_on_x_brk120.npy",        0.16, +1, "10y_full"),
        (W2B_DIR / "b6_s33_lockup_trend_vs_crowd.npy", 0.15, +1, "10y_full"),
        (W2B_DIR / "b6_s01_pm_cnt_3_5_sweet_bell.npy", 0.12, +1, "10y_full"),
        (W2B_DIR / "b1_glb_33_corr60_us_cn.npy",       0.10, +1, "10y_full"),
    ],
    # L2b: W2B 2021+ Alternative Layer (B2 3-Layer Heat + B3 Broker + B4 Concept + B6 Guba; strictly 0.5 pre-2021)
    "p_w2b_alt21": [
        (W2B_DIR / "b2_h65_mainline_bell_x_lowvol.npy", 0.30, +1, "2021_plus_only"),
        (W2B_DIR / "b3_r95_dual_research_quality.npy",  0.28, +1, "2021_plus_only"),
        (W2B_DIR / "b6_s55_gb_quiet_shrink.npy",        0.24, +1, "2021_plus_only"),
        (W2B_DIR / "b4_c44_kpl_real_match_nonjunk.npy", 0.18, +1, "2021_plus_only"),
    ],
    # L3a: Nonlinear Inverted-U Bell Top 10Y (oriented strictly from Step 1 IS sign)
    "p_nl_bell10y": [
        (_nl_file("nl01"), 0.36, -1, "10y_full"),  # 5/6 eras, IS +1.16%, OOS +0.94%
        (_nl_file("nl04"), 0.30, -1, "10y_full"),  # 5/6 eras, IS +1.42%, OOS +0.26%
        (_nl_file("nl24"), 0.18, +1, "10y_full"),  # 10Y trend rel SW2 bell
        (_nl_file("nl29"), 0.16, +1, "10y_full"),  # 10Y dry_amt 5/60 bell
    ],
}

# Step 1 IS-Locked Pair & Triple Synergies (all 10y_full, all 6/6 eras in Step 1!)
S3_SYNERGY_DEFS: list[tuple[str, list[Path], float]] = [
    ("GEOM3", [W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy", W2B_DIR / "b1_glb_54_scis60_sweet_5_25_corr.npy", W2A_DIR / "a6_ev_gp_order_adj.npy"], 0.25),
    ("GEOM3", [W2B_DIR / "b7_s69_nl10y_x_r90_lowvol.npy",   W2B_DIR / "b1_glb_33_corr60_us_cn.npy",          W2B_DIR / "b5_m74_rd029_s2_x_bkt_rs.npy"], 0.22),
    ("GEOM3", [W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy", W2B_DIR / "b1_glb_54_scis60_sweet_5_25_corr.npy", W2A_DIR / "a4_sfcf16_cashcow_composite.npy"], 0.18),
    ("MUL2",  [W2B_DIR / "b7_s69_nl10y_x_r90_lowvol.npy",   W2B_DIR / "b1_glb_33_corr60_us_cn.npy"], 0.15),
    ("ADD2",  [W2A_DIR / "a4_ebit_proxy_to_ev.npy",         W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy"], 0.10),
    ("ADD2",  [W2A_DIR / "a5_low_vol_uptrend_qual.npy",     W2B_DIR / "b1_glb_33_corr60_us_cn.npy"], 0.10),
]


def _rank01_slice(vals: np.ndarray, direction: int = 1) -> np.ndarray:
    """Strictly causal cross-sectional percentile rank on a single day; NaN -> 0.50."""
    out = np.full(len(vals), 0.5, dtype=np.float32)
    fin = np.isfinite(vals)
    k = int(fin.sum())
    if k < 10:
        return out
    sub = vals[fin].astype(np.float64)
    if np.std(sub) <= 1e-10:
        return out
    rk = ((rankdata(sub, method="average") - 0.5) / float(k)).astype(np.float32)
    if direction < 0:
        rk = np.float32(1.0) - rk
    out[fin] = rk
    return out


def build_s3_v4_signal_cache(
    out_parquet: Path,
    cutoff_date: str | None = None,
) -> dict:
    """
    Build strictly causal S3 V4 signal+pillar table on `is_s3_trend_pool` (`cutoff_date` safe!).
    Streams `s3_base_panel` row-groups, runs PIT `KillSwitchEngine(cutoff_date)`,
    and cross-sectionally ranks all 6 neutral V4 domains + Step 1 Synergies strictly per date.
    Peak RSS < 1.0 GB.
    """
    t0 = time.time()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    panel_path = W1_DIR / "s3_base_panel_2016_2026_pit.parquet"
    need_cols = [
        "date", "ticker", "code6", "sw1_name", "sw2_name", "is_tmt",
        "is_liq_2yi", "is_non_st", "is_listed_60d", "is_s3_trend_pool", "has_trade",
        "is_bull_align_20_60_120", "dist_high_120d", "dist_high_250d",
        "neg_inv_scissors", "gm_q_qoq", "top50_pm_cnt", "is_fresh_face_pit", "amt20_yi",
    ]
    pf = pq.ParquetFile(panel_path)
    parts = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=need_cols).to_pandas()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]
        if df.empty:
            del df
            continue
        m_pool = (
            df["is_liq_2yi"].astype(bool)
            & df["is_non_st"].astype(bool)
            & df["is_listed_60d"].astype(bool)
            & df["has_trade"].astype(bool)
            & df["is_s3_trend_pool"].astype(bool)
        )
        if m_pool.any():
            parts.append(df.loc[m_pool].copy())
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    sig = pd.concat(parts, ignore_index=True)
    del parts
    sig["date"] = sig["date"].astype(str)
    sig["ticker"] = sig["ticker"].astype(str)
    sig["code6"] = sig["code6"].astype(str).str.zfill(6)
    sig = sig.sort_values(["date", "ticker"]).reset_index(drop=True)
    gc.collect()

    # Exact L0 score inside `is_bull_align_20_60_120 == True` (100% parity with W567A)
    # AND extended `p_l0_all` across entire `is_s3_trend_pool` (for unaligned Rail B testing)
    def _calc_l0_score(df_sub: pd.DataFrame) -> np.ndarray:
        g = df_sub.groupby("date", sort=False)
        r_dh250 = g["dist_high_250d"].rank(pct=True, na_option="keep").fillna(0.5)
        r_dh120 = g["dist_high_120d"].rank(pct=True, na_option="keep").fillna(0.5)
        r_tr = 0.5 * r_dh250 + 0.5 * r_dh120
        r_inv = g["neg_inv_scissors"].rank(pct=True, na_option="keep").fillna(0.5)
        r_gm = g["gm_q_qoq"].rank(pct=True, na_option="keep").fillna(0.5)
        r_fn = 0.5 * r_inv + 0.5 * r_gm
        pm_cnt = df_sub["top50_pm_cnt"].to_numpy(dtype=np.float32)
        ff = df_sub["is_fresh_face_pit"].to_numpy(dtype=np.float32)
        df_sub = df_sub.assign(_pm=((pm_cnt >= 1.0) & (pm_cnt <= 10.0)).astype(np.float32) + (ff > 0.5).astype(np.float32))
        r_pm = df_sub.groupby("date", sort=False)["_pm"].rank(pct=True).fillna(0.5)
        r_amt = g["amt20_yi"].rank(pct=True, na_option="keep").fillna(0.5)
        return ((r_tr + r_fn + r_pm) / 3.0 + 1e-6 * r_amt).to_numpy(dtype=np.float64)

    p_l0_bull = np.zeros(len(sig), dtype=np.float64)
    m_bull = sig["is_bull_align_20_60_120"].to_numpy(dtype=bool)
    p_l0_bull[m_bull] = _calc_l0_score(sig.loc[m_bull])
    sig["p_l0_bull"] = p_l0_bull
    sig["p_l0_all"] = _calc_l0_score(sig)
    sig["r_amt20"] = sig.groupby("date", sort=False)["amt20_yi"].rank(pct=True, na_option="keep").fillna(0.5).astype(np.float32)

    # Attach PIT KillSwitch flags (50k chunks -> <600 MB RSS)
    eng = ks4.KillSwitchEngine(as_of_cutoff_date=cutoff_date)
    td_l = sig["date"].tolist()
    tk_l = sig["ticker"].tolist()
    n_sig = len(sig)
    ks_full = np.zeros(n_sig, dtype=bool)
    ks_fund = np.zeros(n_sig, dtype=bool)
    ks_hyg4 = np.zeros(n_sig, dtype=bool)
    for s0 in range(0, n_sig, 50_000):
        e0 = min(n_sig, s0 + 50_000)
        kf = eng.evaluate_pairs(td_l[s0:e0], tk_l[s0:e0], mode="full_pit")
        ks_full[s0:e0] = kf["hard_kill"].to_numpy(dtype=bool)
        ks_hyg4[s0:e0] = kf["hard_rules"].apply(
            lambda x: any(r in KS_HYGIENE_4 for r in str(x).split(",") if r)
        ).to_numpy(dtype=bool)
        del kf
        kfd = eng.evaluate_pairs(td_l[s0:e0], tk_l[s0:e0], mode="fundamental_only")
        ks_fund[s0:e0] = kfd["hard_kill"].to_numpy(dtype=bool)
        del kfd
        if (s0 // 50_000) % 4 == 0:
            gc.collect()
    sig["ks_hard_full"] = ks_full
    sig["ks_hard_fund"] = ks_fund
    sig["ks_hygiene_4"] = ks_hyg4
    eng.close()
    del eng, td_l, tk_l, ks_full, ks_fund, ks_hyg4
    gc.collect()

    # Map each `sig` row to factor cache coordinates `(tf, j)` (all W2A/W2B/NL share 2647 x 5828!)
    meta = json.loads((W2A_DIR / "_meta.json").read_text(encoding="utf-8"))
    d_map = {str(d)[:10]: i for i, d in enumerate(meta["dates_ev"])}
    c_map = {str(c).zfill(6): j for j, c in enumerate(meta["codes"])}
    t_max_cache = len(meta["dates_ev"])
    if cutoff_date:
        valid_ev = [i for i, d in enumerate(meta["dates_ev"]) if str(d)[:10] <= cutoff_date]
        t_max_cache = (max(valid_ev) + 1) if valid_ev else 0

    sig_dates_arr = sig["date"].to_numpy(dtype=object)
    sig_c6_arr = sig["code6"].to_numpy(dtype=object)
    tf_arr = np.array([d_map.get(d, -1) for d in sig_dates_arr], dtype=np.int32)
    jf_arr = np.array([c_map.get(c, -1) for c in sig_c6_arr], dtype=np.int32)
    tf_arr = np.where((tf_arr >= 0) & (tf_arr < t_max_cache), tf_arr, -1)

    # Pre-group row indices by date for lightning-fast cross-sectional ranking
    day_groups: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    # sig is sorted by date
    d_chg = np.flatnonzero(sig_dates_arr[1:] != sig_dates_arr[:-1]) + 1
    d_st = np.concatenate([[0], d_chg])
    d_ed = np.concatenate([d_chg, [n_sig]])
    for a, b in zip(d_st, d_ed):
        d_str = str(sig_dates_arr[a])
        t_c = int(tf_arr[a])
        if t_c < 0:
            continue
        rows_slice = np.arange(a, b, dtype=np.int32)
        j_sub = jf_arr[a:b]
        ok_j = j_sub >= 0
        if ok_j.any():
            day_groups.append((d_str, t_c, rows_slice[ok_j], j_sub[ok_j], m_bull[a:b][ok_j]))

    # Helper to compute one factor vector ranked strictly per date (within `is_s3_trend_pool`)
    def _rank_factor_across_days(npy_path: Path, direction: int, scope: str) -> np.ndarray:
        vec = np.full(n_sig, 0.5, dtype=np.float32)
        mm = np.load(npy_path, mmap_mode="r")
        for d_str, t_c, r_idx, j_idx, _ in day_groups:
            if scope != "10y_full" and d_str < "2021-01-04":
                continue
            if t_c >= mm.shape[0]:
                continue
            raw_v = np.asarray(mm[t_c, j_idx], dtype=np.float32)
            vec[r_idx] = _rank01_slice(raw_v, direction=direction)
        del mm
        return vec

    # Build Linear Neutral Domain Pillars
    for p_name, items in S3_PILLAR_DEFS.items():
        acc = np.zeros(n_sig, dtype=np.float32)
        w_sum = 0.0
        for fp, wt, sdir, scope in items:
            assert fp.exists(), f"Missing factor {fp}"
            acc += np.float32(wt) * _rank_factor_across_days(fp, sdir, scope)
            w_sum += wt
        if w_sum > 0:
            acc /= np.float32(w_sum)
        # Re-rank composite within each day so pillar lives smoothly on [0, 1]
        out_p = np.full(n_sig, 0.5, dtype=np.float32)
        for d_str, _, r_idx, _, _ in day_groups:
            if p_name == "p_w2b_alt21" and d_str < "2021-01-04":
                continue
            out_p[r_idx] = _rank01_slice(acc[r_idx], direction=1)
        sig[p_name] = out_p
        del acc, out_p
        gc.collect()

    # Build Step 1 IS-Locked Synergy Pair/Triple Pillar (`p_syn_pair3`, 10y_full)
    syn_acc = np.zeros(n_sig, dtype=np.float32)
    syn_w = 0.0
    for op_nm, paths, wt in S3_SYNERGY_DEFS:
        mms = [np.load(p, mmap_mode="r") for p in paths]
        comp = np.full(n_sig, 0.5, dtype=np.float32)
        for _, t_c, r_idx, j_idx, _ in day_groups:
            if t_c >= mms[0].shape[0]:
                continue
            rks = [_rank01_slice(np.asarray(mm[t_c, j_idx], dtype=np.float32), direction=1) for mm in mms]
            if op_nm == "GEOM3":
                comp[r_idx] = np.cbrt(np.maximum(rks[0] * rks[1] * rks[2], np.float32(0.0)))
            elif op_nm == "MUL2":
                comp[r_idx] = np.sqrt(np.maximum(rks[0] * rks[1], np.float32(0.0)))
            else:
                comp[r_idx] = np.float32(0.5) * (rks[0] + rks[1])
        for mm in mms:
            del mm
        syn_acc += np.float32(wt) * comp
        syn_w += wt
        del comp
        gc.collect()

    syn_acc /= np.float32(max(syn_w, 1e-6))
    out_syn = np.full(n_sig, 0.5, dtype=np.float32)
    for _, _, r_idx, _, _ in day_groups:
        out_syn[r_idx] = _rank01_slice(syn_acc[r_idx], direction=1)
    sig["p_syn_pair3"] = out_syn
    del syn_acc, out_syn
    gc.collect()

    # Build targeted 100% neutral V4 Trend-Breakout, Continuous Crack-Shield & Exact Step-1 Pair/Triple pillars
    sig["p_ath"] = _rank_factor_across_days(W2A_DIR / "a5_dist_ath.npy", 1, "10y_full")
    sig["p_crack_shield"] = _rank_factor_across_days(W2A_DIR / "a3_shield_cont_crack_deduction.npy", 1, "10y_full")

    def _build_unrenorm_synergy(op_kind: str, paths: list[Path]) -> np.ndarray:
        mms = [np.load(p, mmap_mode="r") for p in paths]
        comp = np.full(n_sig, 0.5, dtype=np.float32)
        for _, t_c, r_idx, j_idx, _ in day_groups:
            if t_c >= mms[0].shape[0]:
                continue
            rks = [_rank01_slice(np.asarray(mm[t_c, j_idx], dtype=np.float32), direction=1) for mm in mms]
            if op_kind == "GEOM3":
                comp[r_idx] = np.cbrt(np.maximum(rks[0] * rks[1] * rks[2], np.float32(0.0)))
            elif op_kind == "MUL2":
                comp[r_idx] = np.sqrt(np.maximum(rks[0] * rks[1], np.float32(0.0)))
            else:
                comp[r_idx] = np.float32(0.5) * (rks[0] + rks[1])
        for mm in mms:
            del mm
        return comp

    sig["p_pair_s70_g33"] = _build_unrenorm_synergy("MUL2", [
        W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy",
        W2B_DIR / "b1_glb_33_corr60_us_cn.npy",
    ])
    sig["p_tri_g3a"] = _build_unrenorm_synergy("GEOM3", [
        W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy",
        W2B_DIR / "b1_glb_54_scis60_sweet_5_25_corr.npy",
        W2A_DIR / "a6_ev_gp_order_adj.npy",
    ])
    sig["p_tri_g3b"] = _build_unrenorm_synergy("GEOM3", [
        W2B_DIR / "b7_s69_nl10y_x_r90_lowvol.npy",
        W2B_DIR / "b1_glb_33_corr60_us_cn.npy",
        W2B_DIR / "b5_m74_rd029_s2_x_bkt_rs.npy",
    ])
    sig["p_tri_twp"] = _build_unrenorm_synergy("GEOM3", [
        W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy",
        W2B_DIR / "b1_glb_33_corr60_us_cn.npy",
        W2B_DIR / "b5_m67_wp_pct3y_x_bkt_rs.npy",
    ])
    gc.collect()

    # Keep only slim required columns
    keep_cols = [
        "date", "ticker", "sw1_name", "sw2_name", "is_bull_align_20_60_120", "amt20_yi",
        "ks_hard_full", "ks_hard_fund", "ks_hygiene_4",
        "p_l0_bull", "p_l0_all", "r_amt20",
        "p_w2a_inflect", "p_w2a_ballast", "p_w2a_sweet",
        "p_w2b_core10y", "p_w2b_alt21", "p_nl_bell10y", "p_syn_pair3",
        "p_ath", "p_crack_shield", "p_pair_s70_g33", "p_tri_g3a", "p_tri_g3b", "p_tri_twp",
    ]
    sig[keep_cols].to_parquet(out_parquet, index=False)
    rss = assert_rss_budget(tag="s3_v4_signal_cache")
    info = {
        "cutoff_date": cutoff_date or "FULL",
        "n_rows": int(len(sig)),
        "n_bull_rows": int(m_bull.sum()),
        "n_dates": int(sig["date"].nunique()),
        "max_date": str(sig["date"].max()),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": round(rss, 1),
    }
    print(f"[S3V4SigCache] cutoff={info['cutoff_date']} rows={info['n_rows']} (bull={info['n_bull_rows']}) max_d={info['max_date']} RSS={info['peak_rss_mb']} MB ({info['elapsed_sec']}s)", flush=True)
    return info


def build_by_day_v4(
    sig_df: pd.DataFrame,
    store: S3PanelStore,
    pillar_weights: dict[str, float],
    require_bull_align: bool = True,
    ks_mode: str = "HYGIENE4",
    score_min: float = 0.0,
    alt21_weight: float = 0.0,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Build per-day sorted `(t_id, score)` map from precomputed neutral pillars.
    Pure L0 when `pillar_weights == {'p_l0_bull': 1.0}` and `require_bull_align=True` (100% W567A parity).
    """
    m = np.ones(len(sig_df), dtype=bool)
    if require_bull_align:
        m &= sig_df["is_bull_align_20_60_120"].to_numpy(dtype=bool)
    if ks_mode == "HYGIENE4":
        m &= ~sig_df["ks_hygiene_4"].to_numpy(dtype=bool)
    elif ks_mode == "FULL_PIT":
        m &= ~sig_df["ks_hard_full"].to_numpy(dtype=bool)
    elif ks_mode == "FUND_ONLY":
        m &= ~sig_df["ks_hard_fund"].to_numpy(dtype=bool)

    sub = sig_df.loc[m]
    if sub.empty:
        return {}

    if list(pillar_weights.keys()) == ["p_l0_bull"]:
        sc = sub["p_l0_bull"].to_numpy(dtype=np.float64)
    else:
        acc = np.zeros(len(sub), dtype=np.float64)
        w_tot = np.zeros(len(sub), dtype=np.float64)
        for col, wt in pillar_weights.items():
            if wt <= 0:
                continue
            acc += float(wt) * sub[col].to_numpy(dtype=np.float64)
            w_tot += float(wt)
        if alt21_weight > 0.0:
            is21 = (sub["date"].astype(str) >= "2021-01-04").to_numpy(dtype=bool)
            acc += np.where(is21, float(alt21_weight) * sub["p_w2b_alt21"].to_numpy(dtype=np.float64), 0.0)
            w_tot += np.where(is21, float(alt21_weight), 0.0)
        sc = acc / np.maximum(w_tot, 1e-9) + 1e-6 * sub["r_amt20"].to_numpy(dtype=np.float64)

    if score_min > 0.0:
        keep_sc = sc >= float(score_min)
        sub = sub.iloc[keep_sc]
        sc = sc[keep_sc]
        if sub.empty:
            return {}

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    d_idx_s = sub["date"].map(store.date_to_idx)
    valid = d_idx_s.notna().to_numpy()
    d_arr = d_idx_s[valid].to_numpy(dtype=np.int32)
    t_arr = sub["ticker"].iloc[valid].map(tkr_to_tid).fillna(-1).to_numpy(dtype=np.int32)
    s_arr = sc[valid]

    ok_t = t_arr >= 0
    d_arr, t_arr, s_arr = d_arr[ok_t], t_arr[ok_t], s_arr[ok_t]
    if len(d_arr) == 0:
        return {}
    order = np.lexsort((t_arr, -s_arr, d_arr))
    d_arr, t_arr, s_arr = d_arr[order], t_arr[order], s_arr[order]

    by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    chg = np.flatnonzero(d_arr[1:] != d_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(d_arr)]])
    for a, b in zip(starts, ends):
        by_day[int(d_arr[a])] = (t_arr[a:b], s_arr[a:b])
    return by_day


def build_daily_nav_v4_exact(
    store: S3PanelStore,
    legs_df: pd.DataFrame,
    one_way_bps: float = 30.0,
) -> pd.DataFrame:
    """
    Exact daily MTM NAV aligned bit-for-bit with `v4_universal_double_audit.build_daily_mtm_series`:
    deducts `buy_cost = (bps - 5)/20000` at entry open and `sell_cost = (bps + 5)/20000` at exit,
    and normalizes overflow allocations > 1.001. Achieves <= 1e-4 recon diff in Gatekeeper G9 & UDA.
    """
    dates = store.dates_ev
    n_t = store.n_dates
    daily_pnl = np.zeros(n_t, dtype=np.float64)
    daily_alloc = np.zeros(n_t, dtype=np.float64)
    if legs_df.empty:
        return pd.DataFrame({"date": dates, "ret": daily_pnl, "nav": np.ones(n_t), "exposure": daily_alloc})

    bps_i = int(round(one_way_bps))
    if bps_i == 30:
        bc, sc = 0.00125, 0.00175
    elif bps_i == 50:
        bc, sc = 0.00225, 0.00275
    elif bps_i == 80:
        bc, sc = 0.00375, 0.00425
    else:
        bc, sc = (one_way_bps - 5.0) / 20000.0, (one_way_bps + 5.0) / 20000.0

    d_to_i = store.date_to_idx
    adj_open_c = store.cols["adj_open"]
    adj_close_c = store.cols["adj_close"]

    for row in legs_df.itertuples(index=False):
        tkr = str(row.ticker)
        sl = store.ticker_slices.get(tkr)
        if sl is None:
            continue
        s_r, e_r = sl
        di_e = d_to_i.get(str(row.entry_date), -1)
        di_x = d_to_i.get(str(row.exit_date), -1)
        if di_e < 0 or di_x < di_e:
            continue
        r0 = _find_next_bar(store, s_r, e_r, di_e)
        r1 = _find_next_bar(store, s_r, e_r, di_x)
        if r0 < 0 or r1 < 0:
            continue
        af = float(row.alloc_frac)
        if af <= 0:
            continue
        entry_px = float(adj_open_c[r0]) * (1.0 + bc)
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue
        is_eod = str(row.reason) in ("EOD_OPEN", "DELIST_END")

        if r0 == r1:
            px_end = float(adj_close_c[r1]) * (1.0 - sc)
            daily_pnl[di_e] += af * (px_end / entry_px - 1.0)
            daily_alloc[di_e] += af
            continue

        c0 = float(adj_close_c[r0])
        daily_pnl[di_e] += af * (c0 / entry_px - 1.0)
        daily_alloc[di_e] += af
        prev_val = c0
        for rr in range(r0 + 1, r1):
            di = int(store.d_idx[rr])
            cc = float(adj_close_c[rr])
            daily_pnl[di] += af * (cc / prev_val - 1.0)
            daily_alloc[di] += af
            prev_val = cc
        di_end = int(store.d_idx[r1])
        ex_base = float(adj_close_c[r1]) if is_eod else float(adj_open_c[r1])
        ex_px = ex_base * (1.0 - sc)
        daily_pnl[di_end] += af * (ex_px / prev_val - 1.0)
        daily_alloc[di_end] += af

    scale = np.where(daily_alloc > 1.001, 1.0 / np.maximum(daily_alloc, 1.0), 1.0)
    daily_ret = daily_pnl * scale
    return pd.DataFrame({
        "date": dates,
        "ret": daily_ret,
        "nav": np.cumprod(1.0 + daily_ret),
        "exposure": np.minimum(daily_alloc, 1.0),
    })


def simulate_s3_v4(
    store: S3PanelStore,
    by_day: dict[int, tuple[np.ndarray, np.ndarray]],
    policy: wc.SimPolicy,
    max_t: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Runs `wc.simulate_s3_portfolio` (with optional `max_t` truncation for Walk-Forward)
    and attaches exact `v4_universal_double_audit`-aligned MTM daily NAV.
    """
    cfg = policy.e6_cfg if policy.e6_cfg is not None else E6Config(max_hold_days=120, enable_ma60_floor=False)
    if max_t is not None and max_t < store.n_dates:
        # Lightweight store slice view for causal Walk-Forward inside yr - 1
        orig_n = store.n_dates
        orig_dates = store.dates_ev
        try:
            store.n_dates = max_t
            store.dates_ev = orig_dates[:max_t]
            legs_df, diags_df, _ = wc.simulate_s3_portfolio(store, by_day, policy)
        finally:
            store.n_dates = orig_n
            store.dates_ev = orig_dates
        nav_df = build_daily_nav_v4_exact(store, legs_df, one_way_bps=cfg.one_way_bps)
        nav_df = nav_df.iloc[:max_t].copy()
        nav_df["nav"] = np.cumprod(1.0 + nav_df["ret"].to_numpy(np.float64))
        return legs_df, diags_df, nav_df

    legs_df, diags_df, _ = wc.simulate_s3_portfolio(store, by_day, policy)
    nav_df = build_daily_nav_v4_exact(store, legs_df, one_way_bps=cfg.one_way_bps)
    return legs_df, diags_df, nav_df


def blend_dual_rail_v4(
    legs_a: pd.DataFrame,
    diags_a: pd.DataFrame,
    nav_a: pd.DataFrame,
    legs_b: pd.DataFrame,
    diags_b: pd.DataFrame,
    nav_b: pd.DataFrame,
    w_a: float,
    config_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Combine two independent S3 rails (e.g. Growth MainTrend Rail A + Supply-Tight/FCF Ballast Rail B)
    with capital weights `w_a` and `1 - w_a`, disjoint parent_trade_id, and exact blended daily NAV.
    """
    w_b = 1.0 - float(w_a)
    la = legs_a.copy()
    lb = legs_b.copy()
    da = diags_a.copy()
    db = diags_b.copy()

    if not la.empty:
        la["config_id"] = config_id
        la["rail"] = "RAIL_A_GROWTH"
        la["alloc_frac"] = la["alloc_frac"].astype(np.float64) * float(w_a)
    if not lb.empty:
        lb["config_id"] = config_id
        lb["rail"] = "RAIL_B_BALLAST"
        lb["parent_trade_id"] = lb["parent_trade_id"].astype(np.int64) + 100_000
        lb["alloc_frac"] = lb["alloc_frac"].astype(np.float64) * w_b
    legs = pd.concat([la, lb], ignore_index=True)
    if not legs.empty:
        legs = legs.sort_values(["entry_date", "exit_date", "ticker", "parent_trade_id"]).reset_index(drop=True)

    if not da.empty:
        da["rail"] = "RAIL_A_GROWTH"
    if not db.empty:
        db["rail"] = "RAIL_B_BALLAST"
        db["parent_trade_id"] = db["parent_trade_id"].astype(np.int64) + 100_000
    diags = pd.concat([da, db], ignore_index=True)

    r_blend = float(w_a) * nav_a["ret"].to_numpy(np.float64) + w_b * nav_b["ret"].to_numpy(np.float64)
    exp_blend = float(w_a) * nav_a["exposure"].to_numpy(np.float64) + w_b * nav_b["exposure"].to_numpy(np.float64)
    nav_df = pd.DataFrame({
        "date": nav_a["date"].to_numpy(),
        "ret": r_blend,
        "nav": np.cumprod(1.0 + r_blend),
        "exposure": exp_blend,
    })
    return legs, diags, nav_df


def reprice_legs_80bps(legs_df: pd.DataFrame) -> pd.DataFrame:
    if legs_df.empty:
        return legs_df.copy()
    sub = legs_df.copy()
    sub["ret"] = (sub["exit_px"].to_numpy(np.float64) / sub["entry_px"].to_numpy(np.float64)) * (1.0 - 0.0080) - 1.0
    return sub


def evaluate_s3_v4_full(
    store: S3PanelStore,
    legs30: pd.DataFrame,
    diags30: pd.DataFrame,
    nav30: pd.DataFrame,
    csi_ret: np.ndarray,
    config_id: str,
    group_tag: str,
    legs80: pd.DataFrame | None = None,
    nav80: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Comprehensive D15 + 6-Era + 4/8/10 + 4-Bear + 80bps + ex_top2 + Hold/SellFly evaluation."""
    dates = store.dates_ev.astype(str)
    r30 = nav30["ret"].to_numpy(np.float64)
    exp = nav30["exposure"].to_numpy(np.float64)

    if nav80 is None:
        l80 = reprice_legs_80bps(legs30)
        nav80 = build_daily_nav_v4_exact(store, l80, one_way_bps=80.0)
    r80 = nav80["ret"].to_numpy(np.float64)

    if legs30.empty:
        ex2_10y_cagr = ex2_10y_ex = ex2_oos_cagr = ex2_oos_ex = 0.0
        sell_fly_60 = 0.0
        w4810 = 0.0
    else:
        contrib = legs30.assign(wr=legs30["alloc_frac"] * legs30["ret"]).groupby("ticker")["wr"].sum().sort_values(ascending=False)
        top2 = contrib.head(2).index.tolist()
        sub_ex2 = legs30[~legs30["ticker"].isin(top2)].copy()
        nav_ex2 = build_daily_nav_v4_exact(store, sub_ex2, one_way_bps=30.0)
        r_ex2 = nav_ex2["ret"].to_numpy(np.float64)
        wx10 = wc._window_stats(dates, r_ex2, csi_ret, exp, "2016-01-01", "2026-12-31")
        wxoo = wc._window_stats(dates, r_ex2, csi_ret, exp, "2024-01-01", "2026-12-31")
        ex2_10y_cagr, ex2_10y_ex = wx10["cagr_pct"], wx10["excess_cagr_pct"]
        ex2_oos_cagr, ex2_oos_ex = wxoo["cagr_pct"], wxoo["excess_cagr_pct"]

        em = pd.to_datetime(legs30["entry_date"]).dt.month
        sub_4810 = legs30[em.isin([4, 8, 10])]
        w4810 = round(float((sub_4810["ret"] > 0).mean() * 100.0), 1) if not sub_4810.empty else 0.0

        ac_col = store.cols["adj_close"]
        d_to_i = store.date_to_idx
        fly60 = eval60 = 0
        for row in legs30.itertuples(index=False):
            if str(row.reason) in ("EOD_OPEN", "DELIST_END", "VOLUNTARY_SWAP"):
                continue
            sl = store.ticker_slices.get(str(row.ticker))
            if sl is None:
                continue
            di_x = d_to_i.get(str(row.exit_date), -1)
            if di_x < 0:
                continue
            rx = _find_next_bar(store, sl[0], sl[1], di_x)
            if rx < 0:
                continue
            ex_px = float(row.exit_px)
            if ex_px > 0 and np.isfinite(ex_px) and (rx + 60 < sl[1]):
                eval60 += 1
                if float(np.max(ac_col[rx + 1 : rx + 61]) / ex_px - 1.0) >= 0.30:
                    fly60 += 1
        sell_fly_60 = round(fly60 / max(eval60, 1) * 100.0, 2)

    w10 = wc._window_stats(dates, r30, csi_ret, exp, "2016-01-01", "2026-12-31")
    wis = wc._window_stats(dates, r30, csi_ret, exp, "2016-01-01", "2023-12-31")
    wo24 = wc._window_stats(dates, r30, csi_ret, exp, "2024-01-01", "2026-12-31")
    wo25 = wc._window_stats(dates, r30, csi_ret, exp, "2025-01-01", "2026-12-31")
    w80_10 = wc._window_stats(dates, r80, csi_ret, exp, "2016-01-01", "2026-12-31")
    w80_is = wc._window_stats(dates, r80, csi_ret, exp, "2016-01-01", "2023-12-31")
    w80_o24 = wc._window_stats(dates, r80, csi_ret, exp, "2024-01-01", "2026-12-31")

    # 6 historical eras excess vs CSI300
    era_exs: dict[str, float] = {}
    era_rets: dict[str, float] = {}
    era_pos_cnt = 0
    for ename, d0, d1 in SIX_ERAS:
        we = wc._window_stats(dates, r30, csi_ret, exp, d0, d1)
        era_exs[ename] = we["excess_ret_pct"]
        era_rets[ename] = we["ret_pct"]
        if we["excess_ret_pct"] > 0.0:
            era_pos_cnt += 1

    # Positive annual excess count across 11 calendar years (2016..2026)
    yr_pos_cnt = 0
    for y in range(2016, 2027):
        wy = wc._window_stats(dates, r30, csi_ret, exp, f"{y}-01-01", f"{y}-12-31")
        if wy["excess_ret_pct"] > 0.0:
            yr_pos_cnt += 1

    b1 = wc._window_stats(dates, r30, csi_ret, exp, "2018-01-02", "2018-12-28")
    b2 = wc._window_stats(dates, r30, csi_ret, exp, "2022-01-04", "2022-12-30")
    b3 = wc._window_stats(dates, r30, csi_ret, exp, "2023-07-03", "2024-06-28")
    b4 = wc._window_stats(dates, r30, csi_ret, exp, "2026-09-01", "2026-12-31")

    n_par = int(len(diags30)) if not diags30.empty else 0
    wr = round(float((diags30["blended_ret"] > 0).mean() * 100.0), 2) if n_par else 0.0
    mret = round(float(diags30["blended_ret"].mean() * 100.0), 2) if n_par else 0.0
    hmed = float(diags30["hold_days"].median()) if n_par else 0.0
    tmt_sh = round(float(legs30["sw1"].isin({"电子", "计算机", "通信", "传媒"}).mean() * 100.0), 1) if not legs30.empty else 0.0
    retent_80 = round(w80_10["ret_pct"] / max(w10["ret_pct"], 1e-6) * 100.0, 1) if w10["ret_pct"] > 0 else 0.0

    return {
        "group": group_tag,
        "config_id": config_id,
        "n_parent": n_par,
        "n_legs": int(len(legs30)),
        "wr_pct": wr,
        "w4810_wr_pct": w4810,
        "mean_ret_pct": mret,
        "hold_med": hmed,
        "sell_fly_60d_pct": sell_fly_60,
        "tmt_share_pct": tmt_sh,
        "is_cagr": wis["cagr_pct"],
        "is_ex_cagr": wis["excess_cagr_pct"],
        "is_mdd": wis["mdd_pct"],
        "is_calmar": wis["calmar"],
        "oos24_cagr": wo24["cagr_pct"],
        "oos24_ex_cagr": wo24["excess_cagr_pct"],
        "oos24_mdd": wo24["mdd_pct"],
        "oos24_calmar": wo24["calmar"],
        "oos25_cagr": wo25["cagr_pct"],
        "oos25_ex_cagr": wo25["excess_cagr_pct"],
        "oos25_mdd": wo25["mdd_pct"],
        "oos25_calmar": wo25["calmar"],
        "y10_ret": w10["ret_pct"],
        "y10_cagr": w10["cagr_pct"],
        "y10_ex_cagr": w10["excess_cagr_pct"],
        "y10_mdd": w10["mdd_pct"],
        "y10_calmar": w10["calmar"],
        "y10_sharpe": w10["sharpe"],
        "avg_exp_pct": w10["avg_exp_pct"],
        "bps80_10y_cagr": w80_10["cagr_pct"],
        "bps80_is_cagr": w80_is["cagr_pct"],
        "bps80_oos24_cagr": w80_o24["cagr_pct"],
        "bps80_retent_pct": retent_80,
        "ex_top2_10y_cagr": ex2_10y_cagr,
        "ex_top2_oos24_cagr": ex2_oos_cagr,
        "era6_beat_csi_cnt": era_pos_cnt,
        "yr11_beat_csi_cnt": yr_pos_cnt,
        "era1_1617_ex": era_exs["Era1_16_17"],
        "era2_1920_ex": era_exs["Era2_19_20"],
        "era3_21_ex": era_exs["Era3_21"],
        "era4_22_ex": era_exs["Era4_22"],
        "era5_23_ex": era_exs["Era5_23"],
        "era6_2426_ex": era_exs["Era6_24_26"],
        "b18_ret": b1["ret_pct"],
        "b22_ret": b2["ret_pct"],
        "b23_24_ret": b3["ret_pct"],
        "b26q4_ret": b4["ret_pct"],
    }


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Build S3 V4 Neutral Signal+Pillar Cache")
    ap.add_argument("--out-parquet", type=Path, required=True)
    ap.add_argument("--cutoff-date", type=str, default=None)
    args = ap.parse_args()
    build_s3_v4_signal_cache(args.out_parquet, cutoff_date=args.cutoff_date)


if __name__ == "__main__":
    _cli()
