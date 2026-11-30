#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared causal utilities for Stage 4B S3 x S1/S2 Cross-Strategy Factor Meeting."""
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
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

try:
    import pyarrow as _pa
    _pa.set_cpu_count(1)
    _pa.set_io_thread_count(1)
    _pa.set_memory_pool(_pa.system_memory_pool())
except Exception:
    _pa = None

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
OUT_DIR = REFINERY / "stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting"
STAGE4A_DIR = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting"
SHARED_AUDIT_DIR = REFINERY / "shared_audit_engine"

S3_ROOT = REFINERY / "s3_maintrend_leader"
S3_SEAL_DIR = S3_ROOT / "s3_v4_final_seal"
S3_W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
S3_W567A_DIR = S3_ROOT / "w567a_entry_exit_macro_grid"
S3_A2_DIR = S3_ROOT / "a2_s3_frontier_challenger"
S3_W2A_CACHE = S3_ROOT / "_cache/w2a_top60_factors"
S3_W2B_CACHE = S3_ROOT / "_cache/w2b_top60_factors"

S1_SEAL_DIR = REFINERY / "s1_policy_bottom/s1_v41_double_audit_final"
S1_SUPP_DIR = REFINERY / "s1_policy_bottom/s1_supp_pair_triple_and_weekly1000"
S1_V4_DIR = REFINERY / "s1_policy_bottom/s1_v4_final_seal"
S1_CD_DIR = REFINERY / "s1_policy_bottom/a2_crossdomain_master"
W1B_POL_PQ = REFINERY / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
S1_ON_S2_CACHE = STAGE4A_DIR / "_cache_tmp_s1_f16"

S2_SEAL_DIR = REFINERY / "s2_subbeta_rotation/s2_v4_final_seal"
S2_FR_DIR = REFINERY / "s2_subbeta_rotation/a2_w2_frontier"
S2_PILLAR_DIR = S2_SEAL_DIR / "_cache_pillars_v4"
S2_W2A_CACHE = REFINERY / "s2_subbeta_rotation/_cache/w2a_top60_factors"
W1A_SW_PQ = REFINERY / "s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"


def rss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0), 1)


def save_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def cs_rank01_row(row: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Strictly causal cross-sectional rank in [-0.5, +0.5]; 0.0 for NaN/invalid."""
    out = np.zeros(len(row), dtype=np.float32)
    m = np.isfinite(row)
    if valid_mask is not None:
        m = m & valid_mask
    idx = np.flatnonzero(m)
    k = len(idx)
    if k < 5:
        return out
    rk = rankdata(row[idx].astype(np.float64), method="average")
    out[idx] = ((rk - 1.0) / float(k - 1) - 0.5).astype(np.float32)
    return out


def rank01_unit_slice(vals: np.ndarray, direction: int = 1) -> np.ndarray:
    """Strictly causal cross-sectional percentile rank in [0, 1] on a single date; NaN -> 0.50."""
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


def build_sw2_prosperity_panel(
    dates: Iterable[str],
    sw2_names: list[str],
    cutoff_date: str | None = None,
) -> dict[str, np.ndarray]:
    """
    Build strictly causal (T, M) SW2 industry prosperity ranks from S2 W1A panel.
    100% 10Y-full columns: desoe_strength_20d, ex_top3_ew_ret_20d,
    pct_above_ma20, ind_amt_share_surge_5v60.
    """
    date_list = [str(d)[:10] for d in dates]
    T = len(date_list)
    M = len(sw2_names)
    d2i = {d: i for i, d in enumerate(date_list)}
    s2i = {s: j for j, s in enumerate(sw2_names)}

    cols = [
        "trade_date", "layer", "ind_name",
        "desoe_strength_20d", "ex_top3_ew_ret_20d",
        "pct_above_ma20", "ind_amt_share_surge_5v60",
    ]
    df = pd.read_parquet(W1A_SW_PQ, columns=cols, filters=[("layer", "==", "SW2")])
    df["td"] = df["trade_date"].astype(str).str[:10]
    if cutoff_date:
        df = df[df["td"] <= str(cutoff_date)]
    df["ti"] = df["td"].map(d2i)
    df["si"] = df["ind_name"].map(s2i)
    df = df[df["ti"].notna() & df["si"].notna()]

    ti = df["ti"].astype(np.int32).to_numpy()
    si = df["si"].astype(np.int32).to_numpy()
    feats = {}
    for col_nm in ("desoe_strength_20d", "ex_top3_ew_ret_20d", "pct_above_ma20", "ind_amt_share_surge_5v60"):
        arr = np.full((T, M), np.nan, dtype=np.float32)
        arr[ti, si] = df[col_nm].to_numpy(dtype=np.float32)
        feats[col_nm] = arr
    del df, ti, si
    gc.collect()
    if _pa is not None:
        _pa.default_memory_pool().release_unused()

    prosp_01 = np.full((T, M), np.nan, dtype=np.float32)
    wts = (
        ("desoe_strength_20d", 0.35),
        ("ex_top3_ew_ret_20d", 0.25),
        ("pct_above_ma20", 0.20),
        ("ind_amt_share_surge_5v60", 0.20),
    )

    for t in range(T):
        valid = np.isfinite(feats["desoe_strength_20d"][t]) & np.isfinite(feats["ex_top3_ew_ret_20d"][t])
        vidx = np.flatnonzero(valid)
        if len(vidx) < 5:
            continue
        sc = np.zeros(len(vidx), dtype=np.float64)
        wsum = np.zeros(len(vidx), dtype=np.float64)
        for c_nm, w in wts:
            vals = feats[c_nm][t, vidx]
            fin = np.isfinite(vals)
            if fin.sum() >= 5:
                rk = rankdata(vals[fin].astype(np.float64), method="average")
                rk01 = (rk - 1.0) / float(fin.sum() - 1)
                sc[fin] += w * rk01
                wsum[fin] += w
        ok = wsum > 0
        comp = np.where(ok, sc / np.maximum(wsum, 1e-9), np.nan)
        fin_c = np.isfinite(comp)
        if fin_c.sum() < 5:
            continue
        cidx = vidx[fin_c]
        cvals = comp[fin_c]
        order = np.argsort(-cvals, kind="mergesort")
        ranks = np.empty(len(cidx), dtype=np.int16)
        ranks[order] = np.arange(1, len(cidx) + 1, dtype=np.int16)
        rk01_final = 1.0 - (ranks.astype(np.float32) - 1.0) / float(len(cidx) - 1)
        prosp_01[t, cidx] = rk01_final

    return {"prosp_01": prosp_01}


def build_pol_pulse_vectors(dates: Iterable[str], cutoff_date: str | None = None) -> dict[str, np.ndarray]:
    """
    Build strictly causal S1 policy pulse windows aligned to `dates`:
      - pol_win20 / pol_win40: rolling 20d/40d window from `pol_d0 = (v3_eod >= 60.0) | F6_16`
      - f616_win20 / f616_win40: rolling 20d/40d window from exact `Ladder_S1_F616 = S1_EOD_ge60_causal | F6_16`
    """
    w1b = pd.read_parquet(
        W1B_POL_PQ,
        columns=[
            "date", "v3_score_eod", "w1b_v3_max5_eod_or_live", "w1b_bench_dd60_min5d",
            "w1b_amt_ratio20", "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d",
        ],
    )
    w1b["d"] = w1b["date"].astype(str).str[:10]
    if cutoff_date:
        w1b = w1b[w1b["d"] <= str(cutoff_date)].copy()
    date_df = pd.DataFrame({"d": [str(d)[:10] for d in dates]})
    m = date_df.merge(w1b, on="d", how="left")
    v3e = m["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
    v3m5 = m["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
    dd60m5 = m["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
    amtr20 = m["w1b_amt_ratio20"].fillna(1.0).to_numpy(np.float64)
    cl10 = m["pos_cluster_causal_10d"].fillna(0.0).to_numpy(np.float64)
    hr5 = m["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy(np.float64)

    f6_16 = (dd60m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3m5 >= 65.0))
    pol_d0 = (v3e >= 60.0) | f6_16

    s1_raw = v3e >= 60.0
    s1_mask = np.zeros(len(v3e), dtype=bool)
    last_s1 = -999
    for i in np.flatnonzero(s1_raw):
        if i - last_s1 >= 20:
            s1_mask[i] = True
            last_s1 = int(i)
    ladder_f616 = s1_mask | f6_16

    return {
        "pol_d0": pol_d0,
        "pol_win20": pd.Series(pol_d0.astype(np.int8)).rolling(20, min_periods=1).max().to_numpy(bool),
        "pol_win40": pd.Series(pol_d0.astype(np.int8)).rolling(40, min_periods=1).max().to_numpy(bool),
        "ladder_f616": ladder_f616,
        "f616_win20": pd.Series(ladder_f616.astype(np.int8)).rolling(20, min_periods=1).max().to_numpy(bool),
        "f616_win40": pd.Series(ladder_f616.astype(np.int8)).rolling(40, min_periods=1).max().to_numpy(bool),
    }


S3_B1_B2_FACTOR_DEFS: dict[str, list[tuple[str, float]]] = {
    "S3_W2A_NEWFACE": [
        ("a3_shield_cont_crack_deduction", 0.40),
        ("a3_pm_anti_crowd_decay", 0.30),
        ("a1_pre_anti_decel_health", 0.30),
    ],
    "S3_W2A_SFCF": [
        ("a4_sfcf21_div_low_vol", 0.25),
        ("a4_sfcf34_fcf_plus_div_yield", 0.25),
        ("a4_sfcf33_low_pe_fcf_dual", 0.25),
        ("a4_low_vol_fcf_ev", 0.25),
    ],
    "S3_W2A_CRACK_SHIELD": [("a3_shield_cont_crack_deduction", 1.0)],
    "S3_W2A_DIST_ATH": [("a5_dist_ath", 1.0)],
    "S3_W2A_SFCF21": [("a4_sfcf21_div_low_vol", 1.0)],
    "S3_W2A_EV_GP_ORD": [("a6_ev_gp_order_adj", 1.0)],
    "S3_W2A_MASTER": [
        ("a3_shield_cont_crack_deduction", 0.25),
        ("a3_pm_anti_crowd_decay", 0.15),
        ("a4_sfcf21_div_low_vol", 0.20),
        ("a4_sfcf33_low_pe_fcf_dual", 0.15),
        ("a5_dist_ath", 0.15),
        ("a6_ev_gp_order_adj", 0.10),
    ],
}
