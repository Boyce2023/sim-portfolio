#!/usr/bin/env python3
"""Shared causal utilities for Stage 4A S1 x S2 factor meeting."""
from __future__ import annotations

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
except Exception:  # pragma: no cover
    _pa = None

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery")
OUT_DIR = BASE / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting"

S1_SEAL_DIR = BASE / "s1_policy_bottom/s1_v41_double_audit_final"
S1_SUPP_DIR = BASE / "s1_policy_bottom/s1_supp_pair_triple_and_weekly1000"
S1_V4_DIR = BASE / "s1_policy_bottom/s1_v4_final_seal"
S1_CD_DIR = BASE / "s1_policy_bottom/a2_crossdomain_master"
S1_W2A_CACHE = BASE / "s1_policy_bottom/_cache/w2a_top60_factors"
S1_W2B_CACHE = BASE / "s1_policy_bottom/_cache/w2b_top60_factors"
W1B_POL_PQ = BASE / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"

S2_SEAL_DIR = BASE / "s2_subbeta_rotation/s2_v4_final_seal"
S2_FR_DIR = BASE / "s2_subbeta_rotation/a2_w2_frontier"
S2_PILLAR_DIR = S2_SEAL_DIR / "_cache_pillars_v4"
S2_W2A_CACHE = BASE / "s2_subbeta_rotation/_cache/w2a_top60_factors"
S2_W2B_CACHE = BASE / "s2_subbeta_rotation/_cache/w2b_top60_factors"
S2_AUDIT_CSV = S2_SEAL_DIR / "s2_150_factor_neutrality_audit.csv"
W1A_SW_PQ = BASE / "s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
SHARED_AUDIT_DIR = BASE / "shared_audit_engine"

WEIGHT_GRID = (0.10, 0.15, 0.20, 0.25, 0.30)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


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


def cs_rank01_matrix(mat: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Apply causal cs_rank01_row across all T dates (row[t] uses ONLY [t, :])."""
    T, N = mat.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        vm = valid_mask[t] if valid_mask is not None else None
        out[t] = cs_rank01_row(mat[t], vm)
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
    sw2_rank = np.full((T, M), 999, dtype=np.int16)
    sw2_comp = np.full((T, M), np.nan, dtype=np.float32)
    wts = (
        ("desoe_strength_20d", 0.35),
        ("ex_top3_ew_ret_20d", 0.25),
        ("pct_above_ma20", 0.20),
        ("ind_amt_share_surge_5v60", 0.20),
    )

    for t in range(T):
        # Use industries that exist on date t (require at least desoe + ex_top3 finite)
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
        sw2_comp[t, cidx] = cvals.astype(np.float32)
        # 1 = highest prosperity
        order = np.argsort(-cvals, kind="mergesort")
        ranks = np.empty(len(cidx), dtype=np.int16)
        ranks[order] = np.arange(1, len(cidx) + 1, dtype=np.int16)
        sw2_rank[t, cidx] = ranks
        rk01_final = 1.0 - (ranks.astype(np.float32) - 1.0) / float(len(cidx) - 1)
        prosp_01[t, cidx] = rk01_final

    return {
        "prosp_01": prosp_01,
        "sw2_rank": sw2_rank,
        "sw2_comp": sw2_comp,
        "desoe_20d": feats["desoe_strength_20d"],
        "ex3_ret20": feats["ex_top3_ew_ret_20d"],
    }


def save_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))
