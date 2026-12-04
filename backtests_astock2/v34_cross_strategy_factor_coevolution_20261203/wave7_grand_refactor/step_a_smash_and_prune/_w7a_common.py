#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_common.py — Unified hub, D15 metrics, queue builders & zero-leakage guards for Wave 7A."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
COEV_DIR = WORK_DIR.parent.parent
SIM_DIR = COEV_DIR.parent.parent
STOCK_PQ = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
TABLE2_PQ = SIM_DIR / "data/feature_store/mainline_reflexivity_pit.parquet"

W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W4B_DIR = COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity"
W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"
W6A_DIR = COEV_DIR / "wave6a_greenfield_spiral_swing"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(COEV_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR), str(W4A_DIR), str(W4B_DIR), str(W5_DIR), str(W6A_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
ANCHORS = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]
FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})

def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)

def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)

def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)

def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS]
    assert not bad, f"FORBIDDEN fwd_* columns present: {bad}"

def load_unified_hub(cutoff: str = "2026-12-02") -> tuple[dict[str, Any], dict[str, Any]]:
    import w3b_engine as eng
    from _wave6b_merge_helper import extend_hub_for_tickers
    hub, siphon = eng.load_w3b_hub_and_siphon(cutoff)
    req: set[str] = set()
    p6b_iv = W6B_DIR / ("_cache/pool_trunc2024.parquet" if cutoff <= "2024-12-31" else "_cache/pool_isval.parquet")
    if p6b_iv.exists():
        req.update(pd.read_parquet(p6b_iv, columns=["ticker"])["ticker"].astype(str).unique())
    p6b_vl = W6B_DIR / "_cache/pool_vault.parquet"
    if cutoff > "2025-06-30" and p6b_vl.exists():
        req.update(pd.read_parquet(p6b_vl, columns=["ticker"])["ticker"].astype(str).unique())
    p6a_p = W6A_DIR / ("_cache/pool_w6_full.parquet" if cutoff > "2025-06-30" else "_cache/pool_w6_isval.parquet")
    if p6a_p.exists():
        d6a = pd.read_parquet(p6a_p, columns=["date", "code6"])
        d6a = d6a[d6a["date"].astype(str) <= cutoff]
        for c in d6a["code6"].astype(str).str.zfill(6).unique():
            if c not in hub["c2m"]:
                suf = "SH" if c.startswith(("6", "9")) else "SZ"
                req.add(f"{c}.{suf}")
    hub = extend_hub_for_tickers(hub, sorted(req))
    gc.collect()
    return hub, siphon

def calc_csi300_excess(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> float:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0.0
    pm = float(np.prod(1.0 + res["daily_ret"][idx]))
    c300 = res["c300"]
    i0 = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0], 1e-9)) if len(c300) else 1.0
    return round(((pm - 1.0) - (cm - 1.0)) * 100.0, 2)

def slice_d15_metrics(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    import wave3_unified_engine as w3e
    m = w3e.slice_7metrics(res, lo, hi, exclude_924=exclude_924)
    m["csi300_excess_pct"] = calc_csi300_excess(res, lo, hi, exclude_924=exclude_924)
    return m

def compute_6bin_mono(scores: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    sc = np.asarray(scores, dtype=np.float64)
    rt = np.asarray(rets, dtype=np.float64)
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    bins = [("<50", -1e9, 50.0), ("50-60", 50.0, 60.0), ("60-70", 60.0, 70.0),
            ("70-80", 70.0, 80.0), ("80-90", 80.0, 90.0), (">=90", 90.0, 1e9)]
    b_res, means, xs = {}, [], []
    for i, (nm, lo, hi) in enumerate(bins):
        m = (sc >= lo) & (sc < hi)
        if m.sum() >= 3:
            mn = round(float(np.mean(rt[m]) * 100.0), 3)
            wr = round(float(np.mean(rt[m] > 0) * 100.0), 2)
            b_res[nm] = {"n": int(m.sum()), "mean_pct": mn, "wr_pct": wr}
            means.append(mn); xs.append(i)
        else:
            b_res[nm] = {"n": int(m.sum()), "mean_pct": None, "wr_pct": None}
    sp = float(spearmanr(xs, means).statistic) if len(means) >= 3 else 0.0
    row_sp = float(spearmanr(sc, rt).statistic) if len(sc) >= 10 else 0.0
    return {"spearman": round(sp, 4) if np.isfinite(sp) else 0.0,
            "row_spearman": round(row_sp, 4) if np.isfinite(row_sp) else 0.0, "bins": b_res}
