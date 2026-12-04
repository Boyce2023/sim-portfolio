#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w8b_common.py — Shared paths, constants, low-RSS hub helpers, and D15/Five-Gate evaluators for Wave 8B."""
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
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

W8B_DIR = Path(__file__).resolve().parent
CACHE_DIR = W8B_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

COEV_DIR = W8B_DIR.parent.parent
SIM_DIR = COEV_DIR.parent.parent
DATA_DIR = SIM_DIR / "data"

W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W4B_DIR = COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity"
W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"
W6A_DIR = COEV_DIR / "wave6a_greenfield_spiral_swing"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"
W7_DIR = COEV_DIR / "wave7_grand_refactor"
W7A_DIR = W7_DIR / "step_a_smash_and_prune"
W7B_DIR = W7_DIR / "step_b_theme_firstboard_refactor"
W7C_DIR = W7_DIR / "step_c_unified_reassembly"
RES_CACHE = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"

for _p in (
    str(W8B_DIR), str(W7C_DIR), str(W5_DIR), str(W4A_DIR), str(W4B_DIR),
    str(W2B_DIR), str(W2_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR),
    str(W6A_DIR), str(W6B_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VAL_924_LO, VAL_924_HI = "2024-09-24", "2024-10-10"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
ANCHORS_6 = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]
ANCHORS_12 = [f"2025-{m:02d}-01" for m in range(1, 13)]

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* columns found: {bad}"


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def load_theme_maps(cutoff: str) -> dict[str, Any]:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = [str(x) for x in npz["cal"] if str(x) <= cutoff]
    T = len(cal)
    codes = [str(x).zfill(6) for x in npz["codes"]]
    out = {
        "cal": cal, "d2i": {d: i for i, d in enumerate(cal)},
        "codes": codes, "c2j": {c: j for j, c in enumerate(codes)},
        "sw2_list": [str(x) for x in npz["sw2_list"]],
        "sub_ids": [str(x) for x in npz["sub_ids"]],
        "stock_sw2": npz["stock_sw2"][:T].copy(),
        "sub_mask": npz["sub_mask"][:T].astype(np.uint64).copy(),
    }
    del npz
    return out


def attach_theme_keys(df: pd.DataFrame, tmap: dict[str, Any], date_col: str = "date", code_col: str = "code6") -> pd.DataFrame:
    d2i, c2j = tmap["d2i"], tmap["c2j"]
    sw2_l, st_sw2, sub_m = tmap["sw2_list"], tmap["stock_sw2"], tmap["sub_mask"]
    n = len(df)
    ti = df[date_col].astype(str).str[:10].map(d2i).fillna(-1).to_numpy(np.int32)
    jj = df[code_col].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    mask_arr = np.zeros(n, dtype=np.uint64)
    sw2_arr = np.full(n, "", dtype=object)
    mask_arr[ok] = sub_m[ti[ok], jj[ok]]
    sw2_idx = np.where(ok, st_sw2[np.maximum(ti, 0), np.maximum(jj, 0)], -1)
    for i in np.flatnonzero(ok):
        si = int(sw2_idx[i])
        if 0 <= si < len(sw2_l):
            sw2_arr[i] = sw2_l[si]
    out = df.copy()
    out["pit_sub_mask"] = mask_arr
    out["pit_sw2"] = sw2_arr
    return out


def compute_6bin_mono(scores: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    bins = [(-1e9, 50.0, "<50"), (50.0, 60.0, "50-60"), (60.0, 70.0, "60-70"), (70.0, 80.0, "70-80"), (80.0, 90.0, "80-90"), (90.0, 1e9, ">=90")]
    ok = np.isfinite(scores) & np.isfinite(rets)
    sc, rt = scores[ok], rets[ok]
    out_b, means, xs = {}, [], []
    for bi, (lo, hi, lbl) in enumerate(bins):
        m = (sc >= lo) & (sc < hi)
        n = int(m.sum())
        if n > 0:
            mn = round(float(np.mean(rt[m]) * 100.0), 3)
            wr = round(float(np.mean(rt[m] > 0) * 100.0), 2)
            out_b[lbl] = {"n": n, "mean_pct": mn, "wr_pct": wr}
            means.append(mn); xs.append(bi)
        else:
            out_b[lbl] = {"n": 0, "mean_pct": None, "wr_pct": None}
    sp_bin = round(float(spearmanr(xs, means)[0]), 4) if len(means) >= 3 and np.std(means) > 0 else 0.0
    sp_row = round(float(spearmanr(sc, rt)[0]), 4) if len(sc) >= 10 and np.std(sc) > 0 else 0.0
    return {"spearman": sp_bin, "row_spearman": sp_row, "bins": out_b}


def ex_top_k(trades: pd.DataFrame, k: int) -> float:
    if trades is None or trades.empty or len(trades) <= k:
        return 1.0
    sr = np.sort(1.0 + trades["ret"].to_numpy(np.float64))
    return round(float(np.prod(sr[:-k])), 4)
