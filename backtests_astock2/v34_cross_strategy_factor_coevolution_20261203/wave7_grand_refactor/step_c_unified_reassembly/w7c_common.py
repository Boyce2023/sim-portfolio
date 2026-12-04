#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w7c_common.py — Shared constants, helpers, Policy-Amplifier context & metrics for Wave 7C."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import math
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W7C_DIR = Path(__file__).resolve().parent
COEV_DIR = W7C_DIR.parent.parent
SIM_DIR = COEV_DIR.parent.parent
DATA_DIR = SIM_DIR / "data"
CACHE_DIR = W7C_DIR / "_cache"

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
RES_CACHE = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"

for _p in (
    str(W7C_DIR), str(W5_DIR), str(W4A_DIR), str(W4B_DIR), str(W2B_DIR), str(W2_DIR),
    str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo"),
    str(W3_DIR), str(W3B_DIR), str(W3C_DIR), str(W6A_DIR), str(W6B_DIR),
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
    if "pit_sw2" not in out.columns:
        out["pit_sw2"] = sw2_arr
    return out


def build_policy_amp_context(s1_df: pd.DataFrame, hub_dates: np.ndarray, d2i: dict[str, int], thr_pol: float = 120.0, win_days: int = 10) -> dict[str, Any]:
    """Strictly causal policy amplification lookup keyed by hub signal index ts (<= t-1)."""
    T = len(hub_dates)
    pol_mkt = np.zeros(T, dtype=np.float32)
    pol_sw2_sets: list[set[str]] = [set() for _ in range(T)]
    pol_sub_masks = np.zeros(T, dtype=np.uint64)

    sub = s1_df[gcol(s1_df, "sc_C_sector_leader", -1.0) >= float(thr_pol)]
    if "pit_sub_mask" not in sub.columns:
        sub = sub.copy()
        sub["pit_sub_mask"] = np.uint64(0)
    for ds, g in sub.groupby("date", sort=False):
        ts0 = d2i.get(str(ds), -1)
        if ts0 < 0:
            continue
        sws = {str(x) for x in g["sw2"].astype(str) if str(x) and str(x) != "未知"}
        sm = np.uint64(0)
        for v in g["pit_sub_mask"].to_numpy(np.uint64):
            sm |= np.uint64(v)
        max_sc = float(gcol(g, "sc_C_sector_leader", thr_pol).max())
        strength = min(1.5, max(0.5, (max_sc - 115.0) / 25.0))
        for k in range(0, int(win_days) + 1):
            tk = ts0 + k
            if tk >= T:
                break
            decay = 1.0 - 0.05 * k
            pol_mkt[tk] = max(pol_mkt[tk], float(strength * decay))
            pol_sw2_sets[tk].update(sws)
            pol_sub_masks[tk] |= sm
    return {"pol_mkt": pol_mkt, "pol_sw2_sets": pol_sw2_sets, "pol_sub_masks": pol_sub_masks}


def annotate_policy_flags(df: pd.DataFrame, pol_ctx: dict[str, Any], d2i: dict[str, int], date_col: str = "date", sw2_col: str = "pit_sw2") -> pd.DataFrame:
    n = len(df)
    in_mkt = np.zeros(n, dtype=np.float32)
    in_sw2 = np.zeros(n, dtype=np.float32)
    in_sub = np.zeros(n, dtype=np.float32)
    pm, psw, psm = pol_ctx["pol_mkt"], pol_ctx["pol_sw2_sets"], pol_ctx["pol_sub_masks"]
    ds_arr = df[date_col].astype(str).str[:10].to_numpy()
    sw_arr = df[sw2_col].astype(str).to_numpy() if sw2_col in df.columns else (df["sw2"].astype(str).to_numpy() if "sw2" in df.columns else np.full(n, "", dtype=object))
    sm_arr = df["pit_sub_mask"].to_numpy(np.uint64) if "pit_sub_mask" in df.columns else np.zeros(n, dtype=np.uint64)
    for i in range(n):
        ts = d2i.get(str(ds_arr[i]), -1)
        if ts < 0:
            continue
        in_mkt[i] = pm[ts]
        if str(sw_arr[i]) in psw[ts]:
            in_sw2[i] = 1.0
        if (int(sm_arr[i]) & int(psm[ts])) != 0:
            in_sub[i] = 1.0
    out = df.copy()
    out["pol_mkt_amp"] = in_mkt
    out["pol_sw2_amp"] = in_sw2
    out["pol_sub_amp"] = in_sub
    out["pol_any_amp"] = np.maximum(in_sw2, in_sub)
    return out


def compute_csi300_excess(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> float:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= VAL_924_LO) & (dates <= VAL_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0.0
    port_mult = float(np.prod(1.0 + res["daily_ret"][idx]))
    c300 = res["c300"]
    i_prev = max(0, int(idx[0]) - 1)
    c300_mult = float(c300[idx[-1]] / max(c300[i_prev], 1e-9)) if len(c300) else 1.0
    return round(((port_mult - 1.0) - (c300_mult - 1.0)) * 100.0, 2)


def compute_6bin_mono(scores: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    bins = [(-1e9, 50.0, "<50"), (50.0, 60.0, "50-60"), (60.0, 70.0, "60-70"), (70.0, 80.0, "70-80"), (80.0, 90.0, "80-90"), (90.0, 1e9, ">=90")]
    ok = np.isfinite(scores) & np.isfinite(rets)
    sc, rt = scores[ok], rets[ok]
    out_b = {}
    means, xs = [], []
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
