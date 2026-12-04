#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l43_common.py — Read-only adapter to L4.1 (B1) & causal Table-2 SW2 context for L4.3."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L43_DIR = Path(__file__).resolve().parent
L43_CACHE = L43_DIR / "_cache"
L43_CACHE.mkdir(parents=True, exist_ok=True)

L41_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l41_spiral_resonance_sorting_exits_20261203")
L42_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l42_trend_continuation_exits_20261204")
W10_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203")
W8_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")

for _p in (str(L41_DIR), str(L42_DIR), str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l41_common import (  # noqa: E402
    ANCHORS_12, A_DAILY_PQ, A_DELIST_PQ, CUTOFF_924_HI, CUTOFF_924_LO,
    FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, MAINLINE_PQ,
    RES_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W10_CACHE,
    calc_fee_rates, compute_cscv_pbo, load_l41_pool, load_px_hub, rss_mb, slice_d15_metrics,
)
from step2_freeze_l41_iv import EX_C6, FROZEN_SPECS, prepare_l41_extras, score_l41_scheme  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

B1_SPEC = FROZEN_SPECS["B1"]

L43_MR_COLS = [
    "trade_date", "theme_layer", "theme_name",
    "ex_10d_prior", "amt_surge_20d",
    "score_track1_info", "F_big_core_net", "F_spiral_break_alert",
    "score_track4_reflex", "score_track2_money",
]
assert FORBIDDEN_FWD_COLS.isdisjoint(set(L43_MR_COLS))
assert not any(str(c).startswith("fwd_") for c in L43_MR_COLS)


def load_gap_pct_only(mode: str) -> np.ndarray:
    """Load strictly non-fwd T+1 open gap_pct column (zero fwd_* columns loaded)."""
    df_g = pd.read_parquet(W10_CACHE / f"w10_fwd_{mode}.parquet", columns=["gap_pct"])
    assert not any(str(c).startswith("fwd_") for c in df_g.columns), "FORBIDDEN fwd_* loaded"
    return df_g["gap_pct"].to_numpy(np.float64)


def build_l43_ctx(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal (<= cutoff) SW2 Table-2 arrays with explicit fwd_* assert."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz_t = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz_t["codes"].astype("<U6"), px["codes"].astype("<U6")), "codes mismatch"
    T = int(px["T"])
    stock_sw2 = npz_t["stock_sw2"][:T].astype(np.int16)
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    npz_t.close()

    K2 = len(sw2_list)
    d2i = px["d2i"]
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    unk_k = sw2_to_k.get("未知", -1)

    mr = pd.read_parquet(
        MAINLINE_PQ,
        columns=L43_MR_COLS,
        filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SW2")],
    )
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(mr.columns))
    assert not any(str(c).startswith("fwd_") for c in mr.columns)

    ti_m = mr["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_m = mr["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_m = (ti_m >= 0) & (ki_m >= 0)

    out_arrs: dict[str, np.ndarray] = {}
    specs = [
        ("ex_10d_prior", "ex10", 0.0),
        ("amt_surge_20d", "amts", 1.0),
        ("score_track1_info", "t1_info", 0.0),
        ("F_big_core_net", "bcn", 0.0),
        ("F_spiral_break_alert", "brk", 0.0),
        ("score_track4_reflex", "t4", 0.0),
        ("score_track2_money", "t2", 0.0),
    ]
    for col, key, dv in specs:
        arr = np.full((T, K2), dv, dtype=np.float32)
        vals = np.nan_to_num(mr[col].to_numpy(np.float32), nan=dv)
        arr[ti_m[ok_m], ki_m[ok_m]] = vals[ok_m]
        out_arrs[key] = arr

    return {"T": T, "K2": K2, "unk_k": unk_k, "stock_sw2": stock_sw2, "sw2_list": sw2_list, **out_arrs}


def compute_row_sw2_flags(df: pd.DataFrame, ctx: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Compute strictly causal SW2 flags for every row in candidate DataFrame `df`."""
    cfg = cfg or {}
    ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    T = ctx["T"]
    valid_ti = ti < T
    ti_c = np.minimum(ti, T - 1)
    sw_k = np.where(valid_ti, ctx["stock_sw2"][ti_c, jj], -1)
    valid_k = (sw_k >= 0) & (sw_k != ctx["unk_k"])
    sk_c = np.maximum(sw_k, 0)

    ex10 = np.where(valid_k, ctx["ex10"][ti_c, sk_c], 0.0)
    amts = np.where(valid_k, ctx["amts"][ti_c, sk_c], 1.0)
    t1i = np.where(valid_k, ctx["t1_info"][ti_c, sk_c], 0.0)
    bcn = np.where(valid_k, ctx["bcn"][ti_c, sk_c], 0.0)
    brk = np.where(valid_k, ctx["brk"][ti_c, sk_c], 0.0)

    ex_hi = float(cfg.get("clx_ex10_hi", 0.10))
    amt_hi = float(cfg.get("clx_amt_hi", 2.2))
    ex_lo = float(cfg.get("clx_ex10_lo", 0.05))
    amt_lo = float(cfg.get("clx_amt_lo", 2.5))
    is_climax = valid_k & (((ex10 >= ex_hi) & (amts >= amt_hi)) | ((ex10 >= ex_lo) & (amts >= amt_lo)))
    is_info_weak = valid_k & (t1i >= float(cfg.get("info_thr", 55.0))) & (bcn < 0.0)
    is_brk = valid_k & (brk == 1.0)
    return {"is_climax": is_climax, "is_info_weak": is_info_weak, "is_brk": is_brk}


def adjust_entry_scores(
    sc: np.ndarray, flags: dict[str, np.ndarray], entry_cfg: dict[str, Any],
) -> np.ndarray:
    """Apply Group A entry climax veto or soft penalty cleanly without touching base B1 features."""
    emode = str(entry_cfg.get("entry_mode", "none"))
    if emode == "none":
        return sc
    if emode == "a1_veto":
        return np.where(flags["is_climax"], np.float64(-1e9), sc)
    if emode == "a2_soft":
        p_clx = float(entry_cfg.get("pen_clx", 6.0))
        p_iw = float(entry_cfg.get("pen_iw", 4.0))
        p_brk = float(entry_cfg.get("pen_brk", 3.0))
        p_cap = float(entry_cfg.get("pen_cap", 8.0))
        pen = np.minimum(
            p_cap,
            np.where(flags["is_climax"], p_clx, 0.0)
            + np.where(flags["is_info_weak"], p_iw, 0.0)
            + np.where(flags["is_brk"], p_brk, 0.0),
        )
        return np.where(sc > -1e8, sc - pen, np.float64(-1e9))
    raise ValueError(f"Unknown entry_mode={emode}")


def compute_daily_max_nonclx_sc(
    df: pd.DataFrame, sc: np.ndarray, is_climax: np.ndarray, T: int, min_thr: float = 95.0,
) -> np.ndarray:
    """For each signal day t, return max L4.1 score among non-climax candidates >= min_thr."""
    ti = df["sig_ti"].to_numpy(np.int32)
    m_ok = np.isfinite(sc) & (sc >= float(min_thr)) & (~is_climax) & (ti >= 0) & (ti < T)
    out = np.full(T, -1e9, dtype=np.float64)
    if not m_ok.any():
        return out
    for tv, sv in zip(ti[m_ok], sc[m_ok]):
        if sv > out[tv]:
            out[tv] = float(sv)
    return out
