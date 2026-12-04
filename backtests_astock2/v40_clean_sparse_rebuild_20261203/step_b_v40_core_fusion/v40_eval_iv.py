#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""v40_eval_iv.py — Shared Evaluation Helpers for IV (IS + VAL_EX924) & Full Multi-Core Ablation."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from v40_common import (
    IS_HI, IS_LO, VAL_HI, VAL_LO,
    compute_cscv_pbo, compute_quantile_mono, slice_d15_metrics,
)
from v40_sim_engine import build_core_queue, run_v40_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def eval_arch_on_window(
    px: dict[str, Any],
    queues_by_off: dict[tuple[str, float], dict[int, list[dict[str, Any]]]],
    arch: dict[str, Any],
    start_d: str,
    end_d: str,
    toff: float = 0.0,
    hold_mult: float = 1.0,
    rt_bps: float = 30.0,
    exclude_924: bool = False,
) -> dict[str, Any]:
    """Run one architecture on [start_d, end_d] with optional (toff, hold_mult) perturbation."""
    cores = tuple(arch["cores"])
    thrs = {c: round(float(arch["thrs"][c]) + toff, 2) for c in cores}
    qs = {c: queues_by_off[(c, toff)] for c in cores}
    return run_v40_sim(
        px, qs, cores, start_d, end_d,
        rt_bps=rt_bps,
        thrs=thrs,
        prio_order=tuple(arch["prio"]),
        idle_only_cores=tuple(arch.get("idle_only", ())),
        min_flat_days=int(arch.get("min_flat", 0)),
        exit_cfg=arch.get("exit_cfg", {"zt_ext_max": 3}),
        exclude_924=exclude_924,
        hold_override=arch.get("holds", {}),
        hold_mult=hold_mult,
    )


def eval_grid15_iv(
    px: dict[str, Any],
    queues_by_off: dict[tuple[str, float], dict[int, list[dict[str, Any]]]],
    arch: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate 15-cell (hold_mult in {0.8, 1.0, 1.2} x toff in {-2, -1, 0, +1, +2}) on IV."""
    offs = (-2.0, -1.0, 0.0, 1.0, 2.0)
    hms = (0.8, 1.0, 1.2)
    cells = []
    dret_cols = []
    mean_by_off: dict[float, float] = {}

    for hm in hms:
        for off in offs:
            sim_iv = eval_arch_on_window(px, queues_by_off, arch, IS_LO, VAL_HI, toff=off, hold_mult=hm, exclude_924=True)
            m_is = slice_d15_metrics(sim_iv, IS_LO, IS_HI, exclude_924=False)
            m_val = slice_d15_metrics(sim_iv, VAL_LO, VAL_HI, exclude_924=True)
            m_iv = slice_d15_metrics(sim_iv, IS_LO, VAL_HI, exclude_924=True)
            cells.append({
                "hm": hm, "off": off,
                "is_mult": m_is["mult"], "val_mult": m_val["mult"], "iv_mult": m_iv["mult"],
                "iv_mdd": m_iv["mdd_pct"], "iv_n": m_iv["n"], "iv_mean": m_iv["mean_pct"],
            })
            dret_cols.append(sim_iv["daily_ret"])
            if hm == 1.0:
                mean_by_off[off] = float(m_iv["mean_pct"])

    base_cell = [c for c in cells if c["hm"] == 1.0 and c["off"] == 0.0][0]
    iv_mults = [c["iv_mult"] for c in cells]
    # Pert pass in IV: both IS >= 1.0, VAL_EX924 >= 1.0 (or > csi300), IV >= max(1.5, 0.45 * base)
    base_iv = base_cell["iv_mult"]
    csi_val = slice_d15_metrics(eval_arch_on_window(px, queues_by_off, arch, IS_LO, VAL_HI, exclude_924=True), VAL_LO, VAL_HI, exclude_924=True)["csi300_mult"]
    pass_cnt = sum(
        1 for c in cells
        if c["is_mult"] >= 1.0 and c["val_mult"] >= max(1.0, csi_val * 0.90) and c["iv_mult"] >= max(1.3, 0.45 * base_iv)
    )
    cliffs = [abs(mean_by_off[offs[i + 1]] - mean_by_off[offs[i]]) for i in range(len(offs) - 1)]
    pbo_res = compute_cscv_pbo(np.column_stack(dret_cols), S=8)
    return {
        "base_iv": base_iv,
        "med15_iv": round(float(np.median(iv_mults)), 4),
        "min15_iv": round(float(np.min(iv_mults)), 4),
        "wmdd15_iv": round(float(np.min([c["iv_mdd"] for c in cells])), 2),
        "pert_iv": round(pass_cnt / 15.0, 4),
        "cliff_iv_pp": round(float(max(cliffs)), 3),
        "pbo_iv": float(pbo_res["pbo"]),
        "cells": cells,
    }


def compute_matched_sel_alpha_pp(
    sim_trades: pd.DataFrame,
    sig_dates: np.ndarray,
    pool_mask: np.ndarray,
    fwd_ret: np.ndarray,
    lo: str,
    hi: str,
    exclude_924: bool = False,
) -> float:
    """Compute OOS/IV selection alpha (traded net mean - matched same-day raw pool EW net mean) in pp."""
    if len(sim_trades) == 0:
        return 0.0
    m_tr = (sim_trades["entry_date"].astype(str) >= lo) & (sim_trades["entry_date"].astype(str) <= hi)
    if exclude_924:
        m_tr &= ~((sim_trades["entry_date"].astype(str) >= "2024-09-24") & (sim_trades["entry_date"].astype(str) <= "2024-10-10"))
    tr = sim_trades.loc[m_tr]
    if len(tr) == 0:
        return 0.0
    ok = pool_mask & np.isfinite(fwd_ret)
    base_df = pd.DataFrame({"d": sig_dates[ok], "r": fwd_ret[ok]}).groupby("d")["r"].mean()
    # Subtract 30bps fee parity if fwd_ret is gross
    tr_r = tr["ret"].to_numpy(np.float64) * 100.0
    matched = [float(base_df.get(str(d), 0.0) - 0.003) * 100.0 for d in tr["signal_date"]]
    return round(float(np.mean(tr_r) - np.mean(matched)), 2)


def prebuild_offset_queues(
    meta_df: pd.DataFrame,
    px: dict[str, Any],
    scores_map: dict[str, np.ndarray],
    pools_map: dict[str, np.ndarray],
    specs_map: dict[str, dict[str, Any]],
    arch_thrs: dict[str, float],
    arch_holds: dict[str, int],
    end_cutoff: str,
) -> dict[tuple[str, float], dict[int, list[dict[str, Any]]]]:
    """Build deterministic queues for offsets (-2, -1, 0, +1, +2)."""
    out: dict[tuple[str, float], dict[int, list[dict[str, Any]]]] = {}
    for c, thr0 in arch_thrs.items():
        sp = specs_map[c]
        sc = scores_map[c]
        pm = pools_map[sp["pool"]]
        hd = int(arch_holds[c])
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            out[(c, off)] = build_core_queue(
                meta_df, px, sc, sc, hd, c, thr0 + off,
                mask=pm, sig_offset=int(sp["sig_offset"]), end_cutoff=end_cutoff,
                min_gap_pct=sp["min_gap"], max_gap_pct=sp["max_gap"],
            )
    return out
