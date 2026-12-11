#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""track3_common.py — Fast strict IS+VAL / Blind OOS evaluation & diff diagnostics."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
W1D_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
for _p in (L50_DIR, W1D_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import step2_drop_n_and_dev25_referee as st2_ref  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402


def eval_dev25(
    df_dev: pd.DataFrame, px_dev: dict[str, Any], sc: np.ndarray, hd: np.ndarray,
    tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    base_top1: dict[int, int] | None = None, base_tr30: dict[int, tuple] | None = None,
    run_mc: bool = True, run_80: bool = False,
) -> dict[str, Any]:
    """Evaluate strictly on IS+VAL (<= 2025-12-31, excl 924) with zero 2026 access."""
    dates, c300 = px_dev["dates"], px_dev["c300_c"]
    i1 = int(np.searchsorted(dates, "2025-12-31", side="right")) - 1
    top1, pool, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(
        df_dev, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1,
    )
    ew_m, _, tr30, _, _, _ = rext._build_ew_and_traces(
        px_dev, df_dev, top1, pool, sig_ti, jj, hd_v, None, None, i1,
    )
    i0_tr = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i1_tr = int(np.searchsorted(dates, "2023-12-31", side="right")) - 1
    i0_vl = int(np.searchsorted(dates, "2024-01-01", side="left"))
    s2 = rext.eval_k_slot_portfolio(px_dev, df_dev, pool, sig_ti, jj, hd_v, None, None, veto, i0_tr, i1, K=2, rt_bps=30.0)
    a_tr = ref._replay_single_slot(tr30, dates, c300, i0_tr, i1_tr, 0)
    a_vl = ref._replay_single_slot(tr30, dates, c300, i0_vl, i1, 0)
    a_fu = ref._replay_single_slot(tr30, dates, c300, i0_tr, i1, 0)
    out: dict[str, Any] = {
        "nD": ew_m["FULL_30"]["n"],
        "EW_TR": ew_m["TRAIN_30"]["mult"], "EW_VL": ew_m["VAL_30"]["mult"], "EW_FU": ew_m["FULL_30"]["mult"],
        "EW_Ex3_FU": ew_m["FULL_30"]["ex3_mult"], "EW120_FU": ew_m["FULL_120"]["mult"],
        "2S_TR": s2["TRAIN"]["mult"], "2S_VL": s2["VAL"]["mult"], "2S_FU": s2["FULL"]["mult"],
        "Act1S_TR": a_tr["mult"], "Act1S_VL": a_vl["mult"], "Act1S_FU": a_fu["mult"],
        "Ex3_FU": a_fu["ex3_mult"], "MDD_FU": a_fu["mdd_pct"], "Cal_FU": a_fu["calmar"],
        "WR_FU": a_fu["wr_pct"], "Ex300_FU": a_fu["ex300_pct"],
    }
    if run_mc:
        mc_fu, _ = rext.eval_mc50_perturb5_window(tr30, dates, c300, i0_tr, i1, 0.05, 50, 42)
        mc_vl, _ = rext.eval_mc50_perturb5_window(tr30, dates, c300, i0_vl, i1, 0.05, 50, 42)
        out.update({"P5Med_FU": mc_fu["Perturb5_Med"], "P5P10_FU": mc_fu["Perturb5_P10"], "P5P10_VL": mc_vl["Perturb5_P10"]})
    if run_80:
        e80 = st2_ref.eval_80bps_extras(df_dev, sc, hd, tr, tie, veto, px_dev, "2025-12-31")
        out.update({k: e80[k] for k in ("EW80_TR", "EW80_VL", "EW80_FU", "2S80_TR", "2S80_VL", "2S80_FU", "Act1S80_FU", "Act1S120_FU")})
    if base_top1 is not None and base_tr30 is not None:
        cb, cs = calc_fee_rates(30.0)
        all_et = sorted(set(base_top1) | set(top1))
        d_all, d_add, d_cash, d_rerank = [], [], [], []
        for et in all_et:
            if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
                continue
            r0, r1 = base_top1.get(et), top1.get(et)
            if r0 == r1:
                continue
            v0 = base_tr30[et][2] if et in base_tr30 else 0.0
            v1 = tr30[et][2] if et in tr30 else 0.0
            dv = (v1 - v0) * 100.0
            d_all.append(dv)
            if r0 is None:
                d_add.append(dv)
            elif r1 is None:
                d_cash.append(dv)
            else:
                d_rerank.append(dv)
        ex1 = float(np.mean(np.sort(d_all)[:-1])) if len(d_all) > 1 else (float(d_all[0]) if d_all else 0.0)
        out.update({
            "diff_days": len(d_all), "add_days": len(d_add), "to_cash": len(d_cash), "rerank": len(d_rerank),
            "diff_mean30": round(float(np.mean(d_all)), 3) if d_all else 0.0,
            "diff_exTop1": round(ex1, 3),
            "diff_imp_pct": round(float(np.mean([x > 0 for x in d_all]) * 100.0), 1) if d_all else 0.0,
        })
    return out
