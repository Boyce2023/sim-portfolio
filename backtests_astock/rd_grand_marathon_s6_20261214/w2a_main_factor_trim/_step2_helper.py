#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_step2_helper.py — Unified D15 (5-era + 80/120bps + marginal drop/add) evaluator for Task 2."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

EPOCHS_TRIM = [
    ("P1a", "2021-11-16", "2024-09-23"),
    ("P1b", "2024-09-24", "2024-12-31"),
    ("IS21_24", "2021-11-16", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("IS21_25", "2021-11-16", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-03"),
    ("P4_26H2", "2026-07-01", "2026-12-03"),
    ("Y5", "2021-11-16", "2026-12-03"),
]


def dr80_to_dr120(dr80: np.ndarray, tdf: pd.DataFrame, cal_arr: np.ndarray, exit_col: str = "exit_dt") -> np.ndarray:
    dm = 1.0 + np.asarray(dr80, dtype=np.float64)
    if tdf is not None and not tdf.empty and exit_col in tdf.columns:
        d2i = {str(d)[:10]: i for i, d in enumerate(cal_arr)}
        sc = 0.988 / 0.992
        for ed in tdf[exit_col].astype(str).str[:10]:
            idx = d2i.get(ed)
            if idx is not None:
                dm[idx] *= sc
    return dm - 1.0


def eval_factor_variant(
    strat: str, factor: str, role: str, tdf: pd.DataFrame, dr80: np.ndarray,
    cal_arr: np.ndarray, c300_arr: np.ndarray, base_tdf: pd.DataFrame | None = None,
    dt_col: str = "dt", c6_col: str = "c6", ret_col: str = "net_ret_080", exit_col: str = "exit_dt",
    dr120: np.ndarray | None = None,
) -> dict[str, Any]:
    if dr120 is None:
        dr120 = dr80_to_dr120(dr80, tdf, cal_arr, exit_col)
    row: dict[str, Any] = {"strategy": strat, "factor": factor, "role": role}
    dts_t = tdf[dt_col].astype(str).str[:10].to_numpy() if (tdf is not None and not tdf.empty) else np.array([], str)
    r80_all = tdf[ret_col].to_numpy(float) if (tdf is not None and not tdf.empty) else np.array([], float)

    for ep, lo, hi in EPOCHS_TRIM:
        mc = (cal_arr >= lo) & (cal_arr <= hi)
        s80, s120, c3 = dr80[mc], dr120[mc], c300_arr[mc]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        nav120 = float(np.prod(1.0 + s120)) if len(s120) else 1.0
        c3x = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.min(cv / pk - 1.0) * 100.0) if len(cv) else 0.0
        mt = (dts_t >= lo) & (dts_t <= hi) if len(dts_t) else np.array([], bool)
        r = r80_all[mt] if len(mt) else np.array([], float)
        n = int(len(r))
        ex3 = float(nav80 / max(float(np.prod(1.0 + np.sort(r)[-3:])), 1e-9)) if n > 3 else 1.0
        ex1_avg = float(np.delete(r, int(np.argmax(r))).mean() * 100.0) if (n > 1 and np.max(r) > 0) else (float(r.mean() * 100.0) if n else 0.0)
        w, l = r[r > 0], r[r <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
        row.update({
            f"{ep}_n": n, f"{ep}_wr%": round(float((r > 0).mean() * 100.0), 1) if n else 0.0,
            f"{ep}_avg80%": round(float(r.mean() * 100.0), 2) if n else 0.0,
            f"{ep}_ex1_avg80%": round(ex1_avg, 2),
            f"{ep}_nav80x": round(nav80, 3), f"{ep}_nav120x": round(nav120, 3),
            f"{ep}_c300x": round(c3x, 4), f"{ep}_ex300_80x": round(nav80 / max(c3x, 1e-9), 3),
            f"{ep}_ex300_80pp": round((nav80 - c3x) * 100.0, 1),
            f"{ep}_ex3_80x": round(ex3, 3), f"{ep}_mdd80%": round(mdd, 2),
            f"{ep}_plr": round(plr, 2), f"{ep}_bl7%": round(float((r < -0.07).mean() * 100.0), 1) if n else 0.0,
        })

    if base_tdf is not None:
        bm = {(str(r[dt_col])[:10], str(r[c6_col]).zfill(6)): float(r[ret_col]) for _, r in base_tdf.iterrows()} if not base_tdf.empty else {}
        vm = {(str(r[dt_col])[:10], str(r[c6_col]).zfill(6)): float(r[ret_col]) for _, r in tdf.iterrows()} if not tdf.empty else {}
        dr_r = np.array([bm[k] for k in sorted(set(bm) - set(vm))], float)
        ad_r = np.array([vm[k] for k in sorted(set(vm) - set(bm))], float)
        row.update({
            "drop_n": int(len(dr_r)), "add_n": int(len(ad_r)),
            "drop_mean80%": round(float(dr_r.mean() * 100.0), 2) if len(dr_r) else 0.0,
            "drop_wr%": round(float((dr_r > 0).mean() * 100.0), 1) if len(dr_r) else 0.0,
            "add_mean80%": round(float(ad_r.mean() * 100.0), 2) if len(ad_r) else 0.0,
            "add_wr%": round(float((ad_r > 0).mean() * 100.0), 1) if len(ad_r) else 0.0,
        })
    else:
        row.update({"drop_n": 0, "add_n": 0, "drop_mean80%": 0.0, "drop_wr%": 0.0, "add_mean80%": 0.0, "add_wr%": 0.0})
    return row
