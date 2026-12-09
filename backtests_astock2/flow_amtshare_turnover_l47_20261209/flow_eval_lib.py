"""Layer 1 single-factor & 2D-grid evaluation helpers (5Y DEV vs 2026 OOS, T+10/T+15, CSI300 excess)."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEV_LO, DEV_HI = "2021-01-04", "2025-12-31"
OOS_LO, OOS_HI = "2026-01-01", "2026-12-01"
C924_LO, C924_HI = "2024-09-24", "2024-10-10"


def _stat_slice(
    mask: np.ndarray, r10: np.ndarray, ex10: np.ndarray, r15: np.ndarray, ex15: np.ndarray,
) -> dict[str, Any]:
    m10 = mask & np.isfinite(r10) & np.isfinite(ex10)
    m15 = mask & np.isfinite(r15) & np.isfinite(ex15)
    n10, n15 = int(m10.sum()), int(m15.sum())
    return {
        "n10": n10,
        "m10": round(float(np.mean(r10[m10]) * 100.0), 3) if n10 else np.nan,
        "wr10": round(float(np.mean(r10[m10] > 0) * 100.0), 1) if n10 else np.nan,
        "ex10": round(float(np.mean(ex10[m10]) * 100.0), 3) if n10 else np.nan,
        "n15": n15,
        "m15": round(float(np.mean(r15[m15]) * 100.0), 3) if n15 else np.nan,
        "wr15": round(float(np.mean(r15[m15] > 0) * 100.0), 1) if n15 else np.nan,
        "ex15": round(float(np.mean(ex15[m15]) * 100.0), 3) if n15 else np.nan,
    }


def eval_bins(
    dim: str, fname: str, pool_nm: str, vals: np.ndarray,
    bins: list[tuple[str, np.ndarray]],
    ds: np.ndarray, base_mask: np.ndarray,
    r10: np.ndarray, ex10: np.ndarray, r15: np.ndarray, ex15: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate fixed physical bins across DEV5Y and OOS26."""
    m_dev_all = base_mask & (ds >= DEV_LO) & (ds <= DEV_HI) & (~((ds >= C924_LO) & (ds <= C924_HI)))
    m_oos_all = base_mask & (ds >= OOS_LO) & (ds <= OOS_HI)
    rows: list[dict[str, Any]] = []
    for blabel, bmask in bins:
        sd = _stat_slice(m_dev_all & bmask, r10, ex10, r15, ex15)
        so = _stat_slice(m_oos_all & bmask, r10, ex10, r15, ex15)
        rows.append({
            "dim": dim, "factor": fname, "pool": pool_nm, "bin": blabel,
            **{f"dev_{k}": v for k, v in sd.items()},
            **{f"oos_{k}": v for k, v in so.items()},
        })
    return rows


def eval_quintiles_and_ic(
    dim: str, fname: str, pool_nm: str, vals: np.ndarray,
    ds: np.ndarray, base_mask: np.ndarray,
    r10: np.ndarray, ex10: np.ndarray, r15: np.ndarray, ex15: np.ndarray,
    n_q: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate sample-adaptive quintiles (cutoffs learned on DEV or pooled cleanly) & Spearman IC."""
    ok_v = base_mask & np.isfinite(vals)
    m_dev = ok_v & (ds >= DEV_LO) & (ds <= DEV_HI) & (~((ds >= C924_LO) & (ds <= C924_HI)))
    m_oos = ok_v & (ds >= OOS_LO) & (ds <= OOS_HI)

    def _ic(msk: np.ndarray, y: np.ndarray) -> float:
        mm = msk & np.isfinite(y)
        if mm.sum() < 25 or np.std(vals[mm]) < 1e-12:
            return np.nan
        v = float(spearmanr(vals[mm], y[mm]).statistic)
        return round(v, 4) if np.isfinite(v) else np.nan

    ic_row = {
        "dim": dim, "factor": fname, "pool": pool_nm,
        "dev_n": int((m_dev & np.isfinite(r10)).sum()),
        "dev_ic10": _ic(m_dev, r10), "dev_ic_ex10": _ic(m_dev, ex10),
        "dev_ic15": _ic(m_dev, r15), "dev_ic_ex15": _ic(m_dev, ex15),
        "oos_n": int((m_oos & np.isfinite(r10)).sum()),
        "oos_ic10": _ic(m_oos, r10), "oos_ic_ex10": _ic(m_oos, ex10),
        "oos_ic15": _ic(m_oos, r15), "oos_ic_ex15": _ic(m_oos, ex15),
    }

    rows: list[dict[str, Any]] = []
    if (m_dev & np.isfinite(r10)).sum() < 40:
        return rows, ic_row
    qs = np.unique(np.nanquantile(vals[m_dev], np.linspace(0.0, 1.0, n_q + 1)))
    if len(qs) < 3:
        return rows, ic_row
    bins_q = []
    for k in range(len(qs) - 1):
        lo, hi = qs[k], qs[k + 1]
        if k == 0:
            bm = ok_v & (vals <= hi)
        elif k == len(qs) - 2:
            bm = ok_v & (vals > lo)
        else:
            bm = ok_v & (vals > lo) & (vals <= hi)
        bins_q.append((f"Q{k+1}({lo:.2f}..{hi:.2f})", bm))
    rows = eval_bins(dim, f"{fname}_Q", pool_nm, vals, bins_q, ds, base_mask, r10, ex10, r15, ex15)
    return rows, ic_row
