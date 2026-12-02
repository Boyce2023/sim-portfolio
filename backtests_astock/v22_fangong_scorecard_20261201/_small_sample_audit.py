#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_small_sample_audit.py
A股《反攻》策略少样本统计学防过拟合审计引擎（Wave 1 / Wave 2 共用核心库）。

设计原则：
1. 严格按独立波次簇（17 轮 / 22 轮）检验统计显著性，严禁把横截面 ~10,000 只股票当独立样本算假 t 值。
2. 拒绝渐近正态假设：使用波次内分层置换、精确配对符号翻转置换（N<=18 全枚举）、精确 Wilcoxon 符号秩、
   波次块状 Bootstrap、严格留一嵌套交叉验证（LOWO）、对称组合交叉验证（CSCV / PBO）与多重试验折损夏普（DSR）。
3. 严禁 import yfinance；严禁修改任何上游生产文件。
"""
from __future__ import annotations

import itertools
import math
import sys
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance is permanently forbidden"

DEFAULT_IS_CUTOFF = "2024-06-30"
DEFAULT_OOS_START = "2024-07-01"
DEFAULT_924_DATE = "2024-09-24"
_EULER_GAMMA = 0.5772156649015329


def _resolve_col(df: pd.DataFrame, col: str, default_name: str, fallbacks: tuple[str, ...]) -> Optional[str]:
    """Resolve column name, allowing safe fallback only when caller kept the default alias."""
    if col in df.columns:
        return col
    if col == default_name:
        for fb in fallbacks:
            if fb in df.columns:
                return fb
    return None


def _resolve_required_col(df: pd.DataFrame, col: str, default_name: str, fallbacks: tuple[str, ...]) -> str:
    resolved = _resolve_col(df, col, default_name, fallbacks)
    if resolved is None:
        raise KeyError(f"Column '{col}' not found in DataFrame (available sample: {list(df.columns[:12])})")
    return resolved


def _get_tie_col(df: pd.DataFrame) -> Optional[str]:
    for cand in ("ticker", "code"):
        if cand in df.columns:
            return cand
    return None


def _align_pair(ret_a: Any, ret_b: Any) -> tuple[np.ndarray, np.ndarray]:
    """Align two 1D return sequences (by Series index if both are Series with overlap, else positional)."""
    if isinstance(ret_a, pd.Series) and isinstance(ret_b, pd.Series):
        common = ret_a.index.intersection(ret_b.index)
        if len(common) == len(ret_a) == len(ret_b) or (len(common) > 0 and set(ret_a.index) != set(range(len(ret_a)))):
            a = pd.to_numeric(ret_a.loc[common], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(ret_b.loc[common], errors="coerce").to_numpy(dtype=float)
        else:
            a = pd.to_numeric(ret_a, errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(ret_b, errors="coerce").to_numpy(dtype=float)
    else:
        a = np.asarray(ret_a, dtype=float).ravel()
        b = np.asarray(ret_b, dtype=float).ravel()
    if len(a) != len(b):
        raise ValueError(f"Length mismatch between ret_a ({len(a)}) and ret_b ({len(b)})")
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def _max_drawdown(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    eq = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = eq / peak - 1.0
    return float(np.min(dd))


def _payoff_ratio(rets: np.ndarray) -> float:
    gains = rets[rets > 0]
    losses = rets[rets <= 0]
    if len(losses) == 0:
        return float("inf") if len(gains) > 0 else 0.0
    mean_loss = float(np.mean(np.abs(losses)))
    if mean_loss <= 1e-12:
        return float("inf") if len(gains) > 0 else 0.0
    if len(gains) == 0:
        return 0.0
    return float(np.mean(gains) / mean_loss)


def eval_scorecard_waves(
    df: pd.DataFrame,
    score_col: str,
    top_k: int = 1,
    ret_col: str = "ret_h5",
    idx4x_col: str = "im_4x_h5",
    wave_col: str = "t0_date",
    is_cutoff: str = DEFAULT_IS_CUTOFF,
    oos_start: str = DEFAULT_OOS_START,
    ascending: bool = False,
) -> dict[str, Any]:
    """
    Evaluate a cross-sectional scorecard across independent market waves.

    For each wave (`wave_col`), selects Top-K finite-scored eligible candidates (with deterministic
    ticker tie-breaking) and computes equal-weight wave returns, IS/OOS splits, ExTop3, Ex924,
    sequential equity drawdown, and head-to-head comparison against 4x IM index futures.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if score_col not in df.columns:
        raise KeyError(f"score_col '{score_col}' not found in DataFrame")
    if wave_col not in df.columns:
        raise KeyError(f"wave_col '{wave_col}' not found in DataFrame")

    r_col = _resolve_required_col(df, ret_col, "ret_h5", ("H5_CLOSE", "net_ret"))
    i4_col = _resolve_col(df, idx4x_col, "im_4x_h5", ("H5_CLOSE_idx4x", "csi1000_im_4x"))
    tie_col = _get_tie_col(df)

    valid_mask = pd.to_numeric(df[score_col], errors="coerce").notna() & pd.to_numeric(df[r_col], errors="coerce").notna()
    sub = df.loc[valid_mask].copy()
    # Round at 1e-12 to eliminate IEEE-754 subtraction artifacts when breaking mathematical ties
    sub[score_col] = np.round(sub[score_col].astype(float), 12)
    sub[r_col] = sub[r_col].astype(float)
    if i4_col is not None:
        sub[i4_col] = pd.to_numeric(sub[i4_col], errors="coerce")

    if sub.empty:
        return {
            "n_waves": 0,
            "n_trades": 0,
            "score_col": score_col,
            "ret_col": r_col,
            "idx4x_col": i4_col,
            "top_k": int(top_k),
            "wave_dates": [],
            "wave_rets": np.array([], dtype=float),
            "im4x_rets": np.array([], dtype=float) if i4_col is not None else None,
            "ledger_df": pd.DataFrame(),
            "picks_df": pd.DataFrame(),
        }

    sort_cols = [wave_col, score_col]
    sort_asc = [True, ascending]
    if tie_col is not None:
        sort_cols.append(tie_col)
        sort_asc.append(True)

    sorted_df = sub.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
    picks_df = sorted_df.groupby(wave_col, sort=True, group_keys=False).head(top_k).copy()
    picks_df["pick_rank"] = picks_df.groupby(wave_col, sort=False).cumcount() + 1

    # Detect exit date column matching ret_col if present
    exit_date_col = None
    for cand in (f"{r_col}_exit_date", "exit_date"):
        if cand in picks_df.columns:
            exit_date_col = cand
            break
    entry_date_col = "t1_date" if "t1_date" in picks_df.columns else ("entry_date" if "entry_date" in picks_df.columns else None)

    ledger_rows: list[dict[str, Any]] = []
    for w_dt, grp in picks_df.groupby(wave_col, sort=True):
        w_str = str(w_dt)
        w_ret = float(grp[r_col].mean())
        i4_val = float(grp[i4_col].mean()) if (i4_col is not None and grp[i4_col].notna().any()) else np.nan
        tickers_list = grp[tie_col].astype(str).tolist() if tie_col is not None else [str(i) for i in grp.index]
        rets_list = [round(float(x) * 100.0, 2) for x in grp[r_col].tolist()]
        sw2_list = grp["sw2"].astype(str).tolist() if "sw2" in grp.columns else []
        entry_dt = str(grp[entry_date_col].iloc[0]) if entry_date_col is not None else ""
        exit_dt = str(grp[exit_date_col].iloc[0]) if exit_date_col is not None else ""
        mdd_col = f"{r_col}_mdd" if f"{r_col}_mdd" in grp.columns else ("max_float_dd" if "max_float_dd" in grp.columns else None)
        worst_float_dd = float(grp[mdd_col].min()) if (mdd_col is not None and grp[mdd_col].notna().any()) else np.nan
        i4_mdd_col = f"{r_col}_idx4x_mdd" if f"{r_col}_idx4x_mdd" in grp.columns else ("csi1000_im_4x_float_dd" if "csi1000_im_4x_float_dd" in grp.columns else None)
        i4_float_dd = float(grp[i4_mdd_col].min()) if (i4_mdd_col is not None and grp[i4_mdd_col].notna().any()) else np.nan

        ledger_rows.append({
            "t0_date": w_str,
            "entry_date": entry_dt,
            "exit_date": exit_dt,
            "is_oos": bool(w_str >= oos_start),
            "k": int(len(grp)),
            "pool_size": int((sub[wave_col].astype(str) == w_str).sum()),
            "tickers": "|".join(tickers_list),
            "sw2": "|".join(sw2_list),
            "picks_ret_pct": "|".join(f"{x:+.2f}%" for x in rets_list),
            "wave_ret": w_ret,
            "wave_ret_pct": round(w_ret * 100.0, 2),
            "worst_float_dd_pct": round(worst_float_dd * 100.0, 2) if np.isfinite(worst_float_dd) else None,
            "im_4x_ret": i4_val if np.isfinite(i4_val) else None,
            "im_4x_ret_pct": round(i4_val * 100.0, 2) if np.isfinite(i4_val) else None,
            "im_4x_float_dd_pct": round(i4_float_dd * 100.0, 2) if np.isfinite(i4_float_dd) else None,
            "excess_vs_im4x": (w_ret - i4_val) if np.isfinite(i4_val) else None,
            "excess_vs_im4x_pct": round((w_ret - i4_val) * 100.0, 2) if np.isfinite(i4_val) else None,
            "beat_im4x": bool(w_ret > i4_val) if np.isfinite(i4_val) else None,
        })

    ledger_df = pd.DataFrame(ledger_rows).sort_values("t0_date").reset_index(drop=True)
    wave_dates = ledger_df["t0_date"].tolist()
    wave_rets = ledger_df["wave_ret"].to_numpy(dtype=float)
    nw = len(wave_rets)

    ex_top3_idx = np.argsort(wave_rets)[:-3] if nw > 3 else np.arange(nw)
    ex_top3_rets = wave_rets[ex_top3_idx]
    ex_top3_excl = [wave_dates[i] for i in np.argsort(wave_rets)[-3:][::-1]] if nw > 3 else []

    ex924_mask = np.array([d != DEFAULT_924_DATE for d in wave_dates], dtype=bool)
    ex924_rets = wave_rets[ex924_mask] if ex924_mask.any() else wave_rets

    is_mask = np.array([d <= is_cutoff for d in wave_dates], dtype=bool)
    oos_mask = np.array([d >= oos_start for d in wave_dates], dtype=bool)
    is_rets = wave_rets[is_mask]
    oos_rets = wave_rets[oos_mask]

    worst_i = int(np.argmin(wave_rets))
    best_i = int(np.argmax(wave_rets))
    comp_nav = float(np.prod(1.0 + wave_rets))
    payoff = _payoff_ratio(wave_rets)

    res: dict[str, Any] = {
        "score_col": score_col,
        "ret_col": r_col,
        "idx4x_col": i4_col,
        "top_k": int(top_k),
        "n_waves": int(nw),
        "n_trades": int(len(picks_df)),
        "avg_k": round(float(ledger_df["k"].mean()), 2),
        "mean_ret": float(np.mean(wave_rets)),
        "mean_pct": round(float(np.mean(wave_rets) * 100.0), 2),
        "med_ret": float(np.median(wave_rets)),
        "med_pct": round(float(np.median(wave_rets) * 100.0), 2),
        "std_ret": float(np.std(wave_rets, ddof=1)) if nw > 1 else 0.0,
        "std_pct": round(float(np.std(wave_rets, ddof=1) * 100.0), 2) if nw > 1 else 0.0,
        "win_rate": float(np.mean(wave_rets > 0)),
        "win_pct": round(float(np.mean(wave_rets > 0) * 100.0), 1),
        "payoff": round(payoff, 2) if np.isfinite(payoff) else 99.0,
        "worst_wave": float(wave_rets[worst_i]),
        "worst_wave_pct": round(float(wave_rets[worst_i] * 100.0), 2),
        "worst_wave_date": wave_dates[worst_i],
        "best_wave": float(wave_rets[best_i]),
        "best_wave_pct": round(float(wave_rets[best_i] * 100.0), 2),
        "best_wave_date": wave_dates[best_i],
        "comp_nav": round(comp_nav, 4),
        "cum_ret": float(comp_nav - 1.0),
        "cum_ret_pct": round((comp_nav - 1.0) * 100.0, 2),
        "port_mdd_pct": round(_max_drawdown(wave_rets) * 100.0, 2),
        "ex_top3_mean": float(np.mean(ex_top3_rets)),
        "ex_top3_mean_pct": round(float(np.mean(ex_top3_rets) * 100.0), 2),
        "ex_top3_med_pct": round(float(np.median(ex_top3_rets) * 100.0), 2),
        "ex_top3_win_pct": round(float(np.mean(ex_top3_rets > 0) * 100.0), 1),
        "ex_top3_excluded_waves": ex_top3_excl,
        "ex_924_mean": float(np.mean(ex924_rets)),
        "ex_924_mean_pct": round(float(np.mean(ex924_rets) * 100.0), 2),
        "ex_924_med_pct": round(float(np.median(ex924_rets) * 100.0), 2),
        "ex_924_win_pct": round(float(np.mean(ex924_rets > 0) * 100.0), 1),
        "is_nw": int(len(is_rets)),
        "is_mean": float(np.mean(is_rets)) if len(is_rets) else None,
        "is_mean_pct": round(float(np.mean(is_rets) * 100.0), 2) if len(is_rets) else None,
        "is_med": float(np.median(is_rets)) if len(is_rets) else None,
        "is_med_pct": round(float(np.median(is_rets) * 100.0), 2) if len(is_rets) else None,
        "is_win_pct": round(float(np.mean(is_rets > 0) * 100.0), 1) if len(is_rets) else None,
        "oos_nw": int(len(oos_rets)),
        "oos_mean": float(np.mean(oos_rets)) if len(oos_rets) else None,
        "oos_mean_pct": round(float(np.mean(oos_rets) * 100.0), 2) if len(oos_rets) else None,
        "oos_med": float(np.median(oos_rets)) if len(oos_rets) else None,
        "oos_med_pct": round(float(np.median(oos_rets) * 100.0), 2) if len(oos_rets) else None,
        "oos_win_pct": round(float(np.mean(oos_rets > 0) * 100.0), 1) if len(oos_rets) else None,
        "wave_dates": wave_dates,
        "wave_rets": wave_rets,
        "im4x_rets": None,
        "ledger_df": ledger_df,
        "picks_df": picks_df.reset_index(drop=True),
    }

    if i4_col is not None and ledger_df["im_4x_ret"].notna().all():
        i4_rets = ledger_df["im_4x_ret"].to_numpy(dtype=float)
        i4_nav = float(np.prod(1.0 + i4_rets))
        diff4 = wave_rets - i4_rets
        res.update({
            "im4x_rets": i4_rets,
            "im4x_mean": float(np.mean(i4_rets)),
            "im4x_mean_pct": round(float(np.mean(i4_rets) * 100.0), 2),
            "im4x_med_pct": round(float(np.median(i4_rets) * 100.0), 2),
            "im4x_win_pct": round(float(np.mean(i4_rets > 0) * 100.0), 1),
            "im4x_comp_nav": round(i4_nav, 4),
            "im4x_cum_ret_pct": round((i4_nav - 1.0) * 100.0, 2),
            "im4x_worst_wave_pct": round(float(np.min(i4_rets) * 100.0), 2),
            "im4x_port_mdd_pct": round(_max_drawdown(i4_rets) * 100.0, 2),
            "excess_vs_im4x_mean": float(np.mean(diff4)),
            "excess_vs_im4x_mean_pct": round(float(np.mean(diff4) * 100.0), 2),
            "excess_vs_im4x_med_pct": round(float(np.median(diff4) * 100.0), 2),
            "beat_im4x_count": int(np.sum(wave_rets > i4_rets)),
            "beat_im4x_rate": float(np.mean(wave_rets > i4_rets)),
            "beat_im4x_pct": round(float(np.mean(wave_rets > i4_rets) * 100.0), 1),
        })

    return res


def wave_clustered_permutation_test(
    df: pd.DataFrame,
    score_col: str,
    top_k: int = 1,
    ret_col: str = "ret_h5",
    wave_col: str = "t0_date",
    n_perm: int = 10000,
    seed: int = 42,
    ascending: bool = False,
    pool_scope: str = "scored",
) -> dict[str, Any]:
    """
    Exact wave-clustered cross-sectional permutation test (Phipson & Smyth +1 estimator).

    Independently shuffles stock ranks within each wave `n_perm` times and samples `min(top_k, M_w)`
    stocks without replacement to form the exact null distribution under random selection.
    pool_scope='scored': permute among candidates with finite `score_col` and `ret_col` in each wave.
    pool_scope='all_valid_ret': permute among all candidates in `df` with finite `ret_col` (tests filter+rank).
    """
    obs = eval_scorecard_waves(
        df,
        score_col=score_col,
        top_k=top_k,
        ret_col=ret_col,
        wave_col=wave_col,
        ascending=ascending,
    )
    if obs["n_waves"] == 0:
        raise ValueError("No valid waves found for permutation test")

    r_col = obs["ret_col"]
    wave_dates = obs["wave_dates"]
    obs_rets = obs["wave_rets"]
    obs_mean = float(np.mean(obs_rets))
    obs_med = float(np.median(obs_rets))
    obs_win = float(np.mean(obs_rets > 0))

    if pool_scope == "scored":
        pool_mask = pd.to_numeric(df[score_col], errors="coerce").notna() & pd.to_numeric(df[r_col], errors="coerce").notna()
    elif pool_scope == "all_valid_ret":
        pool_mask = pd.to_numeric(df[r_col], errors="coerce").notna()
    else:
        raise ValueError(f"Unknown pool_scope '{pool_scope}', expected 'scored' or 'all_valid_ret'")

    pool_df = df.loc[pool_mask, [wave_col, r_col]].copy()
    pool_df[r_col] = pool_df[r_col].astype(float)
    pool_df[wave_col] = pool_df[wave_col].astype(str)
    grouped = {w: grp[r_col].to_numpy(dtype=float) for w, grp in pool_df.groupby(wave_col, sort=False)}

    rng = np.random.default_rng(seed)
    nw = len(wave_dates)
    perm_wave_mat = np.empty((n_perm, nw), dtype=float)
    pool_sizes: list[int] = []

    for wi, w_dt in enumerate(wave_dates):
        y_w = grouped[str(w_dt)]
        m_w = len(y_w)
        k_w = min(top_k, m_w)
        pool_sizes.append(m_w)
        if k_w == m_w:
            perm_wave_mat[:, wi] = float(np.mean(y_w))
        elif k_w == 1:
            idx = rng.integers(0, m_w, size=n_perm)
            perm_wave_mat[:, wi] = y_w[idx]
        else:
            # Chunked exact without-replacement sampling via random keys + argpartition
            chunk = 2000
            for start in range(0, n_perm, chunk):
                end = min(start + chunk, n_perm)
                u = rng.random((end - start, m_w))
                cols = np.argpartition(u, kth=k_w - 1, axis=1)[:, :k_w]
                perm_wave_mat[start:end, wi] = y_w[cols].mean(axis=1)

    perm_means = perm_wave_mat.mean(axis=1)
    perm_meds = np.median(perm_wave_mat, axis=1)
    perm_wins = (perm_wave_mat > 0).mean(axis=1)

    eps = 1e-12
    p_mean = float((1 + np.sum(perm_means >= obs_mean - eps)) / (1 + n_perm))
    p_med = float((1 + np.sum(perm_meds >= obs_med - eps)) / (1 + n_perm))
    p_win = float((1 + np.sum(perm_wins >= obs_win - eps)) / (1 + n_perm))

    null_mean = float(np.mean(perm_means))
    null_med = float(np.mean(perm_meds))

    return {
        "n_waves": int(nw),
        "n_perm": int(n_perm),
        "top_k": int(top_k),
        "pool_scope": pool_scope,
        "avg_pool_size": round(float(np.mean(pool_sizes)), 1),
        "min_pool_size": int(np.min(pool_sizes)),
        "obs_mean_pct": round(obs_mean * 100.0, 2),
        "obs_med_pct": round(obs_med * 100.0, 2),
        "obs_win_pct": round(obs_win * 100.0, 1),
        "null_mean_pct": round(null_mean * 100.0, 2),
        "null_med_pct": round(null_med * 100.0, 2),
        "null_mean_p05_pct": round(float(np.percentile(perm_means, 5) * 100.0), 2),
        "null_mean_p95_pct": round(float(np.percentile(perm_means, 95) * 100.0), 2),
        "null_mean_p99_pct": round(float(np.percentile(perm_means, 99) * 100.0), 2),
        "alpha_over_null_mean_pp": round((obs_mean - null_mean) * 100.0, 2),
        "alpha_over_null_med_pp": round((obs_med - null_med) * 100.0, 2),
        "p_one_sided_mean": round(p_mean, 5),
        "p_one_sided_med": round(p_med, 5),
        "p_one_sided_win": round(p_win, 5),
    }


def paired_wave_signflip_test(
    ret_a: Any,
    ret_b: Any,
    n_perm: int = 10000,
    seed: int = 42,
    exact_max_waves: int = 18,
) -> dict[str, Any]:
    """
    Exact paired wave-level sign-flip randomization test (H1: A > B).

    Uses full exact enumeration of all `2^N` sign assignments when `N <= exact_max_waves`,
    plus Monte Carlo sign-flip verification (`n_perm` iterations).
    """
    a, b = _align_pair(ret_a, ret_b)
    d = a - b
    nw = len(d)
    if nw == 0:
        raise ValueError("No valid paired observations")

    obs_mean = float(np.mean(d))
    obs_med = float(np.median(d))
    n_pos = int(np.sum(d > 0))
    n_neg = int(np.sum(d < 0))
    n_zero = int(np.sum(d == 0))
    eps = 1e-12

    rng = np.random.default_rng(seed)
    signs_mc = rng.choice((-1.0, 1.0), size=(n_perm, nw))
    mc_d = signs_mc * d[None, :]
    mc_means = mc_d.mean(axis=1)
    mc_meds = np.median(mc_d, axis=1)

    p_mc_1s = float((1 + np.sum(mc_means >= obs_mean - eps)) / (1 + n_perm))
    p_mc_2s = float((1 + np.sum(np.abs(mc_means) >= abs(obs_mean) - eps)) / (1 + n_perm))
    p_mc_med_1s = float((1 + np.sum(mc_meds >= obs_med - eps)) / (1 + n_perm))

    p_ex_1s: Optional[float] = None
    p_ex_2s: Optional[float] = None
    p_ex_med_1s: Optional[float] = None
    method = "monte_carlo"

    if nw <= exact_max_waves:
        total = 1 << nw
        bit_pos = np.arange(nw, dtype=np.uint32)
        chunk = 32768
        ge_mean = 0
        ge_abs_mean = 0
        ge_med = 0
        for start in range(0, total, chunk):
            end = min(start + chunk, total)
            ints = np.arange(start, end, dtype=np.uint32)[:, None]
            sgn = np.where(((ints >> bit_pos) & 1) == 1, 1.0, -1.0)
            signed_d = sgn * d[None, :]
            m_vals = signed_d.mean(axis=1)
            med_vals = np.median(signed_d, axis=1)
            ge_mean += int(np.sum(m_vals >= obs_mean - eps))
            ge_abs_mean += int(np.sum(np.abs(m_vals) >= abs(obs_mean) - eps))
            ge_med += int(np.sum(med_vals >= obs_med - eps))
        p_ex_1s = float(ge_mean / total)
        p_ex_2s = float(ge_abs_mean / total)
        p_ex_med_1s = float(ge_med / total)
        method = f"exact_enum_2^{nw}"

    return {
        "n_waves": int(nw),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "win_rate_a_gt_b_pct": round(float((n_pos / nw) * 100.0), 1),
        "mean_a_pct": round(float(np.mean(a) * 100.0), 2),
        "mean_b_pct": round(float(np.mean(b) * 100.0), 2),
        "mean_diff_pp": round(obs_mean * 100.0, 2),
        "med_diff_pp": round(obs_med * 100.0, 2),
        "p_one_sided_mean": round(p_ex_1s if p_ex_1s is not None else p_mc_1s, 5),
        "p_two_sided_mean": round(p_ex_2s if p_ex_2s is not None else p_mc_2s, 5),
        "p_one_sided_med": round(p_ex_med_1s if p_ex_med_1s is not None else p_mc_med_1s, 5),
        "p_exact_one_sided_mean": round(p_ex_1s, 5) if p_ex_1s is not None else None,
        "p_mc_one_sided_mean": round(p_mc_1s, 5),
        "method": method,
    }


def wave_block_bootstrap_ci(
    wave_rets: Any,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
    benchmark_rets: Optional[Any] = None,
) -> dict[str, Any]:
    """
    Wave-level block bootstrap confidence intervals for mean, median, win rate,
    and (optionally) paired excess return over a benchmark such as 4x IM futures.
    """
    r = np.asarray(wave_rets, dtype=float).ravel()
    r = r[np.isfinite(r)]
    nw = len(r)
    if nw == 0:
        raise ValueError("wave_rets is empty")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, size=(n_boot, nw))
    boot_r = r[idx]
    boot_means = boot_r.mean(axis=1)
    boot_meds = np.median(boot_r, axis=1)
    boot_wins = (boot_r > 0).mean(axis=1)

    lo_q = ((1.0 - ci) / 2.0) * 100.0
    hi_q = ((1.0 + ci) / 2.0) * 100.0

    out: dict[str, Any] = {
        "n_waves": int(nw),
        "n_boot": int(n_boot),
        "ci_level": float(ci),
        "obs_mean_pct": round(float(np.mean(r) * 100.0), 2),
        "mean_ci_pct": [
            round(float(np.percentile(boot_means, lo_q) * 100.0), 2),
            round(float(np.percentile(boot_means, hi_q) * 100.0), 2),
        ],
        "obs_med_pct": round(float(np.median(r) * 100.0), 2),
        "med_ci_pct": [
            round(float(np.percentile(boot_meds, lo_q) * 100.0), 2),
            round(float(np.percentile(boot_meds, hi_q) * 100.0), 2),
        ],
        "obs_win_pct": round(float(np.mean(r > 0) * 100.0), 1),
        "win_ci_pct": [
            round(float(np.percentile(boot_wins, lo_q) * 100.0), 1),
            round(float(np.percentile(boot_wins, hi_q) * 100.0), 1),
        ],
        "prob_mean_gt_0": round(float(np.mean(boot_means > 0)), 4),
        "prob_med_gt_0": round(float(np.mean(boot_meds > 0)), 4),
        "prob_win_gt_50": round(float(np.mean(boot_wins > 0.5)), 4),
    }

    if benchmark_rets is not None:
        r_al, b_al = _align_pair(wave_rets, benchmark_rets)
        if len(r_al) != nw:
            idx = rng.integers(0, len(r_al), size=(n_boot, len(r_al)))
            boot_r = r_al[idx]
        boot_b = b_al[idx]
        boot_diff = boot_r - boot_b
        ex_means = boot_diff.mean(axis=1)
        ex_meds = np.median(boot_diff, axis=1)
        beat_rates = (boot_diff > 0).mean(axis=1)
        out.update({
            "obs_excess_mean_pp": round(float(np.mean(r_al - b_al) * 100.0), 2),
            "excess_mean_ci_pp": [
                round(float(np.percentile(ex_means, lo_q) * 100.0), 2),
                round(float(np.percentile(ex_means, hi_q) * 100.0), 2),
            ],
            "obs_excess_med_pp": round(float(np.median(r_al - b_al) * 100.0), 2),
            "excess_med_ci_pp": [
                round(float(np.percentile(ex_meds, lo_q) * 100.0), 2),
                round(float(np.percentile(ex_meds, hi_q) * 100.0), 2),
            ],
            "beat_rate_ci_pct": [
                round(float(np.percentile(beat_rates, lo_q) * 100.0), 1),
                round(float(np.percentile(beat_rates, hi_q) * 100.0), 1),
            ],
            "prob_excess_mean_gt_0": round(float(np.mean(ex_means > 0)), 4),
            "prob_excess_med_gt_0": round(float(np.mean(ex_meds > 0)), 4),
            "prob_beat_gt_50": round(float(np.mean(beat_rates > 0.5)), 4),
        })

    return out


def exact_wilcoxon_and_ttest(diff_arr: Any, exact_max_nonzero: int = 20, mc_n: int = 100000, seed: int = 42) -> dict[str, Any]:
    """
    Compute exact Wilcoxon signed-rank test (exact combinatorial enumeration even with ties
    for N <= 20), small-sample Student's t-test, exact binomial sign test, and Hodges-Lehmann
    robust location estimator (median of Walsh averages).
    """
    d = np.asarray(diff_arr, dtype=float).ravel()
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        raise ValueError("diff_arr has no finite values")

    mean_val = float(np.mean(d))
    med_val = float(np.median(d))
    std_val = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_val = std_val / math.sqrt(n) if n > 1 else 0.0

    # Hodges-Lehmann estimator: median of all Walsh averages (d_i + d_j)/2 for i <= j
    ii, jj = np.triu_indices(n)
    walsh = 0.5 * (d[ii] + d[jj])
    hl_est = float(np.median(walsh))

    # Small-sample t-test
    if n > 1 and std_val > 1e-15:
        t_res_1s = stats.ttest_1samp(d, 0.0, alternative="greater")
        t_res_2s = stats.ttest_1samp(d, 0.0, alternative="two-sided")
        t_stat = float(t_res_1s.statistic)
        t_p_1s = float(t_res_1s.pvalue)
        t_p_2s = float(t_res_2s.pvalue)
    else:
        t_stat = float("inf") if mean_val > 0 else (float("-inf") if mean_val < 0 else 0.0)
        t_p_1s = 0.0 if mean_val > 0 else 1.0
        t_p_2s = 0.0 if mean_val != 0 else 1.0

    # Exact binomial sign test
    n_pos = int(np.sum(d > 0))
    n_neg = int(np.sum(d < 0))
    n_nz = n_pos + n_neg
    binom_p_1s = float(stats.binomtest(n_pos, n_nz, p=0.5, alternative="greater").pvalue) if n_nz > 0 else 1.0

    # Exact Wilcoxon signed-rank test (handles ties cleanly without asymptotic warning)
    d_nz = d[d != 0]
    m = len(d_nz)
    if m == 0:
        w_stat, w_p_1s, w_p_2s, w_method = 0.0, 1.0, 1.0, "degenerate_all_zero"
    else:
        ranks = stats.rankdata(np.abs(d_nz), method="average")
        w_plus = float(np.sum(ranks[d_nz > 0]))
        total_rank_sum = float(np.sum(ranks))
        w_stat = w_plus
        eps = 1e-12
        if m <= exact_max_nonzero:
            total_comb = 1 << m
            bit_pos = np.arange(m, dtype=np.uint32)
            chunk = 65536
            ge_cnt = 0
            le_cnt = 0
            ext_cnt = 0
            obs_dev = abs(w_plus - 0.5 * total_rank_sum)
            for start in range(0, total_comb, chunk):
                end = min(start + chunk, total_comb)
                ints = np.arange(start, end, dtype=np.uint32)[:, None]
                bits = ((ints >> bit_pos) & 1).astype(np.float64)
                wp_null = bits @ ranks
                ge_cnt += int(np.sum(wp_null >= w_plus - eps))
                le_cnt += int(np.sum(wp_null <= w_plus + eps))
                ext_cnt += int(np.sum(np.abs(wp_null - 0.5 * total_rank_sum) >= obs_dev - eps))
            w_p_1s = float(ge_cnt / total_comb)
            w_p_2s = float(min(1.0, ext_cnt / total_comb))
            w_method = f"exact_signed_rank_2^{m}"
        elif len(np.unique(ranks)) == m and m == n:
            res_1s = stats.wilcoxon(d_nz, alternative="greater", method="exact")
            res_2s = stats.wilcoxon(d_nz, alternative="two-sided", method="exact")
            w_p_1s = float(res_1s.pvalue)
            w_p_2s = float(res_2s.pvalue)
            w_method = "scipy_exact"
        else:
            rng = np.random.default_rng(seed)
            bits = rng.integers(0, 2, size=(mc_n, m), dtype=np.int8).astype(np.float64)
            wp_null = bits @ ranks
            obs_dev = abs(w_plus - 0.5 * total_rank_sum)
            w_p_1s = float((1 + np.sum(wp_null >= w_plus - eps)) / (1 + mc_n))
            w_p_2s = float((1 + np.sum(np.abs(wp_null - 0.5 * total_rank_sum) >= obs_dev - eps)) / (1 + mc_n))
            w_method = f"mc_signed_rank_{mc_n}"

    return {
        "n": int(n),
        "n_nonzero": int(m),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "mean_pct": round(mean_val * 100.0, 2),
        "med_pct": round(med_val * 100.0, 2),
        "std_pct": round(std_val * 100.0, 2),
        "hodges_lehmann_pct": round(hl_est * 100.0, 2),
        "t_stat": round(t_stat, 3) if np.isfinite(t_stat) else None,
        "t_p_one_sided": round(t_p_1s, 5),
        "t_p_two_sided": round(t_p_2s, 5),
        "wilcoxon_stat": round(w_stat, 2),
        "wilcoxon_p_one_sided": round(w_p_1s, 5),
        "wilcoxon_p_two_sided": round(w_p_2s, 5),
        "wilcoxon_method": w_method,
        "binom_p_one_sided": round(binom_p_1s, 5),
    }


def lowo_nested_cv(
    df: pd.DataFrame,
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame], Any],
    wave_col: str = "t0_date",
    return_details: bool = False,
) -> Any:
    """
    Strict Leave-One-Wave-Out (LOWO) nested cross-validation.

    For every wave `w`, fits parameters exclusively on the remaining `N - 1` waves
    and predicts blind scores for `test_df` of wave `w`. Returns 100% OOS concatenated scores.
    `fit_predict_fn(train_df, test_df)` may return either `pred_scores` or `(pred_scores, meta_dict)`.
    """
    if wave_col not in df.columns:
        raise KeyError(f"wave_col '{wave_col}' not found in DataFrame")

    waves = sorted(df[wave_col].astype(str).unique())
    oof_scores = pd.Series(np.nan, index=df.index, dtype=float)
    fold_details: list[dict[str, Any]] = []

    wave_series = df[wave_col].astype(str)
    for w in waves:
        test_mask = wave_series == w
        train_df = df.loc[~test_mask].copy()
        test_df = df.loc[test_mask].copy()

        assert set(train_df[wave_col].astype(str)).isdisjoint(set(test_df[wave_col].astype(str))), (
            f"Leakage detected in LOWO fold {w}"
        )

        out = fit_predict_fn(train_df, test_df)
        meta: dict[str, Any] = {}
        if isinstance(out, tuple) and len(out) == 2:
            pred, maybe_meta = out
            if isinstance(maybe_meta, dict):
                meta = maybe_meta
        else:
            pred = out

        if isinstance(pred, pd.Series):
            pred_arr = pred.reindex(test_df.index).to_numpy(dtype=float)
        else:
            pred_arr = np.asarray(pred, dtype=float).ravel()
            if len(pred_arr) != len(test_df):
                raise ValueError(f"Fold {w}: predicted length {len(pred_arr)} != test_df length {len(test_df)}")

        oof_scores.loc[test_df.index] = pred_arr
        fold_details.append({
            "wave": w,
            "n_train_rows": int(len(train_df)),
            "n_train_waves": int(train_df[wave_col].nunique()),
            "n_test_rows": int(len(test_df)),
            "n_finite_pred": int(np.isfinite(pred_arr).sum()),
            **meta,
        })

    if return_details:
        return oof_scores, pd.DataFrame(fold_details)
    return oof_scores


def _perf_metric_matrix(arr: np.ndarray, metric: str) -> np.ndarray:
    """Compute column-wise Sharpe (mean/std) or mean for a 2D wave-by-strategy array."""
    means = np.mean(arr, axis=0)
    if metric == "mean":
        return means
    if metric == "sharpe":
        stds = np.std(arr, axis=0, ddof=1)
        out = np.zeros_like(means)
        pos = stds > 1e-12
        out[pos] = means[pos] / stds[pos]
        out[~pos & (means > 0)] = 10.0
        out[~pos & (means < 0)] = -10.0
        return out
    raise ValueError(f"Unsupported metric '{metric}'; use 'sharpe' or 'mean'")


def cscv_pbo_and_dsr(
    strategy_matrix_waves: Any,
    n_trials: Optional[int] = None,
    n_splits: Optional[int] = None,
    metric: str = "sharpe",
    seed: int = 42,
    max_combos: int = 5000,
) -> dict[str, Any]:
    """
    Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (PBO)
    and Deflated Sharpe Ratio (DSR) tailored for discrete wave-level return matrices `(W, M)`.
    """
    if isinstance(strategy_matrix_waves, pd.DataFrame):
        col_names = list(strategy_matrix_waves.columns.astype(str))
        mat = strategy_matrix_waves.to_numpy(dtype=float)
    else:
        mat = np.asarray(strategy_matrix_waves, dtype=float)
        if mat.ndim == 1:
            mat = mat[:, None]
        col_names = [f"strat_{i}" for i in range(mat.shape[1])]

    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix (W, M), got shape {mat.shape}")

    valid_rows = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid_rows]
    w_cnt, m_cnt = mat.shape
    if w_cnt < 4:
        raise ValueError(f"Need at least 4 waves for CSCV/DSR, got {w_cnt}")

    eff_trials = int(max(m_cnt, n_trials)) if n_trials is not None else int(m_cnt)

    # Full-sample per-wave Sharpe ratios across M columns
    full_means = np.mean(mat, axis=0)
    full_stds = np.std(mat, axis=0, ddof=1)
    full_srs = np.where(full_stds > 1e-12, full_means / full_stds, 0.0)
    best_idx = int(np.argmax(full_srs))
    best_rets = mat[:, best_idx]
    sr_hat = float(full_srs[best_idx])

    gamma_3 = float(stats.skew(best_rets, bias=False)) if w_cnt >= 3 and np.std(best_rets, ddof=1) > 1e-12 else 0.0
    gamma_4 = float(stats.kurtosis(best_rets, fisher=False, bias=False)) if w_cnt >= 4 and np.std(best_rets, ddof=1) > 1e-12 else 3.0

    # Probabilistic Sharpe Ratio (vs benchmark SR0 = 0)
    denom_sq = max(1e-6, 1.0 - gamma_3 * sr_hat + 0.25 * (gamma_4 - 1.0) * (sr_hat ** 2))
    psr_z = sr_hat * math.sqrt(max(1, w_cnt - 1)) / math.sqrt(denom_sq)
    psr = float(stats.norm.cdf(psr_z))

    # Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
    if eff_trials <= 1:
        sr_0 = 0.0
        dsr = psr
        var_sr: Optional[float] = 0.0
    elif m_cnt >= 2:
        var_sr = float(np.var(full_srs, ddof=1))
        z1 = float(stats.norm.ppf(1.0 - 1.0 / eff_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (eff_trials * math.e)))
        sr_0 = math.sqrt(max(0.0, var_sr)) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)
        dsr_z = (sr_hat - sr_0) * math.sqrt(max(1, w_cnt - 1)) / math.sqrt(denom_sq)
        dsr = float(stats.norm.cdf(dsr_z))
    else:
        # M == 1 but caller specified n_trials > 1 without competing trial matrix
        var_sr = None
        sr_0 = None
        dsr = None

    # CSCV PBO (requires M >= 2)
    pbo_info: dict[str, Any]
    if m_cnt < 2 or w_cnt < 6:
        pbo_info = {
            "pbo": None,
            "pbo_note": "CSCV requires M >= 2 competing configurations and W >= 6 waves",
            "n_cscv_splits": 0,
            "n_blocks_S": 0,
        }
    else:
        if n_splits is None:
            s_blocks = 8 if w_cnt < 20 else (10 if w_cnt < 28 else 12)
        else:
            s_blocks = int(n_splits)
        if s_blocks % 2 != 0:
            s_blocks -= 1
        s_blocks = max(4, min(s_blocks, w_cnt if w_cnt % 2 == 0 else w_cnt - 1))

        blocks = np.array_split(np.arange(w_cnt), s_blocks)
        half = s_blocks // 2
        all_combos = list(itertools.combinations(range(s_blocks), half))
        if len(all_combos) > max_combos:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(all_combos), size=max_combos, replace=False)
            combos = [all_combos[i] for i in sel]
        else:
            combos = all_combos

        logits = np.empty(len(combos), dtype=float)
        oos_losses = np.empty(len(combos), dtype=bool)
        rank_corrs = np.empty(len(combos), dtype=float)

        for ci, is_blocks in enumerate(combos):
            is_set = set(is_blocks)
            is_idx = np.concatenate([blocks[b] for b in range(s_blocks) if b in is_set])
            oos_idx = np.concatenate([blocks[b] for b in range(s_blocks) if b not in is_set])

            perf_is = _perf_metric_matrix(mat[is_idx], metric)
            perf_oos = _perf_metric_matrix(mat[oos_idx], metric)

            n_star = int(np.argmax(perf_is))
            oos_ranks = stats.rankdata(perf_oos, method="average")
            omega = float(oos_ranks[n_star] / (m_cnt + 1.0))
            omega = min(max(omega, 1.0 / (m_cnt + 1.0)), m_cnt / (m_cnt + 1.0))
            logits[ci] = math.log(omega / (1.0 - omega))
            oos_losses[ci] = bool(np.mean(mat[oos_idx, n_star]) <= 0.0)
            rc = stats.spearmanr(perf_is, perf_oos).statistic
            rank_corrs[ci] = float(rc) if np.isfinite(rc) else 0.0

        pbo_val = float(np.mean(logits <= 0.0))
        pbo_info = {
            "pbo": round(pbo_val, 4),
            "pbo_mean_logit": round(float(np.mean(logits)), 4),
            "pbo_med_logit": round(float(np.median(logits)), 4),
            "pbo_prob_oos_loss": round(float(np.mean(oos_losses)), 4),
            "is_oos_rank_corr_mean": round(float(np.mean(rank_corrs)), 4),
            "n_cscv_splits": int(len(combos)),
            "n_blocks_S": int(s_blocks),
        }

    return {
        "n_waves": int(w_cnt),
        "n_strategies": int(m_cnt),
        "n_trials_used": int(eff_trials),
        "best_strategy": col_names[best_idx],
        "best_per_wave_sharpe": round(sr_hat, 4),
        "skewness": round(gamma_3, 3),
        "kurtosis_pearson": round(gamma_4, 3),
        "psr_vs_zero": round(psr, 4),
        "sr0_hurdle": round(sr_0, 4) if sr_0 is not None else None,
        "dsr": round(dsr, 4) if dsr is not None else None,
        "trial_sr_var": round(var_sr, 4) if var_sr is not None else None,
        **pbo_info,
    }


def _build_factor_matrix(
    df: pd.DataFrame,
    factor_cols: list[str],
    wave_col: str,
    score_mode: str,
) -> pd.DataFrame:
    """Prepare factor matrix in either raw 'linear' mode or wave-wise 'pct_rank' mode."""
    work = df.copy()
    if score_mode == "linear":
        for c in factor_cols:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        return work
    if score_mode == "pct_rank":
        for c in factor_cols:
            work[c] = pd.to_numeric(work[c], errors="coerce")
            work[c] = work.groupby(wave_col, sort=False)[c].rank(pct=True)
        return work
    raise ValueError(f"Unsupported score_mode '{score_mode}'; use 'linear' or 'pct_rank'")


def ablation_and_weight_perturbation(
    df: pd.DataFrame,
    factor_weights: dict[str, float],
    top_k: int = 1,
    ret_col: str = "ret_h5",
    idx4x_col: str = "im_4x_h5",
    wave_col: str = "t0_date",
    perturb: float = 0.30,
    n_perturb: int = 500,
    seed: int = 42,
    score_mode: str = "linear",
) -> dict[str, Any]:
    """
    Run Leave-One-Factor-Out ablation and `n_perturb` random ±30% weight perturbations.
    """
    if not factor_weights:
        raise ValueError("factor_weights cannot be empty")
    factor_cols = list(factor_weights.keys())
    for c in factor_cols:
        if c not in df.columns:
            raise KeyError(f"Factor column '{c}' not found in DataFrame")

    r_col = _resolve_required_col(df, ret_col, "ret_h5", ("H5_CLOSE", "net_ret"))
    tie_col = _get_tie_col(df)

    work = _build_factor_matrix(df, factor_cols, wave_col=wave_col, score_mode=score_mode)
    need_cols = factor_cols + [r_col]
    valid = work[need_cols].notna().all(axis=1)
    work = work.loc[valid].copy()
    work[r_col] = work[r_col].astype(float)

    weights_vec = np.array([float(factor_weights[c]) for c in factor_cols], dtype=float)
    work["__full_score__"] = work[factor_cols].to_numpy(dtype=float) @ weights_vec

    full_eval = eval_scorecard_waves(
        work,
        score_col="__full_score__",
        top_k=top_k,
        ret_col=r_col,
        idx4x_col=idx4x_col,
        wave_col=wave_col,
    )
    full_rets = full_eval["wave_rets"]

    # Leave-One-Factor-Out ablation
    ablation_rows: list[dict[str, Any]] = []
    for fi, fcol in enumerate(factor_cols):
        if len(factor_cols) == 1:
            break
        rem_cols = [c for c in factor_cols if c != fcol]
        rem_w = np.array([float(factor_weights[c]) for c in rem_cols], dtype=float)
        if np.all(rem_w == 0.0):
            continue
        col_ab = f"__ablate_{fi}__"
        work[col_ab] = work[rem_cols].to_numpy(dtype=float) @ rem_w
        ev_ab = eval_scorecard_waves(
            work,
            score_col=col_ab,
            top_k=top_k,
            ret_col=r_col,
            idx4x_col=idx4x_col,
            wave_col=wave_col,
        )
        sf = paired_wave_signflip_test(full_rets, ev_ab["wave_rets"], n_perm=5000, seed=seed + fi)
        delta_mean = (full_eval["mean_ret"] - ev_ab["mean_ret"]) * 100.0
        delta_med = (full_eval["med_ret"] - ev_ab["med_ret"]) * 100.0
        delta_oos = (
            (full_eval["oos_mean"] - ev_ab["oos_mean"]) * 100.0
            if (full_eval["oos_mean"] is not None and ev_ab["oos_mean"] is not None)
            else None
        )
        delta_ex3 = (full_eval["ex_top3_mean"] - ev_ab["ex_top3_mean"]) * 100.0

        # Redundant/harmful if dropping it improves BOTH mean and median, or improves mean >= 0.30pp without hurting median
        is_harmful = bool((delta_mean < -1e-6 and delta_med <= 1e-6) or (delta_mean <= -0.30 and delta_med <= 0.10))
        is_zero_effect = bool(abs(delta_mean) < 1e-6 and abs(delta_med) < 1e-6)

        ablation_rows.append({
            "dropped_factor": fcol,
            "weight": float(factor_weights[fcol]),
            "ablated_mean_pct": ev_ab["mean_pct"],
            "ablated_med_pct": ev_ab["med_pct"],
            "ablated_win_pct": ev_ab["win_pct"],
            "ablated_ex3_pct": ev_ab["ex_top3_mean_pct"],
            "ablated_oos_pct": ev_ab["oos_mean_pct"],
            "delta_mean_pp": round(delta_mean, 2),
            "delta_med_pp": round(delta_med, 2),
            "delta_oos_pp": round(delta_oos, 2) if delta_oos is not None else None,
            "delta_ex3_pp": round(delta_ex3, 2),
            "p_full_gt_ablated": sf["p_one_sided_mean"],
            "is_harmful_or_redundant": is_harmful,
            "is_zero_effect": is_zero_effect,
        })

    # Vectorized weight perturbation across waves
    rng = np.random.default_rng(seed)
    mults = rng.uniform(1.0 - perturb, 1.0 + perturb, size=(len(factor_cols), n_perturb))
    w_pert = weights_vec[:, None] * mults  # shape (F, n_perturb)

    if tie_col is not None:
        work = work.sort_values([wave_col, tie_col], ascending=[True, True], kind="mergesort")
    else:
        work = work.sort_values([wave_col], ascending=[True], kind="mergesort")

    wave_dates = full_eval["wave_dates"]
    nw = len(wave_dates)
    pert_wave_rets = np.empty((n_perturb, nw), dtype=float)
    groups = {str(k): grp for k, grp in work.groupby(work[wave_col].astype(str), sort=False)}

    for wi, w_dt in enumerate(wave_dates):
        grp = groups[str(w_dt)]
        x_w = grp[factor_cols].to_numpy(dtype=float)  # (M_w, F)
        y_w = grp[r_col].to_numpy(dtype=float)        # (M_w,)
        m_w = len(y_w)
        k_w = min(top_k, m_w)
        scores_mat = np.round(x_w @ w_pert, 12)  # (M_w, n_perturb)
        # Tiny deterministic tie-breaker preserving ascending ticker order (smaller index = slightly larger tie-break)
        tie_eps = (np.arange(m_w, 0, -1, dtype=float) * 1e-13)[:, None]
        scores_mat = scores_mat + tie_eps
        top_idx = np.argpartition(-scores_mat, kth=k_w - 1, axis=0)[:k_w, :]  # (k_w, n_perturb)
        pert_wave_rets[:, wi] = y_w[top_idx].mean(axis=0)

    pert_means = pert_wave_rets.mean(axis=1)
    pert_meds = np.median(pert_wave_rets, axis=1)
    pert_wins = (pert_wave_rets > 0).mean(axis=1)

    full_mean = full_eval["mean_ret"]
    full_med = full_eval["med_ret"]
    ret_ratio_med = float(np.median(pert_means) / full_mean) if abs(full_mean) > 1e-12 else 0.0
    ret_ratio_min = float(np.min(pert_means) / full_mean) if abs(full_mean) > 1e-12 else 0.0
    med_ratio_med = float(np.median(pert_meds) / full_med) if abs(full_med) > 1e-12 else 0.0

    return {
        "score_mode": score_mode,
        "top_k": int(top_k),
        "perturb_pct": round(perturb * 100.0, 1),
        "n_perturb": int(n_perturb),
        "full_mean_pct": full_eval["mean_pct"],
        "full_med_pct": full_eval["med_pct"],
        "full_win_pct": full_eval["win_pct"],
        "ablation": ablation_rows,
        "perturbation": {
            "mean_median_pct": round(float(np.median(pert_means) * 100.0), 2),
            "mean_min_pct": round(float(np.min(pert_means) * 100.0), 2),
            "mean_p05_pct": round(float(np.percentile(pert_means, 5) * 100.0), 2),
            "mean_p95_pct": round(float(np.percentile(pert_means, 95) * 100.0), 2),
            "mean_max_pct": round(float(np.max(pert_means) * 100.0), 2),
            "med_median_pct": round(float(np.median(pert_meds) * 100.0), 2),
            "med_min_pct": round(float(np.min(pert_meds) * 100.0), 2),
            "win_median_pct": round(float(np.median(pert_wins) * 100.0), 1),
            "retention_ratio_mean_med": round(ret_ratio_med, 4),
            "retention_ratio_mean_min": round(ret_ratio_min, 4),
            "retention_ratio_med_med": round(med_ratio_med, 4),
            "pct_perturbs_mean_gt_0": round(float(np.mean(pert_means > 0) * 100.0), 1),
            "pct_perturbs_retain_85": round(
                float(np.mean(pert_means >= 0.85 * full_mean) * 100.0) if full_mean > 0 else 0.0, 1
            ),
            "worst_perturb_positive": bool(np.min(pert_means) > 0),
        },
    }


def check_7_small_sample_gates(audit_res: dict[str, Any]) -> dict[str, Any]:
    """
    Score a strategy against the 7 mandatory small-sample anti-overfitting gates (PASS / CONDITIONAL / FAIL).

    Expected keys in `audit_res`:
      - model_eval: dict from `eval_scorecard_waves`
      - lowo_eval: optional dict from `eval_scorecard_waves` on LOWO predictions (defaults to model_eval)
      - baseline_eval: optional dict from `eval_scorecard_waves` for baseline comparator
      - perm_test: dict from `wave_clustered_permutation_test`
      - paired_vs_baseline: optional dict from `paired_wave_signflip_test` vs baseline
      - paired_vs_im4x: optional dict from `paired_wave_signflip_test` vs 4x IM futures
      - ablation_perturb: optional dict from `ablation_and_weight_perturbation`
      - cscv_dsr: optional dict from `cscv_pbo_and_dsr`
      - is_baseline: bool (True when auditing the baseline benchmark itself)
    """
    m_ev = audit_res["model_eval"]
    l_ev = audit_res.get("lowo_eval") or m_ev
    b_ev = audit_res.get("baseline_eval")
    perm = audit_res["perm_test"]
    p_base = audit_res.get("paired_vs_baseline")
    p_im4 = audit_res.get("paired_vs_im4x")
    ab_pt = audit_res.get("ablation_perturb")
    cscv = audit_res.get("cscv_dsr")
    is_base = bool(audit_res.get("is_baseline", False))

    gates: dict[str, dict[str, Any]] = {}

    def _fmt_p(v: Optional[float]) -> str:
        return f"{v:+.2f}%" if v is not None else "NA"

    # Gate 1: LOWO beats baseline (mean & median) AND beats random pick p < 0.05
    p_rand = float(perm["p_one_sided_mean"])
    if is_base or b_ev is None:
        g1_status = "PASS" if p_rand < 0.05 else ("CONDITIONAL" if p_rand < 0.10 else "FAIL")
        g1_msg = (
            f"基线自身（无先验基线可比）：单波均值 {l_ev['mean_pct']:+.2f}% / 中位 {l_ev['med_pct']:+.2f}%，"
            f"波次内随机选股置换 p={p_rand:.4f}"
        )
    else:
        beats_m = l_ev["mean_ret"] > b_ev["mean_ret"]
        beats_md = l_ev["med_ret"] > b_ev["med_ret"]
        if beats_m and beats_md and p_rand < 0.05:
            g1_status = "PASS"
        elif (beats_m or beats_md) and p_rand < 0.10:
            g1_status = "CONDITIONAL"
        else:
            g1_status = "FAIL"
        g1_msg = (
            f"LOWO 均值 {l_ev['mean_pct']:+.2f}% vs 基线 {b_ev['mean_pct']:+.2f}%；"
            f"中位 {l_ev['med_pct']:+.2f}% vs 基线 {b_ev['med_pct']:+.2f}%；置换 p={p_rand:.4f}"
        )
    gates["gate1_lowo_and_perm"] = {"status": g1_status, "detail": g1_msg, "perm_p": p_rand}

    # Gate 2: Paired wave sign-flip test vs simple baseline
    if is_base or p_base is None:
        g2_status = "CONDITIONAL"
        g2_msg = "当前为基线自身基准体检，待 Wave 2 多因子打分表发起配对挑战"
        g2_p = None
    else:
        diff_pp = float(p_base["mean_diff_pp"])
        g2_p = float(p_base["p_one_sided_mean"])
        if diff_pp > 0 and g2_p < 0.05:
            g2_status = "PASS"
        elif diff_pp > 0 and g2_p < 0.20:
            g2_status = "CONDITIONAL"
        else:
            g2_status = "FAIL"
        g2_msg = (
            f"相对基线均值差 {diff_pp:+.2f}pp / 中位差 {p_base['med_diff_pp']:+.2f}pp，"
            f"逐波胜率 {p_base['win_rate_a_gt_b_pct']}%，配对符号翻转 p={g2_p:.4f}"
        )
    gates["gate2_paired_vs_baseline"] = {"status": g2_status, "detail": g2_msg, "p_one_sided": g2_p}

    # Gate 3: ExTop3 & Ex924 remain robustly positive and beat baseline
    ex3 = float(m_ev["ex_top3_mean"])
    ex924 = float(m_ev["ex_924_mean"])
    if is_base or b_ev is None:
        g3_status = "PASS" if (ex3 > 0 and ex924 > 0) else "FAIL"
        g3_msg = f"ExTop3={m_ev['ex_top3_mean_pct']:+.2f}%，Ex924={m_ev['ex_924_mean_pct']:+.2f}%（均保持正收益）"
    else:
        b_ex3 = float(b_ev["ex_top3_mean"])
        b_ex924 = float(b_ev["ex_924_mean"])
        if ex3 > 0 and ex924 > 0 and ex3 > b_ex3 and ex924 > b_ex924:
            g3_status = "PASS"
        elif ex3 > 0 and ex924 > 0 and (ex3 > b_ex3 or ex924 > b_ex924):
            g3_status = "CONDITIONAL"
        else:
            g3_status = "FAIL"
        g3_msg = (
            f"ExTop3 {m_ev['ex_top3_mean_pct']:+.2f}% vs 基线 {b_ev['ex_top3_mean_pct']:+.2f}%；"
            f"Ex924 {m_ev['ex_924_mean_pct']:+.2f}% vs 基线 {b_ev['ex_924_mean_pct']:+.2f}%"
        )
    gates["gate3_ex_outliers"] = {"status": g3_status, "detail": g3_msg}

    # Gate 4: Strict IS (2022-2024H1) & OOS (2024H2-2026) both beat baseline without OOS collapse
    is_m = m_ev.get("is_mean")
    oos_m = m_ev.get("oos_mean")
    oos_md = m_ev.get("oos_med")
    non_collapse = (
        oos_m is not None
        and oos_md is not None
        and oos_m > 0
        and oos_md > 0
        and (is_m is None or is_m <= 0 or oos_m >= 0.50 * is_m)
    )
    if is_base or b_ev is None:
        g4_status = "PASS" if (non_collapse and (is_m is not None and is_m > 0)) else ("CONDITIONAL" if non_collapse else "FAIL")
        g4_msg = f"IS={_fmt_p(m_ev.get('is_mean_pct'))}（n={m_ev['is_nw']}），OOS={_fmt_p(m_ev.get('oos_mean_pct'))}（中位 {_fmt_p(m_ev.get('oos_med_pct'))}，n={m_ev['oos_nw']}）"
    else:
        b_is = b_ev.get("is_mean")
        b_oos = b_ev.get("oos_mean")
        beats_is = (is_m is not None and b_is is not None and is_m > b_is)
        beats_oos = (oos_m is not None and b_oos is not None and oos_m > b_oos)
        if non_collapse and beats_is and beats_oos:
            g4_status = "PASS"
        elif non_collapse and beats_oos:
            g4_status = "CONDITIONAL"
        else:
            g4_status = "FAIL"
        g4_msg = (
            f"IS {_fmt_p(m_ev.get('is_mean_pct'))} vs 基线 {_fmt_p(b_ev.get('is_mean_pct'))}；"
            f"OOS {_fmt_p(m_ev.get('oos_mean_pct'))} vs 基线 {_fmt_p(b_ev.get('oos_mean_pct'))}"
        )
    gates["gate4_is_oos_split"] = {"status": g4_status, "detail": g4_msg}

    # Gate 5: Weight +-30% perturbation retains >= 85% median return and worst > 0
    if ab_pt is None or "perturbation" not in ab_pt:
        g5_status = "CONDITIONAL"
        g5_msg = "未提供连续多因子权重配置，跳过权重扰动"
    else:
        pt = ab_pt["perturbation"]
        ret_med = float(pt["retention_ratio_mean_med"])
        min_pos = bool(pt["worst_perturb_positive"])
        if ret_med >= 0.85 and min_pos:
            g5_status = "PASS"
        elif ret_med >= 0.70 and (min_pos or pt["mean_p05_pct"] > 0):
            g5_status = "CONDITIONAL"
        else:
            g5_status = "FAIL"
        g5_msg = (
            f"权重±{ab_pt['perturb_pct']:.0f}% 扰动 {ab_pt['n_perturb']} 次：中位均值 {pt['mean_median_pct']:+.2f}%"
            f"（保留度 {ret_med*100:.1f}%），最差均值 {pt['mean_min_pct']:+.2f}%"
        )
    gates["gate5_weight_perturbation"] = {"status": g5_status, "detail": g5_msg}

    # Gate 6: Leave-One-Factor-Out ablation shows no harmful/redundant drag factor
    if ab_pt is None or not ab_pt.get("ablation"):
        g6_status = "CONDITIONAL"
        g6_msg = "未提供可消融的连续多因子组合（或仅单主导排序因子）"
    else:
        ab_rows = ab_pt["ablation"]
        harmful = [r["dropped_factor"] for r in ab_rows if r["is_harmful_or_redundant"]]
        zero_eff = [r["dropped_factor"] for r in ab_rows if r["is_zero_effect"]]
        if not harmful and not zero_eff:
            g6_status = "PASS"
        elif len(harmful) == 0 and len(zero_eff) <= 1:
            g6_status = "CONDITIONAL"
        else:
            g6_status = "FAIL"
        g6_msg = (
            f"检验 {len(ab_rows)} 个因子：拖后腿因子={harmful if harmful else '无'}，零增量因子={zero_eff if zero_eff else '无'}"
        )
    gates["gate6_factor_ablation"] = {"status": g6_status, "detail": g6_msg}

    # Gate 7: CSCV PBO < 0.35 & transparent comparison vs 4x IM futures
    im4_txt = ""
    if m_ev.get("im4x_rets") is not None:
        p4 = f"，配对 p(优胜4xIM)={p_im4['p_one_sided_mean']:.4f}" if p_im4 else ""
        im4_txt = (
            f" | 对决 4x IM 期货：策略 {m_ev['mean_pct']:+.2f}% vs 期货 {m_ev['im4x_mean_pct']:+.2f}%，"
            f"逐轮胜期货 {m_ev['beat_im4x_pct']}%（最差轮 {m_ev['worst_wave_pct']:+.2f}% vs 期货 {m_ev['im4x_worst_wave_pct']:+.2f}%{p4}）"
        )
    if cscv is None or cscv.get("pbo") is None:
        g7_status = "CONDITIONAL"
        psr_str = f"，单策略 PSR={cscv['psr_vs_zero']:.3f}" if (cscv and cscv.get("psr_vs_zero") is not None) else ""
        g7_msg = f"单一预设规则（未做多版本海选，PBO 需 M>=2 候选矩阵{psr_str}）{im4_txt}"
    else:
        pbo_val = float(cscv["pbo"])
        if pbo_val < 0.35:
            g7_status = "PASS"
        elif pbo_val < 0.50:
            g7_status = "CONDITIONAL"
        else:
            g7_status = "FAIL"
        g7_msg = (
            f"过拟合概率 PBO={pbo_val:.3f}（门槛 <0.35），多重试验折损夏普 DSR={cscv['dsr']}{im4_txt}"
        )
    gates["gate7_pbo_and_im4x"] = {"status": g7_status, "detail": g7_msg, "pbo": cscv.get("pbo") if cscv else None}

    statuses = [g["status"] for g in gates.values()]
    n_pass = statuses.count("PASS")
    n_cond = statuses.count("CONDITIONAL")
    n_fail = statuses.count("FAIL")
    overall = "FAIL" if n_fail > 0 else ("CONDITIONAL" if n_cond > 0 else "PASS")

    return {
        "overall": overall,
        "counts": {"PASS": n_pass, "CONDITIONAL": n_cond, "FAIL": n_fail},
        "gates": gates,
    }


__all__ = [
    "eval_scorecard_waves",
    "wave_clustered_permutation_test",
    "paired_wave_signflip_test",
    "wave_block_bootstrap_ci",
    "exact_wilcoxon_and_ttest",
    "lowo_nested_cv",
    "cscv_pbo_and_dsr",
    "ablation_and_weight_perturbation",
    "check_7_small_sample_gates",
]
