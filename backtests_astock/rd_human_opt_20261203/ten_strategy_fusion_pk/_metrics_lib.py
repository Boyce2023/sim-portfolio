#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_metrics_lib.py — Unified D15 metrics, Top-2 drawdowns, Sharpe/Calmar,
excess vs CSI300/CSI1000, V23 correlation, and paired permutation tests.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats

TRD_DAYS_YEAR = 242.0

WINS_5Y = [
    ("FULL_5Y", "2021-11-16", "2026-11-16", False),
    ("IS_21_23", "2021-11-16", "2023-12-31", False),
    ("OOS_24_26", "2024-01-01", "2026-11-16", False),
    ("OOS_24_26_EX924", "2024-01-01", "2026-11-16", True),
    ("VAL_24_25H1", "2024-01-01", "2025-06-30", False),
    ("VAL_EX924", "2024-01-01", "2025-06-30", True),
    ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
    ("Y2022", "2022-01-01", "2022-12-31", False),
    ("Y2023", "2023-01-01", "2023-12-31", False),
    ("Y2024", "2024-01-01", "2024-12-31", False),
    ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ("Y2025", "2025-01-01", "2025-12-31", False),
    ("Y2026", "2026-01-01", "2026-11-16", False),
]

WINS_MODERN = [
    ("FULL_MODERN", "2020-08-24", "2026-12-01", False),
    ("IS_20_23", "2020-08-24", "2023-12-31", False),
    ("VAL_EX924", "2024-01-01", "2025-06-30", True),
    ("VAULT_25H2_26", "2025-07-01", "2026-12-01", False),
    ("OOS_24_26_EX924", "2024-01-01", "2026-12-01", True),
    ("Y2021", "2021-01-01", "2021-12-31", False),
    ("Y2022", "2022-01-01", "2022-12-31", False),
    ("Y2023", "2023-01-01", "2023-12-31", False),
    ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ("Y2025", "2025-01-01", "2025-12-31", False),
    ("Y2026", "2026-01-01", "2026-12-01", False),
]


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + np.clip(dr, -0.999, 10.0))
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / np.maximum(pk, 1e-12)
    eps = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return (round(eps[0], 2) if eps else 0.0), (round(eps[1], 2) if len(eps) > 1 else 0.0)


def eval_window_metrics(
    dr: np.ndarray,
    cal_arr: np.ndarray,
    c300_ret: np.ndarray,
    c1000_ret: np.ndarray,
    trades_df: pd.DataFrame,
    lo: str,
    hi: str,
    ex924: bool = False,
    dr_v23: np.ndarray | None = None,
    hold_mask: np.ndarray | None = None,
    trade_segs: list[list[tuple[int, float]]] | None = None,
    trade_port_segs: list[list[tuple[int, float]]] | None = None,
    arch2_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = (cal_arr >= lo) & (cal_arr <= hi)
    if ex924:
        m &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
    tw = int(m.sum())
    if tw == 0:
        return {"n_days": 0, "nav": 1.0}

    ds = dr[m]
    c3 = c300_ret[m]
    c1 = c1000_ret[m]
    nav = float(np.prod(1.0 + ds))
    c3_mult = float(np.prod(1.0 + c3))
    c1_mult = float(np.prod(1.0 + c1))
    mdd, mdd2 = calc_top2_dd(ds)
    cagr = (nav ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0 if nav > 0 else -100.0
    sd = float(np.std(ds, ddof=1)) if tw > 1 else 0.0
    sharpe = float(np.mean(ds) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
    util_pct = float(hold_mask[m].mean() * 100.0) if hold_mask is not None else float((np.abs(ds) > 1e-12).mean() * 100.0)

    corr_v23 = None
    if dr_v23 is not None and len(dr_v23) == len(dr):
        dv = dr_v23[m]
        if np.std(ds) > 1e-12 and np.std(dv) > 1e-12:
            corr_v23 = round(float(np.corrcoef(ds, dv)[0, 1]), 4)
        else:
            corr_v23 = 0.0

    if trades_df is not None and not trades_df.empty:
        mask_tr = (trades_df["buy_date"] >= lo) & (trades_df["buy_date"] <= hi)
        if ex924:
            mask_tr &= ~((trades_df["buy_date"] >= "2024-09-24") & (trades_df["buy_date"] <= "2024-10-10"))
        sub = trades_df[mask_tr].copy()
        win_idx = np.flatnonzero(mask_tr.to_numpy())
    else:
        sub = pd.DataFrame()
        win_idx = np.array([], dtype=int)

    n = int(len(sub))
    if n > 0:
        rets = sub["net_ret"].to_numpy(float)
        wr = float((rets > 0).mean() * 100.0)
        mean_r = float(rets.mean() * 100.0)
        med_r = float(np.median(rets) * 100.0)
        w, l = rets[rets > 0], rets[rets <= 0]
        plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
        avg_hold = float(sub["hold_days"].mean()) if "hold_days" in sub.columns else 1.0
        eff = mean_r / max(avg_hold, 1e-6)
        tr_mult = float(np.prod(1.0 + rets))

        if arch2_ctx is not None:
            ex3, ex5 = _calc_arch2_exk(arch2_ctx, m, lo, hi, ex924, (3, 5))
        elif trade_port_segs is not None:
            imps = []
            for idx_i in win_idx:
                imp = sum(math.log(max(1e-12, 1.0 + d_r)) for ti, d_r in trade_port_segs[idx_i] if m[ti])
                imps.append((imp, idx_i))
            imps.sort(key=lambda x: x[0], reverse=True)
            def _drop_port(k: int) -> float:
                if n <= k:
                    return 1.0
                dr_ex = dr.copy()
                for _, idx_i in imps[:k]:
                    for ti, d_r in trade_port_segs[idx_i]:
                        if m[ti]:
                            dr_ex[ti] -= d_r
                return float(np.prod(1.0 + np.clip(dr_ex[m], -0.999, 10.0)))
            ex3, ex5 = _drop_port(3), _drop_port(5)
        elif trade_segs is not None:
            imps = []
            for idx_i in win_idx:
                imp = sum(math.log(max(1e-12, mult)) for ti, mult in trade_segs[idx_i] if m[ti])
                imps.append((imp, idx_i))
            imps.sort(key=lambda x: x[0], reverse=True)
            def _drop_single(k: int) -> float:
                if n <= k:
                    return 1.0
                mult_ex = 1.0 + dr.copy()
                for _, idx_i in imps[:k]:
                    for ti, mult in trade_segs[idx_i]:
                        if m[ti] and mult > 1e-12:
                            mult_ex[ti] /= mult
                return float(np.prod(np.clip(mult_ex[m], 1e-6, 20.0)))
            ex3, ex5 = _drop_single(3), _drop_single(5)
        else:
            sr = np.sort(rets)
            ex3 = float(np.prod(1.0 + np.clip(sr[:-3], -0.999, 10.0))) if n > 3 else 1.0
            ex5 = float(np.prod(1.0 + np.clip(sr[:-5], -0.999, 10.0))) if n > 5 else 1.0
    else:
        wr = mean_r = med_r = plr = avg_hold = eff = 0.0
        ex3 = ex5 = tr_mult = 1.0

    return {
        "n_days": tw,
        "n": n,
        "wr_pct": round(wr, 2),
        "mean_pct": round(mean_r, 3),
        "med_pct": round(med_r, 3),
        "plr": round(plr, 2),
        "avg_hold": round(avg_hold, 2),
        "daily_eff_pct": round(eff, 3),
        "nav": round(nav, 4),
        "tr_mult": round(tr_mult, 4),
        "ex3_mult": round(ex3, 4),
        "ex5_mult": round(ex5, 4),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": mdd,
        "mdd2_pct": mdd2,
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 2),
        "util_pct": round(util_pct, 2),
        "corr_v23": corr_v23,
        "csi300_mult": round(c3_mult, 4),
        "csi1000_mult": round(c1_mult, 4),
        "excess_csi300_pp": round((nav - c3_mult) * 100.0, 2),
        "excess_csi1000_pp": round((nav - c1_mult) * 100.0, 2),
    }


def _calc_arch2_exk(
    ctx: dict[str, Any],
    m: np.ndarray,
    lo: str,
    hi: str,
    ex924: bool,
    ks: tuple[int, ...],
) -> tuple[float, ...]:
    dr_sleeves = ctx["dr_sleeves"]
    tr_sleeves = ctx["tr_sleeves"]
    segs_sleeves = ctx["segs_sleeves"]
    weights = ctx["weights"]
    w_hist = ctx["w_hist"]
    rmode = ctx["rebal_mode"]
    rfee = ctx["rebal_fee_bps"]
    cal = ctx["cal"]
    rebal_fn = ctx["rebal_fn"]

    cands: list[tuple[float, int, int]] = []
    for s_idx, (tdf, segs_lst) in enumerate(zip(tr_sleeves, segs_sleeves)):
        if tdf is None or tdf.empty:
            continue
        mtr = (tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)
        if ex924:
            mtr &= ~((tdf["buy_date"] >= "2024-09-24") & (tdf["buy_date"] <= "2024-10-10"))
        for tr_idx in np.flatnonzero(mtr.to_numpy()):
            imp = sum(
                math.log(max(1e-12, 1.0 + float(w_hist[ti, s_idx]) * (mult - 1.0)))
                for ti, mult in segs_lst[tr_idx] if m[ti]
            )
            cands.append((imp, s_idx, int(tr_idx)))

    cands.sort(key=lambda x: x[0], reverse=True)
    n_tot = len(cands)
    out = []
    for k in ks:
        if n_tot <= k:
            out.append(1.0)
            continue
        mult_sleeves = [1.0 + np.asarray(d, dtype=np.float64) for d in dr_sleeves]
        for _, s_idx, tr_idx in cands[:k]:
            for ti, mult in segs_sleeves[s_idx][tr_idx]:
                if m[ti] and mult > 1e-12:
                    mult_sleeves[s_idx][ti] /= mult
        dr_mod = [ms - 1.0 for ms in mult_sleeves]
        if rmode == "DAILY":
            dr_ex = sum(w * d for w, d in zip(weights, dr_mod))
        else:
            dr_c = dr_mod[2] if len(dr_mod) > 2 else None
            w_c = weights[2] if len(weights) > 2 else 0.0
            dr_ex = rebal_fn(dr_mod[0], dr_mod[1], weights[0], weights[1], cal, rmode, rfee, dr_c=dr_c, w_c=w_c)["dr"]
        out.append(float(np.prod(1.0 + np.clip(dr_ex[m], -0.999, 10.0))))
    return tuple(out)


def paired_perm_test(dr_new: np.ndarray, dr_base: np.ndarray, n_perm: int = 2000, seed: int = 20261203) -> dict[str, Any]:
    dd = np.asarray(dr_new, dtype=float) - np.asarray(dr_base, dtype=float)
    T = len(dd)
    nz = np.abs(dd) > 1e-12
    n_diff = int(nz.sum())
    if n_diff < 2:
        return {"n_diff_days": n_diff, "paired_t": 0.0, "p_2sided": 1.0, "perm_p_1sided": 0.5}
    sd = float(np.std(dd, ddof=1))
    t_stat = float(np.mean(dd) / (sd / math.sqrt(T))) if sd > 1e-12 else 0.0
    p2_t = float(2.0 * stats.t.sf(abs(t_stat), df=T - 1)) if sd > 1e-12 else 1.0
    nz_dd = dd[nz]
    obs_sum = float(np.sum(nz_dd))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_diff))
    perm_sums = signs @ nz_dd
    p1_perm = float((np.sum(perm_sums >= obs_sum - 1e-12) + 1) / (n_perm + 1))
    return {
        "n_diff_days": n_diff,
        "mean_daily_diff_bps": round(float(np.mean(dd) * 10000.0), 3),
        "paired_t": round(t_stat, 3),
        "p_2sided": round(p2_t, 5),
        "perm_p_1sided": round(p1_perm, 5),
    }
