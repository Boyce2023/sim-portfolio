#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_factor_audit_lib.py — Unified oriented factor spread & IC evaluator for 3M/2M vs Base."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


def _eval_one_window(df: pd.DataFrame, col: str, ret_col: str) -> dict[str, Any]:
    if df.empty or col not in df.columns:
        return {"N": 0, "act_N": 0, "act_pct": 0.0, "spread": np.nan, "ic": np.nan, "p": np.nan}
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    r = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(float)
    ok = np.isfinite(v) & np.isfinite(r)
    v, r = v[ok], r[ok]
    n = len(v)
    if n < 3:
        return {"N": n, "act_N": 0, "act_pct": 0.0, "spread": np.nan, "ic": np.nan, "p": np.nan}
    nz = np.abs(v) > 1e-9
    # If binary/constant-sign bonus or penalty (mode == 0), split triggered vs non-triggered
    uniq = np.unique(np.round(v, 4))
    if len(uniq) <= 1:
        return {"N": n, "act_N": int(nz.sum()), "act_pct": round(nz.mean() * 100, 1), "spread": np.nan, "ic": np.nan, "p": np.nan}

    # Orient so + always means higher factor score => higher return (works as designed)
    ic, p_ic = stats.spearmanr(v, r)
    if len(uniq) == 2:
        hi_m = v == uniq.max()
        lo_m = v == uniq.min()
        # active_N = minority/non-zero side count
        act_n = int(nz.sum()) if (0.0 in uniq) else int(min(hi_m.sum(), lo_m.sum()))
        sp = float((r[hi_m].mean() - r[lo_m].mean()) * 100.0) if (hi_m.sum() >= 1 and lo_m.sum() >= 1) else np.nan
        p_t = float(stats.ttest_ind(r[hi_m], r[lo_m], equal_var=False).pvalue) if (hi_m.sum() >= 2 and lo_m.sum() >= 2) else np.nan
    else:
        # Multi-valued factor: compare top-half (v > median or v > 0) vs bottom-half (v <= median or v <= 0)
        med = float(np.median(v))
        hi_m = v > med
        lo_m = v <= med
        if hi_m.sum() < 2:
            hi_m = v >= med
            lo_m = v < med
        act_n = int(nz.sum())
        sp = float((r[hi_m].mean() - r[lo_m].mean()) * 100.0) if (hi_m.sum() >= 1 and lo_m.sum() >= 1) else np.nan
        p_t = float(stats.ttest_ind(r[hi_m], r[lo_m], equal_var=False).pvalue) if (hi_m.sum() >= 2 and lo_m.sum() >= 2) else np.nan

    return {
        "N": n, "act_N": act_n, "act_pct": round(act_n / n * 100.0, 1),
        "spread": round(sp, 2) if np.isfinite(sp) else np.nan,
        "ic": round(float(ic), 3) if np.isfinite(ic) else np.nan,
        "p": round(float(p_t if np.isfinite(p_t) else p_ic), 4) if np.isfinite(p_t if np.isfinite(p_t) else p_ic) else np.nan,
    }


def audit_strategy_factors(
    sid: str,
    df: pd.DataFrame,
    dt_col: str,
    ret_col: str,
    score_col: str,
    thr: float | str,
    factor_cols: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit strategy score health + every factor across Base (2025..26-09-14), 3M (>=09-15), 2M (>=10-15)."""
    d = df.copy()
    d["_dt"] = d[dt_col].astype(str).str[:10]
    d["_r"] = pd.to_numeric(d[ret_col], errors="coerce")
    d = d[np.isfinite(d["_r"])].copy()

    w_base = d[(d["_dt"] >= "2025-01-01") & (d["_dt"] < "2026-09-15")]
    w_3m = d[d["_dt"] >= "2026-09-15"]
    w_2m = d[d["_dt"] >= "2026-10-15"]

    # Score health check
    def _sc_health(sub: pd.DataFrame) -> tuple[int, int, float, float, float]:
        if sub.empty:
            return 0, 0, np.nan, np.nan, np.nan
        sc = pd.to_numeric(sub[score_col], errors="coerce").to_numpy(float)
        r = sub["_r"].to_numpy(float)
        ok = np.isfinite(sc) & np.isfinite(r)
        sc, r = sc[ok], r[ok]
        if len(sc) < 3:
            return len(sc), 0, np.nan, np.nan, np.nan
        t_val = pd.to_numeric(sub.loc[ok, thr], errors="coerce").to_numpy(float) if isinstance(thr, str) else float(thr)
        pm = sc >= t_val
        ic = float(stats.spearmanr(sc, r).statistic) if len(np.unique(sc)) > 1 else np.nan
        p_m = float(r[pm].mean() * 100) if pm.any() else np.nan
        f_m = float(r[~pm].mean() * 100) if (~pm).any() else np.nan
        return len(sc), int(pm.sum()), round(p_m, 2) if np.isfinite(p_m) else np.nan, round(f_m, 2) if np.isfinite(f_m) else np.nan, round(ic, 3) if np.isfinite(ic) else np.nan

    sb, s3, s2 = _sc_health(w_base), _sc_health(w_3m), _sc_health(w_2m)
    strat_row = {
        "sid": sid, "max_dt": str(d["_dt"].max()) if len(d) else "",
        "base_N": sb[0], "base_passN": sb[1], "base_pass%": sb[2], "base_fail%": sb[3], "base_IC": sb[4],
        "m3_N": s3[0], "m3_passN": s3[1], "m3_pass%": s3[2], "m3_fail%": s3[3], "m3_IC": s3[4],
        "m2_N": s2[0], "m2_passN": s2[1], "m2_pass%": s2[2], "m2_fail%": s2[3], "m2_IC": s2[4],
    }

    f_rows = []
    for fc in factor_cols:
        mb = _eval_one_window(w_base, fc, "_r")
        m3 = _eval_one_window(w_3m, fc, "_r")
        m2 = _eval_one_window(w_2m, fc, "_r")
        # Classify strictly on 3M + 2M
        if pd.isna(m3["spread"]):
            verdict = "ZERO_VAR_3M"
        elif m3["act_N"] < 5 or (m3["N"] - m3["act_N"]) < 5:
            verdict = "LOW_N_3M"
        elif m3["spread"] <= -1.5 and (pd.isna(m2["spread"]) or m2["spread"] <= -0.5) and (pd.isna(m3["ic"]) or m3["ic"] <= -0.04):
            verdict = "REVERSE_3M"
        elif abs(m3["spread"]) <= 0.8 and (pd.isna(m3["ic"]) or abs(m3["ic"]) <= 0.04):
            verdict = "REDUNDANT_3M"
        elif m3["spread"] >= 1.0:
            verdict = "WORKING_3M"
        else:
            verdict = "WEAK_3M"
        f_rows.append({
            "sid": sid, "factor": fc, "verdict": verdict,
            "base_actN": mb["act_N"], "base_sp%": mb["spread"], "base_ic": mb["ic"],
            "m3_N": m3["N"], "m3_actN": m3["act_N"], "m3_act%": m3["act_pct"],
            "m3_sp%": m3["spread"], "m3_ic": m3["ic"], "m3_p": m3["p"],
            "m2_actN": m2["act_N"], "m2_sp%": m2["spread"], "m2_ic": m2["ic"],
        })
    return strat_row, f_rows
