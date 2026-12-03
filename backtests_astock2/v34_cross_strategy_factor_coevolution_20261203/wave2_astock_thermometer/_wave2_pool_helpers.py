#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave2_pool_helpers.py — Wave 2A pool enrichment + IS factor atlas with whitelisted inst-chip compliance."""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

from _zflib_core import assert_zero_fin_compliance, rss_mb  # noqa: E402
from _zflib_inst_chip import INST_CHIP_CATALOG, attach_inst_chip_cols_fast  # noqa: E402
from shared_zero_fin_factor_lib import enrich_candidates  # noqa: E402


def enrich_chunked_pure(df_cand: pd.DataFrame, env: dict[str, Any], mode: str, chunk_size: int = 3500) -> tuple[pd.DataFrame, pd.DataFrame]:
    d_col = "sig_date" if "sig_date" in df_cand.columns else "date"
    df_sorted = df_cand.sort_values([d_col, "code"]).reset_index(drop=True)
    dts = df_sorted[d_col].astype(str).to_numpy()
    parts: list[pd.DataFrame] = []
    cat_df: pd.DataFrame | None = None
    n = len(df_sorted)
    s = 0
    while s < n:
        e = min(n, s + chunk_size)
        while e < n and dts[e] == dts[e - 1]:
            e += 1
        sub = df_sorted.iloc[s:e].copy()
        enr, cat = enrich_candidates(sub, env, mode=mode, include_inst_holdings=False)
        parts.append(enr)
        if cat_df is None:
            cat_df = cat
        s = e
        gc.collect()
    full = pd.concat(parts, ignore_index=True) if parts else df_sorted.copy()
    assert_zero_fin_compliance(full, allow_inst_holdings=False)
    return full, (cat_df if cat_df is not None else pd.DataFrame())


def attach_whitelisted_inst(df: pd.DataFrame, end_cutoff: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    res = attach_inst_chip_cols_fast(df, end_cutoff=end_cutoff)
    assert_zero_fin_compliance(res, allow_inst_holdings=True)
    extra_meta = [
        {"factor": r["factor"], "dimension": r["dim"], "description": r["desc"], "t1o_only": 0}
        for r in INST_CHIP_CATALOG
    ]
    return res, extra_meta


def compute_is_factor_atlas_w2(
    df_is_val: pd.DataFrame,
    factor_meta: list[dict[str, Any]],
    out_csv: Path,
    target_col: str = "is_5d_eod_ret",
) -> pd.DataFrame:
    is_df = df_is_val[df_is_val["sig_date"] <= "2023-12-31"].copy()
    y = pd.to_numeric(is_df[target_col], errors="coerce").to_numpy(float)
    yrs = is_df["sig_date"].astype(str).str[:4].to_numpy()
    ok_y = np.isfinite(y)
    rows = []
    for fm in factor_meta:
        fn = fm["factor"]
        if fn not in is_df.columns:
            continue
        x = pd.to_numeric(is_df[fn], errors="coerce").to_numpy(float)
        m = ok_y & np.isfinite(x)
        n_m = int(m.sum())
        if n_m < 50 or np.std(x[m]) < 1e-10:
            ic, p_v, sp, sp10, sign_cons = 0.0, 1.0, 0.0, 0.0, 0
        else:
            rho, p_v = spearmanr(x[m], y[m])
            ic = 0.0 if not np.isfinite(rho) else float(rho)
            q10, q20, q80, q90 = np.quantile(x[m], [0.10, 0.20, 0.80, 0.90])
            hi2, lo2 = m & (x >= q80), m & (x <= q20)
            hi1, lo1 = m & (x >= q90), m & (x <= q10)
            sp = float(np.mean(y[hi2]) - np.mean(y[lo2])) if (hi2.sum() >= 10 and lo2.sum() >= 10) else 0.0
            sp10 = float(np.mean(y[hi1]) - np.mean(y[lo1])) if (hi1.sum() >= 10 and lo1.sum() >= 10) else 0.0
            base_sgn = 1 if ic >= 0 else -1
            sign_cons = 0
            for yr_s in ("2021", "2022", "2023"):
                my = m & (yrs == yr_s)
                if my.sum() >= 25 and np.std(x[my]) > 1e-10:
                    r_y, _ = spearmanr(x[my], y[my])
                    if np.isfinite(r_y) and ((r_y >= 0 and base_sgn > 0) or (r_y < 0 and base_sgn < 0)):
                        sign_cons += 1
        t_stat = ic * np.sqrt(max(n_m - 2, 1)) / max(np.sqrt(max(1.0 - ic * ic, 1e-6)), 1e-6)
        rows.append({
            "factor": fn, "dimension": fm["dimension"], "description": fm["description"],
            "t1o_only": int(fn.startswith("t1o_")), "is_n": n_m,
            "is_mean": round(float(np.mean(x[m])) if n_m else 0.0, 5),
            "is_std": round(float(np.std(x[m])) if n_m else 0.0, 5),
            "is_ic": round(ic, 5), "is_abs_ic": round(abs(ic), 5),
            "is_tstat": round(float(t_stat), 3), "is_pvalue": round(float(p_v), 6),
            "is_q80_minus_q20": round(sp, 5), "is_top10_spread": round(sp10, 5),
            "is_yr_sign_cons": int(sign_cons), "direction": "POS" if ic >= 0 else "REV_TRAP",
        })
    atlas = pd.DataFrame(rows).sort_values(["is_abs_ic", "is_yr_sign_cons"], ascending=[False, False]).reset_index(drop=True)
    assert_zero_fin_compliance(atlas["factor"].tolist(), allow_inst_holdings=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    atlas.to_csv(out_csv, index=False)
    print(f"[Atlas-W2] Wrote {len(atlas)} factors ({target_col}) -> {out_csv.name} (RSS={rss_mb()} MB)")
    return atlas
