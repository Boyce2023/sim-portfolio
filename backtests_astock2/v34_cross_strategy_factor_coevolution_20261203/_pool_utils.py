#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_pool_utils.py — Shared Zero-Fin Pool Enrichment, Forward Causal Path Attachment,
Physical IS+VAL vs VAULT Splitting, and Strictly-IS 200+ Factor Atlas Generator.
Zero yfinance (D12).
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))

from _zflib_core import assert_zero_fin_compliance, rss_mb  # noqa: E402
from shared_zero_fin_factor_lib import enrich_candidates, is_tox_reg_blocked  # noqa: E402

IS_END = "2023-12-31"
VAL_START = "2024-01-01"
VAL_END = "2025-06-30"
VAULT_START = "2025-07-01"
FWD_H = 15


def export_market_calendar(env: dict[str, Any], out_dir: Path) -> Path:
    hub = env["hub"]
    mc = hub["macro"]
    dates = hub["dates"]
    m21 = (dates >= "2021-01-01")
    cal = pd.DataFrame({
        "date": dates[m21],
        "csi300_c": mc["csi300_c"][m21],
        "csi300_r1": mc["csi300_r1"][m21],
        "csi300_r5": mc["csi300_r5"][m21],
        "csi300_r20": mc["csi300_r20"][m21],
        "csi1000_r5": mc["csi1000_r5"][m21],
        "mkt_ew_ret": hub["mkt_ew_ret"][m21],
        "mkt_ew_r5": hub["mkt_ew_r5"][m21],
        "mkt_zb_rate": hub["mkt_zb_rate"][m21],
        "mkt_amt_5v20": hub["mkt_amt_5v20"][m21],
        "rd049_y_eco": hub["rd049_y_eco"][m21],
        "bj_ew_r20": hub["bj_ew_r20"][m21],
        "v3_score_eod": mc["v3_score_eod"][m21],
    })
    out_p = out_dir / "_cache/market_cal.parquet"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cal.to_parquet(out_p, index=False)
    return out_p


def enrich_chunked(df_cand: pd.DataFrame, env: dict[str, Any], mode: str, chunk_size: int = 3500) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    cat_df = None
    for s0 in range(0, len(df_cand), chunk_size):
        sub = df_cand.iloc[s0 : s0 + chunk_size].copy()
        enr, cat = enrich_candidates(sub, env, mode=mode)
        parts.append(enr)
        if cat_df is None:
            cat_df = cat
        gc.collect()
    full = pd.concat(parts, ignore_index=True) if parts else df_cand.copy()
    assert_zero_fin_compliance(full)
    return full, (cat_df if cat_df is not None else pd.DataFrame())


def attach_causal_fwd_paths(df: pd.DataFrame, env: dict[str, Any]) -> pd.DataFrame:
    """Attach h=0..14 forward OHLC + tradeability + T+1 metadata for offline single-slot sims."""
    hub = env["hub"]
    T, N = hub["T"], hub["N"]
    d2i, c2j, dates = hub["d2i"], hub["c2j"], hub["dates"]
    ti_a = np.array([d2i[str(d)] for d in df["sig_date"]], dtype=np.int32)
    j_a = np.array([c2j[str(c).zfill(6)] for c in df["code"]], dtype=np.int32)
    n_r = len(df)

    cols: dict[str, np.ndarray] = {}
    t1_ti = np.minimum(ti_a + 1, T - 1)
    has_t1 = (ti_a + 1 < T)
    t1_dt = np.where(has_t1, dates[t1_ti], "")
    t1_tox = np.array([
        int(is_tox_reg_blocked(env, int(t1_ti[i]), str(df["code"].iloc[i]).zfill(6), "OPEN")) if has_t1[i] else 1
        for i in range(n_r)
    ], dtype=np.int8)

    cols["sig_ti"] = ti_a
    cols["t1_date"] = t1_dt
    cols["t1_tox_blocked"] = t1_tox
    cols["t0_sell_c_str"] = hub["sellable_close_strict"][ti_a, j_a].astype(np.int8)
    cols["t0_p_in"] = hub["ac_ff"][ti_a, j_a].astype(np.float32)
    cols["t1_p_in"] = np.where(has_t1, hub["ao"][t1_ti, j_a], np.nan).astype(np.float32)
    cols["t1_buyable_open"] = (has_t1 & hub["buyable_open"][t1_ti, j_a] & (t1_tox == 0)).astype(np.int8)

    for h in range(FWD_H):
        th = np.minimum(ti_a + h, T - 1)
        ok = (ti_a + h < T)
        cols[f"f_dt_{h}"] = np.where(ok, dates[th], "")
        cols[f"f_ht_{h}"] = (ok & hub["ht"][th, j_a]).astype(np.int8)
        cols[f"f_ao_{h}"] = np.where(ok, hub["ao"][th, j_a], np.nan).astype(np.float32)
        cols[f"f_ah_{h}"] = np.where(ok, hub["ah_u"][th, j_a], np.nan).astype(np.float32)
        cols[f"f_al_{h}"] = np.where(ok, hub["al_u"][th, j_a], np.nan).astype(np.float32)
        cols[f"f_ac_{h}"] = np.where(ok, hub["ac_ff"][th, j_a], np.nan).astype(np.float32)
        cols[f"f_zt_{h}"] = (ok & hub["is_zt"][th, j_a]).astype(np.int8)
        cols[f"f_sello_{h}"] = (ok & hub["sellable_open"][th, j_a]).astype(np.int8)
        cols[f"f_sellc_{h}"] = (ok & hub["sellable_close_strict"][th, j_a]).astype(np.int8)
        cols[f"f_sellnl_{h}"] = (ok & hub["sellable_close_nonldt"][th, j_a]).astype(np.int8)
        cols[f"f_ldt_{h}"] = (ok & hub["is_locked_dt"][th, j_a]).astype(np.int8)

    fwd_df = pd.DataFrame(cols, index=df.index)
    return pd.concat([df, fwd_df], axis=1)


def compute_is_factor_atlas(
    df_is_val: pd.DataFrame,
    factor_meta: list[dict[str, str]],
    out_csv: Path,
    target_col: str = "is_5d_eod_ret",
) -> pd.DataFrame:
    """Strictly inside IS (2021-01-01..2023-12-31), rank >=200 pure zero-fin PIT factors."""
    is_df = df_is_val[df_is_val["sig_date"] <= IS_END].copy()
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
            ic, p_v, sp = 0.0, 1.0, 0.0
            sign_cons = 0
        else:
            rho, p_v = spearmanr(x[m], y[m])
            ic = 0.0 if not np.isfinite(rho) else float(rho)
            q20, q80 = np.quantile(x[m], [0.20, 0.80])
            hi_m = m & (x >= q80)
            lo_m = m & (x <= q20)
            if hi_m.sum() >= 10 and lo_m.sum() >= 10:
                sp = float(np.mean(y[hi_m]) - np.mean(y[lo_m]))
            else:
                sp = 0.0
            base_sgn = 1 if ic >= 0 else -1
            cons = 0
            for yr_s in ("2021", "2022", "2023"):
                my = m & (yrs == yr_s)
                if my.sum() >= 25 and np.std(x[my]) > 1e-10:
                    r_y, _ = spearmanr(x[my], y[my])
                    if np.isfinite(r_y) and ((r_y >= 0 and base_sgn > 0) or (r_y < 0 and base_sgn < 0)):
                        cons += 1
            sign_cons = cons
        t_stat = ic * np.sqrt(max(n_m - 2, 1)) / max(np.sqrt(max(1.0 - ic * ic, 1e-6)), 1e-6)
        rows.append({
            "factor": fn,
            "dimension": fm["dimension"],
            "description": fm["description"],
            "t1o_only": int(fn.startswith("t1o_")),
            "is_n": n_m,
            "is_mean": round(float(np.mean(x[m])) if n_m else 0.0, 5),
            "is_std": round(float(np.std(x[m])) if n_m else 0.0, 5),
            "is_ic": round(ic, 5),
            "is_abs_ic": round(abs(ic), 5),
            "is_tstat": round(float(t_stat), 3),
            "is_pvalue": round(float(p_v), 6),
            "is_q80_minus_q20": round(sp, 5),
            "is_yr_sign_cons": int(sign_cons),
            "direction": "POS" if ic >= 0 else "REV_TRAP",
        })
    atlas = pd.DataFrame(rows).sort_values(["is_abs_ic", "is_yr_sign_cons"], ascending=[False, False]).reset_index(drop=True)
    assert_zero_fin_compliance(atlas["factor"].tolist())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    atlas.to_csv(out_csv, index=False)
    print(f"[Atlas] Wrote {len(atlas)} unique zero-fin PIT factors to {out_csv} (RSS={rss_mb()} MB)")
    return atlas


def save_split_lockbox(df_full: pd.DataFrame, out_dir: Path, prefix: str) -> tuple[Path, Path]:
    cache = out_dir / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    is_val = df_full[df_full["sig_date"] <= VAL_END].copy().reset_index(drop=True)
    vault = df_full[df_full["sig_date"] >= VAULT_START].copy().reset_index(drop=True)
    p_iv = cache / f"{prefix}_is_val.parquet"
    p_vt = cache / f"{prefix}_vault_locked.parquet"
    is_val.to_parquet(p_iv, index=False)
    vault.to_parquet(p_vt, index=False)
    print(f"[Lockbox] Saved {prefix}: IS+VAL={len(is_val)} ({p_iv.stat().st_size/1e6:.1f}MB), VAULT={len(vault)} ({p_vt.stat().st_size/1e6:.1f}MB)")
    return p_iv, p_vt
