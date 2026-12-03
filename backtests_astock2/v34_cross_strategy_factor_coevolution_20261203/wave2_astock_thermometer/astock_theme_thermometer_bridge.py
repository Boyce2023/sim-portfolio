#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
astock_theme_thermometer_bridge.py — Public Cross-Strategy PIT Thermometer & Short-Term Bridge.

Reusable across ALL 6 A-share strategies:
  政策、轮动、主升浪、美股映射、20cm 补涨、缩量二波.

Integrates:
  1. astock Dynamic Theme Scorecards 5 Engines (M1/M1_X/M2/M3/M4)
  2. Universal Theme Engine V1 (7d Flash News Dedup, >=3B/20cm Fine Mainline, 4-Stage Lifecycle, US 1d/3d/20d)
  3. strategy_astock.md High-Win-Rate Short-Term Factors

Hard Causal & Compliance Guarantees:
  - Strict separation of EOD-safe (`thm_*`, <= T 14:45/15:00 & T 09:25) vs T+1 09:25-only (`t1o_*`)
  - ZERO yfinance (D12), ZERO PE/PB/PS/ROE/FCF/preann/MAINOP_PRODUCT_PIT/IR_REPORT_CONCEPT_MENTION_PIT
  - Exact `end_cutoff` physical truncation parity (2024-12-31 diff == 0.0)
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BRIDGE_DIR = Path(__file__).resolve().parent
COEV_DIR = BRIDGE_DIR.parent
for _p in (str(BRIDGE_DIR), str(COEV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _zflib_core import assert_zero_fin_compliance, rss_mb  # noqa: E402
from shared_zero_fin_factor_lib import build_shared_env  # noqa: E402
from _thm_dynamic_ctx import (  # noqa: E402
    _build_dynamic_kpl_zt, _build_zero_fin_sub_theme_map, build_heat_and_sub_matrices,
)
from _thm_flash_dedup import load_flash_daily_avail  # noqa: E402
from _thm_us_extra import load_us_dual_ctx  # noqa: E402
from _thm_attach import attach_thermometer_core  # noqa: E402


def build_thermometer_context(
    end_cutoff: str = "2026-12-02",
    env: dict[str, Any] | None = None,
    include_flash_dedup: bool = True,
) -> dict[str, Any]:
    """Build complete strictly PIT thermometer context <= `end_cutoff`, reusing `env` if provided."""
    t0 = time.time()
    own_env = env is None
    if env is None:
        env = build_shared_env(start_slice="2020-01-02", end_cutoff=end_cutoff, include_bj=True)
    hub, alt = env["hub"], env["alt"]
    sub_hist = _build_zero_fin_sub_theme_map(hub, alt, end_cutoff)
    dyn = _build_dynamic_kpl_zt(hub, end_cutoff)
    hs = build_heat_and_sub_matrices(hub, sub_hist, end_cutoff)
    us_ctx = load_us_dual_ctx(end_cutoff)
    flash_avail = load_flash_daily_avail(hub["dates"], end_cutoff) if include_flash_dedup else np.zeros(hub["T"], dtype=np.int8)
    gc.collect()
    print(f"[astock_theme_thermometer_bridge] context ready (cutoff={end_cutoff}) in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return {
        "end_cutoff": end_cutoff,
        "env": env,
        "own_env": own_env,
        "dyn": dyn,
        "hs": hs,
        "us_ctx": us_ctx,
        "flash_avail": flash_avail,
    }


def attach_thermometer_features(
    df_cand: pd.DataFrame,
    thm_ctx: dict[str, Any],
    env: dict[str, Any] | None = None,
    include_flash_dedup: bool = True,
    allow_inst_holdings: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Attach all `thm_*` (EOD <= T 15:00) and `t1o_*` (T+1 09:25 only) thermometer features
    onto `df_cand` (requires `date` or `sig_date` and `code` or `ticker`).
    Returns (enriched_df, thermometer_catalog_df).
    """
    use_env = env if env is not None else thm_ctx["env"]
    res_df, cat_df = attach_thermometer_core(df_cand, thm_ctx, use_env, include_flash_dedup=include_flash_dedup)
    assert_zero_fin_compliance(res_df, allow_inst_holdings=allow_inst_holdings)
    return res_df, cat_df


def self_test_and_trunc_check() -> dict[str, Any]:
    """Run causal timestamp isolation + 2024-12-31 physical truncation check in isolated subprocesses."""
    t0 = time.time()
    sample_rows = [
        {"sig_date": "2021-06-15", "code": "002466", "ticker": "002466.SZ"},
        {"sig_date": "2022-05-10", "code": "600536", "ticker": "600536.SH"},
        {"sig_date": "2023-04-06", "code": "300308", "ticker": "300308.SZ"},
        {"sig_date": "2024-03-18", "code": "300502", "ticker": "300502.SZ"},
        {"sig_date": "2024-12-20", "code": "688256", "ticker": "688256.SH"},
        {"sig_date": "2024-12-31", "code": "002256", "ticker": "002256.SZ"},
        {"sig_date": "2026-11-25", "code": "300502", "ticker": "300502.SZ"},
    ]
    df_s = pd.DataFrame(sample_rows)

    ctx_full = build_thermometer_context(end_cutoff="2026-12-02", include_flash_dedup=True)
    enr_full, cat = attach_thermometer_features(df_s, ctx_full, include_flash_dedup=True)
    del ctx_full
    gc.collect()

    trunc_pq = "/tmp/_wave2_bridge_trunc_20241231.parquet"
    df_pre = df_s[df_s["sig_date"] <= "2024-12-31"].copy()
    in_pq = "/tmp/_wave2_bridge_sample_in.parquet"
    df_pre.to_parquet(in_pq, index=False)
    sub_code = (
        f"import sys, pandas as pd; sys.path.insert(0, {str(BRIDGE_DIR)!r}); "
        "from astock_theme_thermometer_bridge import build_thermometer_context, attach_thermometer_features; "
        f"df=pd.read_parquet({in_pq!r}); ctx=build_thermometer_context(end_cutoff='2024-12-31', include_flash_dedup=True); "
        f"enr,_=attach_thermometer_features(df, ctx, include_flash_dedup=True); enr.to_parquet({trunc_pq!r}, index=False)"
    )
    subprocess.run([sys.executable, "-c", sub_code], check=True)
    enr_tr = pd.read_parquet(trunc_pq)
    enr_full_pre = enr_full[enr_full["sig_date"] <= "2024-12-31"].reset_index(drop=True)

    eod_cols = [c for c in cat["factor"] if not c.startswith("t1o_")]
    t1o_cols = [c for c in cat["factor"] if c.startswith("t1o_")]

    max_eod_diff = 0.0
    bad_eod = {}
    for c in eod_cols:
        d = float(np.max(np.abs(enr_full_pre[c].to_numpy(float) - enr_tr[c].to_numpy(float))))
        max_eod_diff = max(max_eod_diff, d)
        if d > 1e-6:
            bad_eod[c] = d

    m_pre30 = (enr_full_pre["sig_date"] <= "2024-12-30").to_numpy(bool)
    max_t1o_diff = 0.0
    bad_t1o = {}
    for c in t1o_cols:
        d = float(np.max(np.abs(enr_full_pre.loc[m_pre30, c].to_numpy(float) - enr_tr.loc[m_pre30, c].to_numpy(float))))
        max_t1o_diff = max(max_t1o_diff, d)
        if d > 1e-6:
            bad_t1o[c] = d

    m_31 = (enr_tr["sig_date"] == "2024-12-31").to_numpy(bool)
    t1o_on_31_zero = all(float(np.max(np.abs(enr_tr.loc[m_31, c].to_numpy(float)))) == 0.0 for c in t1o_cols)

    row_nov25 = enr_full[enr_full["sig_date"] == "2026-11-25"].iloc[0]
    delta_bridge_live = {
        "thm_fn_avail_20261125": float(row_nov25["thm_fn_avail"]),
        "t1o_fn_avail_20261125": float(row_nov25["t1o_fn_avail"]),
        "thm_m2_sw2_flash_avail_20261125": float(row_nov25["thm_m2_sw2_flash_avail"]),
        "thm_m2_sw2_heat_z60_20261125": float(row_nov25["thm_m2_sw2_heat_z60"]),
    }

    for p in (in_pq, trunc_pq):
        if os.path.exists(p):
            os.remove(p)

    ok_delta = delta_bridge_live["thm_fn_avail_20261125"] == 1.0 and delta_bridge_live["thm_m2_sw2_flash_avail_20261125"] == 1.0
    summary = {
        "status": "PASS" if (not bad_eod and not bad_t1o and t1o_on_31_zero and ok_delta) else "FAIL",
        "n_total_thermometer_features": int(cat["factor"].nunique()),
        "n_eod_safe_features": len(eod_cols),
        "n_t1o_only_features": len(t1o_cols),
        "dim_counts": {str(k): int(v) for k, v in cat.groupby("dimension")["factor"].count().to_dict().items()},
        "max_eod_trunc_diff_incl_20241231": round(max_eod_diff, 10),
        "max_t1o_trunc_diff_le_20241230": round(max_t1o_diff, 10),
        "t1o_masked_zero_on_20241231_cutoff": t1o_on_31_zero,
        "delta_bridge_20261125": delta_bridge_live,
        "bad_eod": bad_eod,
        "bad_t1o": bad_t1o,
        "rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    cat.to_csv(BRIDGE_DIR / "thermometer_factor_catalog.csv", index=False)
    (BRIDGE_DIR / "bridge_self_test.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    self_test_and_trunc_check()
