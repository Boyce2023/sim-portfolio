#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
shared_zero_fin_factor_lib.py — Six-Strategy Shared Pure Zero-Financial PIT Factor Library (Wave 1A).

Importable by S1 (Policy V3.3), S2 (Rotation V3), S3 (MainTrend V3), S4 (US-Mapping V3),
E3 (20cm Hot-Theme Catchup), and E2 (True Monster Shrink Wave-2).

Hard Compliance Guarantees (code-enforced):
  - ZERO PE / PB / PS / ROE / ROA / EPS / FCF / Revenue / Gross Margin / MAINOP_PRODUCT_PIT
  - ZERO valuations & ZERO earnings preannouncements (a_earnings_preannounce_pit)
  - Whitelisted (optional D11): V3.3 institutional chip-crowding (fund_cnt & prev_year_top50_pit)
  - ZERO static snapshots or denial-noisy tags (a_concept_live_snapshot / IR_REPORT_CONCEPT_MENTION_PIT)
  - ZERO yfinance (D12); SQLite strictly ?mode=ro
  - Exact `end_cutoff` physical truncation support (`2024-12-31` diff == 0.0)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from _zflib_core import (
    BANNED_COL_RE, LIB_DIR, assert_zero_fin_compliance, build_shared_pit_hub, rss_mb,
)
from _zflib_alt_themes import build_alt_theme_context, get_pit_name
from _zflib_enrich import enrich_zero_fin_factors
from _zflib_inst_chip import INST_CHIP_CATALOG, attach_inst_chip_cols_fast, load_inst_chip_matrices

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_shared_env(
    start_slice: str = "2020-01-02",
    end_cutoff: str = "2026-12-02",
    include_bj: bool = True,
) -> dict[str, Any]:
    """Build complete shared strictly PIT, 100% zero-financial environment up to `end_cutoff`."""
    hub = build_shared_pit_hub(start_slice=start_slice, end_cutoff=end_cutoff, include_bj=include_bj)
    pa.default_memory_pool().release_unused()
    gc.collect()
    alt = build_alt_theme_context(hub, end_cutoff=end_cutoff)
    pa.default_memory_pool().release_unused()
    gc.collect()
    print(f"[shared_zero_fin_factor_lib] env ready | RSS={rss_mb()} MB", flush=True)
    return {"hub": hub, "alt": alt, "end_cutoff": end_cutoff}


def enrich_candidates(
    df_cand: pd.DataFrame,
    env: dict[str, Any],
    mode: str = "general",
    include_inst_holdings: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Enrich any candidate DataFrame with 280 pure zero-holdings + optional 10 whitelisted V3.3 inst-chip factors."""
    res_df, cat_df = enrich_zero_fin_factors(df_cand, env, mode=mode)
    if include_inst_holdings:
        res_df = attach_inst_chip_cols_fast(res_df, end_cutoff=env.get("end_cutoff"))
        extra = pd.DataFrame([
            {"factor": r["factor"], "dimension": r["dim"], "source_strategy": r["source_strategy"], "desc": r["desc"], "t1o_only": False}
            for r in INST_CHIP_CATALOG
        ])
        cat_df = pd.concat([cat_df, extra], ignore_index=True)
    assert_zero_fin_compliance(res_df, allow_inst_holdings=include_inst_holdings)
    return res_df, cat_df


def is_tox_reg_blocked(env: dict[str, Any], ti: int, c6: str, buy_mode: str = "EOD") -> bool:
    """Strictly causal 90d toxic & 10d regulatory notice check (EOD 14:45 or T+1 09:25)."""
    import numpy as np
    hub = env["hub"]
    dt_s = str(hub["dates"][ti])
    cutoff_ts = f"{dt_s} 14:45:00" if buy_mode == "EOD" else f"{dt_s} 09:25:00"
    d90 = f"{hub['dates'][max(0, ti - 90)]} 00:00:00"
    d10 = f"{hub['dates'][max(0, ti - 10)]} 00:00:00"
    t_arr = hub["tox_dt_by_code"].get(c6)
    if t_arr is not None and len(t_arr):
        if int(np.searchsorted(t_arr, cutoff_ts, side="left")) > int(np.searchsorted(t_arr, d90, side="left")):
            return True
    r_arr = hub["reg_dt_by_code"].get(c6)
    if r_arr is not None and len(r_arr):
        if int(np.searchsorted(r_arr, cutoff_ts, side="left")) > int(np.searchsorted(r_arr, d10, side="left")):
            return True
    return False


def verify_and_export_catalog(end_cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Self-test the shared factor library on a representative multi-date sample and export catalog."""
    t0 = time.time()
    env = build_shared_env(start_slice="2020-01-02", end_cutoff=end_cutoff, include_bj=True)
    hub = env["hub"]
    sample_rows = []
    for ds in ("2021-06-15", "2022-05-10", "2023-08-22", "2024-03-18", "2025-09-12", "2026-11-25"):
        ti = hub["d2i"].get(ds, -1)
        if ti < 0:
            continue
        js = [int(j) for j in range(0, hub["N"], 400) if hub["ht"][ti, j]][:5]
        for j in js:
            sample_rows.append({"date": ds, "code": str(hub["codes"][j]), "ticker": str(hub["tickers"][j])})
    df_s = pd.DataFrame(sample_rows)
    enr, cat = enrich_candidates(df_s, env, include_inst_holdings=True)
    assert_zero_fin_compliance(enr, allow_inst_holdings=True)

    cat_path = LIB_DIR / "shared_factor_catalog.csv"
    cat.to_csv(cat_path, index=False)
    dim_counts = cat.groupby("dimension")["factor"].count().to_dict()
    n_pure = int((cat["dimension"] != "D11_v33_inst_chip_coev").sum())
    n_inst = int((cat["dimension"] == "D11_v33_inst_chip_coev").sum())
    summary = {
        "status": "PASS",
        "end_cutoff": end_cutoff,
        "data_as_of_date": str(hub["dates"][-1]),
        "n_shared_factors": int(cat["factor"].nunique()),
        "n_pure_zero_holdings_factors": n_pure,
        "n_whitelisted_v33_inst_chip_factors": n_inst,
        "n_t1o_only_factors": int(cat["t1o_only"].sum()),
        "zero_financial": 0, "zero_valuation": 0, "zero_preannounce": 0,
        "whitelisted_inst_holdings_cnt_pm": True,
        "dimension_counts": {str(k): int(v) for k, v in dim_counts.items()},
        "rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (LIB_DIR / "shared_factor_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    verify_and_export_catalog()
