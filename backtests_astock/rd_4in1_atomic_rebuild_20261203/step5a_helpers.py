#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5a_vault_and_stress.py — Step 5A: SINGLE-SHOT VAULT (2025-01-01..2026-12-03) UNBOX + Stress Suite
Uses frozen_params.json WITHOUT modification. Runs:
  1. Exact 2024-12-31 physical truncation drift proof (<= 2024-12-16)
  2. Dual-metric (Daily-EW + 100% Single-Slot) across IS, VAL_EX924, VAULT (2025+), FULL + 2025 12 monthly anchors
  3. 50x neutral +/-10% JOINT Monte Carlo perturbation (all 14 tuned params simultaneously)
  4. 20,000x random blind draw from same-date/same-streak hygiene pool
  5. a_daily + a_delisted_daily trade-by-trade price audit & zero same-day swap check
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))

import atomic_core_lib as ac  # noqa: E402
import eval_lib as ev  # noqa: E402


def _load_csi300() -> dict[str, float]:
    raw = json.loads((SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8"))
    obj = raw.get("sh000300", raw.get("000300", {}))
    return {str(k)[:10]: float(v) for k, v in obj.items() if float(v) > 0}


def _csi_ret(csi: dict[str, float], d_lo: str, d_hi: str) -> float:
    ds = sorted(d for d in csi if d_lo <= d <= d_hi)
    if len(ds) < 2:
        return 0.0
    return (csi[ds[-1]] / csi[ds[0]] - 1.0) * 100.0


def _anchors_2025(sl: pd.DataFrame, csi: dict[str, float]) -> list[dict]:
    out = []
    d_end = str(sl["buy_date"].max())[:10] if len(sl) else "2026-12-03"
    for m in range(1, 13):
        st = f"2025-{m:02d}-01"
        sub = sl[sl["buy_date"] >= st]
        r = sub["dly_ret_030"].to_numpy(float) if len(sub) else np.array([], float)
        eq = np.cumprod(1.0 + r) if len(r) else np.array([1.0])
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(r) else 0.0
        mult = float(eq[-1])
        csi_r = _csi_ret(csi, st, d_end)
        out.append({"anchor": st, "n": int(len(r)), "mult": round(mult, 3), "ret_pct": round((mult - 1.0) * 100.0, 1),
                    "mdd_pct": round(mdd, 1), "csi300_pct": round(csi_r, 1), "beat_csi": bool((mult - 1.0) * 100.0 > csi_r)})
    return out


def _verify_prices_adaily(sl: pd.DataFrame) -> dict[str, float]:
    codes = sorted(sl["c6"].astype(str).str.zfill(6).unique().tolist())
    a1 = pd.read_parquet(SIM / "data/cn_hk_price_db/a_daily.parquet", columns=["ticker", "date", "open", "close", "qfq_factor"]).rename(columns={"ticker": "code"})
    a2 = pd.read_parquet(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet")
    cc2 = "ticker" if "ticker" in a2.columns else "code"
    if "qfq_factor" not in a2.columns: a2["qfq_factor"] = 1.0
    a2 = a2[[cc2, "date", "open", "close", "qfq_factor"]].rename(columns={cc2: "code"})
    raw = pd.concat([a1, a2], ignore_index=True)
    raw["c6"] = raw["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    raw = raw[raw["c6"].isin(codes)].copy()
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.drop_duplicates(["c6", "dt"], keep="last").set_index(["c6", "dt"])
    errs = []
    for r in sl.itertuples(index=False):
        c6 = str(r.c6).zfill(6)
        b_k = (c6, str(r.buy_date)[:10])
        e_k = (c6, str(r.dly_exit_date)[:10])
        if b_k not in raw.index or e_k not in raw.index:
            errs.append(999.0); continue
        rb, re_ = raw.loc[b_k], raw.loc[e_k]
        buy_adj = float(rb["open"]) * float(rb["qfq_factor"])
        ex_px = float(re_["open"] if int(r.dly_exit_hhmm) == 925 else re_["close"]) * float(re_["qfq_factor"])
        rec = (ex_px / buy_adj) * 0.9970 - 1.0
        errs.append(abs(rec - float(r.dly_ret_030)))
    return {"n_checked": len(errs), "max_abs_err": float(max(errs)) if errs else 0.0}
