#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_dev_factor_audit.py — Inspect single-factor spreads & 5m shapes on 2025 DEV ONLY (never touches 2026)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR  # noqa: E402


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "scored_intraday_trades.parquet")
    dev = df[df["dt"] <= "2025-12-31"].copy()
    strat = dev[dev["sample_type"] == "stratified_q1_q5"].copy()

    print(f"[DEV_2025] total={len(dev)}, stratified={len(strat)}")
    for h in ("ret_t0_close", "ret_t1_open", "ret_t1_close", "ret_t3_close", "ret_t5_close"):
        s = strat[h].dropna()
        print(f"  Stratified {h:13s}: n={len(s):4d}, raw_mean={s.mean()*100:+.3f}%, wr={(s>0).mean()*100:.1f}%")

    # Single-factor top-bottom quintile spread on 2025 DEV (stratified + full DEV)
    factors = [
        "f_focus", "f_scarcity", "f_solid", "f_resonance", "f_fresh",
        "f_kpl_solid", "f_kpl_acc", "f_roll_1_4w", "f_pre_cap",
        "f_5m_ret", "f_5m_vwap", "f_5m_vol",
        "ret_now", "dist_vwap", "day_pos", "vol_slope", "hhmm_int",
        "score_info_35", "score_theme_35", "score_5m_30", "score",
    ]
    out_rows = []
    for f in factors:
        vals = dev[f].to_numpy(np.float64)
        ok = np.isfinite(vals) & np.isfinite(dev["ret_t1_close"].to_numpy(np.float64))
        sub = dev[ok].copy()
        if sub[f].nunique() < 3:
            continue
        q_lo = sub[f].quantile(0.25)
        q_hi = sub[f].quantile(0.75)
        hi = sub[sub[f] >= q_hi]
        lo = sub[sub[f] <= q_lo]
        row = {
            "factor": f,
            "n_hi": len(hi), "n_lo": len(lo),
            "t0_diff_pp": round(float((hi["ret_t0_close"].mean() - lo["ret_t0_close"].mean()) * 100.0), 3),
            "t1op_diff_pp": round(float((hi["ret_t1_open"].mean() - lo["ret_t1_open"].mean()) * 100.0), 3),
            "t1_diff_pp": round(float((hi["ret_t1_close"].mean() - lo["ret_t1_close"].mean()) * 100.0), 3),
            "t3_diff_pp": round(float((hi["ret_t3_close"].mean() - lo["ret_t3_close"].mean()) * 100.0), 3),
            "t5_diff_pp": round(float((hi["ret_t5_close"].mean() - lo["ret_t5_close"].mean()) * 100.0), 3),
            "t1_hi_pct": round(float(hi["ret_t1_close"].mean() * 100.0), 3),
        }
        out_rows.append(row)
    res_df = pd.DataFrame(out_rows)
    print("\n=== 2025 DEV Single-Factor Top25% minus Bot25% Spread (pp) ===")
    print(res_df.to_string(index=False))
    (CACHE_DIR / "dev_factor_audit.json").write_text(json.dumps(out_rows, indent=2, ensure_ascii=False))

    # Check ret_now buckets & time-of-day buckets on 2025 DEV
    print("\n=== 2025 DEV ret_now buckets ===")
    dev["r_norm"] = dev["ret_now"] / np.where(dev["is_20cm"], 0.20, 0.10)
    dev["rbuk"] = pd.cut(dev["r_norm"], [-2, -0.2, 0.0, 0.25, 0.50, 0.75, 1.1])
    print(dev.groupby("rbuk", observed=True)[["ret_t0_close", "ret_t1_open", "ret_t1_close", "ret_t3_close"]].agg(["count", lambda s: round(float(s.mean()*100), 2)]))

    print("\n=== 2025 DEV Time-of-day buckets ===")
    dev["tbuk"] = pd.cut(dev["hhmm_int"], [925, 1030, 1130, 1300, 1400, 1450])
    print(dev.groupby("tbuk", observed=True)[["ret_t0_close", "ret_t1_open", "ret_t1_close", "ret_t3_close"]].agg(["count", lambda s: round(float(s.mean()*100), 2)]))


if __name__ == "__main__":
    main()
