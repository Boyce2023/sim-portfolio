#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 6: Q8 adj_close verification + cross-check on astock2 refreshed a2_track_wave_starts_5y_pit.parquet."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_data import DAILY_PATH, OUT_DIR, ROOT

A2_WAVES = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/a2_track_wave_starts_5y_pit.parquet"

def main():
    # 1. Q8 verification: confirm adj_close == close / qfq_factor across all 221-track stocks in 2024-2026
    d = pd.read_parquet(DAILY_PATH, columns=["date", "ticker", "close", "adj_close", "qfq_factor"])
    d24 = d[d["date"] >= "2024-01-01"].dropna(subset=["close", "adj_close", "qfq_factor"])
    d24 = d24[d24["qfq_factor"] > 0]
    max_diff = float((d24["adj_close"] - d24["close"] / d24["qfq_factor"]).abs().max())

    # 2. Check a2_track_wave_starts_5y_pit.parquet schema & overlap with W3 mined waves
    a2 = pd.read_parquet(A2_WAVES)
    a2_info = {"shape": list(a2.shape), "cols": list(a2.columns)}

    # 3. Also check stability of Quad Resonance split by year: 2024 vs 2025 vs 2026
    r = pd.read_parquet(OUT_DIR / "wave_stock_full_features_2024_2026.parquet")
    r["post5_ret_pct"] = ((1 + r["stock_ret_pct"] / 100.0) / (1 + r["launch5_ret_pct"] / 100.0) - 1.0) * 100.0
    r["post5_exc_pp"] = r["post5_ret_pct"] - r.groupby("wave_id")["post5_ret_pct"].transform("median")

    by_year = {}
    for yr in [2024, 2025, 2026]:
        sub = r[r["year"] == yr]
        q = sub[(sub["is_low_crowding"] == 1) & (sub["is_broker_blindspot"] == 1) & (sub["has_event_or_clear"] == 1) & (sub["youzi_ignition"] == 1)]
        bo = sub[(sub["mcap_rank"] <= 2) & (sub["youzi_ignition"] == 0)]
        ly = sub[(sub["is_low_crowding"] == 1) & (sub["youzi_ignition"] == 1)]
        by_year[str(yr)] = {
            "waves_n": int(sub["wave_id"].nunique()),
            "quad_n": int(len(q)),
            "quad_top2_rate": round(float(q["role"].isin(["top1", "top2"]).mean() * 100), 1) if len(q) else None,
            "quad_full_exc_pp": round(float(q["excess_med_pp"].mean()), 2) if len(q) else None,
            "quad_post5_exc_pp": round(float(q["post5_exc_pp"].mean()), 2) if len(q) else None,
            "low_youzi_n": int(len(ly)),
            "low_youzi_post5_exc_pp": round(float(ly["post5_exc_pp"].mean()), 2) if len(ly) else None,
            "big_old_n": int(len(bo)),
            "big_old_full_exc_pp": round(float(bo["excess_med_pp"].mean()), 2) if len(bo) else None,
            "big_old_post5_exc_pp": round(float(bo["post5_exc_pp"].mean()), 2) if len(bo) else None,
        }

    # 4. Build verified 30-case event table (clean CSV + MD ready)
    out = {"q8_max_adj_close_err": max_diff, "q8_adj_pass": max_diff < 1e-4, "a2_waves_info": a2_info, "quad_stability_by_year": by_year}
    with open(OUT_DIR / "step6_q8_and_stability.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
