#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fetch_5m_finalists.py — Fetch missing 5m bars for Arch A/B/C finalist pools (zero yfinance)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _lib_5m_loader as l5  # noqa: E402


def main() -> None:
    u_full = pickle.load(open(CACHE_DIR / "universe_full.pkl", "rb"))
    elig = u_full["elig"]
    cal = u_full["cal_dates"]
    d2i = {d: i for i, d in enumerate(cal)}
    clean = elig[elig["non_yizi_prev"]].copy()

    op = clean["open_ret"]
    lt16 = clean["prev_mkt20_zt"] < 16
    sl10 = clean["prev_seal_ratio"].fillna(0) < 0.10
    rturn25 = (clean["prev_turn_pct"] / (1.0 - clean["prev_lock_top10_pct"].fillna(0) / 100.0).clip(lower=0.05)) >= 25.0
    noYZ = clean["mkt20_yz0925"] == 0
    zt60 = clean["prev_zt_cnt_60d"].fillna(0) >= 2
    sc_a = noYZ.astype(int) + sl10.astype(int) + zt60.astype(int) + (clean["prev_low_ret"].fillna(0) <= 0).astype(int) + (clean["prev_mkt10_zt"].fillna(0) > 55).astype(int)

    m_all = (
        ((clean["prev_streak"] == 1) & op.between(-0.07, -0.03, inclusive="left") & lt16 & (sc_a >= 3))
        | ((clean["prev_streak"] == 1) & op.between(0.07, 0.12, inclusive="left") & lt16 & (rturn25 | sl10))
        | ((clean["prev_streak"] == 2) & op.between(0.03, 0.08, inclusive="left"))
    )
    need = set()
    for c6, bd, ed in zip(clean[m_all]["c6"], clean[m_all]["dt"], clean[m_all]["simp_exit_date"]):
        i0 = d2i.get(bd)
        i1 = d2i.get(ed)
        if i0 is not None:
            for k in range(i0, min(len(cal), (i1 if i1 is not None else i0 + 1) + 1)):
                need.add((c6, cal[k]))

    raw_open_map = {}
    for c6, dc in u_full["daily_by_code"].items():
        for i_d, dt_s in enumerate(dc["dates"]):
            raw_open_map[(c6, dt_s)] = float(dc["open_raw"][i_d])

    b5m = l5.load_5m_for_pairs(need, raw_open_map, max_dt="2026-12-03", allow_baostock=True)
    cov = sum(1 for p in need if p in b5m) / max(1, len(need))
    print(f"[5m Fetch DONE] loaded {len(b5m)}/{len(need)} ({cov*100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
