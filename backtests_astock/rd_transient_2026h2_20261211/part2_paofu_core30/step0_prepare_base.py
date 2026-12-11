#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_prepare_base.py — Build 2025-2026.12.10 PIT daily panel, SW2 ranks & unified 5m store."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _tr_common as tc  # noqa: E402


def main() -> None:
    t0 = time.time()
    tc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Step 0] Loading HS300, Breadth & 2024-10..2026-12 SFC PIT...", flush=True)
    hs300_map, cal_all, mb = tc.load_hs300_cal_breadth()
    sfc, stk, px_maps = tc.load_sfc_pit_window("2024-10-01", "2026-12-10")

    # Filter panel candidates >= 2025-01-01 with basic liquidity >= 3亿
    cand = sfc[
        (sfc["date"] >= "2025-01-01")
        & (~sfc["is_st"].fillna(True))
        & (~sfc["t1_is_st"].fillna(True))
        & (sfc["listed_days"].fillna(0) >= 30)
        & (sfc["t1_date"].fillna("") < sfc["date"])
        & (sfc["t1_amt_yi"].fillna(0.0) >= 3.0)
        & (~sfc["t1_zdjk_active"].fillna(False))
        & (sfc["t1_reg_letter_10d"].fillna(0) == 0)
        & (~sfc["t1_tox_90d"].fillna(False))
    ].copy()
    cand = cand.merge(mb, on="date", how="left")
    cand = tc.attach_sw2_t1_ranks(cand)

    # Load queue tags (eo=0) & IS 2021-2023 vol curve
    q = pd.read_parquet(tc.QUEUE_PQ)
    q["c6"] = q["c6"].astype(str).str.zfill(6)
    q["date"] = q["date"].astype(str).str[:10]
    q_eo0 = q[q["is_exit_only"] == 0]
    q_pf_set = set(zip(q_eo0.loc[q_eo0["pool_tags"].str.contains("P1_B2_PAOFU_20CM", na=False), "c6"], q_eo0.loc[q_eo0["pool_tags"].str.contains("P1_B2_PAOFU_20CM", na=False), "date"]))
    q_c3_set = set(zip(q_eo0.loc[q_eo0["pool_tags"].str.contains("P1_D_CORE30_DIP", na=False), "c6"], q_eo0.loc[q_eo0["pool_tags"].str.contains("P1_D_CORE30_DIP", na=False), "date"]))

    cand["in_q_paofu"] = [(c, d) in q_pf_set for c, d in zip(cand["c6"], cand["date"])]
    cand["in_q_core30"] = [(c, d) in q_c3_set for c, d in zip(cand["c6"], cand["date"])]

    bars_5m, srcs_5m, audit_5m = tc.load_5m_union_dict(px_maps, min_date="2024-12-01")
    cand["has_5m"] = [(c, d) in bars_5m for c, d in zip(cand["c6"], cand["date"])]

    w2b2_pkg = pickle.load(open(tc.W2B2_CACHE, "rb"))
    is_curve = w2b2_pkg["is_curve"]
    del w2b2_pkg

    cal_win = [d for d in cal_all if "2025-01-01" <= d <= "2026-12-10"]
    out_meta = {
        "cand_rows": int(len(cand)),
        "cand_2026h2": int((cand["date"] >= "2026-07-01").sum()),
        "q_paofu_h2": int(((cand["date"] >= "2026-07-01") & cand["in_q_paofu"]).sum()),
        "q_core30_h2": int(((cand["date"] >= "2026-07-01") & cand["in_q_core30"]).sum()),
        "audit_5m": audit_5m,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (tc.OUT_DIR / "gate0_base_audit.json").write_text(json.dumps(out_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    pickle.dump({
        "cand": cand, "stk": stk, "bars_5m": bars_5m, "srcs_5m": srcs_5m,
        "cal_win": cal_win, "hs300_map": hs300_map, "is_curve": is_curve,
    }, open(tc.OUT_DIR / "base_cache.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps(out_meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
