#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_pools_and_gate0.py — Build 6 edge pools, audit 5m hygiene & Gate 0 coverage."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _l2_common as lc  # noqa: E402
import _l2_pools as lp  # noqa: E402


def _cov_row(
    leg_name: str, df: pd.DataFrame, cal_all: list[str],
    bars_w2m5: dict, bars_sub2: dict, bars_unb: dict,
) -> dict[str, Any]:
    d_a4 = df[df["pit_a1_a4_ok"].astype(bool)] if not df.empty else df
    next_td = {cal_all[i]: cal_all[i + 1] for i in range(len(cal_all) - 1)}
    keys = [(str(r.code6).zfill(6), str(r.buy_date)[:10]) for r in df.itertuples(index=False)]
    t1_keys = [(str(r.code6).zfill(6), next_td.get(str(r.buy_date)[:10], "")) for r in df.itertuples(index=False)]
    dts = df["buy_date"].astype(str).str[:10].tolist() if not df.empty else []

    bars_sh = {**bars_w2m5, **bars_sub2}
    bars_all = {**bars_sh, **bars_unb}
    hw2 = [k in bars_w2m5 for k in keys]
    hsh = [k in bars_sh for k in keys]
    hall = [k in bars_all for k in keys]
    ht1 = [tk in bars_all for tk in t1_keys]

    row: dict[str, Any] = {
        "leg": leg_name, "n_tot": len(df), "n_a4_ok": len(d_a4),
        "w2m5_hit": sum(hw2), "w2m5%": round(sum(hw2) / max(1, len(df)) * 100.0, 1),
        "w2m5_sub2%": round(sum(hsh) / max(1, len(df)) * 100.0, 1),
        "all_unb%": round(sum(hall) / max(1, len(df)) * 100.0, 1),
        "t1_5m%": round(sum(ht1) / max(1, len(df)) * 100.0, 1),
    }
    for lbl, lo, hi in lc.SPLITS_A:
        idx = [i for i, d in enumerate(dts) if lo <= d <= hi]
        nt = len(idx)
        row[f"{lbl}_n"] = nt
        row[f"{lbl}_w2m5%"] = round(sum(hw2[i] for i in idx) / max(1, nt) * 100.0, 1) if nt else np.nan
        row[f"{lbl}_unb%"] = round(sum(hall[i] for i in idx) / max(1, nt) * 100.0, 1) if nt else np.nan

    is_sh = "SHigh" in leg_name
    base_cov = row["w2m5_sub2%"] if is_sh else row["w2m5%"]
    val_cov = row.get("24_25_VAL_w2m5%", np.nan)
    oos_cov = row.get("26_OOS_w2m5%", np.nan)
    if row["n_tot"] == 0 or base_cov < 50.0 or (pd.notna(val_cov) and val_cov < 50.0) or (pd.notna(oos_cov) and oos_cov < 50.0):
        st = "GATE0_FAIL_GAP"
    elif base_cov >= 90.0:
        st = "GATE0_PASS"
    else:
        st = "GATE0_PARTIAL_80"
    row["gate0_status"] = st
    return row


def main() -> None:
    print("[Step 1] Loading SFC PIT & building all 6 S4.5 edge pools...", flush=True)
    sfc_idx = lc.load_sfc_index()
    pools, _ = lp.build_all_edge_pools(sfc_idx)
    need_c6 = {str(r.code6).zfill(6) for df in pools.values() for r in df.itertuples(index=False)}
    print(f"  Total pools={len(pools)}, unique candidate codes={len(need_c6)}", flush=True)

    wh = lc.load_5m_warehouses(sfc_idx["open_map"], sfc_idx["close_map"], need_c6=need_c6)
    print("  5m hygiene audit:", json.dumps(wh["audit"], ensure_ascii=False), flush=True)

    cov_rows = [_cov_row(k, df, sfc_idx["cal_all"], wh["w2m5"], wh["sub2"], wh["extra_unb"]) for k, df in pools.items()]
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(lc.OUT_DIR / "gate0_coverage_audit.csv", index=False)
    print("\n=== GATE 0 5m COVERAGE AUDIT ===")
    cols_show = ["leg", "n_tot", "n_a4_ok", "w2m5_hit", "w2m5%", "w2m5_sub2%", "all_unb%", "t1_5m%", "21_23_IS_n", "21_23_IS_w2m5%", "24_25_VAL_n", "24_25_VAL_w2m5%", "26_OOS_n", "26_OOS_w2m5%", "gate0_status"]
    print(cov_df[cols_show].to_string(index=False))

    pickle.dump({"pools": pools, "audit": wh["audit"], "cov_df": cov_df}, open(lc.OUT_DIR / "step1_cache.pkl", "wb"))
    print("  Saved step1_cache.pkl & gate0_coverage_audit.csv", flush=True)


if __name__ == "__main__":
    main()
