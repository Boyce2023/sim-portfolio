#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_p01_p05_audit.py — Standalone V3.2 pure-skeleton blind audit for P01..P05."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _pb_builders import build_p01_p02_p05, build_p03_p04  # noqa: E402
from _pb_data import load_csi300, load_sfc_packed  # noqa: E402
from _pb_eval import eval_d15_horizon, eval_m3_overlap, load_m3_empty_days  # noqa: E402
from _pb_kpl import build_p03_p04_signals, load_kpl_causal  # noqa: E402
from _pb_raw_bench import compute_raw_board_benchmarks  # noqa: E402


def _add_variants(
    df: pd.DataFrame,
    specs: list[tuple[str, str, Any, str]],
    cal_all: list[str],
    c3_px: dict[str, float],
    d2prev: dict[str, str],
    empty_main: set[str],
    empty_0925: set[str],
    raw_df: pd.DataFrame,
    all_rows: list[dict[str, Any]],
    m3_rows: list[dict[str, Any]],
) -> None:
    raw_lu = {
        (r["pool"], r["horizon"], r["era"]): r
        for r in raw_df.to_dict("records")
    }
    for vid, board_pool, filt_fn, rank_col in specs:
        sub = df[filt_fn(df)].copy() if (not df.empty and filt_fn is not None) else df.copy()
        for h in ("d2", "d3", "zt"):
            d15_list = eval_d15_horizon(sub, h, cal_all, c3_px, d2prev, rank_col=rank_col)
            for row in d15_list:
                rb = raw_lu.get((board_pool, h, row["era"]), {})
                rb_dew = float(rb.get("dew_avg%", np.nan))
                rb_raw = float(rb.get("raw_avg%", np.nan))
                row.update({
                    "variant": vid, "board_pool": board_pool,
                    "pool_dew%": rb_dew, "pool_raw%": rb_raw,
                    "dew_vs_pool_pp": round(row["dew_avg%"] - rb_dew, 2) if np.isfinite(rb_dew) and row["n_raw"] > 0 else np.nan,
                    "raw_vs_pool_pp": round(row["raw_avg%"] - rb_raw, 2) if np.isfinite(rb_raw) and row["n_raw"] > 0 else np.nan,
                })
                all_rows.append(row)
            ov = eval_m3_overlap(sub, h, empty_main, empty_0925, rank_col=rank_col)
            ov.update({"variant": vid, "horizon": h, "board_pool": board_pool})
            m3_rows.append(ov)


def main() -> None:
    t0 = time.time()
    print("[A2-P01..P05] Loading SFC & CSI300...", flush=True)
    c3_px, d2prev, _ = load_csi300()
    packed, cal_all = load_sfc_packed()
    empty_main, empty_0925 = load_m3_empty_days(cal_all)
    print(f"  Loaded {len(packed)} stocks, {len(cal_all)} days | M3 empty days={len(empty_main)} (0925={len(empty_0925)}) [{time.time()-t0:.1f}s]", flush=True)

    print("[A2-P01..P05] Computing same-board raw pool benchmarks...", flush=True)
    raw_df = compute_raw_board_benchmarks(packed, cal_all)
    raw_df.to_csv(CUR / "raw_board_benchmarks.csv", index=False)
    print(f"  Raw benchmarks computed in {time.time()-t0:.1f}s", flush=True)

    print("[A2-P01..P05] Loading KPL causal themes & building P01..P05 candidates...", flush=True)
    kpl_data = load_kpl_causal(cal_all)
    kpl_sigs = build_p03_p04_signals(kpl_data, packed, cal_all)
    dfs_125 = build_p01_p02_p05(packed)
    dfs_34 = build_p03_p04(packed, kpl_sigs, cal_all)
    dfs = {**dfs_125, **dfs_34}
    for k, v in dfs.items():
        print(f"  Raw candidate table {k}: n={len(v)}", flush=True)

    all_rows: list[dict[str, Any]] = []
    m3_rows: list[dict[str, Any]] = []

    # P01 specs
    p01_specs = [
        ("P01_dd20_0_op[-3,+5]_ALL", "RAW_ALL", lambda s: (s["c_dd0"] == 1) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_dd20_0_op[-3,+5]_10cm", "RAW_10cm", lambda s: (s["c_dd0"] == 1) & (s["is_20"] == 0) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_dd20_0_op[-3,+5]_20cm", "RAW_20cm", lambda s: (s["c_dd0"] == 1) & (s["is_20"] == 1) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_c20brk_op[-3,+5]_ALL", "RAW_ALL", lambda s: (s["c_c20"] == 1) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_c60brk_op[-3,+5]_ALL", "RAW_ALL", lambda s: (s["c_c60"] == 1) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_h60brk_op[-3,+5]_ALL", "RAW_ALL", lambda s: (s["c_h60"] == 1) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_h60brk_op[-3,+5]_10cm", "RAW_10cm", lambda s: (s["c_h60"] == 1) & (s["is_20"] == 0) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
        ("P01_h60brk_op[-3,+5]_20cm", "RAW_20cm", lambda s: (s["c_h60"] == 1) & (s["is_20"] == 1) & s["open_ret"].between(-0.03, 0.05), "t1_amt_yi"),
    ]
    _add_variants(dfs["p01"], p01_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    # P02 specs
    p02_specs = [
        ("P02_combo_preMA_op[-3,+4]", "RAW_10cm", lambda s: ((s["p2a"] == 1) | (s["p2b_pre"] == 1)) & s["open_ret"].between(-0.03, 0.04), "t1_amt_yi"),
        ("P02_combo_preMA_allOp", "RAW_10cm", lambda s: ((s["p2a"] == 1) | (s["p2b_pre"] == 1)), "t1_amt_yi"),
        ("P02a_resealZT_op[-3,+4]", "RAW_10cm", lambda s: (s["p2a"] == 1) & s["open_ret"].between(-0.03, 0.04), "t1_amt_yi"),
        ("P02a_resealZT_allOp", "RAW_10cm", lambda s: (s["p2a"] == 1), "t1_amt_yi"),
        ("P02b_vol2dPre_op[-3,+4]", "RAW_10cm", lambda s: (s["p2b_pre"] == 1) & s["open_ret"].between(-0.03, 0.04), "t1_amt_yi"),
        ("P02b_vol2dCur_op[-3,+4]", "RAW_10cm", lambda s: (s["p2b_cur"] == 1) & s["open_ret"].between(-0.03, 0.04), "t1_amt_yi"),
    ]
    _add_variants(dfs["p02"], p02_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    # P03 specs
    p03a_specs = [
        ("P03a_10cm_W60_allOp", "RAW_10cm", lambda s: (s["in_w60"] == 1), "t1_amt_yi"),
        ("P03a_10cm_W60_dip[-5,+3]", "RAW_10cm", lambda s: (s["in_w60"] == 1) & s["open_ret"].between(-0.05, 0.03), "t1_amt_yi"),
        ("P03a_10cm_W20_dip[-5,+3]", "RAW_10cm", lambda s: (s["in_w20"] == 1) & s["open_ret"].between(-0.05, 0.03), "t1_amt_yi"),
        ("P03a_10cm_Wall_dip[-5,+3]", "RAW_10cm", lambda s: (s["in_all"] == 1) & s["open_ret"].between(-0.05, 0.03), "t1_amt_yi"),
        ("P03a_10cm_W60_ma20up", "RAW_10cm", lambda s: (s["in_w60"] == 1) & (s["t1_dma20"] >= 0.0) & s["open_ret"].between(-0.05, 0.03), "t1_amt_yi"),
    ]
    _add_variants(dfs["p03a"], p03a_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    p03b_specs = [
        ("P03b_20cm_W60_1b", "RAW_20cm", lambda s: (s["in_w60"] == 1) & (s["t1_stk"] == 1), "t1_amt_yi"),
        ("P03b_20cm_W60_actZT20", "RAW_20cm", lambda s: (s["in_w60"] == 1) & (s["t1_zt20"] >= 1), "t1_amt_yi"),
        ("P03b_20cm_W60_any", "RAW_20cm", lambda s: (s["in_w60"] == 1), "t1_amt_yi"),
        ("P03b_20cm_W20_actZT20", "RAW_20cm", lambda s: (s["in_w20"] == 1) & (s["t1_zt20"] >= 1), "t1_amt_yi"),
    ]
    _add_variants(dfs["p03b"], p03b_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    # P04 specs
    p04_specs = [
        ("P04_twinPK_ALL_k2p", "RAW_10cm", lambda s: pd.Series(True, index=s.index), "spread_op"),
        ("P04_twinPK_10cm_k2p", "RAW_10cm", lambda s: (s["is_20"] == 0), "spread_op"),
        ("P04_twinPK_op[+2,+7]", "RAW_10cm", lambda s: (s["is_20"] == 0) & (s["open_ret"] <= 0.07), "spread_op"),
        ("P04_twinPK_k2_only", "RAW_10cm", lambda s: (s["is_20"] == 0) & (s["t1_stk"] == 2), "spread_op"),
        ("P04_twinPK_k3p", "RAW_10cm", lambda s: (s["is_20"] == 0) & (s["t1_stk"] >= 3), "spread_op"),
    ]
    _add_variants(dfs["p04"], p04_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    # P05a & P05b specs
    p05a_specs = [
        ("P05a_10cm_m5_p4", "RAW_10cm", lambda s: s["open_ret"].between(-0.05, 0.04), "t1_amt_yi"),
        ("P05a_10cm_w2s[0,+4]", "RAW_10cm", lambda s: s["open_ret"].between(0.0, 0.04), "t1_amt_yi"),
        ("P05a_10cm_w2s[0,+9.5)", "RAW_10cm", lambda s: s["open_ret"] >= 0.0, "t1_amt_yi"),
        ("P05a_10cm_deep[-5,0)", "RAW_10cm", lambda s: s["open_ret"] < 0.0, "t1_amt_yi"),
    ]
    _add_variants(dfs["p05a"], p05a_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    p05b_specs = [
        ("P05b_20cm_ds1_5_op[-7,+3]", "RAW_20cm", lambda s: pd.Series(True, index=s.index), "t1_amt_yi"),
        ("P05b_20cm_ds1_3_op[-7,+3]", "RAW_20cm", lambda s: s["ds_last"] <= 3, "t1_amt_yi"),
        ("P05b_20cm_ds1_5_amt3", "RAW_20cm", lambda s: s["t1_amt_yi"] >= 3.0, "t1_amt_yi"),
        ("P05b_20cm_ds1_5_ma20up", "RAW_20cm", lambda s: s["t1_dma20"] >= 0.0, "t1_amt_yi"),
    ]
    _add_variants(dfs["p05b"], p05b_specs, cal_all, c3_px, d2prev, empty_main, empty_0925, raw_df, all_rows, m3_rows)

    res_df = pd.DataFrame(all_rows)
    m3_df = pd.DataFrame(m3_rows)
    res_df.to_csv(CUR / "playbooks_p01_p05_d15_results.csv", index=False)
    m3_df.to_csv(CUR / "playbooks_p01_p05_m3_overlap.csv", index=False)
    print(f"[DONE in {time.time()-t0:.1f}s] Saved D15 ({len(res_df)} rows) & M3 overlap ({len(m3_df)} rows).", flush=True)


if __name__ == "__main__":
    main()
