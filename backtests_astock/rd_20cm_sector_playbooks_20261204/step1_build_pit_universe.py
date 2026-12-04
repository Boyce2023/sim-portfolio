#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_pit_universe.py — Step 1 PIT universe builder & completeness audit (zero lookahead)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from collections import defaultdict
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _pit_data_lib as pdl  # noqa: E402
import _kpl_pit_lib as kpl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402


def build_universe(max_dt: str, tag: str) -> None:
    t0 = time.time()
    print(f"[Step1:{tag}] Loading merged a_daily + a_delisted <= {max_dt}...", flush=True)
    df_all = pdl.load_merged_price_panel(max_dt)
    df_all = pdl.attach_chip_and_rolling(df_all, max_dt)

    cal_all = sorted(df_all.loc[df_all["dt"] >= "2020-12-01", "dt"].unique().tolist())
    sig_map = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    cal_eval = [d for d in cal_all if d >= "2021-01-04"]

    csi_map = pdl.load_csi300_map(max_dt)
    csi_px = np.array([csi_map.get(d, np.nan) for d in cal_all], dtype=np.float64)
    csi_r = np.zeros(len(cal_eval), dtype=np.float64)
    off = len(cal_all) - len(cal_eval)
    for j in range(len(cal_eval)):
        p0, p1 = csi_px[off + j - 1], csi_px[off + j]
        csi_r[j] = (p1 / p0 - 1.0) if (np.isfinite(p0) and np.isfinite(p1) and p0 > 0) else 0.0

    # Build daily index on all 20cm rows >= 2020-12-01 before slicing >= 2021-01-04
    df20_all = df_all[df_all["is_20cm"]].sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    daily_idx20 = sel.build_daily_index_20cm(df20_all[df20_all["dt"] >= "2020-12-01"])

    # Shift T-1 features strictly inside df20_all
    g = df20_all.groupby("c6", sort=False)
    df20_all["prev_dt"] = g["dt"].shift(1)
    shift_cols = [
        "is_st", "listed_days", "amt_yi", "turn_pct", "ret", "open_ret", "high_ret", "low_ret",
        "ret_3d", "ret_5d", "ret_10d", "ret_20d", "amt_20d_mean", "amt_60d_mean", "turn_20d_mean",
        "amt_ratio_20d", "amp_20d", "real_free_mcap_yi", "float_mv_yi", "is_zt", "is_yizi", "streak",
        "zt_cnt_20d", "zt_cnt_60d", "zt_cnt_120d", "big10_cnt_60d", "big10_cnt_120d",
        "brk_20d_high", "brk_60d_high", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct",
        "zdjk_active", "tox_90d", "reg_risk_10d", "reg_letter_10d", "halt_10d",
        "fund_cnt", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    for c in shift_cols:
        df20_all[f"prev_{c}"] = g[c].shift(1)
    df20_all["prev_dist_ma5"] = (df20_all.groupby("c6", sort=False)["adj_c"].shift(1) / df20_all.groupby("c6", sort=False)["ma5_adj"].shift(1)) - 1.0

    df20 = df20_all[(df20_all["dt"] >= "2021-01-04") & (df20_all["dt"] <= max_dt)].copy()
    del df20_all
    df20["sig_dt"] = df20["dt"].map(sig_map)
    df20 = df20[df20["prev_dt"] == df20["sig_dt"]].copy().reset_index(drop=True)

    print(f"[Step1:{tag}] Building causal KPL plate linkage ({len(df20)} rows)...", flush=True)
    kpl_df = kpl.build_kpl_20cm_features(df_all, max_dt)
    del df_all
    df20 = df20.merge(kpl_df, on=["dt", "c6"], how="left")
    del kpl_df
    df20["kpl180_hit"] = df20["kpl180_hit"].fillna(0).astype(np.int8)
    df20["kpl365_hit"] = df20["kpl365_hit"].fillna(0).astype(np.int8)

    print(f"[Step1:{tag}] Attaching PIT LHB 180d, SW2/Mainline & premarket notices...", flush=True)
    lhb_df = pdl.load_lhb_180d_pit(df20[["c6", "sig_dt"]], max_dt)
    for col in lhb_df.columns:
        df20[col] = lhb_df[col].to_numpy()
    del lhb_df
    df20 = kpl.attach_sw2_and_mainline_pit(df20, max_dt)

    tox_pre, reg_pre = pdl.load_premarket_tox_reg(df20[["c6", "dt"]], max_dt)
    df20["tox_pre"] = tox_pre
    df20["reg_pre"] = reg_pre
    df20["hygiene_ok"] = (
        (~df20["is_st"]) & (~df20["prev_is_st"].fillna(False))
        & (df20["listed_days"] > 10)
        & (~df20["is_yizi_open"])
        & (~df20["prev_zdjk_active"].fillna(False))
        & (df20["prev_halt_10d"].fillna(0) == 0)
        & (~df20["prev_tox_90d"].fillna(False))
        & (df20["prev_reg_risk_10d"].fillna(0) == 0)
        & (df20["prev_reg_letter_10d"].fillna(0) == 0)
        & (~df20["tox_pre"])
        & (~df20["reg_pre"])
    )

    print(f"[Step1:{tag}] Precomputing matched raw-20cm benchmark curves...", flush=True)
    raw_clean = df20[df20["hygiene_ok"]][["dt", "c6"]].copy()
    valid_map = defaultdict(list)
    for dt_s, c6_s in zip(raw_clean["dt"], raw_clean["c6"]):
        valid_map[c6_s].append(dt_s)
    h_modes = ("t1_close", "simple2", "t3_close", "t5_close", "ma5_trail", "peak20_dd9_ma5")
    sum_by_dt = {f"{hm}_{fl}": defaultdict(float) for hm in h_modes for fl in ("030", "080")}
    cnt_by_dt = defaultdict(int)
    fee_ratio = (1.0 - 0.0080) / (1.0 - 0.0030)
    for c6_s, dts_list in valid_map.items():
        dc = daily_idx20[c6_s]
        d2i = dc["d2i"]
        b0_list = [d2i[d] for d in dts_list]
        res_6 = sel.fast_stock_6horizons_030(dc, b0_list, fee=0.0030)
        for j, dt_s in enumerate(dts_list):
            cnt_by_dt[dt_s] += 1
        for hm in h_modes:
            arr030 = res_6[hm]
            arr080 = (1.0 + arr030) * fee_ratio - 1.0
            s030, s080 = sum_by_dt[f"{hm}_030"], sum_by_dt[f"{hm}_080"]
            for dt_s, r3, r8 in zip(dts_list, arr030, arr080):
                s030[dt_s] += float(r3)
                s080[dt_s] += float(r8)
    raw_bench = {}
    dts_sorted = sorted(cnt_by_dt.keys())
    for key_m, d_sums in sum_by_dt.items():
        raw_bench[key_m] = pd.Series([d_sums[d] / cnt_by_dt[d] for d in dts_sorted], index=dts_sorted)
    del raw_clean, valid_map, sum_by_dt

    df20.to_parquet(CACHE_DIR / f"panel20_{tag}.parquet", index=False)
    with open(CACHE_DIR / f"daily_idx20_{tag}.pkl", "wb") as f:
        pickle.dump(daily_idx20, f, protocol=4)
    with open(CACHE_DIR / f"meta_{tag}.pkl", "wb") as f:
        pickle.dump({"cal_eval": cal_eval, "csi_r": csi_r, "raw_bench": raw_bench}, f, protocol=4)

    n_k180 = int((df20["hygiene_ok"] & (df20["kpl180_hit"] == 1)).sum())
    n_k365 = int((df20["hygiene_ok"] & (df20["kpl365_hit"] == 1)).sum())
    print(f"[Step1:{tag}] Done in {time.time()-t0:.1f}s | rows={len(df20)} clean={int(df20['hygiene_ok'].sum())} kpl180={n_k180} kpl365={n_k365}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dt", default="2026-12-03")
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    build_universe(args.max_dt, args.tag)
