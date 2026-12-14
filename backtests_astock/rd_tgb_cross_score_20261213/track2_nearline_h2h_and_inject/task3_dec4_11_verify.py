#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task3_dec4_11_verify.py — Verify Dec 4-11 out-of-cache rolling PIT TGB events against SFC PIT."""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _t2_common import OUT_DIR, SFC_PQ, TGB_STOCK_PQ, TGB_THEME_PQ


def _agg(sub: pd.DataFrame, label: str) -> dict:
    buy_sub = sub[sub["buyable"].fillna(True)].copy()
    t1 = buy_sub["r_t1%"].dropna()
    d0 = buy_sub["d0_ret%"].dropna()
    return {
        "group": label, "n_total": int(len(sub)), "n_buyable": int(len(buy_sub)),
        "n_t1_settled": int(len(t1)),
        "t1_wr%": round(float((t1 > 0).mean() * 100.0), 1) if len(t1) else np.nan,
        "t1_avg%": round(float(t1.mean()), 2) if len(t1) else np.nan,
        "t1_med%": round(float(t1.median()), 2) if len(t1) else np.nan,
        "t1_bl7%": round(float((t1 < -7.0).mean() * 100.0), 1) if len(t1) else np.nan,
        "d0_wr%": round(float((d0 > 0).mean() * 100.0), 1) if len(d0) else np.nan,
        "d0_avg%": round(float(d0.mean()), 2) if len(d0) else np.nan,
    }


def main() -> None:
    st = pd.read_parquet(TGB_STOCK_PQ)
    st["buy_date"] = st["buy_date"].astype(str).str[:10]
    st["sig_date"] = st["sig_date"].astype(str).str[:10]
    st["code6"] = st["code6"].astype(str).str.zfill(6)
    dec = st[st["buy_date"].between("2026-12-04", "2026-12-11")].copy()

    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "name", "mkt", "board_type", "open_ret", "ret", "amt_yi",
                 "streak", "is_zt", "is_yizi", "is_dt", "margin_elig", "zdjk_active", "reg_letter_10d"],
        filters=[("date", ">=", "2026-12-03"), ("date", "<=", "2026-12-11")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    t0_cols = sfc.rename(columns={
        "date": "buy_date", "name": "sfc_name", "open_ret": "sfc_open_ret",
        "ret": "sfc_d0_ret", "amt_yi": "sfc_d0_amt_yi", "streak": "t0_streak",
        "is_zt": "t0_is_zt", "is_yizi": "t0_is_yizi", "is_dt": "t0_is_dt",
    })
    t1_cols = sfc[["date", "code6", "streak", "amt_yi", "ret", "margin_elig", "zdjk_active", "reg_letter_10d"]].rename(columns={
        "date": "sig_date", "streak": "t1_streak", "amt_yi": "t1_amt_yi", "ret": "t1_ret",
    })
    m = dec.merge(t0_cols, on=["buy_date", "code6"], how="left").merge(t1_cols, on=["sig_date", "code6"], how="left")
    m["sfc_open_ret%"] = (m["sfc_open_ret"] * 100.0).round(2)
    m["sfc_d0_ret%"] = (m["sfc_d0_ret"] * 100.0).round(2)

    evt_mask = m["strict_grade"].isin(["S", "A", "避坑", "分歧"]) | (m["strict_avoid_pts"] < 0) | (m["raw_n_bull"] >= 2)
    evts = m[evt_mask].sort_values(["buy_date", "strict_net_score", "raw_n_bull"], ascending=[True, False, False]).copy()
    evts.to_csv(OUT_DIR / "dec4_11_events.csv", index=False)

    groups = [
        ("ALL_Dec4_11", m),
        ("H1_strict_SA", m[m["strict_grade"].isin(["S", "A"])]),
        ("H2_strict_SAB", m[m["strict_grade"].isin(["S", "A", "B"])]),
        ("H3_rel_bull", m[(m["rel_bull_score"] >= 0.8) & (m["rel_avoid_score"] == 0)]),
        ("H4_raw_pop2", m[m["raw_n_bull"] >= 2]),
        ("H5_raw_tot3", m[m["raw_n_kol_total"] >= 3]),
        ("Avoid_AB_lt0", m[m["strict_avoid_pts"] < 0]),
        ("Avoid_D_ge1", m[m["strict_avoid_d"] >= 1]),
        ("Theme_Main", m[m["stock_th_main"] == 1]),
        ("Theme_Fade", m[m["stock_th_fade_flag"] == 1]),
    ]
    gs = pd.DataFrame([_agg(sub, lbl) for lbl, sub in groups])
    gs.to_csv(OUT_DIR / "dec4_11_group_stats.csv", index=False)

    th = pd.read_parquet(TGB_THEME_PQ)
    th_dec = th[th["buy_date"].astype(str).str[:10].between("2026-12-04", "2026-12-11")].copy()
    th_dec.to_csv(OUT_DIR / "dec4_11_themes.csv", index=False)
    print(f"Dec 4-11 events={len(evts)} / total={len(m)}")
    print(gs.to_string(index=False))


if __name__ == "__main__":
    main()
