#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_factor_atlas_200plus.py
=============================
Step 3 of 7-Step SOP: Computes full >= 220 unique strictly PIT Factor Atlas
across ALL 9 dimensions strictly inside IS_21_23 (`2021-03-01 .. 2023-12-31`).
Saves `factor_atlas_200plus.csv` and prints top consistent factors per Track.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

# Exclude IDs, dates, forward targets, and pool-membership flags
NON_FACTORS = {
    "date", "code6", "name", "mkt", "sig_date", "buy_date", "prev_date",
    "best_sub_id", "best_sub_id_nb", "best_sub_id_rot",
    "sig_ti", "buy_ti", "_ti", "j",
    "in_p1", "in_p2_zt", "in_p2_sg", "in_p3", "in_p4_2b", "in_p4_fb", "in_p4_pb",
    "buy_has_trade", "buy_is_st", "buy_is_yizi", "buy_lim", "buy_hi_ret", "buy_touched_zt", "buy_ok_0925", "eod_ok",
    "r_open_d2c", "r_open_d3c", "r_open_d4c", "r_open_d5c", "r_open_ztext",
    "r_touch_d2c", "r_touch_ztext", "r_eod_d1c", "r_eod_d2c", "r_eod_d3c", "r_eod_d5c",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
}


def assign_dim(col: str) -> str:
    c = col.lower()
    if c.startswith("ix_"):
        return "D9_Interactions"
    if c.startswith("reg_risk") or c.startswith("reg_letter") or c.startswith("halt_") or c in ("zdjk_active", "tox_90d", "reg_total_10d", "clean_reg_flag"):
        return "D7_RegToxicity"
    if c.startswith("mkt_") or c.startswith("c300_"):
        return "D8_MarketCycle"
    if c.startswith("ih_") or c.startswith("reg_"):
        return "D5_CrossSourceHeat"
    if c.startswith("mainop_") or c.startswith("kpl_") or c.startswith("ir_") or c.startswith("broker_") or c.startswith("comm_") or c.startswith("fund_") or c == "top50_pm_cnt":
        return "D6_ConceptIRBroker"
    if c.startswith("best_sub_") or c.startswith("sw2_") or c.startswith("dual_") or c.startswith("any_") or c.startswith("all_") or c.startswith("prev_best_") or c.startswith("prev_dual_") or c.startswith("prev_any_") or c in ("ml_has_sub", "n_sub_match", "n_sub_q1"):
        return "D4_MainlineReflexivity"
    if c.startswith("lhb_") or c.startswith("ths_") or c.startswith("rz") or c.startswith("margin") or c.startswith("prev_lhb_") or c == "prev_rzjme_yi":
        return "D3_SmartMoneyLHB"
    if "zt" in c or "streak" in c or "seal" in c or "reopen" in c:
        return "D2_ZT_MicroTape"
    return "D1_PriceChipStruct"


def eval_factor_pool(sub: pd.DataFrame, factor_cols: list[str], ret_col: str, track_name: str) -> list[dict[str, Any]]:
    g = sub[sub[ret_col].notna()].copy()
    y = g[ret_col].to_numpy(np.float64)
    yr = g["buy_date"].str[:4].to_numpy()
    m21 = yr == "2021"
    m22 = yr == "2022"
    m23 = yr == "2023"

    rows = []
    for col in factor_cols:
        x_raw = g[col]
        if x_raw.dtype == bool:
            x = x_raw.to_numpy(np.float64)
        else:
            x = pd.to_numeric(x_raw, errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(x)
        n_ok = int(ok.sum())
        if n_ok < 100:
            rows.append({"track": track_name, "factor": col, "dim": assign_dim(col), "n_valid": n_ok, "cov_pct": round(n_ok / len(g) * 100, 1), "ic": 0.0, "spread_bps": 0.0, "t_stat": 0.0, "ic_21": 0.0, "ic_22": 0.0, "ic_23": 0.0, "yr_same_sign": 0})
            continue
        xv = x[ok]
        yv = y[ok]
        if np.std(xv) < 1e-12:
            rows.append({"track": track_name, "factor": col, "dim": assign_dim(col), "n_valid": n_ok, "cov_pct": round(n_ok / len(g) * 100, 1), "ic": 0.0, "spread_bps": 0.0, "t_stat": 0.0, "ic_21": 0.0, "ic_22": 0.0, "ic_23": 0.0, "yr_same_sign": 0})
            continue

        ic, _ = stats.spearmanr(xv, yv)
        ic = 0.0 if not np.isfinite(ic) else float(ic)

        # Year-by-year IC inside IS
        ics_y = []
        for my in (m21, m22, m23):
            ok_y = ok & my
            if ok_y.sum() >= 30 and np.std(x[ok_y]) > 1e-12:
                icy, _ = stats.spearmanr(x[ok_y], y[ok_y])
                ics_y.append(0.0 if not np.isfinite(icy) else float(icy))
            else:
                ics_y.append(0.0)
        sign_main = 1 if ic > 0 else (-1 if ic < 0 else 0)
        yr_same = sum(1 for v in ics_y if (v * sign_main) > 0)

        # Top vs Bottom bucket spread (quintiles if >= 10 unique values, else binary split by median/zero)
        nunq = len(np.unique(xv))
        if nunq >= 10:
            q20, q80 = np.quantile(xv, [0.20, 0.80])
            if q80 > q20:
                hi_g = yv[xv >= q80]
                lo_g = yv[xv <= q20]
            else:
                med = np.median(xv)
                hi_g = yv[xv > med]
                lo_g = yv[xv <= med]
        else:
            med = np.median(xv)
            hi_g = yv[xv > med] if (xv > med).sum() >= 15 else yv[xv >= np.max(xv)]
            lo_g = yv[xv <= med] if (xv <= med).sum() >= 15 else yv[xv <= np.min(xv)]

        if len(hi_g) >= 15 and len(lo_g) >= 15:
            sp_bps = float((np.mean(hi_g) - np.mean(lo_g)) * 1e4)
            t_res = stats.ttest_ind(hi_g, lo_g, equal_var=False)
            t_val = 0.0 if not np.isfinite(t_res.statistic) else float(t_res.statistic)
        else:
            sp_bps, t_val = 0.0, 0.0

        rows.append({
            "track": track_name,
            "factor": col,
            "dim": assign_dim(col),
            "n_valid": n_ok,
            "cov_pct": round(n_ok / len(g) * 100.0, 1),
            "ic": round(ic, 4),
            "spread_bps": round(sp_bps, 1),
            "t_stat": round(t_val, 2),
            "ic_21": round(ics_y[0], 4),
            "ic_22": round(ics_y[1], 4),
            "ic_23": round(ics_y[2], 4),
            "yr_same_sign": int(yr_same),
        })
    return rows


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    # STRICT IS ONLY <= 2023-12-31
    is_df = df[df["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    factor_cols = [c for c in is_df.columns if c not in NON_FACTORS and (pd.api.types.is_numeric_dtype(is_df[c]) or is_df[c].dtype == bool)]
    print(f"[Step 3] Evaluating {len(factor_cols)} unique PIT factors across Tracks P1..P4 strictly on IS_21_23...", flush=True)
    assert len(factor_cols) >= 200, f"Need >= 200 unique factors, got {len(factor_cols)}"

    tracks = [
        ("P1_10cm_1B_Open", is_df[is_df["in_p1"] & is_df["buy_ok_0925"]], "r_open_ztext"),
        ("P2_20cm_ZT_NonDeep", is_df[is_df["in_p2_zt"] & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03)], "r_open_ztext"),
        ("P2B_20cm_Surge_Open", is_df[is_df["in_p2_sg"] & is_df["buy_ok_0925"]], "r_open_ztext"),
        ("P3_Midcap_Open", is_df[is_df["in_p3"] & is_df["buy_ok_0925"]], "r_open_d2c"),
        ("P3_Midcap_EOD", is_df[is_df["in_p3"] & is_df["eod_ok"]], "r_eod_d3c"),
        ("P4A_10cm_2B_Open", is_df[is_df["in_p4_2b"] & is_df["buy_ok_0925"]], "r_open_ztext"),
        ("P4B_FirstBreak_Open", is_df[is_df["in_p4_fb"] & is_df["buy_ok_0925"]], "r_open_d2c"),
        ("P4C_Pullback_Open", is_df[is_df["in_p4_pb"] & is_df["buy_ok_0925"]], "r_open_ztext"),
    ]

    all_rows = []
    for tnm, sub, rcol in tracks:
        res = eval_factor_pool(sub, factor_cols, rcol, tnm)
        all_rows.extend(res)
        rdf = pd.DataFrame(res)
        rdf["abs_t"] = rdf["t_stat"].abs()
        top = rdf[(rdf["yr_same_sign"] >= 2) & (rdf["cov_pct"] >= 20.0)].sort_values("abs_t", ascending=False).head(15)
        print(f"\n=== [{tnm}] (n={len(sub)}, ret={rcol}) Top 15 Consistent Factors (yr_same>=2, cov>=20%) ===")
        print(top[["factor", "dim", "cov_pct", "ic", "spread_bps", "t_stat", "ic_21", "ic_22", "ic_23", "yr_same_sign"]].to_string(index=False))

    atlas = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "factor_atlas_200plus.csv"
    atlas.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv} (unique factors={atlas['factor'].nunique()}, rows={len(atlas)}) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
