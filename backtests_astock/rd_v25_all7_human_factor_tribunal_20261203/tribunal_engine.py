#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
tribunal_engine.py — Step 2 (All 156 Human Factors Forensic Tribunal + LOO + 3-Bucket IS Classification)
& Step 3A (Three-Way Per-Strategy Showdown + IS CSCV PBO + Perturbation + Truncation + 20k Monte Carlo).

Zero yfinance (D12). Read-only. Strict IS <= 2024-12-31 selection; blind OOS evaluation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

TRIB_DIR = Path(__file__).resolve().parent
if str(TRIB_DIR) not in sys.path:
    sys.path.insert(0, str(TRIB_DIR))

import tribunal_adapters_a as ta  # noqa: E402
import tribunal_adapters_b as tb  # noqa: E402
import tribunal_lib as tl  # noqa: E402


# Strategy grid configs for Cliff & CSCV
STRAT_META = {
    "1to2":    {"ret_trib": "net_ret_030", "thr_orig": 304.8, "thr_grid": [275.0, 290.0, 300.0, 304.8, 315.0, 330.0, 350.0], "exit_dof": 4, "hard_dof": 10},
    "2to3":    {"ret_trib": "o2t1c_030",   "thr_orig": 90.0,  "thr_grid": [86.0, 88.0, 89.0, 90.0, 91.0, 92.0, 95.0], "exit_dof": 3, "hard_dof": 6},
    "3to4":    {"ret_trib": "net_ret_030", "thr_orig": 90.0,  "thr_grid": [86.0, 88.0, 89.0, 90.0, 91.0, 92.0, 95.0], "exit_dof": 4, "hard_dof": 6},
    "4to5":    {"ret_trib": "net_ret_030", "thr_orig": 114.0, "thr_grid": [108.0, 110.0, 112.0, 114.0, 116.0, 118.0, 121.0], "exit_dof": 3, "hard_dof": 6},
    "high":    {"ret_trib": "net_ret_030", "thr_orig": 88.0,  "thr_grid": [82.0, 85.0, 87.0, 88.0, 90.0, 92.0, 95.0], "exit_dof": 3, "hard_dof": 6},
    "20cm":    {"ret_trib": "net_ret_030", "thr_orig": 80.0,  "thr_grid": [74.0, 76.0, 78.0, 80.0, 82.0, 84.0, 86.0], "exit_dof": 2, "hard_dof": 3},
    "fangong": {"ret_trib": "net_ret_030", "thr_orig": 0.0,   "thr_grid": [65.0, 68.0, 70.0, 72.0, 75.0, 78.0, 82.0], "exit_dof": 2, "hard_dof": 4},
}


def eval_variant_mask_and_slot(
    df: pd.DataFrame,
    sk: str,
    score_vec: np.ndarray,
    thr: float | np.ndarray,
    pass_mask_override: np.ndarray | None = None,
    sort_vec: np.ndarray | None = None,
    is_orig_1to2_gate: bool = False,
    sp_adj_1to2: np.ndarray | None = None,
    thr_shift_1to2: float = 0.0,
    sp_thr_shift_1to2: float = 0.0,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Return (pass_mask, pool_pass_df, standalone_slot_df)."""
    if sk == "fangong":
        w = df.copy()
        w["_rk"] = score_vec
        if pass_mask_override is not None:
            w = w[pass_mask_override].copy()
        srt = w.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort")
        top3 = srt.groupby("t0_date", sort=False).head(3).copy()
        # Wave-level summary DataFrame compatible with summarize_strategy_epochs
        wv_rows = []
        for t0, g in top3.groupby("t0_date", sort=False):
            r30 = float(g["net_ret_030"].mean())
            r80 = float(g["net_ret_080"].mean())
            wv_rows.append({
                "t0_date": str(t0)[:10], "buy_date": str(g["buy_date"].iloc[0])[:10],
                "exit_date": str(g["exit_date_h5"].iloc[0])[:10],
                "code6": "|".join(g["c6"].tolist()), "name": "|".join(g["name"].astype(str).tolist()),
                "score": float(g["_rk"].mean()), "net_ret_030": r30, "net_ret_080": r80,
                "o2t1c_030": float(g["o2t5c_030"].mean()), "o2t5c_030": float(g["o2t5c_030"].mean()),
                "buy_hhmm": 925, "exit_hhmm": 1500, "strategy": "jiushi", "tier": "jiushi",
            })
        wv_df = pd.DataFrame(wv_rows)
        return np.ones(len(df), dtype=bool), wv_df, wv_df

    if sk == "1to2" and is_orig_1to2_gate:
        pm, sc_eff = ta.pass_1to2_from_score(df, score_vec, sp_adj=sp_adj_1to2, thr_shift=thr_shift_1to2, use_v19_gate=True, sp_thr_shift=sp_thr_shift_1to2)
    elif pass_mask_override is not None:
        pm = pass_mask_override
        sc_eff = score_vec
    else:
        pm = df["gate_ok"].to_numpy(bool) & (score_vec >= thr)
        sc_eff = score_vec

    p_df = df[pm].copy()
    p_df["score"] = (sort_vec[pm] if sort_vec is not None else sc_eff[pm]).astype(float)
    sl_df = ta.select_slot_std(p_df, sk, sort_col="score")
    return pm, p_df, sl_df


def _slot_is_oos_means(sl: pd.DataFrame) -> tuple[float, float, float, int, int]:
    if sl.empty:
        return 0.0, 0.0, 0.0, 0, 0
    bd = sl["buy_date"].astype(str).str[:10]
    m_is = bd <= "2024-12-31"
    m_oo = (bd >= "2025-01-01") & (bd <= "2026-11-16")
    r = sl["net_ret_030"].to_numpy(float)
    is_m = float(r[m_is].mean() * 100.0) if m_is.any() else 0.0
    oo_m = float(r[m_oo].mean() * 100.0) if m_oo.any() else 0.0
    ew_is = float(sl[m_is].groupby(bd[m_is])["net_ret_030"].mean().mean() * 100.0) if m_is.any() else 0.0
    return is_m, ew_is, oo_m, int(m_is.sum()), int(m_oo.sum())


def run_step2_factor_tribunal(ctx: dict[str, Any]) -> pd.DataFrame:
    """Evaluate ALL 155 human factors across all 7 strategies -> factor_tribunal_all7.csv."""
    rows_out = []
    mc_raw = ctx["P"]["mc_raw"]["mc_by_strat"]

    for sk in ("1to2", "2to3", "3to4", "4to5", "high", "20cm", "fangong"):
        df = ctx["bundles"][sk]["full"].copy()
        # Exclude True-Future >= 2026-11-17 for clean IS/OOS factor evaluation up to 2026-11-16
        df_hist = df[df["buy_date"] <= "2026-11-16"].copy().reset_index(drop=True)
        meta = STRAT_META[sk]
        ret_col = meta["ret_trib"]
        dates = df_hist["buy_date"].astype(str).str[:10].to_numpy()
        rets = df_hist[ret_col].to_numpy(float)
        cold_m = df_hist["mkt_cold"].to_numpy(bool)

        # Baseline Orig standalone & cliff
        if sk == "1to2":
            _, orig_pool, orig_sl = eval_variant_mask_and_slot(df_hist, sk, df_hist["rec_orig_score"].to_numpy(float), 0.0, is_orig_1to2_gate=True)
        elif sk == "20cm":
            _, orig_pool, orig_sl = eval_variant_mask_and_slot(df_hist, sk, df_hist["score_v25"].to_numpy(float), df_hist["thr_v25"].to_numpy(float), sort_vec=df_hist["base_v25_sort"].to_numpy(float))
        elif sk == "high":
            _, orig_pool, orig_sl = eval_variant_mask_and_slot(df_hist, sk, df_hist["score_base_22"].to_numpy(float), 88.0, sort_vec=df_hist["score_v25"].to_numpy(float))
        elif sk == "2to3":
            pm0 = df_hist["gate_ok"].to_numpy(bool) & df_hist["mask_m2"].to_numpy(bool) & (df_hist["score_v25"].to_numpy(float) >= 90.0)
            _, orig_pool, orig_sl = eval_variant_mask_and_slot(df_hist, sk, df_hist["score_v25"].to_numpy(float), 90.0, pass_mask_override=pm0)
        else:
            _, orig_pool, orig_sl = eval_variant_mask_and_slot(df_hist, sk, df_hist["score_v25"].to_numpy(float), meta["thr_orig"])

        orig_is, orig_ew_is, orig_oo, orig_nis, orig_noo = _slot_is_oos_means(orig_sl)
        orig_cliff = tl.eval_cliff_and_spearman(
            df_hist.loc[df_hist["gate_ok"].to_numpy(bool), "score_v25"].to_numpy(float),
            df_hist.loc[df_hist["gate_ok"].to_numpy(bool), "net_ret_030"].to_numpy(float),
            meta["thr_grid"], meta["thr_orig"],
        )["max_cum_cliff_pp"] or 0.0

        # Raw pool OOS baseline for LOO sel alpha delta
        raw_df = mc_raw[sk]["raw_df"]
        raw_oo = raw_df[(raw_df["date"] >= "2025-01-01") & (raw_df["date"] <= "2026-11-16")]["o2t1c_030"].mean() * 100.0 if sk != "fangong" else mc_raw["fangong"]["all"].mean() * 100.0
        orig_sel_oo = (orig_sl.loc[(orig_sl["buy_date"] >= "2025-01-01") & (orig_sl["buy_date"] <= "2026-11-16"), "o2t1c_030"].mean() * 100.0 - raw_oo) if orig_noo > 0 else 0.0

        for fid, col, kind, wdesc, lcn in tl.ALL_CATALOGS[sk]:
            vals = df_hist[col].to_numpy(float)
            perf = tl.eval_factor_all_periods(dates, vals, rets, kind, mkt_cold_mask=cold_m)

            # LOO Ablation: subtract ONLY this factor's contribution, keeping threshold & all else fixed
            if sk == "1to2":
                sc_l = df_hist["rec_orig_score"].to_numpy(float) - vals
                sp_a = -vals if col in ta.PRIOR_COLS_12 else None
                _, _, sl_l = eval_variant_mask_and_slot(df_hist, sk, sc_l, 0.0, is_orig_1to2_gate=True, sp_adj_1to2=sp_a)
                cl_sc = sc_l[df_hist["gate_ok"].to_numpy(bool)]
            elif sk == "20cm":
                sc_l = df_hist["score_v25"].to_numpy(float) - vals
                srt_l = df_hist["base_v25_sort"].to_numpy(float) - (vals if col.startswith("s20cm_") else 0.0)
                _, _, sl_l = eval_variant_mask_and_slot(df_hist, sk, sc_l, df_hist["thr_v25"].to_numpy(float), sort_vec=srt_l)
                cl_sc = sc_l
            elif sk == "high":
                if col == "v231_sweet_bonus":
                    sc_b = df_hist["score_base_22"].to_numpy(float)
                    _, _, sl_l = eval_variant_mask_and_slot(df_hist, sk, sc_b, 88.0, sort_vec=sc_b)
                    cl_sc = sc_b[df_hist["gate_ok"].to_numpy(bool)]
                else:
                    sc_b = df_hist["score_base_22"].to_numpy(float) - vals
                    srt_l = sc_b + df_hist["v231_sweet_bonus"].to_numpy(float)
                    _, _, sl_l = eval_variant_mask_and_slot(df_hist, sk, sc_b, 88.0, sort_vec=srt_l)
                    cl_sc = sc_b[df_hist["gate_ok"].to_numpy(bool)]
            elif sk == "2to3":
                sc_l = df_hist["score_v25"].to_numpy(float) - vals
                pm_l = df_hist["gate_ok"].to_numpy(bool) & df_hist["mask_m2"].to_numpy(bool) & (sc_l >= 90.0)
                _, _, sl_l = eval_variant_mask_and_slot(df_hist, sk, sc_l, 90.0, pass_mask_override=pm_l)
                cl_sc = sc_l[df_hist["gate_ok"].to_numpy(bool)]
            else:
                sc_l = df_hist["score_v25"].to_numpy(float) - vals
                _, _, sl_l = eval_variant_mask_and_slot(df_hist, sk, sc_l, meta["thr_orig"])
                cl_sc = sc_l[df_hist["gate_ok"].to_numpy(bool)]

            loo_is, loo_ew_is, loo_oo, loo_nis, loo_noo = _slot_is_oos_means(sl_l)
            d_is = round(loo_is - orig_is, 2)
            d_ew_is = round(loo_ew_is - orig_ew_is, 2)
            d_oo = round(loo_oo - orig_oo, 2)
            loo_sel_oo = (sl_l.loc[(sl_l["buy_date"] >= "2025-01-01") & (sl_l["buy_date"] <= "2026-11-16"), "o2t1c_030"].mean() * 100.0 - raw_oo) if loo_noo > 0 else 0.0
            d_sel_oo = round(loo_sel_oo - orig_sel_oo, 2)
            cl_l = tl.eval_cliff_and_spearman(
                cl_sc, df_hist.loc[df_hist["gate_ok"].to_numpy(bool), "net_ret_030"].to_numpy(float),
                meta["thr_grid"], meta["thr_orig"],
            )["max_cum_cliff_pp"] or orig_cliff
            d_cl = round(cl_l - orig_cliff, 2)

            bucket, reason = tl.classify_3bucket_strict_is(perf, d_is, d_ew_is, d_cl, sk)
            oo_sp = perf["OOS"]["ew_sp"]
            if oo_sp is None:
                oos_conf = "OOS_SPARSE"
            elif (bucket == "A_EVERGREEN_CORE" and oo_sp > 0) or (bucket == "C_TOXIC_OR_BLOAT" and (oo_sp <= 0.3 or d_oo >= -0.05)):
                oos_conf = "OOS_CONFIRM"
            elif (bucket == "A_EVERGREEN_CORE" and oo_sp < -1.0) or (bucket == "C_TOXIC_OR_BLOAT" and oo_sp > 2.0 and d_oo < -0.5):
                oos_conf = "OOS_CONFLICT"
            else:
                oos_conf = "OOS_NEUTRAL"

            rows_out.append({
                "strategy": sk, "factor_id": fid, "col": col, "kind": kind, "weight": wdesc, "label_cn": lcn,
                "trig_rate_is_pct": perf["trig_rate_is_pct"],
                "n_hi_is": perf["IS"]["n_hi"], "n_lo_is": perf["IS"]["n_lo"],
                "is_ew_sp": perf["IS"]["ew_sp"], "is_tr_sp": perf["IS"]["tr_sp"],
                "y22_ew_sp": perf["Y22"]["ew_sp"], "y23_ew_sp": perf["Y23"]["ew_sp"], "y24_ew_sp": perf["Y24"]["ew_sp"],
                "is_cold_ew_sp": perf["IS_COLD"]["ew_sp"], "is_warm_ew_sp": perf["IS_WARM"]["ew_sp"],
                "oos_ew_sp": perf["OOS"]["ew_sp"], "oos_tr_sp": perf["OOS"]["tr_sp"],
                "oos_n_hi": perf["OOS"]["n_hi"], "oos_n_lo": perf["OOS"]["n_lo"],
                "loo_d_is_pp": d_is, "loo_d_is_ew_pp": d_ew_is, "loo_d_oos_pp": d_oo,
                "loo_d_oos_sel_pp": d_sel_oo, "loo_d_cliff_pp": d_cl,
                "loo_d_n_is": loo_nis - orig_nis, "loo_d_n_oos": loo_noo - orig_noo,
                "bucket_strict_is": bucket, "is_reason": reason, "oos_blind_check": oos_conf,
            })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(TRIB_DIR / "factor_tribunal_all7.csv", index=False)
    print(f"[Step 2 DONE] factor_tribunal_all7.csv saved ({len(df_out)} rows) | Buckets:",
          df_out["bucket_strict_is"].value_counts().to_dict(), flush=True)
    return df_out
