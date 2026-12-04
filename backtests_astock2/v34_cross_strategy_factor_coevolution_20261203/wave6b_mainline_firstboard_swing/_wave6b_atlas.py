#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_atlas.py — IS 250+ PIT Factor Atlas, Structure Slicing, Collinearity Pruning & 4-Step Salvage."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _wave6b_metrics import greedy_ortho_prune

assert "yfinance" not in sys.modules, "D12 VIOLATION"

NON_FEAT_COLS = frozenset({
    "sig_date", "code6", "sig_ti", "j", "ticker", "t1_date", "t2_date", "date", "name", "mkt",
    "best_sub_id", "best_sub_k", "t1_buyable_open", "t2_buyable_open", "t1_eod_ok",
    "tox_90d_t1_0925", "tox_90d_t2_0925", "is_20cm",
})

# Raw fixed-yuan or lag-heavy cols excluded from scorecard (audited in atlas or tagged)
RAW_YUAN_COLS = frozenset({
    "open", "high", "low", "close", "pre_close", "amt_yi", "prev_amt_yi", "amt_3d_mean", "amt_20d_mean",
    "float_mv_yi", "real_free_mcap_yi", "mkt_amt_yi", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
    "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_north_net_yi", "lhb_inst_3d_sum", "lhb_inst_10d_sum",
    "lhb_youzi_3d_sum", "rzye_yi", "rzmre_yi", "rzjme_yi",
    "t2_bsub_lhb_net", "t2_sw2_lhb_net", "t2_dual_lhb_net",
    "t2_bsub_bcn08", "t2_bsub_bcn05", "t2_bsub_bcn08_net",
    "t2_sw2_bcn08", "t2_sw2_bcn05", "t2_sw2_bcn08_net",
    "t2_dual_bcn08", "t2_dual_bcn05", "t2_dual_bcn08_net",
    "t2_max_bcn08", "t2_max_bcn05", "t2_mkt_bcn08_sum", "t2_mkt_amt_yi",
})


def _classify_dim(col: str) -> str:
    if col.startswith(("t2_bcn_rel", "t2_thm_inst", "t2_bsub_lhb", "t2_bsub_bcn", "t2_max_bcn")):
        return "D1_Table2_InstBeacon"
    if col.startswith(("t2_scis_", "t2_mkt_")):
        return "D2_Table2_Scissors_Regime"
    if col.startswith("t2_la_"):
        return "D3_Table2_LayerA_1500"
    if col.startswith("t2_"):
        return "D4_Table2_DualReflexivity"
    if col.startswith(("ih_", "reg_")):
        return "D5_CrossSource_HeatRegime"
    if col.startswith(("stk_lhb_", "lhb_", "stk_rz", "t1_rz", "margin_", "rz_")):
        return "D6_Table1_RelFlow_Margin"
    if col.startswith(("stk_seal_", "stk_first_", "stk_clean_", "seal_", "first_seal", "reopen_", "is_yizi")):
        return "D7_FirstBoard_MicroTape"
    if col.startswith(("t1_", "t2_op")):
        return "D8_Causal_T1_Auction_EOD"
    if col.startswith("ix_"):
        return "D9_2ndOrder_Interaction"
    if col.startswith(("fund_", "top50_", "lock_")):
        return "D10_Whitelisted_InstCount"
    return "D11_Price_MA_Box_ZTGene"


def build_is_factor_atlas(
    is_df: pd.DataFrame,
    r_h5: np.ndarray,
    r_h10: np.ndarray,
    r_h15: np.ndarray,
    r_h20: np.ndarray,
    r_mb_h10: np.ndarray,
) -> pd.DataFrame:
    """Scan 250+ strictly PIT zero-financial factors on IS (<=2023-12-31) across horizons & slices."""
    yrs = is_df["sig_date"].astype(str).str[:4].to_numpy()
    is20 = is_df["is_20cm"].to_numpy(int) == 1
    bull = is_df["c300_ret_20d"].to_numpy(float) > 0.0
    rfmv_rel = is_df["stk_real_fmv_mkt_ratio"].to_numpy(float)
    med_cap = float(np.nanmedian(rfmv_rel))
    small_cap = rfmv_rel <= med_cap

    cand_cols = [
        c for c in is_df.columns
        if c not in NON_FEAT_COLS
        and c not in RAW_YUAN_COLS
        and not c.startswith("fwd_")
        and (pd.api.types.is_numeric_dtype(is_df[c]) or is_df[c].dtype == bool)
    ]
    # Also allow t2_la_* or keep non-redundant? Keep ALL candidate cols (>= 250)
    rows = []
    ok_h10 = np.isfinite(r_h10)
    for col in cand_cols:
        v = pd.to_numeric(is_df[col], errors="coerce").to_numpy(np.float64)
        mk = ok_h10 & np.isfinite(v)
        n_v = int(mk.sum())
        if n_v < 200 or np.std(v[mk]) < 1e-12:
            continue
        x, y = v[mk], r_h10[mk]
        ic = float(spearmanr(x, y).statistic)
        if not np.isfinite(ic):
            continue
        t_st = ic * np.sqrt(max(n_v - 2, 1) / max(1.0 - ic * ic, 1e-6))

        def _sub_ic(mask_sub: np.ndarray, y_arr: np.ndarray = r_h10) -> float:
            ms = mask_sub & np.isfinite(v) & np.isfinite(y_arr)
            if ms.sum() < 50 or np.std(v[ms]) < 1e-12:
                return 0.0
            val = float(spearmanr(v[ms], y_arr[ms]).statistic)
            return val if np.isfinite(val) else 0.0

        ic_h5 = _sub_ic(np.ones(len(is_df), dtype=bool), r_h5)
        ic_h15 = _sub_ic(np.ones(len(is_df), dtype=bool), r_h15)
        ic_h20 = _sub_ic(np.ones(len(is_df), dtype=bool), r_h20)
        ic_mb = _sub_ic(np.ones(len(is_df), dtype=bool), r_mb_h10)
        ic_21 = _sub_ic(yrs == "2021")
        ic_22 = _sub_ic(yrs == "2022")
        ic_23 = _sub_ic(yrs == "2023")
        same_sgn = sum(1 for z in (ic_21, ic_22, ic_23) if z * ic > 0)

        uniq = np.unique(x)
        base_m = float(np.mean(y))
        if len(uniq) <= 2:
            hi, lo = y[x > 0.5], y[x <= 0.5]
            mid_sw, b10, t10 = 0.0, (float(lo.mean()) - base_m) * 1e4 if len(lo) >= 20 else 0.0, (float(hi.mean()) - base_m) * 1e4 if len(hi) >= 20 else 0.0
            sp_bp = (float(hi.mean()) - float(lo.mean())) * 1e4 if (len(hi) >= 20 and len(lo) >= 20) else 0.0
        else:
            q10, q20, q40, q60, q80, q90 = np.quantile(x, [0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
            hi, lo, mid = y[x >= q80], y[x <= q20], y[(x >= q40) & (x <= q60)]
            sp_bp = (float(hi.mean()) - float(lo.mean())) * 1e4 if (len(hi) >= 20 and len(lo) >= 20) else 0.0
            mid_sw = (float(mid.mean()) - 0.5 * (float(hi.mean()) + float(lo.mean()))) * 1e4 if (len(mid) >= 20 and len(hi) >= 20 and len(lo) >= 20) else 0.0
            b10 = (float(y[x <= q10].mean()) - base_m) * 1e4 if (x <= q10).sum() >= 20 else 0.0
            t10 = (float(y[x >= q90].mean()) - base_m) * 1e4 if (x >= q90).sum() >= 20 else 0.0

        rows.append({
            "factor": col, "dim": _classify_dim(col), "n_valid": n_v,
            "cov_pct": round(n_v / max(1, int(ok_h10.sum())) * 100.0, 1),
            "is_ic": round(ic, 4), "t_stat": round(float(t_st), 2),
            "ic_h5": round(ic_h5, 4), "ic_h15": round(ic_h15, 4), "ic_h20": round(ic_h20, 4), "ic_mb_h10": round(ic_mb, 4),
            "spread_bps": round(sp_bp, 1), "mid_sweet_bps": round(mid_sw, 1),
            "bot10_diff_bps": round(b10, 1), "top10_diff_bps": round(t10, 1),
            "ic_21": round(ic_21, 4), "ic_22": round(ic_22, 4), "ic_23": round(ic_23, 4),
            "yr_same_sign": int(same_sgn),
            "ic_10cm": round(_sub_ic(~is20), 4), "ic_20cm": round(_sub_ic(is20), 4),
            "ic_bull": round(_sub_ic(bull), 4), "ic_bear": round(_sub_ic(~bull), 4),
            "ic_small": round(_sub_ic(small_cap), 4), "ic_large": round(_sub_ic(~small_cap), 4),
        })
    fa = pd.DataFrame(rows).sort_values("t_stat", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    return fa


def run_is_structure_slicing(is_df: pd.DataFrame, factors: list[str], ret_arr: np.ndarray) -> pd.DataFrame:
    is20 = is_df["is_20cm"].to_numpy(int) == 1
    bull = is_df["c300_ret_20d"].to_numpy(float) > 0.0
    rfmv_rel = is_df["stk_real_fmv_mkt_ratio"].to_numpy(float)
    small_cap = rfmv_rel <= np.nanmedian(rfmv_rel)
    q12 = is_df["t2_any_q1q2_nobrk"].to_numpy(float) > 0.5
    slices = [
        ("Board_10cm", ~is20), ("Board_20cm", is20),
        ("Regime_Bull", bull), ("Regime_Bear", ~bull),
        ("Cap_Small", small_cap), ("Cap_Large", ~small_cap),
        ("Theme_Q1Q2", q12), ("Theme_NonQ1Q2", ~q12),
    ]
    rows = []
    for f in factors:
        if f not in is_df.columns:
            continue
        v = pd.to_numeric(is_df[f], errors="coerce").to_numpy(float)
        for snm, sm in slices:
            mk = sm & np.isfinite(v) & np.isfinite(ret_arr)
            if mk.sum() < 40 or np.std(v[mk]) < 1e-12:
                continue
            ic = float(spearmanr(v[mk], ret_arr[mk]).statistic)
            rows.append({"factor": f, "slice": snm, "n": int(mk.sum()), "ic": round(ic if np.isfinite(ic) else 0.0, 4)})
    return pd.DataFrame(rows)
