#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_industry_momentum_test.py — Test continuous industry ZSXQ time-series on 10cm (1->2, 2->3, 3->4) & 20cm stocks."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204")
sys.path.insert(0, str(OUT_DIR))
from _lib import (
    CACHE_DIR,
    audit_zero_code6_lottery,
    batch_simulate,
    build_daily_index,
    eval_dual_epochs,
    load_index_series,
    select_single_slot,
)


def _summarize_slice(sim_df: pd.DataFrame, mask: pd.Series, raw_day_mean: pd.Series,
                     cal_dates: list[str], c300_ret: np.ndarray, c1k_ret: np.ndarray,
                     sort_col: str, ascending: bool = False) -> dict[str, Any]:
    sub = sim_df.loc[mask].copy()
    if sub.empty:
        return {"empty": True}
    audit_zero_code6_lottery(sub, sort_col, "prev_stk_amt_mkt_bps")
    slot = select_single_slot(sub, sort_col=sort_col, tiebreak_col="prev_stk_amt_mkt_bps", ascending=ascending)
    ev30 = eval_dual_epochs(sub, slot, raw_day_mean, cal_dates, c300_ret, c1k_ret, ret_col="ret_030", mtm_col="mtm_030")
    ev80 = eval_dual_epochs(sub, slot, raw_day_mean, cal_dates, c300_ret, c1k_ret, ret_col="ret_080", mtm_col="mtm_080")
    return {
        "n_all": int(len(sub)),
        "slot_n": int(len(slot)),
        "30bps": ev30,
        "80bps": ev80,
    }


def build_industry_regimes(df: pd.DataFrame, prefix: str = "sw_") -> dict[str, pd.Series]:
    """Define clean, parameter-light industry state buckets."""
    has_ind = df[f"{prefix}solid_ewma_7d"].notna()
    solid_ew = df[f"{prefix}solid_ewma_7d"].fillna(0.0)
    flaky_5d = df[f"{prefix}flaky_ratio_5d"].fillna(0.5)
    noise_b = df[f"{prefix}noise_burst_60d"].fillna(0.0)
    solid_b = df[f"{prefix}solid_burst_60d"].fillna(0.0)
    mon_5d = df[f"{prefix}ind_money_confirm_5d"].fillna(0.0)
    mon_10d = df[f"{prefix}ind_money_confirm_10d"].fillna(0.0)
    mon_t1 = df[f"{prefix}ind_money_t1_5d"].fillna(0.0)
    waves_10 = df[f"{prefix}ind_waves_10d"].fillna(0.0)
    sp_brk = df[f"{prefix}spiral_break_flag"].fillna(False).astype(bool)

    # Cross-sectional daily quantiles on solid_ewma_7d among active rows
    q65 = df.loc[has_ind].groupby("dt")[f"{prefix}solid_ewma_7d"].transform(lambda s: s.quantile(0.65)).reindex(df.index).fillna(9e9)
    q35 = df.loc[has_ind].groupby("dt")[f"{prefix}solid_ewma_7d"].transform(lambda s: s.quantile(0.35)).reindex(df.index).fillna(-9e9)

    return {
        "Solid_Accepted": has_ind & (solid_ew >= 80.0) & (mon_5d > 0.0) & (flaky_5d <= 0.45) & (~sp_brk),
        "Solid_TopQ_Acc": has_ind & (solid_ew >= q65) & (mon_5d > 0.0) & (~sp_brk),
        "Solid_T1_Acc": has_ind & (solid_ew >= 80.0) & (mon_t1 > 0.0) & (flaky_5d <= 0.45) & (~sp_brk),
        "Flaky_Unaccepted": has_ind & ((flaky_5d >= 0.50) | ((noise_b >= 1.8) & (solid_b < 1.5)) | (mon_5d < 0.0)),
        "Flaky_PureNoise": has_ind & (flaky_5d >= 0.50) & (mon_5d <= 0.0),
        "Exhausted_SpiralBrk": has_ind & (sp_brk | ((waves_10 >= 3.0) & (mon_5d < 0.0))),
        "MultiWave_Resonance": has_ind & (waves_10 >= 2.0) & (mon_5d > 0.0) & (~sp_brk),
        "MoneyAcc_Pos5d": has_ind & (mon_5d > 0.0),
        "MoneyAcc_Neg5d": has_ind & (mon_5d < 0.0),
        "MoneyAcc_Pos10d": has_ind & (mon_10d > 0.0),
        "MoneyAcc_Neg10d": has_ind & (mon_10d < 0.0),
        "SolidEWMA7_Top35": has_ind & (solid_ew >= q65),
        "SolidEWMA7_Bot35": has_ind & (solid_ew <= q35),
    }


def main() -> None:
    panel = pd.read_parquet(CACHE_DIR / "market_panel_pit.parquet")
    ind_ts = pd.read_parquet(CACHE_DIR / "zsxq_industry_ts_pit.parquet")
    sw_ts = ind_ts[ind_ts["layer"] == "SW2"].copy()
    kpl_ts = ind_ts[ind_ts["layer"] == "KPL_THEME"].copy()

    # Build daily index for simulator (needs >= 2025-02-01)
    idx_map = build_daily_index(panel)
    cal_dates = sorted(panel[panel["dt"] >= "2025-02-13"]["dt"].unique().tolist())
    _, c300_ret = load_index_series("sh000300", cal_dates)
    _, c1k_ret = load_index_series("sh000852", cal_dates)

    # Merge SW2 & KPL_THEME industry features onto panel
    feat_cols = [
        "solid_ewma_3d", "solid_ewma_7d", "solid_ewma_15d", "solid_pts_ewma_7d", "pos_ewma_7d",
        "flaky_ratio_5d", "solid_to_flaky_5d", "noise_burst_60d", "solid_burst_60d", "pos_burst_60d",
        "ind_money_confirm_5d", "ind_money_confirm_10d", "ind_money_vol_5d", "ind_money_t1_5d",
        "ind_ret_5d_prev", "ind_ret_10d_prev", "ind_waves_10d", "spiral_break_flag",
    ]
    sw_m = sw_ts[["dt", "industry"] + feat_cols].rename(columns={"industry": "sw2", **{c: f"sw_{c}" for c in feat_cols}})
    kpl_m = kpl_ts[["dt", "industry"] + feat_cols].rename(columns={"industry": "kpl_plate", **{c: f"kpl_{c}" for c in feat_cols}})

    df = panel[panel["dt"] >= "2025-02-13"].copy()
    df = df.merge(sw_m, on=["dt", "sw2"], how="left")
    df = df.merge(kpl_m, on=["dt", "kpl_plate"], how="left")

    # Composite continuous industry score (SW2): solid persistence + money acceptance - flakiness/exhaustion
    df["sw_comp_score"] = (
        0.5 * np.clip(df["sw_solid_ewma_7d"].fillna(0.0) / 100.0, 0.0, 3.0)
        + 10.0 * np.clip(df["sw_ind_money_confirm_5d"].fillna(0.0), -0.05, 0.05)
        - 0.8 * df["sw_flaky_ratio_5d"].fillna(0.5)
        - 1.0 * df["sw_spiral_break_flag"].fillna(False).astype(float)
    )
    df["kpl_comp_score"] = (
        0.5 * np.clip(df["kpl_solid_ewma_7d"].fillna(0.0) / 100.0, 0.0, 3.0)
        + 10.0 * np.clip(df["kpl_ind_money_confirm_5d"].fillna(0.0), -0.05, 0.05)
        - 0.8 * df["kpl_flaky_ratio_5d"].fillna(0.5)
        - 1.0 * df["kpl_spiral_break_flag"].fillna(False).astype(float)
    )

    hyg = (~df["is_st"]) & (df["listed_days"] > 5) & (~df["is_yizi_open"]) & (df["open"] > 0)
    pools = {
        "10cm_1to2": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 1),
        "10cm_1to2_flow": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 1) & (df["open_ret"] >= 0.01) & (df["open_ret"] <= 0.06) & (df["prev_first_seal_hhmm"].fillna(9999) <= 1130) & (df["prev_amt_ratio_20d"].fillna(0.0) >= 1.1),
        "10cm_2to3": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 2),
        "10cm_3to4": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 3),
        "20cm_1to2": hyg & df["is_20cm"] & (df["prev_streak"] == 1),
        "20cm_deepopen": hyg & df["is_20cm"] & (df["prev_streak"] == 1) & (df["open_ret"] >= -0.10) & (df["open_ret"] <= -0.03),
    }

    sw_regimes = build_industry_regimes(df, "sw_")
    kpl_regimes = build_industry_regimes(df, "kpl_")
    results: dict[str, Any] = {"SW2": {}, "KPL_THEME": {}}

    for pname, pmask in pools.items():
        keep_cols = ["dt", "c6", "prev_stk_amt_mkt_bps", "sw_comp_score", "kpl_comp_score"]
        cands = df.loc[pmask, keep_cols].copy()
        sim_df = batch_simulate(cands, idx_map, mode="t1_close")
        sim_df.index = cands.index[:len(sim_df)] if len(sim_df) == len(cands) else sim_df.index
        # Align accurately via (dt, c6)
        sim_df = sim_df.merge(df.loc[pmask, ["dt", "c6"]].assign(_idx=df.loc[pmask].index), on=["dt", "c6"], how="left")
        raw_day_mean = sim_df.groupby("dt")["ret_030"].mean()

        # Baseline all
        all_mask = pd.Series(True, index=sim_df.index)
        base_eval = _summarize_slice(sim_df, all_mask, raw_day_mean, cal_dates, c300_ret, c1k_ret, "sw_comp_score")
        results["SW2"][pname] = {"ALL_BASELINE": base_eval}
        results["KPL_THEME"][pname] = {"ALL_BASELINE": base_eval}

        for rname, rser in sw_regimes.items():
            rmask = rser.reindex(sim_df["_idx"]).fillna(False).to_numpy(bool)
            results["SW2"][pname][rname] = _summarize_slice(sim_df, pd.Series(rmask, index=sim_df.index), raw_day_mean, cal_dates, c300_ret, c1k_ret, "sw_comp_score")

        for rname, rser in kpl_regimes.items():
            rmask = rser.reindex(sim_df["_idx"]).fillna(False).to_numpy(bool)
            results["KPL_THEME"][pname][rname] = _summarize_slice(sim_df, pd.Series(rmask, index=sim_df.index), raw_day_mean, cal_dates, c300_ret, c1k_ret, "kpl_comp_score")

        # Print concise diagnostic summary for this pool
        sa = results["SW2"][pname].get("Solid_Accepted", {})
        fl = results["SW2"][pname].get("Flaky_Unaccepted", {})
        sp = results["SW2"][pname].get("Exhausted_SpiralBrk", {})
        def _fmt(x):
            if not x or x.get("empty"): return "EMPTY"
            d = x["30bps"]["daily_ew"]
            return f"DEV(n={d['DEV_2025']['n_signals']},{d['DEV_2025']['mean_pct']}%,a={d['DEV_2025']['sel_alpha_pp']}) OOS(n={d['OOS_2026']['n_signals']},{d['OOS_2026']['mean_pct']}%,a={d['OOS_2026']['sel_alpha_pp']},ex3={d['OOS_2026']['ex3_pct']}%)"
        print(f"[SW2:{pname}] BASE={_fmt(base_eval)} | Solid={_fmt(sa)} | Flaky={_fmt(fl)} | SpiralBrk={_fmt(sp)}")

    out_path = CACHE_DIR / "step2_industry_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[step2] Saved {out_path}")


if __name__ == "__main__":
    main()
