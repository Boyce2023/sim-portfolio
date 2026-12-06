#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_lib.py — Strict T-1 PIT verification, per-leg builders, D15 metrics & refill diff."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
P20_PQ = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
OUT_DIR = Path(__file__).resolve().parent

for _p in (str(U31_DIR), str(YF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402

FINAL_4_ACT = {"P1_short", "P2_cross", "P3a_L2", "P4_v11"}


def load_and_verify_pit_data() -> tuple[dict[str, Any], dict[str, tuple[float, float]], dict[tuple[str, str], float], list[str], dict[str, Any]]:
    p20 = pd.read_parquet(
        P20_PQ,
        columns=["dt", "c6", "prev_dt", "float_mv_yi", "prev_float_mv_yi", "zt_cnt_20d", "prev_zt_cnt_20d"],
    ).sort_values(["c6", "dt"]).reset_index(drop=True)
    p20["lag_dt"] = p20.groupby("c6")["dt"].shift(1)
    p20["lag_fmv"] = p20.groupby("c6")["float_mv_yi"].shift(1)
    p20["lag_zt20"] = p20.groupby("c6")["zt_cnt_20d"].shift(1)
    m = p20["lag_dt"].notna() & (p20["prev_dt"] == p20["lag_dt"])
    diff_fmv = float(np.nanmax(np.abs(p20.loc[m, "prev_float_mv_yi"] - p20.loc[m, "lag_fmv"])))
    diff_zt20 = float(np.nanmax(np.abs(p20.loc[m, "prev_zt_cnt_20d"] - p20.loc[m, "lag_zt20"])))
    assert diff_fmv == 0.0 and diff_zt20 == 0.0, f"PIT failure: {diff_fmv}, {diff_zt20}"

    with open(U31_DIR / "_cache/unified_cache_full.pkl", "rb") as f:
        d = pickle.load(f)
    p20_sub = p20[["dt", "c6", "prev_float_mv_yi", "prev_zt_cnt_20d"]].copy()
    d["l4"] = d["l4"].merge(p20_sub[["dt", "c6", "prev_zt_cnt_20d"]], on=["dt", "c6"], how="left")
    assert int(d["l2_all"][["prev_float_mv_yi", "prev_zt_cnt_20d"]].isna().sum().sum()) == 0
    assert int(d["l4"][["prev_float_mv_yi", "prev_zt_cnt_20d"]].isna().sum().sum()) == 0

    ns = sc.compute_dev_norm_stats(d)
    adjc, _, _, all_dts = sl.load_adjc_and_dates()
    pit_info = {"checked_rows": int(m.sum()), "diff_prev_float_mv_yi": diff_fmv, "diff_prev_zt_cnt_20d": diff_zt20}
    print(f"[PIT ASSERT PASS] rows={pit_info['checked_rows']}, diff_fmv={diff_fmv}, diff_zt20={diff_zt20}", flush=True)
    return d, ns, adjc, all_dts, pit_info


def make_filter_mask(df: pd.DataFrame, rule: str, lo: float = 60.0, hi: float = 100.0) -> pd.Series:
    fmv = df["prev_float_mv_yi"].to_numpy(float)
    zt20 = df["prev_zt_cnt_20d"].to_numpy(float)
    in_band = (fmv >= lo) & (fmv < hi)
    if rule == "base":
        return pd.Series(True, index=df.index)
    if rule == "no_band_zt2":
        return pd.Series(~(in_band & (zt20 >= 2)), index=df.index)
    if rule == "no_band_zt3":
        return pd.Series(~(in_band & (zt20 >= 3)), index=df.index)
    if rule == "ge_hi":
        return pd.Series(fmv >= hi, index=df.index)
    if rule == "no_band_all":
        return pd.Series(~in_band, index=df.index)
    raise ValueError(f"Unknown rule: {rule}")


def build_leg_candidates(
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    leg: str,
    rule: str = "base",
    lo: float = 60.0,
    hi: float = 100.0,
    cfg: dict[str, float] | None = None,
) -> pd.DataFrame:
    c = {**sc.DEFAULT_CFG, **(cfg or {})}
    if leg == "L2_Inst":
        src = d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0.0) >= 0.8].copy()
        thr, sd = ns["L2"]
        src["base_score"] = 70.0 + (src["score_l2"].to_numpy(float) - thr) / sd * 10.0 + c["l2_shift"]
        src["score_uni"] = src["base_score"] + sc._compute_pillar_deltas(src, "L2", c, FINAL_4_ACT)
        ret_col, ed_col, tie_col = "simp_ret_030", "simp_exit_date", "stk_amt_mkt_bps"
    elif leg == "L4_V11_DeepOpen":
        src = d["l4"].copy()
        thr, sd = ns["L4"]
        src["base_score"] = 70.0 + c["w_l4_v11"] * (src["v11_score"].to_numpy(float) - thr) / sd * 10.0
        src["score_uni"] = src["base_score"] + 0.5 * sc._compute_pillar_deltas(src, "L4", c, FINAL_4_ACT - {"P2_cross"})
        ret_col, ed_col, tie_col = "v11_4b_ret_030", "v11_4b_exit_date", "stk_amt_mkt_bps"
    else:
        raise ValueError(f"Unsupported standalone leg: {leg}")

    f = src[(src["score_uni"] >= c["thr_uni"]) & make_filter_mask(src, rule, lo, hi)].copy()
    out = pd.DataFrame({
        "dt": f["dt"], "exit_dt": f[ed_col], "hhmm": 925, "c6": f["c6"],
        "name": f["name"], "ret_gross": (1.0 + f[ret_col]) / (1.0 - 0.003) - 1.0,
        "score": f["score_uni"], "tie_bps": f[tie_col].fillna(0.0),
        "buy_ao": f["adj_open"], "leg": leg,
        "prev_float_mv_yi": f["prev_float_mv_yi"], "prev_zt_cnt_20d": f["prev_zt_cnt_20d"],
    })
    out = out.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return out.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)


def eval_standalone_d15(
    cands: pd.DataFrame,
    d: dict[str, Any],
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
    n_slots: int = 1,
    sim_mode: str = "fifo",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep, lo_d, hi_d in [("dev_2025", pdl.DEV_LO, pdl.DEV_HI), ("oos_2026", pdl.OOS_LO, pdl.OOS_HI), ("full", pdl.DEV_LO, pdl.OOS_HI)]:
        cal = [x for x in all_dts if lo_d <= x <= hi_d]
        sub = cands[(cands["dt"] >= lo_d) & (cands["dt"] <= hi_d)].copy()
        r30 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=n_slots, fee_bps=30.0, mode=sim_mode)
        r80 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=n_slots, fee_bps=80.0, mode=sim_mode)
        ew30 = sl.calc_daily_ew_stats(sub, fee_bps=30.0)
        ew80 = sl.calc_daily_ew_stats(sub, fee_bps=80.0)
        out[ep] = {
            "n": r30["n"], "wr_pct": r30["wr_pct"], "avg_30bps_pct": r30["mean_pct"],
            "avg_80bps_pct": r80["mean_pct"], "ex3_pct": r30["ex3_pct"], "ex3_80bps_pct": r80["ex3_pct"],
            "pf": r30["pf"], "nav": r30["nav"], "nav_80bps": r80["nav"],
            "mdd_pct": r30["mdd_pct"], "mdd_80bps_pct": r80["mdd_pct"],
            "calmar": r30["calmar"], "cagr_pct": r30["cagr_pct"],
            "csi300_excess_pp": r30["csi300_excess_pp"], "csi1000_excess_pp": r30["csi1000_excess_pp"],
            "daily_ew": ew30, "daily_ew_80bps": ew80,
            "_picked": r30["picked_df"], "_dr30": r30["daily_rets"],
        }
    return out


def compute_refill_diff(base_picked: pd.DataFrame, var_picked: pd.DataFrame, cand_meta: pd.DataFrame | None = None) -> dict[str, Any]:
    if base_picked.empty and var_picked.empty:
        return {"dropped": [], "refilled": [], "dropped_n": 0, "refilled_n": 0, "dropped_mean_pct": 0.0, "refilled_mean_pct": 0.0}
    b_keys = set(zip(base_picked["dt"], base_picked["c6"])) if not base_picked.empty else set()
    v_keys = set(zip(var_picked["dt"], var_picked["c6"])) if not var_picked.empty else set()
    meta_map = {}
    if cand_meta is not None and not cand_meta.empty:
        for r in cand_meta.itertuples(index=False):
            meta_map[(r.dt, r.c6)] = (float(r.prev_float_mv_yi), int(r.prev_zt_cnt_20d))

    def _rows(df: pd.DataFrame, keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
        res = []
        if df.empty:
            return res
        for r in df.itertuples(index=False):
            if (r.dt, r.c6) in keys:
                fmv, zt = meta_map.get((r.dt, r.c6), (np.nan, -1))
                res.append({
                    "dt": r.dt, "c6": r.c6, "name": getattr(r, "name", r.c6), "leg": r.leg,
                    "score": round(float(r.score), 2), "net_ret_pct": round(float(r.net_ret) * 100.0, 2),
                    "prev_float_mv_yi": round(fmv, 1) if np.isfinite(fmv) else None, "prev_zt_cnt_20d": zt if zt >= 0 else None,
                })
        return res

    dropped = _rows(base_picked, b_keys - v_keys)
    refilled = _rows(var_picked, v_keys - b_keys)
    d_mean = round(float(np.mean([x["net_ret_pct"] for x in dropped])), 2) if dropped else 0.0
    r_mean = round(float(np.mean([x["net_ret_pct"] for x in refilled])), 2) if refilled else 0.0
    return {
        "dropped_n": len(dropped), "refilled_n": len(refilled),
        "dropped_mean_pct": d_mean, "refilled_mean_pct": r_mean,
        "dropped": dropped, "refilled": refilled,
    }


def build_filtered_unified_cands(
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    l2_rule: str = "base",
    l4_rule: str = "base",
    lo: float = 60.0,
    hi: float = 100.0,
) -> pd.DataFrame:
    """Build exact 4-leg unified candidates leaving L1 and L3 100% untouched, filtering L2/L4 BEFORE dedup."""
    c = sc.DEFAULT_CFG
    frames = []
    # L1 untouched
    l1 = d["l1"].copy()
    t1, s1 = ns["L1"]
    l1["score_uni"] = 70.0 + (l1["score_l1"].to_numpy(float) - t1) / s1 * 10.0 + sc._compute_pillar_deltas(l1, "L1", c, FINAL_4_ACT)
    l1["ret_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_ret_030"], l1["simp_ret_030"])
    l1["ed_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_exit_date"], l1["simp_exit_date"])
    l1_f = l1[l1["score_uni"] >= c["thr_uni"]]
    frames.append(pd.DataFrame({
        "dt": l1_f["dt"], "exit_dt": l1_f["ed_use"], "hhmm": 925, "c6": l1_f["c6"],
        "name": l1_f["name"], "ret_gross": (1.0 + l1_f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": l1_f["score_uni"], "tie_bps": l1_f["prev_stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l1_f["adj_open"], "leg": "L1_LowOpen",
    }))
    # L2 filtered
    l2_df = build_leg_candidates(d, ns, "L2_Inst", l2_rule, lo, hi)[["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"]]
    frames.append(l2_df)
    # L3 untouched
    l3 = d["l3"].copy()
    t3, s3 = ns["L3"]
    l3["score_uni"] = 70.0 + (l3["score_pruned"].to_numpy(float) - t3) / s3 * 10.0 + sc._compute_pillar_deltas(l3, "L3", c, FINAL_4_ACT)
    l3_f = l3[l3["score_uni"] >= c["thr_uni"]].copy()
    l3_f = l3_f[l3_f["buy_bar_hhmm"] <= 1405].copy()
    l3_f["_batch"] = np.where(l3_f["buy_bar_hhmm"] <= 1125, 1125, 1400)
    l3_f = l3_f.sort_values(["dt", "_batch", "score_uni", "prev_stk_amt_mkt_bps"], ascending=[True, True, False, False]).drop_duplicates(["dt", "_batch"], keep="first")
    frames.append(pd.DataFrame({
        "dt": l3_f["dt"], "exit_dt": l3_f["exit_dt_ztride"], "hhmm": l3_f["buy_bar_hhmm"].astype(int), "c6": l3_f["c6"],
        "name": l3_f["c6"], "ret_gross": l3_f["ret_ztride"],
        "score": l3_f["score_uni"], "tie_bps": l3_f["prev_stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l3_f["buy_ao"], "leg": "L3_Intraday5m",
    }))
    # L4 filtered
    l4_df = build_leg_candidates(d, ns, "L4_V11_DeepOpen", l4_rule, lo, hi)[["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"]]
    frames.append(l4_df)
    uni = pd.concat(frames, ignore_index=True)
    uni = uni.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return uni.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
