#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_track1_hot_pullback.py
Track 1: Hot-Regime 1-Day Pullback Re-Acceleration (2021-01-01 .. 2026-11-30)
Complete 5-year PIT backtest, >=35 factor IS atlas, exit tree comparison,
ranking comparison, 30/50/100/120 bps slippage stress test, ±15-20% perturbation,
and strict D15 OOS / OOS_ex924 / 2025-2026 audit.

Zero yfinance (D12). Read-only SQLite (?mode=ro). Outputs solely under:
sim-portfolio/backtests_astock/rd_short_chase_20261202/track1_hot_pullback/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_utils import PERIODS, compute_metrics_block


def _clean_mask(d: pd.DataFrame) -> pd.Series:
    return (d["f_tox_reg_veto"] == 0) & (d["f_dead_cat_trap"] == 0)


def _is_additive_score(d: pd.DataFrame) -> np.ndarray:
    sc = np.zeros(len(d), dtype=np.int32)
    sc += np.where(d["f_tox_reg_veto"] == 0, 1, -3)
    sc += np.where(d["f_dead_cat_trap"] == 0, 1, -2)
    sc += np.where(d["f_double_hot_trap"] == 0, 1, -1)
    sc += np.where(d["f_mkt_zt20"] < 16, 1, -2)
    sc += np.where(d["f_abn_headroom"] >= 0.70, 1, -1)
    sc += np.where(d["f_lock_top10"] >= 45.0, 1, 0)
    sc += np.where(d["f_real_free_mcap"] <= 25.0, 1, 0)
    sc += np.where(d["f_kpl_zt_cnt_t"] >= 3, 1, 0)
    sc += np.where(d["f_prev_board_cnt"] >= 2, 1, 0)
    sc += np.where(d["f_pos60_t"] < 0.55, 1, 0)
    sc += np.where(d["f_ret_t"] <= -0.03, 1, 0)
    sc += np.where(d["f_lhb_lhasa_max_3d"] == 0, 1, -1)
    return sc


def compute_rank_score(d: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "rk_is_score":
        return (
            _is_additive_score(d).astype(np.float64)
            + 0.1 * d["f_sw2_in_r20_rank"].fillna(0.5).to_numpy()
            - 0.05 * d["f_double_hot_trap"].to_numpy()
        )
    if mode == "rk_ret_t_desc":
        return d["f_ret_t"].fillna(-1.0).to_numpy(dtype=np.float64)
    if mode == "rk_ret_t_asc":
        return -d["f_ret_t"].fillna(0.0).to_numpy(dtype=np.float64)
    if mode == "rk_clv_t":
        return d["f_clv_t"].fillna(0.5).to_numpy(dtype=np.float64)
    if mode == "rk_sw2_lead":
        return d["f_sw2_in_r20_rank"].fillna(0.5).to_numpy(dtype=np.float64)
    if mode == "rk_anti_crowd":
        return (
            -d["f_double_hot_trap"].to_numpy(dtype=np.float64) * 10.0
            - d["f_turn_t"].fillna(0.1).to_numpy(dtype=np.float64)
        )
    raise ValueError(mode)


def build_strategies(df: pd.DataFrame) -> list[dict[str, Any]]:
    hot_sector = (
        (df["f_kpl_is_top8"] == 1)
        | (df["f_kpl_zt_cnt_t"] >= 3)
        | (df["f_sw2_ret20_rank"] >= 0.75)
        | (df["f_sw2_zt_cnt"] >= 2)
    )
    hot_kpl = (df["f_kpl_is_top8"] == 1) | (df["f_kpl_zt_cnt_t"] >= 3)
    hot_mkt = (df["f_mkt_amt_ratio20"] >= 1.15) | (df["f_idx_csi1000_r5"] >= 0.015)
    clean = _clean_mask(df)
    sc = _is_additive_score(df)

    # Note: route='ra' -> open buy, route='rb1' -> yhigh break, route='rb2' -> body-top break
    specs = [
        {
            "name": "B0_10cm_Base_PosOpen",
            "board_lbl": "10cm",
            "desc": "10cm naive baseline: ZT3d>=1 & ret in [-8%,-0.5%] & open [+0.5%,+5.5%]",
            "mask": (df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] >= -0.08) & (df["f_ret_t"] <= -0.005) & (df["f_open_gap_t1"] >= 0.005) & (df["f_open_gap_t1"] <= 0.055),
            "route": "ra",
        },
        {
            "name": "B0_20cm_Base_PosOpen",
            "board_lbl": "20cm",
            "desc": "20cm naive baseline: ZT3d>=1 & ret in [-8%,-0.5%] & open [+0.5%,+5.5%]",
            "mask": (df["board"] == 2) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] >= -0.08) & (df["f_ret_t"] <= -0.005) & (df["f_open_gap_t1"] >= 0.005) & (df["f_open_gap_t1"] <= 0.055),
            "route": "ra",
        },
        {
            "name": "B0_AllA_Base_PosOpen",
            "board_lbl": "ALL_A",
            "desc": "All-A naive baseline: ZT3d>=1 & ret in [-8%,-0.5%] & open [+0.5%,+5.5%]",
            "mask": (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] >= -0.08) & (df["f_ret_t"] <= -0.005) & (df["f_open_gap_t1"] >= 0.005) & (df["f_open_gap_t1"] <= 0.055),
            "route": "ra",
        },
        {
            "name": "B0_10cm_Base_BrkYH",
            "board_lbl": "10cm",
            "desc": "10cm naive intraday breakout: ZT3d>=1 & ret<0 & break T high (+0.5% slip)",
            "mask": (df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0) & df["rb1_valid"],
            "route": "rb1",
        },
        {
            "name": "B0_20cm_Base_BrkYH",
            "board_lbl": "20cm",
            "desc": "20cm naive intraday breakout: ZT3d>=1 & ret<0 & break T high (+0.5% slip)",
            "mask": (df["board"] == 2) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0) & df["rb1_valid"],
            "route": "rb1",
        },
        {
            "name": "S1_10cm_HotPull_PosOpen",
            "board_lbl": "10cm",
            "desc": "10cm IS best Hot PosOpen: HotKPL & pos60<0.55 & ret<=-3% & clean & open [+0.5%,+5.5%]",
            "mask": (df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & hot_kpl & (df["f_pos60_t"] < 0.55) & (df["f_ret_t"] <= -0.03) & clean & (df["f_open_gap_t1"] >= 0.005) & (df["f_open_gap_t1"] <= 0.055),
            "route": "ra",
        },
        {
            "name": "S2_10cm_Score9_MildOpen",
            "board_lbl": "10cm",
            "desc": "10cm IS additive score>=9 & open [-1.0%,+4.0%]",
            "mask": (df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0.005) & (sc >= 9) & (df["f_open_gap_t1"] >= -0.01) & (df["f_open_gap_t1"] <= 0.04),
            "route": "ra",
        },
        {
            "name": "S3_10cm_LowOpen_HotWash",
            "board_lbl": "10cm",
            "desc": "10cm Hot market & low pos180<0.45 & clean & open [-5.0%,-0.5%]",
            "mask": (df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0) & hot_mkt & (df["f_pos180_t"] < 0.45) & clean & (df["f_open_gap_t1"] >= -0.05) & (df["f_open_gap_t1"] <= -0.005),
            "route": "ra",
        },
        {
            "name": "S4_20cm_Hot2B_MildOpen",
            "board_lbl": "20cm",
            "desc": "20cm IS-discovered: prev_board>=2 & ret<0 & HotSector & zt20<16 & clean & open [-1%,+4%]",
            "mask": (df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & hot_sector & (df["f_mkt_zt20"] < 16) & clean & (df["f_open_gap_t1"] >= -0.01) & (df["f_open_gap_t1"] <= 0.04),
            "route": "ra",
        },
        {
            "name": "S4b_20cm_Hot2B_PosOpen",
            "board_lbl": "20cm",
            "desc": "20cm prev_board>=2 & ret<0 & HotSector & zt20<16 & clean & open [+0.5%,+5.5%]",
            "mask": (df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & hot_sector & (df["f_mkt_zt20"] < 16) & clean & (df["f_open_gap_t1"] >= 0.005) & (df["f_open_gap_t1"] <= 0.055),
            "route": "ra",
        },
        {
            "name": "S5_20cm_Hot2B_BodyTopBrk",
            "board_lbl": "20cm",
            "desc": "20cm IS-discovered: prev_board>=2 & ret<0 & HotSector & zt20<16 & clean & break body top",
            "mask": (df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & hot_sector & (df["f_mkt_zt20"] < 16) & clean & df["rb2_valid"],
            "route": "rb2",
        },
        {
            "name": "S6_20cm_Hot2B_LowOpen",
            "board_lbl": "20cm",
            "desc": "20cm IS-discovered: prev_board>=2 & ret<0 & HotSector & zt20<16 & clean & open [-5%,-0.5%]",
            "mask": (df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & hot_sector & (df["f_mkt_zt20"] < 16) & clean & (df["f_open_gap_t1"] >= -0.05) & (df["f_open_gap_t1"] <= -0.005),
            "route": "ra",
        },
        {
            "name": "S7_20cm_HeavyVolLock_Mild",
            "board_lbl": "20cm",
            "desc": "20cm IS-discovered: vol_prev>=1.1 & lock>=45% & zt20<16 & clean & open [-1%,+4%]",
            "mask": (df["board"] == 2) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0) & (df["f_vol_prev_ratio"] >= 1.1) & (df["f_lock_top10"] >= 45.0) & (df["f_mkt_zt20"] < 16) & clean & (df["f_open_gap_t1"] >= -0.01) & (df["f_open_gap_t1"] <= 0.04),
            "route": "ra",
        },
        {
            "name": "S8_AllA_MildOpen_Combo",
            "board_lbl": "ALL_A",
            "desc": "Merged ALL_A: 10cm S2_Score9_MildOpen OR 20cm S4_Hot2B_MildOpen",
            "mask": (
                ((df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0.005) & (sc >= 9) & (df["f_open_gap_t1"] >= -0.01) & (df["f_open_gap_t1"] <= 0.04))
                | ((df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & hot_sector & (df["f_mkt_zt20"] < 16) & clean & (df["f_open_gap_t1"] >= -0.01) & (df["f_open_gap_t1"] <= 0.04))
            ),
            "route": "ra",
        },
    ]
    return specs


def eval_strategy(
    df_sub: pd.DataFrame,
    route: str,
    exit_mode: str,
    dates_all: np.ndarray,
    csi300_c: np.ndarray,
    cost_rt: float = 0.0030,
    rank_mode: str = "rk_is_score",
) -> dict[str, Any]:
    gr_col = f"{route}_gr_{exit_mode}"
    ex_col = f"{route}_ex_{exit_mode}"
    if gr_col not in df_sub.columns:
        return {}
    rsc = compute_rank_score(df_sub, rank_mode)
    return compute_metrics_block(
        buy_dates=df_sub["buy_date"].to_numpy(dtype=str),
        buy_ti=df_sub["t1_idx"].to_numpy(dtype=np.int32),
        exit_ti=df_sub[ex_col].to_numpy(dtype=np.int32),
        gross_ret=df_sub[gr_col].to_numpy(dtype=np.float64),
        rank_score=rsc,
        dates_all=dates_all,
        csi300_c=csi300_c,
        cost_rt=cost_rt,
    )


def compute_factor_atlas(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute >=35 pure PIT orthogonal factor spreads on IS (2021-2023) & OOS verification."""
    base_m = (df["f_zt3d_prev"] >= 1) & (df["f_ret_t"] < 0.005) & (df["f_open_gap_t1"] >= -0.01) & (df["f_open_gap_t1"] <= 0.055)
    sub = df[base_m].copy()
    is_m = (sub["buy_date"] >= "2021-01-01") & (sub["buy_date"] <= "2023-12-31")
    oos_m = (sub["buy_date"] >= "2024-01-01") & (sub["buy_date"] <= "2026-11-30")
    facs = sorted([c for c in df.columns if c.startswith("f_") and c not in ("f_open_gap_t1", "f_open_vs_t_high", "f_open_vs_t_open", "f_open_vs_prev_high")])
    # Include T+1 open factors explicitly too
    facs += ["f_open_gap_t1", "f_open_vs_t_high", "f_open_vs_t_open", "f_open_vs_prev_high"]

    atlas = []
    for bv, blbl in [(1, "10cm"), (2, "20cm")]:
        bm = sub["board"] == bv
        for fc in facs:
            row_res = {"board": blbl, "factor": fc}
            for sp_lbl, sm in [("IS", bm & is_m), ("OOS", bm & oos_m)]:
                x = sub.loc[sm, fc]
                y = (1.0 + sub.loc[sm, "ra_gr_H1_CLOSE"]) * 0.997 - 1.0
                ok = x.notna() & y.notna()
                xv, yv = x[ok], y[ok]
                if len(xv) < 100:
                    continue
                if xv.nunique() <= 3:
                    g0 = yv[xv == xv.min()]
                    g1 = yv[xv == xv.max()]
                    sp = float(g1.mean() - g0.mean())
                    ic = float(np.corrcoef(xv, yv)[0, 1]) if xv.std() > 0 else 0.0
                else:
                    q20, q80 = xv.quantile(0.20), xv.quantile(0.80)
                    g0 = yv[xv <= q20]
                    g1 = yv[xv >= q80]
                    if len(g0) < 15 or len(g1) < 15:
                        continue
                    sp = float(g1.mean() - g0.mean())
                    ic = float(xv.corr(yv, method="spearman"))
                row_res[f"{sp_lbl}_spread_pct"] = round(sp * 100.0, 3)
                row_res[f"{sp_lbl}_ic"] = round(ic, 4)
                row_res[f"{sp_lbl}_lo_pct"] = round(float(g0.mean() * 100.0), 3)
                row_res[f"{sp_lbl}_hi_pct"] = round(float(g1.mean() * 100.0), 3)
            if "IS_spread_pct" in row_res:
                atlas.append(row_res)
    return atlas


def run_ablation_and_perturbation(df: pd.DataFrame, dates_all: np.ndarray, csi300_c: np.ndarray) -> dict[str, Any]:
    """Run ablations & ±15-20% parameter perturbation on key IS-selected candidates."""
    hot_sector = (
        (df["f_kpl_is_top8"] == 1)
        | (df["f_kpl_zt_cnt_t"] >= 3)
        | (df["f_sw2_ret20_rank"] >= 0.75)
        | (df["f_sw2_zt_cnt"] >= 2)
    )
    clean = _clean_mask(df)

    # 1) Ablation on S4_20cm_Hot2B_MildOpen & S6_20cm_Hot2B_LowOpen
    ablations = {}
    base_20 = (df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & (df["f_open_gap_t1"] >= -0.05) & (df["f_open_gap_t1"] <= 0.04)
    abl_specs = {
        "20cm_2B_NoFilters": base_20,
        "20cm_2B_+HotSector": base_20 & hot_sector,
        "20cm_2B_+HotSector+FuseZT20<16": base_20 & hot_sector & (df["f_mkt_zt20"] < 16),
        "20cm_2B_+FullClean(S4+S6)": base_20 & hot_sector & (df["f_mkt_zt20"] < 16) & clean,
        "20cm_2B_FUSE_HIT(ZT20>=16)": base_20 & hot_sector & (df["f_mkt_zt20"] >= 16),
        "20cm_2B_DoubleHotTrap==1": base_20 & (df["f_double_hot_trap"] == 1),
        "20cm_2B_DeadCatTrap==1": base_20 & (df["f_dead_cat_trap"] == 1),
        "20cm_2B_ToxReg==1": base_20 & (df["f_tox_reg_veto"] == 1),
    }
    for aname, amask in abl_specs.items():
        ablations[aname] = eval_strategy(df[amask], "ra", "H1_CLOSE", dates_all, csi300_c, 0.0030)

    # 2) ±15-20% Neighborhood Perturbation on S4_20cm_Hot2B_MildOpen & S1_10cm_HotPull_PosOpen
    perts = {"S4_20cm_Hot2B_MildOpen": [], "S1_10cm_HotPull_PosOpen": []}
    for gap_lo, gap_hi, zt20_cap, kpl_min, sw2_q, lbl in [
        (-0.010, 0.040, 16, 3, 0.75, "Nominal"),
        (-0.012, 0.048, 19, 2, 0.70, "Looser(+20%)"),
        (-0.008, 0.032, 13, 4, 0.80, "Tighter(-20%)"),
        (-0.015, 0.035, 16, 3, 0.75, "ShiftDown"),
        (-0.005, 0.045, 16, 3, 0.75, "ShiftUp"),
    ]:
        hs = (df["f_kpl_is_top8"] == 1) | (df["f_kpl_zt_cnt_t"] >= kpl_min) | (df["f_sw2_ret20_rank"] >= sw2_q) | (df["f_sw2_zt_cnt"] >= 2)
        m = (df["board"] == 2) & (df["f_prev_board_cnt"] >= 2) & (df["f_ret_t"] < 0) & hs & (df["f_mkt_zt20"] < zt20_cap) & clean & (df["f_open_gap_t1"] >= gap_lo) & (df["f_open_gap_t1"] <= gap_hi)
        ev = eval_strategy(df[m], "ra", "H1_CLOSE", dates_all, csi300_c, 0.0030)
        perts["S4_20cm_Hot2B_MildOpen"].append({"variant": lbl, "IS": ev.get("IS_21_23"), "OOS_ex924": ev.get("OOS_ex924"), "RECENT_25_26": ev.get("RECENT_25_26")})

    for dip_thr, pos60_thr, gap_lo, gap_hi, lbl in [
        (-0.030, 0.55, 0.005, 0.055, "Nominal"),
        (-0.025, 0.65, 0.004, 0.065, "Looser(+18%)"),
        (-0.035, 0.45, 0.006, 0.045, "Tighter(-18%)"),
    ]:
        hk = (df["f_kpl_is_top8"] == 1) | (df["f_kpl_zt_cnt_t"] >= 3)
        m = (df["board"] == 1) & (df["f_zt3d_prev"] >= 1) & hk & (df["f_pos60_t"] < pos60_thr) & (df["f_ret_t"] <= dip_thr) & clean & (df["f_open_gap_t1"] >= gap_lo) & (df["f_open_gap_t1"] <= gap_hi)
        ev = eval_strategy(df[m], "ra", "H1_CLOSE", dates_all, csi300_c, 0.0030)
        perts["S1_10cm_HotPull_PosOpen"].append({"variant": lbl, "IS": ev.get("IS_21_23"), "OOS_ex924": ev.get("OOS_ex924"), "RECENT_25_26": ev.get("RECENT_25_26")})

    return {"ablations": ablations, "perturbations": perts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Rebuild _cache_candidates.parquet from raw PIT files")
    args = parser.parse_args()

    t0 = time.time()
    cache_pq = HERE / "_cache_candidates.parquet"
    meta_json = HERE / "_cache_meta.json"
    if args.rebuild or (not cache_pq.exists()) or (not meta_json.exists()):
        import step1_build_and_discover
        step1_build_and_discover.main()

    df = pd.read_parquet(cache_pq)
    meta = json.load(open(meta_json))
    dates_all = np.array(meta["dates"], dtype=str)
    csi300_c = np.array(meta["csi300_c"], dtype=np.float64)
    print(f"[Track 1] Loaded {len(df):,} candidate rows ({df['buy_date'].min()} .. {df['buy_date'].max()}).")

    # 1. Strategy Matrix across all periods (default exit H1_CLOSE and best dynamic DYN_RELAY_TREE)
    specs = build_strategies(df)
    strat_results: dict[str, Any] = {}
    for sp in specs:
        sub = df[sp["mask"]].copy()
        strat_results[sp["name"]] = {
            "board": sp["board_lbl"],
            "desc": sp["desc"],
            "route": sp["route"],
            "H1_CLOSE_30bps": eval_strategy(sub, sp["route"], "H1_CLOSE", dates_all, csi300_c, 0.0030),
            "H2_CLOSE_30bps": eval_strategy(sub, sp["route"], "H2_CLOSE", dates_all, csi300_c, 0.0030),
            "DYN_RELAY_30bps": eval_strategy(sub, sp["route"], "DYN_RELAY_TREE", dates_all, csi300_c, 0.0030),
        }

    # 2. Systematic Exit Tree Comparison on key strategies (0.30% & 1.00% friction)
    exit_comp: dict[str, Any] = {}
    ex_modes_all = ["H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "DYN_ZT_RIDE", "DYN_RELAY_TREE", "DYN_MA5_TRAIL", "DYN_STOP6_TRAIL"]
    for sp in specs:
        if sp["name"] not in ("B0_10cm_Base_PosOpen", "B0_20cm_Base_PosOpen", "S1_10cm_HotPull_PosOpen", "S2_10cm_Score9_MildOpen", "S4_20cm_Hot2B_MildOpen", "S5_20cm_Hot2B_BodyTopBrk", "S6_20cm_Hot2B_LowOpen", "S7_20cm_HeavyVolLock_Mild"):
            continue
        sub = df[sp["mask"]].copy()
        avail_ex = ex_modes_all if sp["route"] in ("ra", "rb1") else ["H1_CLOSE", "H2_CLOSE", "DYN_RELAY_TREE", "DYN_MA5_TRAIL"]
        exit_comp[sp["name"]] = {}
        for em in avail_ex:
            exit_comp[sp["name"]][em] = eval_strategy(sub, sp["route"], em, dates_all, csi300_c, 0.0030)

    # 3. Slippage Stress Tests (30 / 50 / 100 / 120 bps)
    slip_stress: dict[str, Any] = {}
    for sp in specs:
        if sp["name"] not in ("S1_10cm_HotPull_PosOpen", "S2_10cm_Score9_MildOpen", "S3_10cm_LowOpen_HotWash", "S4_20cm_Hot2B_MildOpen", "S5_20cm_Hot2B_BodyTopBrk", "S6_20cm_Hot2B_LowOpen", "S7_20cm_HeavyVolLock_Mild", "S8_AllA_MildOpen_Combo"):
            continue
        sub = df[sp["mask"]].copy()
        slip_stress[sp["name"]] = {}
        for bps_lbl, cost in [("30bps", 0.0030), ("50bps", 0.0050), ("100bps", 0.0100), ("120bps", 0.0120)]:
            slip_stress[sp["name"]][bps_lbl] = eval_strategy(sub, sp["route"], "H1_CLOSE", dates_all, csi300_c, cost)

    # 4. Ranking Method Comparison on 1-Slot Sequential Rotation
    rank_comp: dict[str, Any] = {}
    rk_modes = ["rk_is_score", "rk_ret_t_desc", "rk_ret_t_asc", "rk_clv_t", "rk_sw2_lead", "rk_anti_crowd"]
    for sp in specs:
        if sp["name"] not in ("S1_10cm_HotPull_PosOpen", "S2_10cm_Score9_MildOpen", "S4_20cm_Hot2B_MildOpen", "S6_20cm_Hot2B_LowOpen", "S8_AllA_MildOpen_Combo"):
            continue
        sub = df[sp["mask"]].copy()
        rank_comp[sp["name"]] = {}
        for rkm in rk_modes:
            rank_comp[sp["name"]][rkm] = eval_strategy(sub, sp["route"], "H1_CLOSE", dates_all, csi300_c, 0.0030, rank_mode=rkm)

    # 5. Full Factor Atlas (>=35 PIT factors IS vs OOS)
    factor_atlas = compute_factor_atlas(df)

    # 6. Ablation & Perturbation
    ab_pt = run_ablation_and_perturbation(df, dates_all, csi300_c)

    summary = {
        "meta": {
            "track": "Track 1: Hot-Regime 1-Day Pullback Re-Acceleration",
            "date_range": "2021-01-01 to 2026-11-30",
            "total_broad_candidates": int(len(df)),
            "periods": PERIODS,
            "runtime_sec": round(time.time() - t0, 2),
        },
        "strategies": strat_results,
        "exit_comparison": exit_comp,
        "slippage_stress": slip_stress,
        "ranking_comparison": rank_comp,
        "factor_atlas": factor_atlas,
        "ablation_and_perturbation": ab_pt,
    }

    with open(HERE / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Print crisp audit table to stdout
    print("\n=== TRACK 1 D15 MULTI-PERIOD AUDIT (H1_CLOSE, 30 bps, Date-EW & 1-Slot) ===")
    for sname, sdat in strat_results.items():
        h1 = sdat["H1_CLOSE_30bps"]
        is_m = h1.get("IS_21_23", {})
        oo_m = h1.get("OOS_FULL", {})
        ox_m = h1.get("OOS_ex924", {})
        r25 = h1.get("RECENT_25_26", {})
        print(
            f"{sname:26s} | "
            f"IS(n={is_m.get('n',0):4d} wr={is_m.get('win_rate',0)*100:4.1f}% gr={is_m.get('gross_mean',0)*100:+5.2f}% s1={is_m.get('s1_mult',1):.2f}x) | "
            f"OOS(n={oo_m.get('n',0):4d} wr={oo_m.get('win_rate',0)*100:4.1f}% gr={oo_m.get('gross_mean',0)*100:+5.2f}% s1={oo_m.get('s1_mult',1):.2f}x ex={oo_m.get('s1_excess_pp',0):+.0f}pp) | "
            f"ex924(n={ox_m.get('n',0):4d} wr={ox_m.get('win_rate',0)*100:4.1f}% gr={ox_m.get('gross_mean',0)*100:+5.2f}% s1={ox_m.get('s1_mult',1):.2f}x) | "
            f"25-26(n={r25.get('n',0):4d} wr={r25.get('win_rate',0)*100:4.1f}% gr={r25.get('gross_mean',0)*100:+5.2f}% s1={r25.get('s1_mult',1):.2f}x)"
        )

    print("\n=== SLIPPAGE STRESS (120 bps = 1.20%) ===")
    for sname, sdict in slip_stress.items():
        d30 = sdict["30bps"].get("OOS_ex924", {})
        d120_is = sdict["120bps"].get("IS_21_23", {})
        d120_ox = sdict["120bps"].get("OOS_ex924", {})
        d120_25 = sdict["120bps"].get("RECENT_25_26", {})
        print(
            f"{sname:26s} | IS_120bps: net={d120_is.get('net_mean',0)*100:+5.2f}% s1={d120_is.get('s1_mult',1):.2f}x | "
            f"ex924_120bps: net={d120_ox.get('net_mean',0)*100:+5.2f}% s1={d120_ox.get('s1_mult',1):.2f}x | "
            f"25-26_120bps: net={d120_25.get('net_mean',0)*100:+5.2f}% s1={d120_25.get('s1_mult',1):.2f}x"
        )
    print(f"\n[Done] Wrote summary.json in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
