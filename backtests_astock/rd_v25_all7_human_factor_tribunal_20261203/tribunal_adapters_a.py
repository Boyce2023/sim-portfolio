#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
tribunal_adapters_a.py — Exact Strategy Bundles (full + trunc2024) for 1to2, 2to3, 3to4 (post-surgery NoML), 4to5.
Zero yfinance (D12). Read-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
REBUILD_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
for _p in (DEEP_DIR, REBUILD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
import tribunal_lib as tl  # noqa: E402

PRIOR_COLS_12 = {
    "t_rk_c", "t_psz", "t_has_new", "t_own_new", "t_spark", "t_nh_c", "t_is_ma",
    "t_is_tech", "t_gap20", "t_tscore", "t_selo_sc", "t_is_gran", "t_s_elo_tier",
    "t_wk_mask", "t_f3_notice_bad", "t_name_sub20",
}


def _attach_raw_o2t1c(df: pd.DataFrame, lu_o2t1c: dict[tuple[str, str], float]) -> pd.DataFrame:
    df = df.copy()
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    if "c6" not in df.columns:
        src_c = "code6" if "code6" in df.columns else "code"
        df["c6"] = df[src_c].astype(str).str.zfill(6)
    df["code6"] = df["c6"]
    df["o2t1c_030"] = [lu_o2t1c.get((r.buy_date, r.c6), np.nan) for r in df.itertuples(index=False)]
    return df


def _attach_mkt_cold(df: pd.DataFrame, reg_idx: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    zt_col = "mkt10_zt_cnt_t1" if "mkt10_zt_cnt_t1" in reg_idx.columns else "L1_zt_cnt_t1"
    zt_map = reg_idx[zt_col].to_dict() if zt_col in reg_idx.columns else {}
    df["mkt_cold"] = df["buy_date"].map(zt_map).fillna(50.0).to_numpy(float) < 45.0
    return df


def build_1to2_side(
    cv: dict[str, Any],
    u12_df: pd.DataFrame,
    lu_o2t1c: dict[tuple[str, str], float],
    reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    p12 = cv["pools_ext"]["1to2"].copy()
    p12["c6"] = p12["code"].astype(str).str.zfill(6)
    p12["buy_date"] = p12["buy_date"].astype(str).str[:10]
    u = u12_df.copy()
    u["c6"] = u["code"].astype(str).str.zfill(6)
    u["buy_date"] = u["buy_date"].astype(str).str[:10]
    u_cols = [c for c in u.columns if c not in ("code", "c6", "s12_score_active", "orig_score", "v20_pen")]
    m = p12.merge(u[["c6"] + [c for c in u_cols if c != "c6"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    m = m[m["can_buy_hygiene"].fillna(False).to_numpy(bool) & m["net_ret_030"].notna()].copy().reset_index(drop=True)
    m = _attach_raw_o2t1c(m, lu_o2t1c)
    m = _attach_mkt_cold(m, reg_idx)
    m["net_ret_030"] = m["net_ret_030"].astype(float)
    m["net_ret_080"] = m["net_ret_080"].astype(float)
    m["mtm_030"] = m["mtm_5y_030"]
    m["mtm_080"] = m["mtm_5y_080"]
    m["is_untrig"] = False
    m["gate_ok"] = m["u12_base_gate"].fillna(True).to_numpy(bool) & m["u12_open_in_win"].fillna(True).to_numpy(bool)
    m["orig_pass_v25"] = m["orig_pass"].fillna(0).astype(bool)
    m["score_v25"] = m["orig_score"].astype(float)
    # Reconstruct exact baseline gate mask without day_blocks for clean LOO/Purged pass rules
    sp_rec = m["rec_s_prior_wk"].fillna(0.0) + m["t_name_sub20"].fillna(0.0) + 0.5 * m["t_y_v17"].fillna(0.0)
    sc_rec = m["rec_orig_score"].fillna(m["orig_score"]).astype(float)
    raw_orig = (
        (m["u12_base_gate"] & m["u12_open_in_win"] & (sp_rec >= 45.0) & (sc_rec >= m["u12_thr_vec"]))
        | (m["u12_m_t2_base"] & m["u12_cat_ok"] & (sc_rec >= m["u12_thr_vec"]))
        | (m["u12_is_mon"] & (sp_rec >= 38.0) & (sc_rec >= m["u12_thr_vec"]))
        | (m["u12_fb_dom295_base"] & ((sc_rec - m["t_t3_pen"].fillna(0.0)) >= 295.0))
    ).to_numpy(bool)
    # Preserve exact 1to2 day-level blocks (melee / dom_no_dragon / bad_dts) from V19
    m["v19_day_blk"] = raw_orig & (~m["orig_pass_v25"].to_numpy(bool))
    return m


def pass_1to2_from_score(
    df: pd.DataFrame, sc_vec: np.ndarray, sp_adj: np.ndarray | None = None,
    thr_shift: float = 0.0, use_v19_gate: bool = True, sp_thr_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    if not use_v19_gate:
        thr = float(thr_shift)
        pm = df["gate_ok"].to_numpy(bool) & (sc_vec >= thr)
        return pm, sc_vec
    sp = (df["rec_s_prior_wk"].fillna(0.0) + df["t_name_sub20"].fillna(0.0) + 0.5 * df["t_y_v17"].fillna(0.0)).to_numpy(float)
    if sp_adj is not None:
        sp = sp + sp_adj
    thr_v = df["u12_thr_vec"].to_numpy(float) + float(thr_shift)
    m_t1 = df["u12_base_gate"].to_numpy(bool) & df["u12_open_in_win"].to_numpy(bool) & (sp >= 45.0 + sp_thr_shift) & (sc_vec >= thr_v)
    m_t2 = df["u12_m_t2_base"].to_numpy(bool) & df["u12_cat_ok"].to_numpy(bool) & (sc_vec >= thr_v)
    mmon = df["u12_is_mon"].to_numpy(bool) & (sp >= 38.0 + sp_thr_shift) & (sc_vec >= thr_v)
    fb = df["u12_fb_dom295_base"].to_numpy(bool) & ((sc_vec - df["t_t3_pen"].fillna(0.0).to_numpy(float)) >= (295.0 + float(thr_shift)))
    pm = (m_t1 | m_t2 | mmon | fb) & (~df["v19_day_blk"].to_numpy(bool))
    return pm, sc_vec


def build_2to3_side(
    cv: dict[str, Any], sim23: pd.DataFrame, lu_o2t1c: dict[tuple[str, str], float], reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    pk = cv["pools_ext"]["2to3"].copy()
    pk["c6"] = pk["code"].astype(str).str.zfill(6)
    pk["buy_date"] = pk["buy_date"].astype(str).str[:10]
    pk = pk.merge(sim23.drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    pk = _attach_raw_o2t1c(pk, lu_o2t1c)
    pk = _attach_mkt_cold(pk, reg_idx)
    pk["net_ret_030"] = pk["v25_net_ret_030"].astype(float)
    pk["net_ret_080"] = pk["v25_net_ret_080"].astype(float)
    pk["exit_date"] = pk["v25_exit_date"].astype(str).str[:10]
    pk["exit_hhmm"] = pk["v25_exit_hhmm"].astype(int)
    pk["mtm_030"] = pk["v25_mtm_030"]
    pk["mtm_080"] = pk["v25_mtm_080"]
    pk["buy_hhmm"] = 925
    pk["is_untrig"] = False
    pk["gate_ok"] = pk["can_buy_hygiene"].fillna(True).to_numpy(bool)
    # V25 Orig includes m2_pair_cold45_d15 (10 ML rules); keep ml_delta separate!
    v_m2 = cv["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
    sc_m2 = v_m2["score"].astype(float)
    mk_m2 = v_m2["mask"].astype(bool) if v_m2["mask"] is not None else np.ones(len(pk), dtype=bool)
    pk["ml_delta_m2"] = sc_m2 - pk["orig_score"].astype(float)
    pk["score_noml"] = pk["orig_score"].astype(float)
    pk["score_v25"] = sc_m2
    pk["mask_m2"] = mk_m2
    pk["orig_pass_v25"] = pk["gate_ok"].to_numpy(bool) & mk_m2 & (sc_m2 >= 90.0)
    return pk


def build_3to4_side(
    cv: dict[str, Any], sim34: pd.DataFrame, lu_o2t1c: dict[tuple[str, str], float], reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    pk = cv["pools_ext"]["3to4"].copy()
    pk["c6"] = pk["code"].astype(str).str.zfill(6)
    pk["buy_date"] = pk["buy_date"].astype(str).str[:10]
    pk = pk.merge(sim34.drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    pk = _attach_raw_o2t1c(pk, lu_o2t1c)
    pk = _attach_mkt_cold(pk, reg_idx)
    pk["net_ret_030"] = pk["v25_net_ret_030"].astype(float)
    pk["net_ret_080"] = pk["v25_net_ret_080"].astype(float)
    pk["exit_date"] = pk["v25_exit_date"].astype(str).str[:10]
    pk["exit_hhmm"] = pk["v25_exit_hhmm"].astype(int)
    pk["mtm_030"] = pk["v25_mtm_030"]
    pk["mtm_080"] = pk["v25_mtm_080"]
    pk["buy_hhmm"] = 925
    pk["is_untrig"] = False
    pk["gate_ok"] = pk["can_buy_hygiene"].fillna(True).to_numpy(bool)
    # Post-surgery V25.0 3to4 is NoML_Base90 (WITHOUT m4_4way_bl15)! Keep pre-surgery score too for M0 parity.
    v_ml = cv["other5_variants"]["3to4"]["m4_4way_bl15"]
    pk["score_presurg"] = v_ml["score"].astype(float)
    pk["mask_presurg"] = v_ml["mask"].astype(bool) if v_ml["mask"] is not None else np.ones(len(pk), dtype=bool)
    pk["score_v25"] = pk["orig_score"].astype(float)
    pk["orig_pass_v25"] = pk["gate_ok"].to_numpy(bool) & (pk["score_v25"].to_numpy(float) >= 90.0)
    return pk


def build_4to5_side(
    df45: pd.DataFrame, lu_o2t1c: dict[tuple[str, str], float], reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    df = df45.copy()
    df = _attach_raw_o2t1c(df, lu_o2t1c)
    # Fallback raw benchmark for 4to5 rows where ret_raw_b6_030 is finite
    m_nan = df["o2t1c_030"].isna() & df["ret_raw_b6_030"].notna()
    df.loc[m_nan, "o2t1c_030"] = df.loc[m_nan, "ret_raw_b6_030"]
    df = _attach_mkt_cold(df, reg_idx)
    df["buy_hhmm"] = 925
    df["is_untrig"] = False
    df["score_v25"] = df["orig_score"].astype(float)
    df["orig_pass_v25"] = df["orig_pass"].astype(bool)
    return df


def select_slot_std(df_sub: pd.DataFrame, strat: str, sort_col: str = "score") -> pd.DataFrame:
    if df_sub.empty:
        return df_sub.iloc[0:0].copy()
    w = df_sub.copy()
    w["score"] = w[sort_col].astype(float) if sort_col in w.columns else w["score_v25"].astype(float)
    w["net_ret"] = w["net_ret_030"].astype(float)
    w["code6"] = w["c6"].astype(str).str.zfill(6)
    if "buy_hhmm" not in w.columns:
        w["buy_hhmm"] = 925
    if "exit_hhmm" not in w.columns:
        w["exit_hhmm"] = 1500
    sl = ise.select_standalone_single_slot(w, strat)
    if sl.empty:
        return sl
    # Re-preserve net_ret_030 / net_ret_080 / o2t1c_030 / mtm columns
    sl["c6"] = sl["code6"].astype(str).str.zfill(6)
    return sl
