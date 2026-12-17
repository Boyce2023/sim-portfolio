#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_single_leg_gate_ablation.py — Full LOO hard-gate ablation for L4/L2/L1 (5Y) + duli20cm (2026-07+ ONLY)."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _w3_gate_lib import (
    OUT_DIR, SD_L1, SD_L4, SIM, apply_l2_m30_on_dict, bh_fdr, build_d20_and_risk_5y, p3,
)
from _w3_single_leg_eval import (
    WINDOWS, eval_pool_raw_stats, select_l4_daily, summarize_variant,
)

DULI_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b"
if str(DULI_DIR) not in sys.path:
    sys.path.insert(0, str(DULI_DIR))
import _lib_eval as le  # noqa: E402


def _add_bh_fdr(df_res: pd.DataFrame) -> pd.DataFrame:
    """Attach BH-FDR adjusted q-values on OOS_25_26 p-values within each strategy family."""
    df = df_res.copy()
    df["q_oos_vs_zero"] = np.nan
    df["q_oos_vs_base"] = np.nan
    for leg in df["leg"].unique():
        m = (df["leg"] == leg) & (df["window"] == "OOS_25_26")
        if m.sum() == 0:
            continue
        df.loc[m, "q_oos_vs_zero"] = bh_fdr(df.loc[m, "welch_p0"].fillna(1.0).tolist())
        df.loc[m, "q_oos_vs_base"] = bh_fdr(df.loc[m, "mw_p_vs_base"].fillna(1.0).tolist())
    return df


def _run_l4_f061_anatomy(df_l4: pd.DataFrame) -> pd.DataFrame:
    non_f061 = (
        df_l4["gate_halt16"] & df_l4["gate_sw2"] & df_l4["gate_ice3"] & df_l4["gate_ov"]
        & df_l4["gate_b2"] & df_l4["gate_a1"] & df_l4["gate_a2"] & df_l4["gate_halt10"]
        & df_l4["gate_a3"] & df_l4["gate_a4"] & df_l4["gate_tox"] & df_l4["gate_open"]
    )
    sc = df_l4["score"].to_numpy(float)
    sc_e02 = sc + df_l4["s5_delta_e02"].fillna(0.0).to_numpy(float)
    blk = non_f061 & (~df_l4["gate_f061"])
    mrg = non_f061 & df_l4["gate_f061"]

    rows: list[dict[str, Any]] = []
    groups = [
        ("F061_Blocked_AllScore", blk),
        ("F061_Blocked_ScoreGE70", blk & (sc >= 70.0)),
        ("F061_Blocked_ScoreGE70_PostE02", blk & (sc >= 70.0) & (sc_e02 >= 70.0)),
        ("F061_Blocked_ScoreLT70", blk & (sc < 70.0)),
        ("L4_Prod_Margin_ScoreGE70", mrg & (sc >= 70.0)),
    ]
    for nm, m in groups:
        rows.extend(eval_pool_raw_stats(df_l4.loc[m], nm))

    base_sel = select_l4_daily(df_l4, mrg, sc, "NO_PROMOTE")
    rows.extend(eval_pool_raw_stats(base_sel, "L4_Prod_Taken_Rank1_PostE02"))
    base_keys = set(zip(base_sel["buy_date"], base_sel["code6"]))

    for lbl, pen in [("DEL", 0.0), ("SOFT_M2", 2.0), ("SOFT_M4", 4.0), ("SOFT_M6", 6.0)]:
        sc_v = sc - np.where(df_l4["gate_f061"].to_numpy(bool), 0.0, pen)
        sel = select_l4_daily(df_l4, non_f061, sc_v, "NO_PROMOTE")
        is_new = ~pd.Series(list(zip(sel["buy_date"], sel["code6"])), index=sel.index).isin(base_keys)
        new_rk1 = sel[is_new]
        rows.extend(eval_pool_raw_stats(new_rk1, f"F061_{lbl}_NewRank1_Entries"))
    return pd.DataFrame(rows)


def _run_l4_ablation(df_l4: pd.DataFrame, cal: list[str], hs300_map: dict[str, float]) -> list[dict[str, Any]]:
    sc0 = df_l4["score"].to_numpy(float)
    sc_nob1 = df_l4["score_no_b1"].to_numpy(float)
    sc_nof05 = sc0 - df_l4["f_sr_s45"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
    sc_nof08 = sc0 - df_l4["f_yz20_s45"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0
    sc_nof58 = sc0 - (df_l4["f_sr_s45"].fillna(0.0) + df_l4["f_yz20_s45"].fillna(0.0)).to_numpy(float) / SD_L4 * 10.0

    g_f061 = df_l4["gate_f061"].to_numpy(bool)
    g_h16 = df_l4["gate_halt16"].to_numpy(bool)
    g_sw2 = df_l4["gate_sw2"].to_numpy(bool)
    g_ice = df_l4["gate_ice3"].to_numpy(bool)
    g_ov = df_l4["gate_ov"].to_numpy(bool)
    g_b2 = df_l4["gate_b2"].to_numpy(bool)
    g_a13 = (df_l4["gate_a1"] & df_l4["gate_a2"] & df_l4["gate_halt10"] & df_l4["gate_a3"]).to_numpy(bool)
    g_a4 = df_l4["gate_a4"].to_numpy(bool)
    g_tox = df_l4["gate_tox"].to_numpy(bool)
    g_op = df_l4["gate_open"].to_numpy(bool)

    sw2_v = df_l4["sw2_max_stk"].fillna(0.0).to_numpy(float)
    pm20 = df_l4["prev_mkt20_zt"].fillna(0).to_numpy(int)
    ice_v = df_l4["mkt_ice_3d_max"].fillna(0).to_numpy(int)

    base_m = g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op
    non_f061 = g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op

    specs: list[tuple[str, str, np.ndarray, np.ndarray, str]] = [
        ("L4_BASE_PROD", "Prod", base_m, sc0, "NO_PROMOTE"),
        ("L4_LOO_F061_DEL", "F061", non_f061, sc0, "NO_PROMOTE"),
        ("L4_F061_SOFT_M2", "F061", non_f061, sc0 - np.where(g_f061, 0.0, 2.0), "NO_PROMOTE"),
        ("L4_F061_SOFT_M4", "F061", non_f061, sc0 - np.where(g_f061, 0.0, 4.0), "NO_PROMOTE"),
        ("L4_F061_SOFT_M6", "F061", non_f061, sc0 - np.where(g_f061, 0.0, 6.0), "NO_PROMOTE"),
        ("L4_LOO_HALT16_DEL", "Halt16", g_f061 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_HALT16_PERT_12", "Halt16", (pm20 < 12) & g_f061 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_HALT16_PERT_20", "Halt16", (pm20 < 20) & g_f061 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_ICE3_DEL", "Ice3d", g_f061 & g_h16 & g_sw2 & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_ICE3_PERT_2", "Ice3d", (ice_v < 2) & g_f061 & g_h16 & g_sw2 & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_ICE3_PERT_4", "Ice3d", (ice_v < 4) & g_f061 & g_h16 & g_sw2 & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_SW2_DEL", "SW2", g_f061 & g_h16 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_SW2_SOFT_EQ4_M4", "SW2", (sw2_v < 5.0) & g_f061 & g_h16 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0 - np.where(sw2_v == 4.0, 4.0, 0.0), "NO_PROMOTE"),
        ("L4_SW2_SOFT_GE4_M4", "SW2", g_f061 & g_h16 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0 - np.where(sw2_v >= 4.0, 4.0, 0.0), "NO_PROMOTE"),
        ("L4_LOO_OV_DEL", "Overseas", g_f061 & g_h16 & g_sw2 & g_ice & g_b2 & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_B1_DEL", "B1", base_m, sc_nob1, "NO_PROMOTE"),
        ("L4_LOO_B2_DEL", "B2", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_B2_TRAD_ONLY_DEL", "B2", (~df_l4["b2_biosm"].to_numpy(bool)) & g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_B2_BIOSM_ONLY_DEL", "B2", (~df_l4["b2_trad"].to_numpy(bool)) & g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_a13 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_F05_SR_DEL", "F05_F08", base_m, sc_nof05, "NO_PROMOTE"),
        ("L4_LOO_F08_YZ20_DEL", "F05_F08", base_m, sc_nof08, "NO_PROMOTE"),
        ("L4_LOO_F05_F08_DEL", "F05_F08", base_m, sc_nof58, "NO_PROMOTE"),
        ("L4_S5_E02_ALLOW_PROMOTE", "S5_E02", base_m, sc0, "ALLOW_PROMOTE"),
        ("L4_LOO_S5_E02_DEL", "S5_E02", base_m, sc0, "DELETE"),
        ("L4_LOO_A1_A4_DEL", "A1_A4", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_A4_ONLY_DEL", "A1_A4", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_A1A2A3_DEL", "A1_A4", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a4 & g_tox & g_op, sc0, "NO_PROMOTE"),
        ("L4_LOO_TOX90_DEL", "Tox90", g_f061 & g_h16 & g_sw2 & g_ice & g_ov & g_b2 & g_a13 & g_a4 & g_op, sc0, "NO_PROMOTE"),
    ]

    all_rows: list[dict[str, Any]] = []
    base_oos_r120 = None
    for vname, scope, m, sc, e02_m in specs:
        sel = select_l4_daily(df_l4, m, sc, e02_m)
        rows, oos_r120 = summarize_variant("s_20cm_l4_v11", vname, scope, sel, cal, hs300_map, base_oos_r120)
        if vname == "L4_BASE_PROD":
            base_oos_r120 = oos_r120
        all_rows.extend(rows)
    return all_rows


def _select_l2_daily(
    df_l2: pd.DataFrame, mask: np.ndarray, sc_pre: np.ndarray, sc_out: np.ndarray, exit_mode: str = "M30",
    d20: dict[str, Any] | None = None, cal_set: set[str] | None = None,
) -> pd.DataFrame:
    m = mask
    if not np.any(m):
        return df_l2.iloc[0:0].copy()
    sub = df_l2.loc[m].copy()
    sub["score_pre_c2"] = sc_pre[m]
    sub["score"] = sc_out[m]
    sub["_ls"] = sub["score"] + sub["l2_tiebreak_bonus"].fillna(0.0).to_numpy(float)
    sub = sub.sort_values(["buy_date", "_ls", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
    sub = sub.drop_duplicates(["buy_date"], keep="first").reset_index(drop=True)
    if exit_mode == "SIMP2":
        sub["net_ret"] = sub["ret_simp2"].astype(float)
        sub["exit_date"] = sub["ed_simp2"].astype(str)
        sub["exit_hhmm"] = sub["eh_simp2"].astype(int)
        sub["mtm_pairs_json"] = sub["mtm_simp2"].astype(str)
    elif exit_mode.startswith("M30_") and d20 is not None and cal_set is not None:
        thr = float(exit_mode.split("_")[1])
        sub["net_ret"] = sub["ret_simp2"].astype(float)
        sub["exit_date"] = sub["ed_simp2"].astype(str)
        sub["exit_hhmm"] = sub["eh_simp2"].astype(int)
        sub["mtm_pairs_json"] = sub["mtm_simp2"].astype(str)
        recs = [apply_l2_m30_on_dict(r, d20.get(str(r["code6"]).zfill(6)), cal_set, thr=thr) for r in sub.to_dict("records")]
        sub = pd.DataFrame(recs)
    else:
        sub["net_ret"] = sub["ret_m30"].astype(float)
        sub["exit_date"] = sub["ed_m30"].astype(str)
        sub["exit_hhmm"] = sub["eh_m30"].astype(int)
        sub["mtm_pairs_json"] = sub["mtm_m30"].astype(str)
    return sub


def _run_l2_ablation(
    df_l2: pd.DataFrame, cal: list[str], hs300_map: dict[str, float], d20: dict[str, Any], cal_set: set[str],
) -> list[dict[str, Any]]:
    sc_pre = df_l2["score_pre_c2"].to_numpy(float)
    sc_out = df_l2["score"].to_numpy(float)
    c2_el = df_l2["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    sc_unfl = np.where((sc_pre >= 70.0) & c2_el, sc_pre - 5.0, sc_pre)

    inst = df_l2["inst_net_yi"].to_numpy(float)
    g_i08 = df_l2["gate_inst08"].to_numpy(bool)
    g_c2 = df_l2["gate_c2_fund8"].to_numpy(bool)
    fc = df_l2["fund_same_chg"].fillna(0.0).to_numpy(float)
    g_a = (df_l2["gate_a1"] & df_l2["gate_a2"] & df_l2["gate_halt10"] & df_l2["gate_a3"] & df_l2["gate_a4"]).to_numpy(bool)
    g_tox = df_l2["gate_tox"].to_numpy(bool)
    base_m = (sc_pre >= 70.0) & g_i08 & g_c2 & g_a

    # Note: for soft C2 penalty, if fund_same_chg >= 8, subtract pen from both sc_pre and sc_out and require sc_pre - pen >= 70
    specs = [
        ("L2_BASE_PROD", "Prod", base_m, sc_pre, sc_out, "M30"),
        ("L2_INST_GE_050", "Inst", (sc_pre >= 70.0) & (inst >= 0.50) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_INST_GE_030", "Inst", (sc_pre >= 70.0) & (inst >= 0.30) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_LOO_INST_DEL", "Inst", (sc_pre >= 70.0) & (inst >= 0.00) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_INST_GE_100", "Inst", (sc_pre >= 70.0) & (inst >= 1.00) & g_c2 & g_a, sc_pre, sc_out, "M30"),
        ("L2_LOO_C2_FUND8_DEL", "C2_Fund8", (sc_pre >= 70.0) & g_i08 & g_a, sc_pre, sc_out, "M30"),
        ("L2_C2_FUND8_SOFT_M4", "C2_Fund8", ((sc_pre - np.where(g_c2, 0.0, 4.0)) >= 70.0) & g_i08 & g_a,
         sc_pre - np.where(g_c2, 0.0, 4.0), sc_out - np.where(g_c2, 0.0, 4.0), "M30"),
        ("L2_C2_FUND8_SOFT_M6", "C2_Fund8", ((sc_pre - np.where(g_c2, 0.0, 6.0)) >= 70.0) & g_i08 & g_a,
         sc_pre - np.where(g_c2, 0.0, 6.0), sc_out - np.where(g_c2, 0.0, 6.0), "M30"),
        ("L2_C2_FUND8_SOFT_M8", "C2_Fund8", ((sc_pre - np.where(g_c2, 0.0, 8.0)) >= 70.0) & g_i08 & g_a,
         sc_pre - np.where(g_c2, 0.0, 8.0), sc_out - np.where(g_c2, 0.0, 8.0), "M30"),
        ("L2_C2_FUND_PERT_6", "C2_Fund8", (sc_pre >= 70.0) & g_i08 & (fc < 6.0) & g_a, sc_pre, sc_out, "M30"),
        ("L2_C2_FUND_PERT_10", "C2_Fund8", (sc_pre >= 70.0) & g_i08 & (fc < 10.0) & g_a, sc_pre, sc_out, "M30"),
        ("L2_C2_YIELD_UNFLOORED", "C2_Yield", (sc_unfl >= 70.0) & g_i08 & g_c2 & g_a, sc_pre, sc_unfl, "M30"),
        ("L2_LOO_C2_YIELD_DEL", "C2_Yield", base_m, sc_pre, sc_pre, "M30"),
        ("L2_LOO_M30_DEL", "L2_M30", base_m, sc_pre, sc_out, "SIMP2"),
        ("L2_M30_PERT_M225", "L2_M30", base_m, sc_pre, sc_out, "M30_-0.0225"),
        ("L2_M30_PERT_M375", "L2_M30", base_m, sc_pre, sc_out, "M30_-0.0375"),
        ("L2_LOO_A1_A4_DEL", "A1_A4", (sc_pre >= 70.0) & g_i08 & g_c2, sc_pre, sc_out, "M30"),
        ("L2_ADD_TOX90_VETO", "Tox90", base_m & g_tox, sc_pre, sc_out, "M30"),
    ]
    all_rows = []
    base_oos_r120 = None
    for vname, scope, m, sp, so, em in specs:
        sel = _select_l2_daily(df_l2, m, sp, so, em, d20, cal_set)
        rows, oos_r120 = summarize_variant("s_20cm_l2_inst", vname, scope, sel, cal, hs300_map, base_oos_r120)
        if vname == "L2_BASE_PROD":
            base_oos_r120 = oos_r120
        all_rows.extend(rows)
    return all_rows


def _run_l1_ablation(df_l1: pd.DataFrame, cal: list[str], hs300_map: dict[str, float]) -> list[dict[str, Any]]:
    sc0 = df_l1["score"].to_numpy(float)
    sc_noyz = sc0 - df_l1["a_yz20"].fillna(0.0).to_numpy(float) / SD_L1 * 10.0
    g_sw2 = df_l1["gate_sw2"].to_numpy(bool)
    sw2_v = df_l1["sw2_max_stk"].fillna(0.0).to_numpy(float)
    g_ov_m3 = np.where(df_l1["buy_date"].to_numpy(str) >= "2025-01-01", df_l1["gate_ov"].to_numpy(bool), True)
    g_ov_all = df_l1["gate_ov"].to_numpy(bool)
    g_a = (df_l1["gate_a1"] & df_l1["gate_a2"] & df_l1["gate_halt10"] & df_l1["gate_a3"] & df_l1["gate_a4"]).to_numpy(bool)
    g_tox = df_l1["gate_tox"].to_numpy(bool)

    specs = [
        ("L1_BASE_PROD_M3OV", "Prod", (sc0 >= 70.0) & g_sw2 & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_BASE_ALL_OV", "Overseas", (sc0 >= 70.0) & g_sw2 & g_ov_all & g_a & g_tox, sc0),
        ("L1_LOO_SW2_DEL", "SW2", (sc0 >= 70.0) & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_SW2_PERT_3", "SW2", (sc0 >= 70.0) & (sw2_v < 3.0) & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_SW2_PERT_5", "SW2", (sc0 >= 70.0) & (sw2_v < 5.0) & g_ov_m3 & g_a & g_tox, sc0),
        ("L1_LOO_OV_DEL", "Overseas", (sc0 >= 70.0) & g_sw2 & g_a & g_tox, sc0),
        ("L1_LOO_A1_A4_DEL", "A1_A4", (sc0 >= 70.0) & g_sw2 & g_ov_m3 & g_tox, sc0),
        ("L1_LOO_TOX90_DEL", "Tox90", (sc0 >= 70.0) & g_sw2 & g_ov_m3 & g_a, sc0),
        ("L1_LOO_YZ20_PEN_DEL", "YZ20_0925", (sc_noyz >= 70.0) & g_sw2 & g_ov_m3 & g_a & g_tox, sc_noyz),
    ]
    all_rows = []
    base_oos_r120 = None
    for vname, scope, m, sc in specs:
        sub = df_l1.loc[m].copy()
        sub["score"] = sc[m]
        sel = sub.sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort").drop_duplicates(["buy_date"], keep="first").reset_index(drop=True)
        rows, oos_r120 = summarize_variant("s_20cm_l1_lowopen", vname, scope, sel, cal, hs300_map, base_oos_r120)
        if vname == "L1_BASE_PROD_M3OV":
            base_oos_r120 = oos_r120
        all_rows.extend(rows)
    return all_rows


def _run_duli20_h2_ablation(d20_h2: pd.DataFrame, cal: list[str], hs300_map: dict[str, float]) -> pd.DataFrame:
    """Strictly 2026-07-01..2026-12-14 ONLY (NEVER 5Y or M2). 2-slot evaluator."""
    c3_ret = {d: float(hs300_map.get(d, 0.0)) for d in cal}
    cal_h2 = [d for d in cal if "2026-07-01" <= d <= "2026-12-14"]
    t1 = d20_h2["t1_mkt_t"].to_numpy(float)
    l6b = d20_h2["l6b_on"].fillna(False).to_numpy(bool)
    variants = [
        ("DULI20_BASE_PROD_17T_L6B", (t1 >= 1.70) & l6b),
        ("DULI20_T1_150_L6B", (t1 >= 1.50) & l6b),
        ("DULI20_T1_130_L6B", (t1 >= 1.30) & l6b),
        ("DULI20_LOO_T1_DEL_L6B", l6b),
        ("DULI20_LOO_L6B_DEL_17T", (t1 >= 1.70)),
        ("DULI20_LOO_BOTH_DEL", np.ones(len(d20_h2), dtype=bool)),
    ]
    rows = []
    for nm, m in variants:
        sub = d20_h2.loc[m].copy().reset_index(drop=True)
        ev = le.eval_window(sub, cal_h2, c3_ret, "2026-07-01", "2026-12-14", 2)
        r120 = sub["net_ret_120"].to_numpy(float)
        r_trim = np.sort(r120)[:-2] if len(r120) > 2 else r120
        rows.append({
            "variant": nm, "window": "H2_2026_ONLY_SMALL_SAMPLE",
            "pool_n": int(ev["pool_n"]), "taken_n": int(ev["exec_n"]),
            "wr80%": float(ev["wr%"]),
            "wr120%": round(float((r120 > 0).mean() * 100.0), 1) if len(r120) else 0.0,
            "avg80%": float(ev["avg80%"]),
            "avg120%": round(float(r120.mean() * 100.0), 3) if len(r120) else 0.0,
            "top2trim_pool_avg120%": round(float(r_trim.mean() * 100.0), 3) if len(r_trim) else 0.0,
            "nav80x": float(ev["nav_80x"]),
            "nav120x": float(ev["nav_120x"]),
            "exTop1_80x": float(ev["exTop1_80x"]),
            "mdd120%": float(ev["mdd_120%"]),
            "dew_avg120%": float(ev["dew_avg120%"]),
            "dew_nav120x": float(ev["dew_nav_120x"]),
            "ex300_120pp": float(ev["ex300_120_pp"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(OUT_DIR / "_cache_w3_20cm_gates.pkl", "rb"))
    df_l4, df_l2, df_l1 = pack["df_l4"], pack["df_l2"], pack["df_l1"]
    all_dts = pack["all_dts"]
    c3_ret = pickle.load(open(p3.S6_CACHE, "rb"))["c3_ret"]
    cal_set = set(all_dts)
    d20, _, _, _, _ = build_d20_and_risk_5y()

    df_f061 = _run_l4_f061_anatomy(df_l4)
    df_f061.to_csv(OUT_DIR / "w3_f061_nonmargin_anatomy.csv", index=False)

    all_rows = []
    all_rows.extend(_run_l4_ablation(df_l4, all_dts, c3_ret))
    all_rows.extend(_run_l2_ablation(df_l2, all_dts, c3_ret, d20, cal_set))
    all_rows.extend(_run_l1_ablation(df_l1, all_dts, c3_ret))
    df_res = _add_bh_fdr(pd.DataFrame(all_rows))
    df_res.to_csv(OUT_DIR / "w3_single_leg_gate_ablation.csv", index=False)

    df_duli = _run_duli20_h2_ablation(pack["duli20_h2_opt"], all_dts, c3_ret)
    df_duli.to_csv(OUT_DIR / "w3_duli20cm_gate_ablation.csv", index=False)
    print(f"[Step2 DONE in {time.time()-t0:.1f}s] f061_rows={len(df_f061)}, single_leg_rows={len(df_res)}, duli20_rows={len(df_duli)}", flush=True)


if __name__ == "__main__":
    main()
