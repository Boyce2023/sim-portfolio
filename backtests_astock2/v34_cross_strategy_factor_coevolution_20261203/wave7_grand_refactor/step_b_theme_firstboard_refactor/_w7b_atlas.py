#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_atlas.py — 250+ Unique PIT Factor Atlas & IS Structure Slicing across Mode A (H3/H4/H5) & Mode B (H4/H5/H10)."""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _w7b_common import gcol

assert "yfinance" not in sys.modules, "D12 VIOLATION"

EXCL_COLS = {
    "sig_date", "code6", "sig_ti", "j", "ticker", "t1_date", "t2_date",
    "t1_buyable_open", "t2_buyable_open", "t1_eod_ok", "name", "mkt",
    "best_sub_id", "best_sub_k", "sw2_name", "sw2_id", "kpl_best_plate", "zt_plate",
    "open", "high", "low", "close", "pre_close", "mkt_amt_yi", "float_mv_yi", "real_free_mcap_yi",
    "amt_yi", "amt_20d_mean", "amt_3d_mean", "prev_amt_yi", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
    "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_north_net_yi", "lhb_inst_3d_sum", "lhb_inst_10d_sum",
    "lhb_youzi_3d_sum", "rzye_yi", "rzmre_yi", "rzjme_yi", "t2_sw2_amt", "t2_bsub_amt",
    "t2_bsub_lhb_net", "t2_sw2_lhb_net", "t2_dual_lhb_net",
}


def _dim_of(col: str) -> str:
    if any(k in col for k in ("cold_ign", "dormant", "zt1_prev", "t4_jump", "amt_sh_vs_20d")):
        return "01_Theme_ColdStart"
    if col.startswith("kpl_") or "intra_kpl_" in col:
        return "02_KPL_Dynamic_Theme"
    if col.startswith(("intra_sub_", "intra_sw2_", "sub_zt", "sub_fb", "sub_max", "sub_20", "sub_yi", "sw2_zt", "sw2_fb", "sw2_max", "stk_seal", "stk_first_seal", "stk_clean", "zt_open", "zt_rsn")):
        return "03_IntraTheme_Dominance"
    if col.startswith("pol_"):
        return "04_Policy_SuperAmplifier"
    if col.startswith(("t2_scis", "t2_la_scis")):
        return "05_SubVsSW2_Scissors"
    if col.startswith(("t2_bcn", "t2_thm_inst", "stk_lhb", "lhb_", "top50_", "fund_", "stk_rz", "t1_rz")):
        return "06_Inst_Beacon_Chip"
    if col.startswith(("stk_rep", "stk_first", "ind_rep", "biz_", "ir_qa", "ih_", "comm_")):
        return "07_Research_Biz_Heat"
    if col.startswith(("t2_bsub_", "t2_sw2_", "t2_dual_", "t2_max_", "t2_any_", "t2_q1", "t2_la_")):
        return "08_Table2_Mainline"
    if col.startswith(("t1_", "t2_op")):
        return "09_Entry_Auction_Peer"
    if col.startswith("ix_"):
        return "10_Synergy_Interactions"
    if col.startswith(("mkt_", "c300_", "reg_", "t2_mkt", "t2_la_mkt")):
        return "11_Market_Regime"
    return "12_Stock_Tech_Base"


def _ic_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 80:
        return 0.0, 0.0, n
    xv, yv = x[m], y[m]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return 0.0, 0.0, n
    r = float(spearmanr(xv, yv).statistic)
    if not np.isfinite(r):
        return 0.0, 0.0, n
    t = r * np.sqrt((n - 2.0) / max(1e-6, 1.0 - r * r))
    return round(r, 4), round(float(t), 2), n


def _spread_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 150 or np.std(x[m]) < 1e-12:
        return 0.0, 0.0
    xv, yv = x[m], y[m]
    try:
        q20, q40, q60, q80 = np.nanpercentile(xv, [20, 40, 60, 80])
    except Exception:
        return 0.0, 0.0
    bot = yv[xv <= q20]
    mid = yv[(xv >= q40) & (xv <= q60)]
    top = yv[xv >= q80]
    if len(bot) < 15 or len(top) < 15:
        return 0.0, 0.0
    sp_bps = (float(top.mean()) - float(bot.mean())) * 1e4
    mid_sw = (float(mid.mean()) - 0.5 * (float(top.mean()) + float(bot.mean()))) * 1e4 if len(mid) >= 15 else 0.0
    return round(sp_bps, 1), round(mid_sw, 1)


def build_is_factor_atlas(
    df_is: pd.DataFrame,
    rA3: np.ndarray, rA4: np.ndarray, rA5: np.ndarray,
    rB4: np.ndarray, rB5: np.ndarray, rB10: np.ndarray,
) -> pd.DataFrame:
    b20 = gcol(df_is, "is_20cm") > 0.5
    b10 = ~b20
    bull = gcol(df_is, "c300_ret_20d") > 0.0
    bear = ~bull

    rows = []
    for col in df_is.columns:
        if col in EXCL_COLS or col.startswith("fwd_"):
            continue
        if not (pd.api.types.is_numeric_dtype(df_is[col]) or df_is[col].dtype == bool):
            continue
        xv = pd.to_numeric(df_is[col], errors="coerce").to_numpy(np.float64)
        if np.isfinite(xv).sum() < 200 or np.nanstd(xv) < 1e-12:
            continue
        ic_a3, t_a3, n_a = _ic_stats(xv, rA3)
        ic_a4, t_a4, _ = _ic_stats(xv, rA4)
        ic_a5, _, _ = _ic_stats(xv, rA5)
        ic_b4, _, _ = _ic_stats(xv, rB4)
        ic_b5, t_b5, _ = _ic_stats(xv, rB5)
        ic_b10, _, _ = _ic_stats(xv, rB10)
        ic_a10_v, _, _ = _ic_stats(xv[b10], rA4[b10])
        ic_a20_v, _, _ = _ic_stats(xv[b20], rA4[b20])
        ic_b10_v, _, _ = _ic_stats(xv[b10], rB5[b10])
        ic_b20_v, _, _ = _ic_stats(xv[b20], rB5[b20])
        ic_bull, _, _ = _ic_stats(xv[bull], rA4[bull])
        ic_bear, _, _ = _ic_stats(xv[bear], rA4[bear])
        sp_a, mid_a = _spread_stats(xv, rA4)
        sp_b, mid_b = _spread_stats(xv, rB5)
        rows.append({
            "factor": col, "dim": _dim_of(col), "n_valid": n_a,
            "ic_A3": ic_a3, "ic_A4": ic_a4, "t_A4": t_a4, "ic_A5": ic_a5,
            "ic_B4": ic_b4, "ic_B5": ic_b5, "t_B5": t_b5, "ic_B10": ic_b10,
            "is_ic": ic_a4 if abs(t_a4) >= abs(t_b5) else ic_b5,
            "best_abs_t": max(abs(t_a4), abs(t_b5)),
            "ic_A4_10cm": ic_a10_v, "ic_A4_20cm": ic_a20_v,
            "ic_B5_10cm": ic_b10_v, "ic_B5_20cm": ic_b20_v,
            "ic_A4_bull": ic_bull, "ic_A4_bear": ic_bear,
            "sp_A4_bps": sp_a, "mid_A4_bps": mid_a, "sp_B5_bps": sp_b, "mid_B5_bps": mid_b,
        })
    return pd.DataFrame(rows).sort_values("best_abs_t", ascending=False).reset_index(drop=True)


def run_is_structure_slicing(df_is: pd.DataFrame, top_factors: list[str], ret_arr: np.ndarray) -> pd.DataFrame:
    b20 = gcol(df_is, "is_20cm") > 0.5
    bull = gcol(df_is, "c300_ret_20d") > 0.0
    small_rfm = gcol(df_is, "stk_real_fmv_mkt_ratio") <= np.nanmedian(gcol(df_is, "stk_real_fmv_mkt_ratio"))
    cold_t = np.maximum(gcol(df_is, "t2_bsub_cold_ign"), gcol(df_is, "kpl_best_cold_ign")) >= 2.0
    pol_a = gcol(df_is, "pol_super_amp") >= 1.5
    slices = [
        ("BOARD_10cm", ~b20), ("BOARD_20cm", b20),
        ("REGIME_Bull", bull), ("REGIME_Bear", ~bull),
        ("CAP_SmallRel", small_rfm), ("CAP_BigRel", ~small_rfm),
        ("THEME_ColdIgn", cold_t), ("THEME_NonCold", ~cold_t),
        ("POL_AmpOn", pol_a), ("POL_AmpOff", ~pol_a),
    ]
    rows = []
    for col in top_factors:
        if col not in df_is.columns:
            continue
        xv = gcol(df_is, col, np.nan)
        for snm, mk in slices:
            ic, t, n = _ic_stats(xv[mk], ret_arr[mk])
            rows.append({"factor": col, "slice": snm, "n": n, "ic": ic, "t_stat": t})
    return pd.DataFrame(rows)
