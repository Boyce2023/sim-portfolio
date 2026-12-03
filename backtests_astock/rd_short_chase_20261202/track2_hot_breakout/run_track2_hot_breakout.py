#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Track 2: 大热期间真突破追高与熔断空窗期加速策略 5 年全量回测与多因子发掘 (2021-01-01..2026-11-30)
严格 PIT / 含退市股 / 前复权算新高均线 / 跌停顺延 / 30-50-100-120bps 滑点 / IS vs OOS vs OOS_ex924 vs 2025-2026
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import _t2_data as t2d
import _t2_eval as t2e

FACTORS_30 = [
    "pos180", "brk_period", "amtr20", "volr20", "clv", "upsh1", "high_vol_upper_neg",
    "r1_t", "r5_pre", "r20_pre", "rs60_csi300",
    "sw2_r20", "sw2_r5", "sw2_rk20", "sw2_amt_share_z60", "sw2_zt_peers", "sw2_big_peers",
    "kpl_best_rank", "kpl_in_top8", "double_hot_trap",
    "intra_sw2_r20_pct", "intra_sw2_r5_pct",
    "float_mv_yi", "real_free_mcap", "amt20_yi", "turn_1d", "zt_cnt_60",
    "hr10_pit", "has_tox_reg", "has_tox_90d", "has_reg_10d",
    "mkt_amtr20", "mkt_zt10_cnt", "mkt_zt20_cnt", "mkt_nuke_cnt", "mkt_zt_prem", "mkt_broken_rate",
    "op_ret_t1", "margin_rzjme_ratio", "fund_hold_pct", "fund_cnt_qoq",
]


def eval_mask(
    env: dict[str, Any],
    mask: np.ndarray,
    exit_mode: str = "H2_CLOSE",
    rank_mat: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0_arr, j_arr = np.nonzero(mask)
    if len(t0_arr) == 0:
        return pd.DataFrame(), {"empty": True, "raw_n": 0}
    df = t2e.simulate_exits(env, t0_arr, j_arr, mode=exit_mode)
    if df.empty:
        return df, {"empty": True, "raw_n": 0}
    if rank_mat is not None:
        df["rank_score"] = rank_mat[df["t0"].to_numpy(int), df["t0"].to_numpy(int) * 0 + np.array([env["_t2j"][t] for t in df["ticker"]], dtype=int)]
    else:
        t0_i = df["t0"].to_numpy(int)
        j_i = np.array([env["_t2j"][t] for t in df["ticker"]], dtype=int)
        # Default ranking: intra_sw2_r20_pct + clv
        rk = np.nan_to_num(env["intra_sw2_r20_pct"][t0_i, j_i], nan=0.5) + np.nan_to_num(env["clv"][t0_i, j_i], nan=0.5)
        df["rank_score"] = rk
    res = t2e.eval_d15_full(env, df, rank_col="rank_score")
    return df, res


def attach_factors(env: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    t0_i = df["t0"].to_numpy(int)
    t1_i = df["t1"].to_numpy(int)
    j_i = np.array([env["_t2j"][t] for t in df["ticker"]], dtype=int)
    out = df.copy()
    out["is_20cm"] = env["is_20cm"][j_i].astype(int)
    out["pos180"] = env["pos180"][t0_i, j_i]
    ac_t0 = env["adj_close"][t0_i, j_i]
    brk_p = np.zeros(len(t0_i), dtype=np.int16)
    brk_p[ac_t0 > env["pre_hi20"][t0_i, j_i]] = 20
    brk_p[ac_t0 > env["pre_hi60"][t0_i, j_i]] = 60
    brk_p[ac_t0 > env["pre_hi120"][t0_i, j_i]] = 120
    out["brk_period"] = brk_p
    out["amtr20"] = env["amtr20"][t0_i, j_i]
    out["volr20"] = env["volr20"][t0_i, j_i]
    out["clv"] = env["clv"][t0_i, j_i]
    out["upsh1"] = env["upsh1"][t0_i, j_i]
    out["r1_t"] = env["r1"][t0_i, j_i]
    out["r5_pre"] = env["r5_pre"][t0_i, j_i]
    out["r20_pre"] = env["r20_pre"][t0_i, j_i]
    out["rs60_csi300"] = env["r60"][t0_i, j_i] - env["csi300_r60"][t0_i]
    out["high_vol_upper_neg"] = (
        (out["pos180"] >= 0.70) & (out["amtr20"] >= 2.2) & (out["upsh1"] >= 0.35) & (out["r1_t"] < 0)
    ).astype(int)
    out["sw2_r20"] = env["sw2_r20"][t0_i, j_i]
    out["sw2_r5"] = env["sw2_r5"][t0_i, j_i]
    out["sw2_rk20"] = env["sw2_rk20"][t0_i, j_i]
    out["sw2_amt_share_z60"] = env["sw2_amt_share_z60"][t0_i, j_i]
    out["sw2_zt_peers"] = env["sw2_zt_peers"][t0_i, j_i]
    out["sw2_big_peers"] = env["sw2_big_peers"][t0_i, j_i]
    out["kpl_best_rank"] = env["kpl_best_rank"][t0_i, j_i]
    out["kpl_plate_cnt"] = env["kpl_plate_cnt"][t0_i, j_i]
    out["kpl_in_top8"] = (out["kpl_best_rank"] <= 8).astype(int)
    out["double_hot_trap"] = ((out["sw2_rk20"] <= 15) & (out["kpl_best_rank"] <= 8)).astype(int)
    out["intra_sw2_r20_pct"] = env["intra_sw2_r20_pct"][t0_i, j_i]
    out["intra_sw2_r5_pct"] = env["intra_sw2_r5_pct"][t0_i, j_i]
    out["float_mv_yi"] = env["float_mv_yi"][t0_i, j_i]
    out["real_free_mcap"] = env["real_free_mcap"][t0_i, j_i]
    out["amt20_yi"] = env["amt20_yi"][t0_i, j_i]
    out["turn_1d"] = env["turn"][t0_i, j_i]
    out["zt_cnt_60"] = env["zt_cnt_60"][t0_i, j_i]
    out["hr10_pit"] = env["hr10_pit"][t0_i, j_i]
    out["has_tox_reg"] = env["has_tox_reg"][t0_i, j_i].astype(int)
    out["has_tox_90d"] = env["has_tox_90d"][t0_i, j_i].astype(int)
    out["has_reg_10d"] = env["has_reg_10d"][t0_i, j_i].astype(int)
    out["mkt_amtr20"] = env["mkt_amtr20"][t0_i]
    out["mkt_zt10_cnt"] = env["mkt_zt10_cnt"][t0_i]
    out["mkt_zt20_cnt"] = env["mkt_zt20_cnt"][t0_i]
    out["mkt_nuke_cnt"] = env["mkt_nuke_cnt"][t0_i]
    out["mkt_zt_prem"] = env["mkt_zt_prem"][t0_i]
    out["mkt_broken_rate"] = env["mkt_broken_rate"][t0_i]
    out["op_ret_t1"] = env["op_ret"][t1_i, j_i]
    out["margin_rzjme_ratio"] = env["margin_rzjme_ratio"][t0_i, j_i]
    out["fund_hold_pct"] = env["fund_hold_pct"][t0_i, j_i]
    out["fund_cnt_qoq"] = env["fund_cnt_qoq"][t0_i, j_i]
    out["net_030"] = (1.0 + out["gross_ret"]) * (1.0 - 0.0030) - 1.0
    out["net_100"] = (1.0 + out["gross_ret"]) * (1.0 - 0.0100) - 1.0
    return out


def build_base_masks(env: dict[str, Any]) -> dict[str, Any]:
    T, N = env["T"], env["N"]
    dates = env["dates"]
    # Signal day t0 -> buy day t1 = t0+1 must lie in 2021-01-01..2026-11-30
    eval_t0 = np.zeros((T, N), dtype=bool)
    for t0 in range(10, T - 2):
        bdt = str(dates[t0 + 1])
        if "2021-01-01" <= bdt <= "2026-11-30":
            eval_t0[t0, :] = True

    ht = env["has_trade"]
    isst = env["is_st"]
    dl = env["days_listed"]
    cr = env["close_raw"]
    op_ret = env["op_ret"]
    lim = env["lim_mat"]
    one_zt = env["one_zt"]
    one_dt = env["one_dt"]

    base_t0 = eval_t0 & ht & (~isst) & (dl >= 20) & (cr >= 2.0)
    # T+1 buyable at open
    buy_t1 = np.zeros((T, N), dtype=bool)
    buy_t1[:-1] = (
        ht[1:] & (~isst[1:]) & (~one_zt[1:]) & (~one_dt[1:])
        & np.isfinite(op_ret[1:]) & (op_ret[1:] < lim[1:] - 0.003)
        & np.isfinite(env["adj_open"][1:]) & (env["adj_open"][1:] > 0)
    )
    elig = base_t0 & buy_t1
    op_t1 = np.vstack([op_ret[1:], np.full((1, N), np.nan, np.float32)])
    open_win_a = (op_t1 >= -0.02) & (op_t1 <= 0.05)

    # Prior 3-day stats strictly before T
    r1 = env["r1"]
    r1_m1 = np.vstack([np.full((1, N), np.nan, np.float32), r1[:-1]])
    r1_m2 = np.vstack([np.full((2, N), np.nan, np.float32), r1[:-2]])
    r1_m3 = np.vstack([np.full((3, N), np.nan, np.float32), r1[:-3]])
    ac = env["adj_close"]
    ma5 = env["ma5"]
    ma20 = env["ma20"]
    ac_m1 = np.vstack([np.full((1, N), np.nan, np.float32), ac[:-1]])
    ma5_m1 = np.vstack([np.full((1, N), np.nan, np.float32), ma5[:-1]])
    ma20_m1 = np.vstack([np.full((1, N), np.nan, np.float32), ma20[:-1]])
    zt_m1 = np.vstack([np.zeros((1, N), dtype=bool), env["zt_exact"][:-1]])
    zt_5d_pre = t2d.roll_sum_2d(zt_m1.astype(np.float32), 5)

    is10 = env["is_10cm"][None, :]
    is20 = env["is_20cm"][None, :]
    hot_sector_or_mkt = (env["mkt_amtr20"][:, None] >= 1.05) | (env["sw2_rk20"] <= 30) | (env["kpl_plate_cnt"] >= 1)

    # Prototype A: Platform breakout (20/60/120d) + volr20 in [1.5, 3.5] + CLV >= 0.75 + hot sector/mkt + [-2%, +5%]
    brk20 = ac > env["pre_hi20"]
    brk60 = ac > env["pre_hi60"]
    brk120 = ac > env["pre_hi120"]
    vol_band = (env["volr20"] >= 1.5) & (env["volr20"] <= 3.5)
    strong_clv = env["clv"] >= 0.75

    # Prototype B: Steady 3d climb + first acceleration big candle + mid-cap amt20 >= 3亿
    steady_pre = (r1_m1 > -0.035) & (r1_m2 > -0.035) & (r1_m3 > -0.035) & (ac_m1 >= ma5_m1 * 0.98) & (ma5_m1 >= ma20_m1 * 0.98)
    first_acc10 = is10 & steady_pre & (np.fmax(np.fmax(r1_m1, r1_m2), r1_m3) < 0.05) & (r1 >= 0.06) & (~env["one_zt"]) & (env["amtr20"] >= 1.5) & (env["clv"] >= 0.65)
    first_acc20 = is20 & steady_pre & (np.fmax(np.fmax(r1_m1, r1_m2), r1_m3) < 0.08) & (r1 >= 0.10) & (~env["one_zt"]) & (env["amtr20"] >= 1.5) & (env["clv"] >= 0.65)
    mid_liq = env["amt20_yi"] >= 3.0

    # Prototype C: Hot Regime (20cm_zt>=16 | 10cm_zt>=80 | vol accel)
    hot_20zt16 = (env["mkt_zt20_cnt"] >= 16)[:, None]
    hot_10zt80 = (env["mkt_zt10_cnt"] >= 80)[:, None]
    hot_vol = ((env["mkt_amtr20"] >= 1.25) & (env["mkt_up_ratio"] >= 0.60))[:, None]
    hot_union = hot_20zt16 | hot_10zt80 | hot_vol

    c1_20_first_zt = elig & hot_union & is20 & env["zt_exact"] & (~env["one_zt"]) & (zt_5d_pre == 0) & (op_t1 >= 0.01) & (op_t1 <= 0.07)
    c2_20_big_mom = elig & hot_union & is20 & (r1 >= 0.10) & (env["clv"] >= 0.70) & (env["amtr20"] >= 1.5) & (op_t1 >= -0.01) & (op_t1 <= 0.06)
    c3_cap_brk_10 = elig & hot_union & is10 & (env["amt20_yi"] >= 5.0) & ((env["sw2_rk20"] <= 20) | (env["kpl_best_rank"] <= 10)) & brk60 & (env["amtr20"] >= 1.4) & (env["clv"] >= 0.65) & open_win_a
    c3_cap_brk_20 = elig & hot_union & is20 & (env["amt20_yi"] >= 5.0) & ((env["sw2_rk20"] <= 20) | (env["kpl_best_rank"] <= 10)) & brk60 & (env["amtr20"] >= 1.4) & (env["clv"] >= 0.65) & open_win_a
    c4_10_front_zt = elig & hot_union & is10 & env["zt_exact"] & (~env["one_zt"]) & ((env["kpl_best_rank"] <= 8) | (env["sw2_zt_peers"] >= 2)) & (op_t1 >= 0.01) & (op_t1 <= 0.06)

    # Prototype D: Poison / Trap Control Groups
    d1_double_hot = elig & (env["sw2_rk20"] <= 15) & (env["kpl_best_rank"] <= 8) & ((r1 >= 0.05) | brk60) & (op_t1 >= -0.02) & (op_t1 <= 0.06)
    d1b_double_hot_hi = d1_double_hot & (env["pos180"] > 0.92)
    d2_crowd_pos92 = elig & brk60 & vol_band & strong_clv & (env["pos180"] > 0.92) & open_win_a
    d2_ref_sweet = elig & brk60 & vol_band & strong_clv & (env["pos180"] >= 0.55) & (env["pos180"] <= 0.88) & open_win_a
    d3_blind_zt10 = elig & is10 & env["zt_exact"] & (~env["one_zt"])
    d3_blind_zt20 = elig & is20 & env["zt_exact"] & (~env["one_zt"])
    d4_turn30 = elig & (r1 >= 0.05) & (env["turn"] > 0.30)
    d5_isolated_brk = elig & brk60 & vol_band & strong_clv & (env["sw2_zt_peers"] == 0) & (env["sw2_big_peers"] <= 1) & (env["kpl_plate_cnt"] == 0) & open_win_a
    d6_low_liq_brk = elig & brk60 & ((env["amt20_yi"] < 0.8) | (env["float_mv_yi"] < 15.0)) & open_win_a
    d7_hi_vol_upsh = elig & (env["pos180"] >= 0.70) & (env["amtr20"] >= 2.2) & (env["upsh1"] >= 0.35) & (r1 < 0)

    # Unified factor-mining candidate pools (clean momentum breakout/accel universe, separated 10cm vs 20cm)
    pool_10 = elig & is10 & ((brk20 & (env["volr20"] >= 1.3) & (env["clv"] >= 0.65)) | (r1 >= 0.055)) & (op_t1 >= -0.03) & (op_t1 <= 0.07)
    pool_20 = elig & is20 & ((brk20 & (env["volr20"] >= 1.3) & (env["clv"] >= 0.65)) | (r1 >= 0.08)) & (op_t1 >= -0.03) & (op_t1 <= 0.08)

    return {
        "elig": elig, "op_t1": op_t1, "open_win_a": open_win_a,
        "hot_20zt16": hot_20zt16, "hot_10zt80": hot_10zt80, "hot_union": hot_union,
        # Proto A variants
        "A_10_brk20": elig & is10 & brk20 & vol_band & strong_clv & hot_sector_or_mkt & open_win_a,
        "A_10_brk60": elig & is10 & brk60 & vol_band & strong_clv & hot_sector_or_mkt & open_win_a,
        "A_10_brk120": elig & is10 & brk120 & vol_band & strong_clv & hot_sector_or_mkt & open_win_a,
        "A_20_brk20": elig & is20 & brk20 & vol_band & strong_clv & hot_sector_or_mkt & open_win_a,
        "A_20_brk60": elig & is20 & brk60 & vol_band & strong_clv & hot_sector_or_mkt & open_win_a,
        "A_20_brk120": elig & is20 & brk120 & vol_band & strong_clv & hot_sector_or_mkt & open_win_a,
        # Proto B variants
        "B_10_midcap": elig & first_acc10 & mid_liq & open_win_a,
        "B_10_allcap": elig & first_acc10 & open_win_a,
        "B_20_midcap": elig & first_acc20 & mid_liq & open_win_a,
        "B_20_allcap": elig & first_acc20 & open_win_a,
        # Proto C variants
        "C1_20_first_zt": c1_20_first_zt,
        "C1_20_first_zt_2to8": elig & hot_union & is20 & env["zt_exact"] & (~env["one_zt"]) & (zt_5d_pre == 0) & (op_t1 >= 0.02) & (op_t1 <= 0.08),
        "C1_20_first_zt_hot20only": elig & hot_20zt16 & is20 & env["zt_exact"] & (~env["one_zt"]) & (zt_5d_pre == 0) & (op_t1 >= 0.01) & (op_t1 <= 0.07),
        "C2_20_big_mom": c2_20_big_mom,
        "C3_cap_brk_10": c3_cap_brk_10,
        "C3_cap_brk_20": c3_cap_brk_20,
        "C4_10_front_zt": c4_10_front_zt,
        # Proto D traps
        "D1_double_hot": d1_double_hot,
        "D1b_double_hot_hi": d1b_double_hot_hi,
        "D2_crowd_pos92": d2_crowd_pos92,
        "D2_ref_sweet": d2_ref_sweet,
        "D3_blind_zt10": d3_blind_zt10,
        "D3_blind_zt20": d3_blind_zt20,
        "D4_turn30": d4_turn30,
        "D5_isolated_brk": d5_isolated_brk,
        "D6_low_liq_brk": d6_low_liq_brk,
        "D7_hi_vol_upsh": d7_hi_vol_upsh,
        # Factor mining pools
        "POOL_10": pool_10,
        "POOL_20": pool_20,
    }


def stratified_table(df: pd.DataFrame, col: str, bins: list[tuple[str, Any]], cost_bps: int = 30) -> list[dict[str, Any]]:
    rows = []
    c_frac = cost_bps / 10000.0
    m_is = (df["buy_date"] >= "2021-01-01") & (df["buy_date"] <= "2023-12-31")
    m_oos = (df["buy_date"] >= "2024-01-01") & (df["buy_date"] <= "2026-11-30")
    m_ex = m_oos & (~((df["buy_date"] >= t2e.EX924_START) & (df["buy_date"] <= t2e.EX924_END)))
    m_25 = (df["buy_date"] >= "2025-01-01") & (df["buy_date"] <= "2026-11-30")
    for label, cond_fn in bins:
        m = cond_fn(df)
        sub = df[m]
        if sub.empty:
            rows.append({"bucket": label, "n": 0})
            continue
        net = (1.0 + sub["gross_ret"].to_numpy(float)) * (1.0 - c_frac) - 1.0
        ex_csi = net - sub["csi_ret"].to_numpy(float)
        def _m(mask):
            s = df[m & mask]
            if s.empty:
                return None, 0
            rn = (1.0 + s["gross_ret"].to_numpy(float)) * (1.0 - c_frac) - 1.0
            return round(float(rn.mean() * 100.0), 2), int(len(s))
        is_m, is_n = _m(m_is)
        ex_m, ex_n = _m(m_ex)
        y25_m, y25_n = _m(m_25)
        rows.append({
            "bucket": label,
            "n": int(len(sub)),
            "gross_mean": round(float(sub["gross_ret"].mean() * 100.0), 2),
            "mfe_mean": round(float(sub["mfe_ret"].mean() * 100.0), 2),
            "net_mean": round(float(net.mean() * 100.0), 2),
            "wr": round(float((net > 0).mean() * 100.0), 2),
            "excess_csi": round(float(ex_csi.mean() * 100.0), 2),
            "is_net": is_m, "is_n": is_n,
            "oos_ex924_net": ex_m, "oos_ex924_n": ex_n,
            "y25_26_net": y25_m, "y25_26_n": y25_n,
        })
    return rows


def run_structural_audits(pool_df: pd.DataFrame, label: str) -> dict[str, Any]:
    audits: dict[str, Any] = {}
    # 1. 2x2 Orthogonal Axis: Sector Mainline (sw2_rk20 <= 30) vs Intra-Sector Leader (intra_sw2_r20_pct >= 0.85)
    audits["ortho_2x2_axis"] = stratified_table(pool_df, "ortho", [
        ("Mainline_Top30 & IntraLeader>=0.85", lambda d: (d["sw2_rk20"] <= 30) & (d["intra_sw2_r20_pct"] >= 0.85)),
        ("Mainline_Top30 & IntraLag<0.85", lambda d: (d["sw2_rk20"] <= 30) & (d["intra_sw2_r20_pct"] < 0.85)),
        ("NonMainline>30 & IntraLeader>=0.85", lambda d: (d["sw2_rk20"] > 30) & (d["intra_sw2_r20_pct"] >= 0.85)),
        ("NonMainline>30 & IntraLag<0.85", lambda d: (d["sw2_rk20"] > 30) & (d["intra_sw2_r20_pct"] < 0.85)),
    ])
    # 2. Double-hot vs Mainline Sweet Spot
    audits["double_hot_vs_sweet"] = stratified_table(pool_df, "hot", [
        ("DoubleHot(SW2_Top15 & KPL_Top8)", lambda d: d["double_hot_trap"] == 1),
        ("DoubleHot & pos180>0.92", lambda d: (d["double_hot_trap"] == 1) & (d["pos180"] > 0.92)),
        ("SW2_Top15_Only (Not KPL_Top8)", lambda d: (d["sw2_rk20"] <= 15) & (d["kpl_in_top8"] == 0)),
        ("KPL_Top8_Only (Not SW2_Top15)", lambda d: (d["sw2_rk20"] > 15) & (d["kpl_in_top8"] == 1)),
        ("SweetSpot_Mainline_pos[0.55,0.88]", lambda d: (d["sw2_rk20"] <= 30) & (d["pos180"] >= 0.55) & (d["pos180"] <= 0.88) & (d["double_hot_trap"] == 0)),
    ])
    # 3. pos180 ladder vs r20_pre ladder (verifying why blanket r20/r5 penalty hurts leaders while pos180>0.92 hurts)
    audits["pos180_ladder"] = stratified_table(pool_df, "pos180", [
        ("pos180 < 0.55", lambda d: d["pos180"] < 0.55),
        ("pos180 [0.55, 0.75)", lambda d: (d["pos180"] >= 0.55) & (d["pos180"] < 0.75)),
        ("pos180 [0.75, 0.88]", lambda d: (d["pos180"] >= 0.75) & (d["pos180"] <= 0.88)),
        ("pos180 (0.88, 0.92]", lambda d: (d["pos180"] > 0.88) & (d["pos180"] <= 0.92)),
        ("pos180 > 0.92", lambda d: d["pos180"] > 0.92),
    ])
    audits["r20_pre_ladder"] = stratified_table(pool_df, "r20_pre", [
        ("r20_pre < 0%", lambda d: d["r20_pre"] < 0.0),
        ("r20_pre [0%, 15%)", lambda d: (d["r20_pre"] >= 0.0) & (d["r20_pre"] < 0.15)),
        ("r20_pre [15%, 35%)", lambda d: (d["r20_pre"] >= 0.15) & (d["r20_pre"] < 0.35)),
        ("r20_pre >= 35%", lambda d: d["r20_pre"] >= 0.35),
    ])
    # 4. Sector Teammate Resonance (Isolated vs Pioneer/Assist)
    audits["teammate_resonance"] = stratified_table(pool_df, "peers", [
        ("Isolated (zt=0 & big<=1 & noKPL)", lambda d: (d["sw2_zt_peers"] == 0) & (d["sw2_big_peers"] <= 1) & (d["kpl_plate_cnt"] == 0)),
        ("Moderate (zt=0 & big>=2)", lambda d: (d["sw2_zt_peers"] == 0) & (d["sw2_big_peers"] >= 2)),
        ("Strong_ZT_Peers (zt>=1)", lambda d: d["sw2_zt_peers"] >= 1),
        ("Strong_ZT_Peers (zt>=2 & big>=4)", lambda d: (d["sw2_zt_peers"] >= 2) & (d["sw2_big_peers"] >= 4)),
    ])
    # 5. Relay Ecology Gate (nuke, zt_prem, zt20, broken_rate)
    audits["relay_ecology"] = stratified_table(pool_df, "eco", [
        ("LowNuke<=10 & ZT_Prem>1.5%", lambda d: (d["mkt_nuke_cnt"] <= 10) & (d["mkt_zt_prem"] > 0.015)),
        ("Normal_Eco (Nuke<=25 & Prem>0)", lambda d: (d["mkt_nuke_cnt"] <= 25) & (d["mkt_zt_prem"] > 0.0)),
        ("Decay_Eco (Nuke>25 or Prem<0)", lambda d: (d["mkt_nuke_cnt"] > 25) | (d["mkt_zt_prem"] < 0.0)),
        ("Hot_20ZT>=16", lambda d: d["mkt_zt20_cnt"] >= 16),
        ("Hot_10ZT>=80", lambda d: d["mkt_zt10_cnt"] >= 80),
    ])
    # 6. Chip Skeleton, Headroom & Tox/Reg
    audits["chip_headroom_tox"] = stratified_table(pool_df, "chip", [
        ("RealFreeMcap [15,80] & Turn<=15%", lambda d: (d["real_free_mcap"] >= 15) & (d["real_free_mcap"] <= 80) & (d["turn_1d"] <= 0.15)),
        ("HighTurn > 25%", lambda d: d["turn_1d"] > 0.25),
        ("SmallIlliquid (amt20<0.8 | fmv<15)", lambda d: (d["amt20_yi"] < 0.8) | (d["float_mv_yi"] < 15.0)),
        ("TightHeadroom (hr10<0.20)", lambda d: d["hr10_pit"] < 0.20),
        ("SafeHeadroom (hr10>=0.35)", lambda d: d["hr10_pit"] >= 0.35),
        ("PoisonPill_or_Reg (tox90|reg10)", lambda d: (d["has_tox_90d"] == 1) | (d["has_reg_10d"] == 1)),
        ("Clean_NoToxReg", lambda d: (d["has_tox_90d"] == 0) & (d["has_reg_10d"] == 0)),
        ("HiVolUpperNeg_KillSwitch", lambda d: d["high_vol_upper_neg"] == 1),
    ])
    # 7. T+1 Open Gap Ladder
    audits["open_gap_ladder"] = stratified_table(pool_df, "gap", [
        ("Gap [-3%, -1%)", lambda d: (d["op_ret_t1"] >= -0.03) & (d["op_ret_t1"] < -0.01)),
        ("Gap [-1%, +1%)", lambda d: (d["op_ret_t1"] >= -0.01) & (d["op_ret_t1"] < 0.01)),
        ("Gap [+1%, +3%)", lambda d: (d["op_ret_t1"] >= 0.01) & (d["op_ret_t1"] < 0.03)),
        ("Gap [+3%, +5%]", lambda d: (d["op_ret_t1"] >= 0.03) & (d["op_ret_t1"] <= 0.05)),
        ("Gap > +5% (NonYizi)", lambda d: d["op_ret_t1"] > 0.05),
    ])
    return audits


def check_viability(res: dict[str, Any]) -> dict[str, Any]:
    """Check if a strategy passes ALL hard viability & anti-overfit gates."""
    gates = {}
    for w in ("IS_21_23", "OOS_24_26", "OOS_ex924", "Y25_26"):
        wr = res.get(w, {})
        c30 = wr.get("costs", {}).get("30bps", {})
        c100 = wr.get("costs", {}).get("100bps", {})
        c120 = wr.get("costs", {}).get("120bps", {})
        gates[w] = {
            "ew_days": wr.get("ew_days", 0),
            "gross_ew": wr.get("gross_mean_ew", -99.0),
            "ew_30": c30.get("ew_net_mean", -99.0),
            "ew_100": c100.get("ew_net_mean", -99.0),
            "ew_120": c120.get("ew_net_mean", -99.0),
            "ex_30": c30.get("ew_excess_mean", -99.0),
            "slot_nav_30": c30.get("slot", {}).get("nav", 1.0),
            "slot_ex3_30": c30.get("slot", {}).get("ex3_nav", 1.0),
            "slot_excess_30": c30.get("slot", {}).get("slot_excess_total", -99.0),
        }
    pass_gross = all(gates[w]["gross_ew"] >= 2.50 for w in ("IS_21_23", "OOS_ex924") if gates[w]["ew_days"] > 0)
    pass_100 = all(gates[w]["ew_100"] > 0.0 and gates[w]["ex_30"] > 0.0 for w in ("IS_21_23", "OOS_24_26", "OOS_ex924", "Y25_26"))
    pass_slot = all(gates[w]["slot_nav_30"] > 1.0 and gates[w]["slot_ex3_30"] > 1.0 and gates[w]["slot_excess_30"] > 0.0 for w in ("IS_21_23", "OOS_ex924", "Y25_26"))
    return {
        "pass_all": bool(pass_gross and pass_100 and pass_slot),
        "pass_gross_250": bool(pass_gross),
        "pass_100bps_all_windows": bool(pass_100),
        "pass_slot_all_windows": bool(pass_slot),
        "windows": gates,
    }


def search_is_calibrated_rules(
    env: dict[str, Any],
    pool_df: pd.DataFrame,
    board_label: str,
) -> list[dict[str, Any]]:
    """
    Search clean, interpretable orthogonal filter combos strictly calibrated on IS (2021-2023),
    using empirically validated positive-IC ranker (-r20_pre + hr10_pit),
    then evaluate blind on OOS_24_26, OOS_ex924, Y25_26, and 100/120bps slippage!
    """
    if pool_df.empty:
        return []
    base = pool_df.copy()
    is_mask = (base["buy_date"] >= "2021-01-01") & (base["buy_date"] <= "2023-12-31")
    clean_base = (base["has_tox_90d"] == 0) & (base["has_reg_10d"] == 0) & (base["high_vol_upper_neg"] == 0)

    axis1_opts = [
        ("SecAll", pd.Series(True, index=base.index)),
        ("NoDblHot", base["double_hot_trap"] == 0),
        ("SecTop30", base["sw2_rk20"] <= 30),
        ("SecNoDblHot30", (base["sw2_rk20"] <= 30) & (base["double_hot_trap"] == 0)),
    ]
    axis2_opts = [
        ("IntraAll", pd.Series(True, index=base.index)),
        ("Intra85", base["intra_sw2_r20_pct"] >= 0.85),
        ("Peers>=1", base["sw2_zt_peers"] >= 1),
    ]
    pos_opts = [
        ("PosAll", pd.Series(True, index=base.index)),
        ("Pre20<5", base["r20_pre"] < 0.05),
        ("PosSweet55_88", (base["pos180"] >= 0.55) & (base["pos180"] <= 0.88)),
        ("TrueBrk60", base["brk_period"] >= 60),
    ]
    chip_opts = [
        ("ChipAll", clean_base),
        ("ChipTurn20_HR20", clean_base & (base["turn_1d"] <= 0.20) & (base["hr10_pit"] >= 0.20)),
        ("ChipMidCap_Turn15", clean_base & (base["amt20_yi"] >= 3.0) & (base["turn_1d"] <= 0.15) & (base["hr10_pit"] >= 0.20)),
    ]
    eco_opts = [
        ("EcoAll", pd.Series(True, index=base.index)),
        ("EcoHealthy", (base["mkt_nuke_cnt"] <= 20) & (base["mkt_zt_prem"] > 0.0)),
        ("EcoHotUnion", (base["mkt_zt20_cnt"] >= 16) | (base["mkt_zt10_cnt"] >= 80) | (base["mkt_amtr20"] >= 1.25)),
        ("EcoHot20or10", (base["mkt_zt20_cnt"] >= 16) | (base["mkt_zt10_cnt"] >= 80)),
    ]
    gap_opts = [
        ("GapAll", pd.Series(True, index=base.index)),
        ("GapFlatMod", (base["op_ret_t1"] >= -0.02) & (base["op_ret_t1"] <= 0.03)),
        ("GapUp1_5", (base["op_ret_t1"] >= 0.01) & (base["op_ret_t1"] <= 0.05)),
    ]

    is_hits = []
    for a1_n, a1_m in axis1_opts:
        for a2_n, a2_m in axis2_opts:
            for p_n, p_m in pos_opts:
                for c_n, c_m in chip_opts:
                    for e_n, e_m in eco_opts:
                        for g_n, g_m in gap_opts:
                            m = a1_m & a2_m & p_m & c_m & e_m & g_m
                            sub_is = base[m & is_mask]
                            n_is_days = int(sub_is["buy_date"].nunique())
                            if n_is_days < 20:
                                continue
                            ew_gross_is = float(sub_is.groupby("buy_date")["gross_ret"].mean().mean() * 100.0)
                            if ew_gross_is < 0.80:
                                continue
                            ew_net30_is = float(((1.0 + sub_is["gross_ret"]) * 0.997 - 1.0).groupby(sub_is["buy_date"]).mean().mean() * 100.0)
                            is_hits.append((ew_gross_is, f"{board_label}|{a1_n}|{a2_n}|{p_n}|{c_n}|{e_n}|{g_n}", m, n_is_days, ew_net30_is))

    is_hits.sort(key=lambda x: -x[0])
    results = []
    for ew_g, name, m, n_is_d, _ in is_hits[:12]:
        sub = base[m].copy()
        sub["rank_score"] = -np.nan_to_num(sub["r20_pre"], nan=0.0) + np.nan_to_num(sub["hr10_pit"], nan=0.5)
        d15 = t2e.eval_d15_full(env, sub, rank_col="rank_score")
        viab = check_viability(d15)
        results.append({
            "name": name,
            "is_rank_gross": round(ew_g, 2),
            "is_days": n_is_d,
            "viability": viab,
            "d15": d15,
        })
    return results


def run_perturbation_check(env: dict[str, Any], pool_df: pd.DataFrame, base_spec: str) -> list[dict[str, Any]]:
    """Test +/-20% parameter neighborhood stability around a concrete specification."""
    variants = [
        ("Base: pos[0.55,0.88] intra>=0.85 sw2<=30 turn<=0.18",
         (pool_df["pos180"] >= 0.55) & (pool_df["pos180"] <= 0.88) & (pool_df["intra_sw2_r20_pct"] >= 0.85) & (pool_df["sw2_rk20"] <= 30) & (pool_df["turn_1d"] <= 0.18) & (pool_df["has_tox_90d"] == 0)),
        ("Perturb-20%: pos[0.44,0.92] intra>=0.75 sw2<=36 turn<=0.22",
         (pool_df["pos180"] >= 0.44) & (pool_df["pos180"] <= 0.92) & (pool_df["intra_sw2_r20_pct"] >= 0.75) & (pool_df["sw2_rk20"] <= 36) & (pool_df["turn_1d"] <= 0.22) & (pool_df["has_tox_90d"] == 0)),
        ("Perturb+20%: pos[0.62,0.84] intra>=0.90 sw2<=24 turn<=0.14",
         (pool_df["pos180"] >= 0.62) & (pool_df["pos180"] <= 0.84) & (pool_df["intra_sw2_r20_pct"] >= 0.90) & (pool_df["sw2_rk20"] <= 24) & (pool_df["turn_1d"] <= 0.14) & (pool_df["has_tox_90d"] == 0)),
    ]
    out = []
    for label, m in variants:
        sub = pool_df[m].copy()
        if sub.empty:
            out.append({"variant": label, "empty": True})
            continue
        sub["rank_score"] = np.nan_to_num(sub["intra_sw2_r20_pct"], nan=0.5) + np.nan_to_num(sub["clv"], nan=0.5)
        d15 = t2e.eval_d15_full(env, sub, rank_col="rank_score")
        out.append({"variant": label, "viability": check_viability(d15)})
    return out


def format_report_md(summary: dict[str, Any]) -> str:
    lines = []
    lines.append("# Track 2 研究报告：A股大热期间真突破追高与熔断空窗期加速策略（2021–2026）")
    lines.append("")
    lines.append("## 0. 核心裁决（结论先行）")
    lines.append(summary["headline_verdict"])
    lines.append("")

    # Table 1: Prototype A / B / C / D on H2_CLOSE & DYNAMIC_TREE
    lines.append("## 1. 四大追高原型 5 年全量实证对比（默认展示 `H2_CLOSE` 与 `DYNAMIC_TREE`）")
    lines.append("")
    lines.append("| 原型策略 | 离场 | 全期日均净收(30bps) | IS(21-23)净收 | OOS_ex924净收 | 25-26净收 | 全期毛期望 | 100bps净收(ex924) | 120bps净收(ex924) | 单仓净值(30bps/ex3) | 单仓MDD | 相对CSI300总超额(IS / ex924 / 25-26) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, res in summary["prototypes_main"].items():
        for emode in ("H2_CLOSE", "DYNAMIC_TREE"):
            if emode not in res:
                continue
            r = res[emode]
            if r.get("empty"):
                continue
            f5 = r["FULL_5Y"]
            v = check_viability(r)["windows"]
            c30 = f5["costs"]["30bps"]
            s_ex = f"{v['IS_21_23']['slot_excess_30']:+.1f} / {v['OOS_ex924']['slot_excess_30']:+.1f} / {v['Y25_26']['slot_excess_30']:+.1f}pp"
            lines.append(
                f"| `{name}` | `{emode}` | {c30['ew_net_mean']:+.2f}% ({f5['ew_days']}d) | "
                f"{v['IS_21_23']['ew_30']:+.2f}% ({v['IS_21_23']['ew_days']}d) | "
                f"{v['OOS_ex924']['ew_30']:+.2f}% ({v['OOS_ex924']['ew_days']}d) | "
                f"{v['Y25_26']['ew_30']:+.2f}% ({v['Y25_26']['ew_days']}d) | "
                f"{f5['gross_mean_ew']:+.2f}% | {v['OOS_ex924']['ew_100']:+.2f}% | {v['OOS_ex924']['ew_120']:+.2f}% | "
                f"{c30['slot']['nav']:.2f}x / {c30['slot']['ex3_nav']:.2f}x | {c30['slot']['mdd']:.1f}% | {s_ex} |"
            )

    lines.append("")
    lines.append("## 2. 离场方式正面单挑：固定 `H1/H2/H3/H5` vs `MA5_EXIT` vs 连板式 `DYNAMIC_TREE`")
    lines.append("")
    lines.append("| 策略底座 | 离场方式 | 全期ew净收(30bps) | OOS_ex924净收(30bps) | 25-26净收(30bps) | OOS_ex924胜率/盈亏比 | 单仓净值(全期) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for p_name, exits_d in summary["exit_head_to_head"].items():
        for emode, r in exits_d.items():
            if r.get("empty"):
                continue
            f5 = r["FULL_5Y"]["costs"]["30bps"]
            ex = r["OOS_ex924"].get("costs", {}).get("30bps", {})
            y25 = r["Y25_26"].get("costs", {}).get("30bps", {})
            lines.append(
                f"| `{p_name}` | `{emode}` | {f5['ew_net_mean']:+.2f}% | "
                f"{ex.get('ew_net_mean', 0):+.2f}% | {y25.get('ew_net_mean', 0):+.2f}% | "
                f"{ex.get('ew_wr', 0):.1f}% / {ex.get('ew_plr', 0):.2f} | {f5['slot']['nav']:.2f}x |"
            )

    lines.append("")
    lines.append("## 3. 原型 D：反面毒药对照组实证（含盘中 MFE 幻觉 vs 实盘可成交净收益）")
    lines.append("")
    lines.append("| 毒药对照组 | 全期样本(天数) | 全期盘中MFE均值 | 全期净收(30bps) | OOS_ex924净收(30bps) | 25-26净收(30bps) | 25-26胜率(ew) | 100bps全期净收 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in summary["proto_d_traps"].items():
        if r.get("empty"):
            continue
        f5 = r["FULL_5Y"]
        ex = r["OOS_ex924"].get("costs", {}).get("30bps", {})
        y25 = r["Y25_26"].get("costs", {}).get("30bps", {})
        c30 = f5["costs"]["30bps"]
        c100 = f5["costs"]["100bps"]
        lines.append(
            f"| `{name}` | {f5['raw_n']} ({f5['ew_days']}d) | {f5['mfe_mean_ew']:+.2f}% | "
            f"{c30['ew_net_mean']:+.2f}% | {ex.get('ew_net_mean', 0):+.2f}% | "
            f"{y25.get('ew_net_mean', 0):+.2f}% | {y25.get('ew_wr', 0):.1f}% | {c100['ew_net_mean']:+.2f}% |"
        )

    for b_label in ("POOL_10", "POOL_20"):
        lines.append("")
        lines.append(f"## 4.{ '1' if b_label=='POOL_10' else '2'} {b_label} 20+ PIT 正交因子全量扫描与结构交叉拆解")
        lines.append("")
        lines.append("### Top 因子 Spearman IC 与严格 IS 中位数分层价差（30bps `H2_CLOSE`）")
        lines.append("| 因子 | N | IC_all | q_FDR | IC_IS | IC_OOS | IC_ex924 | IC_25_26 | IS高低差 | ex924高低差 | 25-26高低差 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in summary["factor_scans"][b_label][:25]:
            lines.append(
                f"| `{row['factor']}` | {row['n_valid']} | {row['ic_all']:+.4f} | {row['q_fdr']:.2e} | "
                f"{row.get('ic_is', 'nan')} | {row.get('ic_oos', 'nan')} | {row.get('ic_ex924', 'nan')} | "
                f"{row.get('ic_25_26', 'nan')} | {row.get('sp_is_pct', 'nan')}% | {row.get('sp_ex924_pct', 'nan')}% | {row.get('sp_25_26_pct', 'nan')}% |"
            )
        for audit_name, tbl in summary["structural_audits"][b_label].items():
            lines.append("")
            lines.append(f"### 结构拆解：{audit_name}")
            lines.append("| 分档 | N | 毛期望 | 盘中MFE | 净收(30bps) | 胜率 | 超额CSI300 | IS净收 | ex924净收 | 25-26净收 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in tbl:
                if r.get("n", 0) == 0:
                    continue
                lines.append(
                    f"| `{r['bucket']}` | {r['n']} | {r['gross_mean']:+.2f}% | {r['mfe_mean']:+.2f}% | "
                    f"{r['net_mean']:+.2f}% | {r['wr']:.1f}% | {r['excess_csi']:+.2f}% | "
                    f"{r['is_net']}% ({r['is_n']}) | {r['oos_ex924_net']}% ({r['oos_ex924_n']}) | {r['y25_26_net']}% ({r['y25_26_n']}) |"
                )

    lines.append("")
    lines.append("## 5. 严格 IS(2021-2023) 校准组合盲测与 100–120bps 真机滑点终审")
    lines.append("")
    lines.append("| 候选规则 | IS毛期望(天数) | ex924毛期望(天数) | ex924净收(30/100/120bps) | 25-26净收(30/100bps) | ex924单仓(去前3) | 25-26单仓(去前3) | 过四门红线? |")
    lines.append("|---|---:|---:|---|---|---|---|---:|")
    for grp_k, cands in summary["is_calibrated_top"].items():
        for c in cands[:6]:
            w = c["viability"]["windows"]
            lines.append(
                f"| `{c['name']}` | {w['IS_21_23']['gross_ew']:+.2f}% ({w['IS_21_23']['ew_days']}d) | "
                f"{w['OOS_ex924']['gross_ew']:+.2f}% ({w['OOS_ex924']['ew_days']}d) | "
                f"{w['OOS_ex924']['ew_30']:+.2f}% / {w['OOS_ex924']['ew_100']:+.2f}% / {w['OOS_ex924']['ew_120']:+.2f}% | "
                f"{w['Y25_26']['ew_30']:+.2f}% / {w['Y25_26']['ew_100']:+.2f}% | "
                f"{w['OOS_ex924']['slot_nav_30']:.2f}x ({w['OOS_ex924']['slot_ex3_30']:.2f}x) | "
                f"{w['Y25_26']['slot_nav_30']:.2f}x ({w['Y25_26']['slot_ex3_30']:.2f}x) | "
                f"**{'PASS' if c['viability']['pass_all'] else 'FAIL'}** |"
            )

    lines.append("")
    lines.append("## 6. 参数邻域扰动检验（±20%）")
    lines.append("")
    for b_label, p_rows in summary["perturbations"].items():
        lines.append(f"### {b_label}")
        for pr in p_rows:
            if pr.get("empty"):
                continue
            w = pr["viability"]["windows"]
            lines.append(
                f"- `{pr['variant']}`: IS={w['IS_21_23']['ew_30']:+.2f}% ({w['IS_21_23']['ew_days']}d), "
                f"ex924={w['OOS_ex924']['ew_30']:+.2f}% ({w['OOS_ex924']['ew_days']}d), "
                f"25-26={w['Y25_26']['ew_30']:+.2f}% ({w['Y25_26']['ew_days']}d), "
                f"100bps_ex924={w['OOS_ex924']['ew_100']:+.2f}%"
            )
    return "\n".join(lines) + "\n"


def main():
    t_all = time.time()
    env = t2d.load_track2_env()
    env["_t2j"] = {str(t): j for j, t in enumerate(env["tickers"])}
    masks = build_base_masks(env)

    # 1. Main Prototypes (A, B, C) across H2_CLOSE and DYNAMIC_TREE
    proto_keys = [
        "A_10_brk20", "A_10_brk60", "A_10_brk120", "A_20_brk20", "A_20_brk60", "A_20_brk120",
        "B_10_midcap", "B_10_allcap", "B_20_midcap", "B_20_allcap",
        "C1_20_first_zt", "C1_20_first_zt_2to8", "C1_20_first_zt_hot20only",
        "C2_20_big_mom", "C3_cap_brk_10", "C3_cap_brk_20", "C4_10_front_zt",
    ]
    prototypes_main: dict[str, Any] = {}
    for pk in proto_keys:
        print(f"[Run] Prototype {pk} (cnt={int(masks[pk].sum())})...")
        prototypes_main[pk] = {}
        for emode in ("H2_CLOSE", "DYNAMIC_TREE"):
            _, res = eval_mask(env, masks[pk], exit_mode=emode)
            prototypes_main[pk][emode] = res

    # 2. Exit head-to-head across core bases
    exit_bases = ["A_10_brk60", "A_20_brk60", "B_10_midcap", "B_20_midcap", "C1_20_first_zt", "C3_cap_brk_10", "C3_cap_brk_20"]
    exit_head_to_head: dict[str, Any] = {}
    for pk in exit_bases:
        print(f"[Run] Exit comparison on {pk}...")
        exit_head_to_head[pk] = {}
        for emode in ("H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "MA5_EXIT", "DYNAMIC_TREE"):
            if emode in prototypes_main.get(pk, {}):
                exit_head_to_head[pk][emode] = prototypes_main[pk][emode]
            else:
                _, res = eval_mask(env, masks[pk], exit_mode=emode)
                exit_head_to_head[pk][emode] = res

    # 3. Prototype D poison traps (H2_CLOSE as baseline executable exit)
    trap_keys = [
        "D1_double_hot", "D1b_double_hot_hi", "D2_crowd_pos92", "D2_ref_sweet",
        "D3_blind_zt10", "D3_blind_zt20", "D4_turn30", "D5_isolated_brk",
        "D6_low_liq_brk", "D7_hi_vol_upsh",
    ]
    proto_d_traps: dict[str, Any] = {}
    for tk in trap_keys:
        print(f"[Run] Trap {tk} (cnt={int(masks[tk].sum())})...")
        _, res = eval_mask(env, masks[tk], exit_mode="H2_CLOSE")
        proto_d_traps[tk] = res

    # 4. Factor Scans & Structural Audits on POOL_10 and POOL_20 (both H2_CLOSE & DYNAMIC_TREE)
    factor_scans: dict[str, Any] = {}
    structural_audits: dict[str, Any] = {}
    is_calibrated_top: dict[str, Any] = {}
    perturbations: dict[str, Any] = {}
    for b_label in ("POOL_10", "POOL_20"):
        for emode in ("H2_CLOSE", "DYNAMIC_TREE"):
            print(f"[Run] Factor mining on {b_label} [{emode}] (cnt={int(masks[b_label].sum())})...")
            df_raw, _ = eval_mask(env, masks[b_label], exit_mode=emode)
            df_f = attach_factors(env, df_raw)
            if emode == "H2_CLOSE":
                scan_df = t2e.scan_factors_pit(df_f, FACTORS_30, ret_col="net_030")
                factor_scans[b_label] = scan_df.fillna("nan").to_dict("records")
                structural_audits[b_label] = run_structural_audits(df_f, b_label)
                perturbations[b_label] = run_perturbation_check(env, df_f, b_label)
            is_calibrated_top[f"{b_label}_{emode}"] = search_is_calibrated_rules(env, df_f, f"{b_label}_{emode}")

    # Build objective headline verdict based strictly on observed numbers
    pass_cands = []
    for k, cands in is_calibrated_top.items():
        for c in cands:
            if c["viability"]["pass_all"]:
                pass_cands.append((c["name"], c["viability"]["windows"]["OOS_ex924"]["ew_100"]))
    proto_pass = []
    for pk, em_map in prototypes_main.items():
        for emode, res in em_map.items():
            if not res.get("empty"):
                v = check_viability(res)
                if v["pass_all"]:
                    proto_pass.append((f"{pk}:{emode}", v["windows"]["OOS_ex924"]["ew_100"]))

    if pass_cands or proto_pass:
        headline = f"`PASS ({len(proto_pass)} 原型 + {len(pass_cands)} IS校准规则通过全四窗口+100bps真机滑点+毛期望>=2.5%红线)`"
    else:
        headline = "`全线原型及 IS 校准规则在严格 100bps 真机滑点与 OOS_ex924/2025-2026 双重考验下未达+2.5%毛期望与全期稳健超额硬门槛（具体局部可用/证伪清单见下表）`"

    summary = {
        "meta": {
            "eval_range": "2021-01-01 to 2026-11-30 (exits through 2026-12-02)",
            "elapsed_sec": round(time.time() - t_all, 1),
            "hot_regime_days": {
                "mkt_zt20_ge16": int(masks["hot_20zt16"][:env["d2i"]["2026-11-30"]+1, 0].sum()),
                "mkt_zt10_ge80": int(masks["hot_10zt80"][:env["d2i"]["2026-11-30"]+1, 0].sum()),
                "hot_union": int(masks["hot_union"][:env["d2i"]["2026-11-30"]+1, 0].sum()),
            },
        },
        "headline_verdict": headline,
        "prototypes_main": prototypes_main,
        "exit_head_to_head": exit_head_to_head,
        "proto_d_traps": proto_d_traps,
        "factor_scans": factor_scans,
        "structural_audits": structural_audits,
        "is_calibrated_top": is_calibrated_top,
        "perturbations": perturbations,
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(format_report_md(summary), encoding="utf-8")
    print(f"[Done] Wrote summary.json and report.md in {time.time() - t_all:.1f}s")
    print("HEADLINE:", headline)


if __name__ == "__main__":
    main()
