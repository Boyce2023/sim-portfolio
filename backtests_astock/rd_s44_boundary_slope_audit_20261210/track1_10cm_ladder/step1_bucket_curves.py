#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_bucket_curves.py — Fine-grained probability decay bucket audit across all 4 10cm ladders."""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402


def _add_buckets(rows: list[dict], df: pd.DataFrame, strat: str, fname: str, col: str, bins: list[tuple], mask: np.ndarray | None = None) -> None:
    sub = df if mask is None else df.loc[mask]
    rows.extend(tc.calc_bucket_stats(sub, strat, fname, col, bins, dt_col="dt", ret_col="net_ret_080"))


def bucket_2to3(p23: dict) -> list[dict]:
    df = pd.concat([p23["df_h"], p23["df_tf"][p23["df_tf"]["core_gate"]]], ignore_index=True)
    df = df[(~df["w1_veto"].astype(bool)) & df["net_ret_080"].notna()].copy()
    sv_ok = ~((df["dt"].astype(str) >= "2025-01-01") & (df["sv_org_60d"] >= 20))
    op_ok = df["open_pct"].between(-0.065, 0.025).to_numpy(bool)
    psz_ok = (df["plate_sz"] < 15).to_numpy(bool)
    sc90 = (df["base_sc"] >= 90.0).to_numpy(bool)
    sc86 = (df["base_sc"] >= 86.0).to_numpy(bool)
    # Score without P5_1 (+5 for open < 0) so >=0% and <0% can also be compared at fixed static quality
    df["stat_sc"] = df["base_sc"] - np.where(df["open_pct"] < 0.0, 5.0, 0.0)
    stat85 = (df["stat_sc"] >= 85.0).to_numpy(bool)

    rows: list[dict] = []
    op_bins = [
        ("[-8.5%,-6.5%)", -0.085, -0.065, True, False), ("[-6.5%,0%)", -0.065, 0.0, True, False),
        ("[0%,1.5%]", 0.0, 0.015, True, True), ("(1.5%,2.0%]", 0.015, 0.020, False, True),
        ("(2.0%,2.5%]", 0.020, 0.025, False, True), ("(2.5%,2.8%]", 0.025, 0.028, False, True),
        ("(2.8%,3.2%]", 0.028, 0.032, False, True), ("(3.2%,4.0%]", 0.032, 0.040, False, True),
        ("(4.0%,5.0%]", 0.040, 0.050, False, True), ("(5.0%,7.0%]", 0.050, 0.070, False, True),
    ]
    _add_buckets(rows, df, "2to3", "open_pct(sc>=90)", "open_pct", op_bins, sv_ok & psz_ok & sc90)
    _add_buckets(rows, df, "2to3", "open_pct(sc>=86)", "open_pct", op_bins, sv_ok & psz_ok & sc86)
    _add_buckets(rows, df, "2to3", "open_pct(stat>=85)", "open_pct", op_bins, sv_ok & psz_ok & stat85)

    sc_bins = [
        ("[78,84)", 78, 84, True, False), ("[84,86)", 84, 86, True, False), ("[86,88)", 86, 88, True, False),
        ("[88,90)", 88, 90, True, False), ("[90,92)", 90, 92, True, False), ("[92,94)", 92, 94, True, False),
        ("[94,96)", 94, 96, True, False), ("[96,100)", 96, 100, True, False), (">=100", 100, 999, True, True),
    ]
    _add_buckets(rows, df, "2to3", "base_sc", "base_sc", sc_bins, sv_ok & psz_ok & op_ok)
    psz_bins = [
        ("[0,3]", 0, 3, True, True), ("[4,6]", 4, 6, True, True), ("[7,11]", 7, 11, True, True),
        ("[12,14]", 12, 14, True, True), ("[15,17]", 15, 17, True, True), ("[18,20]", 18, 20, True, True),
        (">=21", 21, 999, True, True),
    ]
    _add_buckets(rows, df, "2to3", "plate_sz", "plate_sz", psz_bins, sv_ok & op_ok & sc90)
    # Pre-penalty plate_sz (add back p2_1 -10/+5 so psz>=12 isn't filtered out by sc>=90!)
    df["sc_nop21"] = df["base_sc"] - np.where(df["plate_sz"] >= 12, -10.0, np.where((df["plate_sz"] >= 2) & (df["plate_sz"] <= 6), 5.0, 0.0))
    _add_buckets(rows, df, "2to3", "plate_sz(pre_p21>=90)", "plate_sz", psz_bins, sv_ok & op_ok & (df["sc_nop21"] >= 90.0).to_numpy(bool))
    sv_bins = [
        ("0", 0, 0, True, True), ("[1,5]", 1, 5, True, True), ("[6,10]", 6, 10, True, True),
        ("[11,15]", 11, 15, True, True), ("[16,19]", 16, 19, True, True), ("[20,24]", 20, 24, True, True),
        ("[25,29]", 25, 29, True, True), (">=30", 30, 99999, True, True),
    ]
    _add_buckets(rows, df, "2to3", "sv_org_60d(5Y)", "sv_org_60d", sv_bins, psz_ok & op_ok & sc90)
    _add_buckets(rows, df, "2to3", "sv_org_60d(sc>=86)", "sv_org_60d", sv_bins, psz_ok & op_ok & sc86)
    _add_buckets(rows, df, "2to3", "d2_low_pct", "d2_low_pct", [
        ("<=-4%", -1.0, -0.04, True, True), ("(-4%,-2%]", -0.04, -0.02, False, True),
        ("(-2%,-1%]", -0.02, -0.01, False, True), ("(-1%,0%]", -0.01, 0.0, False, True), (">0%", 0.0, 1.0, False, True),
    ], sv_ok & psz_ok & op_ok & sc86)
    df["sc_nort"] = df["base_sc"] - np.where(df["d2_real_turn"].fillna(30.0) < 15.0, -8.0, 0.0)
    _add_buckets(rows, df, "2to3", "d2_real_turn(pre>=86)", "d2_real_turn", [
        ("<10%", -1, 10, True, False), ("[10%,15%)", 10, 15, True, False), ("[15%,25%)", 15, 25, True, False),
        ("[25%,40%)", 25, 40, True, False), ("[40%,65%]", 40, 65, True, True), ("(65%,80%]", 65, 80, False, True),
        (">80%", 80, 999, False, True),
    ], sv_ok & psz_ok & op_ok & (df["sc_nort"] >= 86.0).to_numpy(bool))
    _add_buckets(rows, df, "2to3", "d2_real_turn(lk>=50)", "d2_real_turn", [
        ("<15%", -1, 15, True, False), ("[15%,25%)", 15, 25, True, False), ("[25%,65%]", 25, 65, True, True), (">65%", 65, 999, False, True),
    ], sv_ok & psz_ok & op_ok & (df["sc_nort"] >= 86.0).to_numpy(bool) & (df["lock_top10"] >= 50.0).to_numpy(bool))
    df["sc_nosar"] = df["base_sc"] - np.where(df["d2_seal_amt_ratio"].fillna(0.0) >= 0.25, -16.0, 0.0)
    _add_buckets(rows, df, "2to3", "d2_seal_amt_ratio(pre>=86)", "d2_seal_amt_ratio", [
        ("<5%", -1, 0.05, True, False), ("[5%,15%)", 0.05, 0.15, True, False), ("[15%,25%)", 0.15, 0.25, True, False),
        ("[25%,40%)", 0.25, 0.40, True, False), (">=40%", 0.40, 99.0, True, True),
    ], sv_ok & psz_ok & op_ok & (df["sc_nosar"] >= 86.0).to_numpy(bool))
    return rows


def bucket_1to2(d12: dict) -> list[dict]:
    hf, tf = d12["df_h"].copy(), d12["df_tf"].copy()
    hc, tcm, tf30, tf80 = d12["h_cache"], d12["tf_cache"], d12["tf30_12"], d12["tf80_12"]

    def _ret80_h(r):
        dd = bool(int(r.gap_days) >= 3 and r.score_active >= 310.0 and r.buy_open_lead >= 0.025)
        sm = hc.get((r.d2_dt, r.c6, dd))
        return np.nan if sm is None else float(sm["net_ret_080"])

    def _ret80_t(r):
        dd = bool(r.is_monday and r.sc_kpl >= 310.0 and r.open_lead >= 0.025)
        k = (r.dt, r.c6)
        if k in tf30 and dd == bool(r.is_direct_o):
            t3 = tf30[k]
            return np.nan if bool(t3.get("is_untrig", False)) else float(tf80.get(k, (1.0 + float(t3["net_ret"])) / 0.997 * 0.992 - 1.0))
        sm = tcm.get((r.dt, r.c6, dd))
        return np.nan if sm is None else float(sm["net_ret_080"])

    hf["dt"] = hf["d2_dt"]
    hf["open_pct"] = hf["d2_o_pct"]
    hf["sc"] = hf["score_active"]
    hf["sp"] = hf["sp_v"]
    hf["lead"] = hf["buy_open_lead"]
    hf["amt_yi"] = hf["t1_amt_yi"]
    hf["dd20"] = hf["f_dd20_d0"]
    hf["is_mon"] = hf["gap_days"] >= 3
    hf["net_ret_080"] = [_ret80_h(r) for r in hf.itertuples(index=False)]

    tf["sc"] = tf["sc_kpl"]
    tf["sp"] = tf["sp_kpl"]
    tf["lead"] = tf["open_lead"]
    tf["amt_yi"] = tf["amount_yi"]
    tf["dd20"] = tf["dd20_d0"]
    tf["is_mon"] = tf["is_monday"]
    tf["net_ret_080"] = [_ret80_t(r) for r in tf.itertuples(index=False)]

    cols = ["dt", "c6", "open_pct", "sc", "sp", "thr_vec", "lead", "amt_yi", "to", "d1_seal_tightness", "mcap", "dd20", "is_mon",
            "common_ok", "pass_l1", "pass_l2", "pass_l3", "pass_nd", "pass_ac", "net_ret_080"]
    df = pd.concat([hf[cols], tf[cols]], ignore_index=True)
    df["sc_diff"] = df["sc"] - df["thr_vec"]
    df = df[df["common_ok"] & df["pass_l1"] & df["pass_l2"] & df["pass_l3"] & df["pass_nd"] & df["pass_ac"] & df["net_ret_080"].notna()].copy()
    tight_ok = (df["d1_seal_tightness"] >= 37.0).to_numpy(bool)
    sp_ok = (df["sp"] >= np.where(df["is_mon"], 38.0, 45.0)).to_numpy(bool)
    sc_ok = (df["sc_diff"] >= 0.0).to_numpy(bool)
    op_ok = np.where(df["is_mon"], df["open_pct"].between(0.015, 0.090), df["open_pct"].between(0.022, 0.078))

    rows: list[dict] = []
    _add_buckets(rows, df, "1to2", "sc_diff", "sc_diff", [
        ("[-30,-15)", -30, -15, True, False), ("[-15,-10)", -15, -10, True, False), ("[-10,-5)", -10, -5, True, False),
        ("[-5,0)", -5, 0, True, False), ("[0,5)", 0, 5, True, False), ("[5,10)", 5, 10, True, False),
        ("[10,20)", 10, 20, True, False), ("[20,35)", 20, 35, True, False), (">=35", 35, 999, True, True),
    ], tight_ok & sp_ok & op_ok)
    op_bins = [
        ("[1.0%,1.5%)", 0.010, 0.015, True, False), ("[1.5%,2.0%)", 0.015, 0.020, True, False),
        ("[2.0%,2.2%)", 0.020, 0.022, True, False), ("[2.2%,3.0%)", 0.022, 0.030, True, False),
        ("[3.0%,4.0%)", 0.030, 0.040, True, False), ("[4.0%,6.0%)", 0.040, 0.060, True, False),
        ("[6.0%,7.8%]", 0.060, 0.078, True, True), ("(7.8%,8.5%]", 0.078, 0.085, False, True),
        ("(8.5%,9.5%]", 0.085, 0.095, False, True),
    ]
    _add_buckets(rows, df, "1to2", "open_pct(sc>=thr)", "open_pct", op_bins, tight_ok & sp_ok & sc_ok)
    _add_buckets(rows, df, "1to2", "open_pct(sc>=thr-20)", "open_pct", op_bins, tight_ok & sp_ok & (df["sc_diff"] >= -20.0).to_numpy(bool))
    _add_buckets(rows, df, "1to2", "amt_yi", "amt_yi", [
        ("<1.5", 0, 1.5, True, False), ("[1.5,1.8)", 1.5, 1.8, True, False), ("[1.8,2.2)", 1.8, 2.2, True, False),
        ("[2.2,5.0)", 2.2, 5.0, True, False), ("[5.0,15.0]", 5.0, 15.0, True, True), ("(15.0,20.0]", 15.0, 20.0, False, True), (">20.0", 20.0, 999, False, True),
    ], tight_ok & sp_ok & op_ok & (df["sc_diff"] >= -25.0).to_numpy(bool))
    _add_buckets(rows, df, "1to2", "to%", "to", [
        ("<=6", 0, 6, True, True), ("(6,9]", 6, 9, False, True), ("(9,15]", 9, 15, False, True),
        ("(15,18]", 15, 18, False, True), ("(18,20]", 18, 20, False, True),
    ], tight_ok & sp_ok & op_ok & (df["sc_diff"] >= -25.0).to_numpy(bool))
    _add_buckets(rows, df, "1to2", "open_lead", "lead", [
        ("<0.5%", -1, 0.005, True, False), ("[0.5%,1.0%)", 0.005, 0.010, True, False),
        ("[1.0%,2.0%)", 0.010, 0.020, True, False), ("[2.0%,2.5%)", 0.020, 0.025, True, False), (">=2.5%", 0.025, 1.0, True, True),
    ], tight_ok & sp_ok & op_ok & (df["sc_diff"] >= -15.0).to_numpy(bool))
    _add_buckets(rows, df, "1to2", "d1_seal_tightness", "d1_seal_tightness", [
        ("<30", -99, 30, True, False), ("[30,34)", 30, 34, True, False), ("[34,37)", 34, 37, True, False),
        ("[37,42)", 37, 42, True, False), ("[42,46)", 42, 46, True, False), (">=46", 46, 99, True, True),
    ], sp_ok & op_ok & sc_ok)
    _add_buckets(rows, df, "1to2", "mcap_yi", "mcap", [
        ("[18,35)", 18, 35, True, False), ("[35,40)", 35, 40, True, False), ("[40,60)", 40, 60, True, False),
        ("[60,90]", 60, 90, True, True), ("(90,155]", 90, 155, False, True), (">155", 155, 999, False, True),
    ], tight_ok & sp_ok & op_ok & (df["sc_diff"] >= -20.0).to_numpy(bool))
    _add_buckets(rows, df, "1to2", "dd20_d0", "dd20", [
        ("<=0.78", 0, 0.78, True, True), ("(0.78,0.82]", 0.78, 0.82, False, True), ("(0.82,0.86]", 0.82, 0.86, False, True),
        ("(0.86,0.90]", 0.86, 0.90, False, True), ("(0.90,0.95]", 0.90, 0.95, False, True), (">0.95", 0.95, 2.0, False, True),
    ], tight_ok & sp_ok & op_ok & (df["sc_diff"] >= -20.0).to_numpy(bool))
    return rows


def bucket_3to4(p34: dict) -> list[dict]:
    df_std = p34["trig_cache"][0.065].copy()
    df_low = p34["df34_low"].copy()
    df = pd.concat([df_std, df_low], ignore_index=True)
    df["sc44"] = df["base_sc"] - df["f_T17_to_out"]
    df["chip_max"] = np.maximum(df["lock_top10"].fillna(0.0), df["real_free_mcap"].fillna(0.0))
    df["amt_yi"] = df["prev_amt"] / 1e8
    df = df[df["bmask"].astype(bool) & df["can_buy"].astype(bool) & df["net_ret_080"].notna()].copy()
    op39 = df["open_pct"].between(0.030, 0.092).to_numpy(bool)
    sc84 = (df["sc44"] >= 84.0).to_numpy(bool)
    sc90 = (df["sc44"] >= 90.0).to_numpy(bool)

    rows: list[dict] = []
    _add_buckets(rows, df, "3to4", "sc44", "sc44", [
        ("<84", -999, 84, True, False), ("[84,86)", 84, 86, True, False), ("[86,88)", 86, 88, True, False),
        ("[88,90)", 88, 90, True, False), ("[90,94)", 90, 94, True, False), ("[94,98)", 94, 98, True, False),
        ("[98,102)", 98, 102, True, False), (">=102", 102, 999, True, True),
    ], op39)
    _add_buckets(rows, df, "3to4", "open_pct(sc>=90)", "open_pct", [
        ("[-5%,0%)", -0.05, 0.0, True, False), ("[0%,2%)", 0.0, 0.02, True, False), ("[2%,3%)", 0.02, 0.03, True, False),
        ("[3%,4.5%)", 0.03, 0.045, True, False), ("[4.5%,6.5%)", 0.045, 0.065, True, False),
        ("[6.5%,8.0%)", 0.065, 0.080, True, False), ("[8.0%,9.2%]", 0.080, 0.092, True, True),
    ], sc90)
    _add_buckets(rows, df, "3to4", "prev_to%", "prev_to", [
        ("<9.5", 0, 9.5, True, False), ("[9.5,15)", 9.5, 15, True, False), ("[15,22)", 15, 22, True, False),
        ("[22,28]", 22, 28, True, True), ("(28,35]", 28, 35, False, True), (">35", 35, 999, False, True),
    ], op39 & sc84)
    _add_buckets(rows, df, "3to4", "px_d3", "px_d3", [
        ("<=10", 0, 10, True, True), ("(10,15]", 10, 15, False, True), ("(15,20]", 15, 20, False, True),
        ("(20,25]", 20, 25, False, True), (">25", 25, 9999, False, True),
    ], op39 & sc84)
    _add_buckets(rows, df, "3to4", "chip_max", "chip_max", [
        ("<35", 0, 35, True, False), ("[35,40)", 35, 40, True, False), ("[40,45)", 40, 45, True, False),
        ("[45,55)", 45, 55, True, False), (">=55", 55, 999, True, True),
    ], op39 & sc84)
    _add_buckets(rows, df, "3to4", "pos20_d0", "pos20_d0", [
        ("<=0.30", -1, 0.30, True, True), ("(0.30,0.40]", 0.30, 0.40, False, True),
        ("(0.40,0.60]", 0.40, 0.60, False, True), (">0.60", 0.60, 2.0, False, True),
    ], op39 & sc84)
    _add_buckets(rows, df, "3to4", "mkt_zt_prev", "mkt_zt_prev", [
        ("<35", 0, 35, True, False), ("[35,55)", 35, 55, True, False), ("[55,85]", 55, 85, True, True), (">85", 85, 999, False, True),
    ], op39 & sc84)
    _add_buckets(rows, df, "3to4", "prev_amt_yi", "amt_yi", [
        ("<3", 0, 3, True, False), ("[3,6)", 3, 6, True, False), ("[6,12)", 6, 12, True, False), (">=12", 12, 999, True, True),
    ], op39 & sc84)
    _add_buckets(rows, df, "3to4", "seal_amt_ratio", "seal_amt_ratio", [
        ("<5%", 0, 0.05, True, False), ("[5%,15%)", 0.05, 0.15, True, False), ("[15%,30%)", 0.15, 0.30, True, False), (">=30%", 0.30, 99, True, True),
    ], op39 & sc84)
    return rows


def bucket_4to5(df45: pd.DataFrame) -> list[dict]:
    in_std = df45["open_pct"].between(0.020, 0.075) & (df45["hr_pit"] >= 0.12)
    elig = df45["in_base_pool"].astype(bool) | (~in_std)
    df = df45[df45["can_buy"].astype(bool) & elig & df45["net_ret_080"].notna()].copy()
    df["sc44"] = df["base_sc"] - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"] + 0.5 * df["f45_lhb_quant_sell"])
    df["chip_max"] = np.maximum(df["lock_top10"].fillna(0.0), df["real_free_mcap"].fillna(0.0))
    op_ok = df["open_pct"].between(0.020, 0.075).to_numpy(bool)
    hr_ok = (df["hr_pit"] >= 0.12).to_numpy(bool)
    sc108 = (df["sc44"] >= 108.0).to_numpy(bool)
    sc114 = (df["sc44"] >= 114.0).to_numpy(bool)

    rows: list[dict] = []
    _add_buckets(rows, df, "4to5", "sc44", "sc44", [
        ("<106", -999, 106, True, False), ("[106,108)", 106, 108, True, False), ("[108,110)", 108, 110, True, False),
        ("[110,112)", 110, 112, True, False), ("[112,114)", 112, 114, True, False), ("[114,117)", 114, 117, True, False),
        ("[117,120)", 117, 120, True, False), (">=120", 120, 999, True, True),
    ], op_ok & hr_ok)
    _add_buckets(rows, df, "4to5", "hr_pit(sc>=110)", "hr_pit", [
        ("<8%", -1, 0.08, True, False), ("[8%,12%)", 0.08, 0.12, True, False), ("[12%,18%)", 0.12, 0.18, True, False),
        ("[18%,22%)", 0.18, 0.22, True, False), ("[22%,25%)", 0.22, 0.25, True, False), (">=25%", 0.25, 9.0, True, True),
    ], op_ok & (df["sc44"] >= 110.0).to_numpy(bool))
    _add_buckets(rows, df, "4to5", "open_pct(sc>=114)", "open_pct", [
        ("[-3%,0%)", -0.03, 0.0, True, False), ("[0%,2%)", 0.0, 0.02, True, False),
        ("[2%,3.5%)", 0.02, 0.035, True, False), ("[3.5%,5.0%)", 0.035, 0.05, True, False),
        ("[5.0%,6.5%)", 0.05, 0.065, True, False), ("[6.5%,7.5%]", 0.065, 0.075, True, True),
        ("(7.5%,9.5%]", 0.075, 0.095, False, True),
    ], hr_ok & sc114)
    _add_buckets(rows, df, "4to5", "open_pct(sc>=110)", "open_pct", [
        ("[-3%,2%)", -0.03, 0.02, True, False), ("[2%,7.5%]", 0.02, 0.075, True, True), ("(7.5%,9.5%]", 0.075, 0.095, False, True),
    ], hr_ok & (df["sc44"] >= 110.0).to_numpy(bool))
    _add_buckets(rows, df, "4to5", "px_d4", "px_d4", [
        ("<=10", 0, 10, True, True), ("(10,15]", 10, 15, False, True), ("(15,20]", 15, 20, False, True),
        ("(20,25]", 20, 25, False, True), (">25", 25, 9999, False, True),
    ], op_ok & hr_ok & sc108)
    _add_buckets(rows, df, "4to5", "chip_max", "chip_max", [
        ("<35", 0, 35, True, False), ("[35,45)", 35, 45, True, False), ("[45,50)", 45, 50, True, False), (">=50", 50, 999, True, True),
    ], op_ok & hr_ok & sc108)
    return rows


def main() -> None:
    t0 = time.time()
    p23 = pickle.load(open(tc.CACHE_DIR / "p23_exp.pkl", "rb"))
    p34 = pickle.load(open(tc.CACHE_DIR / "p34_exp.pkl", "rb"))
    df45 = pickle.load(open(tc.CACHE_DIR / "p45_exp.pkl", "rb"))
    d12 = pickle.load(open(tc.CACHE_DIR / "d12_lite.pkl", "rb"))

    rows = bucket_2to3(p23) + bucket_1to2(d12) + bucket_3to4(p34) + bucket_4to5(df45)
    out = pd.DataFrame(rows)
    out.to_csv(tc.OUT_DIR / "bucket_decay_all4.csv", index=False)
    print(f"[Step1 DONE in {time.time()-t0:.1f}s] Saved {len(out)} bucket rows -> bucket_decay_all4.csv", flush=True)
    for st in ("2to3", "1to2", "3to4", "4to5"):
        sub = out[out["strategy"] == st]
        print(f"\n=== {st} ({len(sub)} rows) ===", flush=True)
        print(sub[["factor", "bucket", "21_24_n", "21_24_wr%", "21_24_avg%", "2025_n", "2025_wr%", "2025_avg%", "26_OOS_n", "26_OOS_wr%", "26_OOS_avg%", "5Y_ALL_bl7%"]].to_string(index=False))


if __name__ == "__main__":
    main()
