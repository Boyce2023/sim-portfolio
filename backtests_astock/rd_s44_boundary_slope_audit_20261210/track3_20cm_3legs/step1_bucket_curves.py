#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_bucket_curves.py — 5Y Probability Decay Curves & Near-Boundary Anatomy for L1/L4/L2."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _t3_bucket_lib as tbl  # noqa: E402
import _t3_common as tc  # noqa: E402


def _prep_21_df(raw: pd.DataFrame, ret_col: str, ov_ok: bool) -> pd.DataFrame:
    d = raw.copy()
    d["buy_date"] = d["dt"].astype(str).str[:10]
    d["code6"] = d["c6"].astype(str).str.zfill(6)
    if ret_col == "ret_use":
        d["net_ret"] = (1.0 + d["ret_use"].astype(float)) / 0.997 * 0.992 - 1.0
    else:
        d["net_ret"] = d[ret_col].astype(float)
    d["open_pct"] = d["open_ret"].astype(float) * 100.0
    if not ov_ok:
        d["is_ov_veto"] = False
    return d


def _prep_l1_5y(cache: dict[str, Any]) -> pd.DataFrame:
    d21 = _prep_21_df(cache["d21"]["l1"], "ret_use", True)
    d21 = d21[d21["elig_a"] | d21["elig_b"]].copy()
    d25 = cache["d25_80"][cache["d25_80"]["sid"] == "s_20cm_l1_lowopen"].copy()
    cols = [
        "buy_date", "sig_date", "code6", "name", "score", "net_ret", "open_ret", "open_pct",
        "sw2_max_stk", "mkt_ice_3d_max", "c1k_dist_ma20", "is_ov_veto", "prev_amt_yi", "prev_turn_pct",
        "elig_a", "elig_b", "zt60" if "zt60" in d25 else "prev_zt_cnt_60d", "d10_st", "d10_yz", "p_str",
        "act5", "yz09", "raw_b", "zdjk_active", "reg_letter_10d", "space_10d100_t1", "space_30d200_t1",
        "t1_wave2_dt",
    ]
    d21["zt60"] = d21["prev_zt_cnt_60d"].fillna(0.0)
    d21["sr"] = d21["prev_seal_ratio"].fillna(0.5)
    d21["yz20"] = d21["mkt20_yz0925"].fillna(0.0)
    d21["amt20_bps"] = d21["stk_amt20_mkt_bps"].fillna(0.0)
    d21["is_overseas"] = d21["old_ov"].fillna(False).to_numpy(bool)
    shared = [c for c in d25.columns if c in d21.columns]
    return pd.concat([d21[shared], d25[shared]], ignore_index=True)


def _prep_l4_5y(cache: dict[str, Any], include_open_ext: bool = False) -> pd.DataFrame:
    d21 = _prep_21_df(cache["d21"]["l4"], "ex_v11_r80", True)
    d21["is_overseas"] = d21["old_ov"].fillna(False).to_numpy(bool)
    if include_open_ext and (not cache["d21"]["l4_ext"].empty):
        ext = _prep_21_df(cache["d21"]["l4_ext"], "ex_v11_r80", True)
        ext["is_overseas"] = ext["old_ov"].fillna(False).to_numpy(bool)
        ext["v11_sc"] = np.nan
        sh_e = [c for c in d21.columns if c in ext.columns]
        d21 = pd.concat([d21[sh_e], ext[sh_e]], ignore_index=True)
    d25 = cache["d25_80"][cache["d25_80"]["sid"] == "s_20cm_l4_v11"].copy()
    d25["v11_F01_open_gap"] = d25["f_op"]; d25["v11_F02_rfm_le20"] = d25["f_rfm"]
    d25["v11_F03_dist3d30_ge10"] = d25["f_dist3"]; d25["v11_F04_zt60d_ge2"] = d25["f_zt60"]
    d25["v11_F05_seal_pen"] = d25["f_sr"]; d25["v11_F06_inst_pos"] = d25["f_inst"]
    d25["v11_F07_mkt10_zt"] = d25["f_m10"]; d25["v11_F08_yizi20_pen"] = d25["f_yz20"]
    d25["v11_F09_monday_pen"] = d25["f_mon"]
    if not include_open_ext:
        d25 = d25[d25["l4_open_ok"]].copy()
    shared = [c for c in d25.columns if c in d21.columns]
    return pd.concat([d21[shared], d25[shared]], ignore_index=True)


def _prep_l2_5y(cache: dict[str, Any]) -> pd.DataFrame:
    d21 = _prep_21_df(cache["d21"]["l2"], "ex_simple2_r80", False)
    d21["is_overseas"] = d21["old_ov"].fillna(False).to_numpy(bool) if "old_ov" in d21.columns else False
    d25 = cache["d25_80"][cache["d25_80"]["sid"] == "s_20cm_l2_inst"].copy()
    d25["l2_c2_ok"] = d25["fund_same_chg"].fillna(0.0) < 8.0
    shared = [c for c in d25.columns if c in d21.columns]
    return pd.concat([d21[shared], d25[shared]], ignore_index=True)


def _run_l1_buckets(l1: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    w1 = tbl.w1_ok_mask(l1)
    sw_ok = l1["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
    ov_ok = ~l1["is_ov_veto"].to_numpy(bool)
    base = l1[w1 & sw_ok & ov_ok].copy()
    sc = base["score"].to_numpy(float)
    rows += tbl.slice_buckets(base, "L1", "score_active", tbl.cut_bins(sc, [
        ("<64", -99, 64), ("64-66", 64, 66), ("66-68", 66, 68), ("68-69", 68, 69),
        ("69-70", 69, 70), ("70-71", 70, 71), ("71-72", 71, 72), ("72-74", 72, 74),
        ("74-78", 74, 78), (">=78", 78, 999),
    ]))
    # Guard slices holding other S4.4 gates fixed at score>=70
    g_sw = l1[w1 & ov_ok & (l1["score"] >= 70.0)]
    sw = g_sw["sw2_max_stk"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(g_sw, "L1", "sw2_max_stk_at70", [
        ("0-1", sw <= 1), ("2", sw == 2), ("3", sw == 3), ("4", sw == 4), ("5", sw == 5), (">=6", sw >= 6),
    ])
    g_ic = l1[w1 & ov_ok & sw_ok & (l1["score"] >= 70.0)]
    ic = g_ic["mkt_ice_3d_max"].fillna(0).to_numpy(int)
    rows += tbl.slice_buckets(g_ic, "L1", "ice_3d_max_at70", [("0", ic == 0), ("1", ic == 1), ("2", ic == 2), (">=3", ic >= 3)])
    g_ov = l1[w1 & sw_ok & (l1["score"] >= 70.0) & l1["is_overseas"].to_numpy(bool)]
    cd = g_ov["c1k_dist_ma20"].to_numpy(float)
    rows += tbl.slice_buckets(g_ov, "L1", "c1k_dist_ma20_overseas_at70", tbl.cut_bins(cd, [
        ("<-2%", -9, -0.02), ("-2..-1%", -0.02, -0.01), ("-1..0%", -0.01, 0.0), ("0..+1%", 0.0, 0.01), (">=+1%", 0.01, 9),
    ]))
    op = base["open_pct"].to_numpy(float)
    rows += tbl.slice_buckets(base, "L1", "open_pct_all", tbl.cut_bins(op, [
        ("<-8", -99, -8), ("-8..-6", -8, -6), ("-6..-4", -6, -4), ("-4..-2", -4, -2),
        ("-2..0", -2, 0), ("0..+2", 0, 2), ("+2..+5", 2, 5), (">=+5", 5, 99),
    ]))
    b_p = base[base["score"] >= 66.0]
    zt = b_p["zt60"].to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L1", "zt60_sc>=66", [("0", zt == 0), ("1", zt == 1), ("2", zt == 2), (">=3", zt >= 3)])
    ds = b_p["d10_st"].to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L1", "d10_st_sc>=66", [("<2(noB)", ds < 2), ("2", ds == 2), ("3", ds == 3), ("4", ds == 4), (">=5", ds >= 5)])
    ea, eb = b_p["elig_a"].to_numpy(bool), b_p["elig_b"].to_numpy(bool)
    rows += tbl.slice_buckets(b_p, "L1", "branch_sc>=66", [("A_only", ea & (~eb)), ("A&B", ea & eb), ("B_only", eb & (~ea))])
    amt = b_p["prev_amt_yi"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L1", "prev_amt_yi_sc>=66", tbl.cut_bins(amt, [("<2", 0, 2), ("2-3", 2, 3), ("3-5", 3, 5), ("5-10", 5, 10), (">=10", 10, 9999)]))
    trn = b_p["prev_turn_pct"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L1", "prev_turn_pct_sc>=66", tbl.cut_bins(trn, [("<5", 0, 5), ("5-10", 5, 10), ("10-20", 10, 20), ("20-35", 20, 35), (">=35", 35, 999)]))
    return rows


def _run_l4_buckets(l4: pd.DataFrame, l4_ext: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    w1 = tbl.w1_ok_mask(l4)
    sw_ok = l4["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
    ic_ok = l4["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3
    ov_ok = ~l4["is_ov_veto"].to_numpy(bool)
    base = l4[w1 & sw_ok & ic_ok & ov_ok].copy()
    sc = base["score"].to_numpy(float)
    rows += tbl.slice_buckets(base, "L4", "score_active", tbl.cut_bins(sc, [
        ("<65", -99, 65), ("65-68", 65, 68), ("68-69", 68, 69), ("69-70", 69, 70),
        ("70-72", 70, 72), ("72-75", 72, 75), ("75-80", 75, 80), (">=80", 80, 999),
    ]))
    # Guards at score>=70
    g_ic = l4[w1 & sw_ok & ov_ok & (l4["score"] >= 70.0)]
    ic = g_ic["mkt_ice_3d_max"].fillna(0).to_numpy(int)
    rows += tbl.slice_buckets(g_ic, "L4", "ice_3d_max_at70", [("0", ic == 0), ("1", ic == 1), ("2", ic == 2), ("3", ic == 3), (">=4", ic >= 4)])
    g_sw = l4[w1 & ic_ok & ov_ok & (l4["score"] >= 70.0)]
    sw = g_sw["sw2_max_stk"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(g_sw, "L4", "sw2_max_stk_at70", [("0-1", sw <= 1), ("2", sw == 2), ("3", sw == 3), ("4", sw == 4), ("5", sw == 5), (">=6", sw >= 6)])
    g_ov = l4[w1 & sw_ok & ic_ok & (l4["score"] >= 70.0) & l4["is_overseas"].to_numpy(bool)]
    cd = g_ov["c1k_dist_ma20"].to_numpy(float)
    rows += tbl.slice_buckets(g_ov, "L4", "c1k_dist_ma20_overseas_at70", tbl.cut_bins(cd, [
        ("<-2%", -9, -0.02), ("-2..-1%", -0.02, -0.01), ("-1..0%", -0.01, 0.0), ("0..+1%", 0.0, 0.01), (">=+1%", 0.01, 9),
    ]))
    # Open pct across extended L4
    e_ok = l4_ext[tbl.w1_ok_mask(l4_ext) & (l4_ext["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (l4_ext["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3) & (~l4_ext["is_ov_veto"].to_numpy(bool))].copy()
    rows += tbl.slice_buckets(e_ok, "L4", "open_pct_ext_all", tbl.cut_bins(e_ok["open_pct"].to_numpy(float), [
        ("<-10", -99, -10), ("-10..-8", -10, -8), ("-8..-7", -8, -7), ("-7..-5", -7, -5),
        ("-5..-3", -5, -3), ("-3..-1", -3, -1), ("-1..+2", -1, 2), (">=+2", 2, 99),
    ]))
    # All 9 V1.1 factor breakpoints + B1_250 on sc>=65 active pool
    b_p = base[base["score"] >= 65.0]
    rows += tbl.slice_buckets(b_p, "L4", "F02_rfm_sc>=65", tbl.cut_bins(b_p["rfm"].to_numpy(float), [("<10", 0, 10), ("10-15", 10, 15), ("15-20", 15, 20), ("20-30", 20, 30), ("30-50", 30, 50), (">=50", 50, 9999)]))
    rows += tbl.slice_buckets(b_p, "L4", "F03_dist3_sc>=65", tbl.cut_bins(b_p["dist3"].to_numpy(float), [("<0", -9, 0), ("0..5%", 0, 0.05), ("5..10%", 0.05, 0.10), ("10..15%", 0.10, 0.15), (">=15%", 0.15, 9)]))
    zt = b_p["zt60"].to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L4", "F04_zt60_sc>=65", [("0", zt == 0), ("1", zt == 1), ("2", zt == 2), (">=3", zt >= 3)])
    rows += tbl.slice_buckets(b_p, "L4", "F05_sr_sc>=65", tbl.cut_bins(b_p["sr"].to_numpy(float), [("<0.03", -1, 0.03), ("0.03-0.06", 0.03, 0.06), ("0.06-0.10", 0.06, 0.10), ("0.10-0.15", 0.10, 0.15), (">=0.15", 0.15, 99)]))
    ins = b_p["inst"].to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L4", "F06_inst_sc>=65", [("<-0.2", ins < -0.2), ("-0.2..0", (ins >= -0.2) & (ins < 0)), ("0(noLHB)", ins == 0), ("0..0.3", (ins > 0) & (ins < 0.3)), (">=0.3", ins >= 0.3)])
    rows += tbl.slice_buckets(b_p, "L4", "F07_m10_sc>=65", tbl.cut_bins(b_p["m10"].to_numpy(float), [("<35", 0, 35), ("35-45", 35, 45), ("45-55", 45, 55), ("55-70", 55, 70), ("70-90", 70, 90), (">=90", 90, 999)]))
    b1 = b_p["b1_250"].fillna(0.0).to_numpy(float)
    age = b_p["b1_min_age"].fillna(999.0).to_numpy(float)
    rows += tbl.slice_buckets(b_p, "L4", "B1_250_sc>=65", [
        ("0", b1 == 0), ("1(age<=90)", (b1 == 1) & (age <= 90)), ("1(91..180)", (b1 == 1) & (age > 90) & (age <= 180)),
        ("1(181..250)", (b1 == 1) & (age > 180)), (">=2", b1 >= 2),
    ])
    return rows


def _run_l2_buckets(l2: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    w1 = tbl.w1_ok_mask(l2)
    c2_ok = l2["l2_c2_ok"].fillna(True).to_numpy(bool)
    base = l2[w1 & c2_ok].copy()
    sc = base["score"].to_numpy(float)
    rows += tbl.slice_buckets(base, "L2", "score_active", tbl.cut_bins(sc, [
        ("<65", -99, 65), ("65-68", 65, 68), ("68-70", 68, 70), ("70-72", 70, 72),
        ("72-75", 72, 75), ("75-80", 75, 80), (">=80", 80, 999),
    ]))
    g70 = base[base["score"] >= 70.0]
    sw = g70["sw2_max_stk"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(g70, "L2", "sw2_max_stk_at70", [("0-1", sw <= 1), ("2", sw == 2), ("3", sw == 3), (">=4", sw >= 4)])
    ic = g70["mkt_ice_3d_max"].fillna(0).to_numpy(int)
    rows += tbl.slice_buckets(g70, "L2", "ice_3d_max_at70", [("0", ic == 0), ("1", ic == 1), ("2", ic == 2), (">=3", ic >= 3)])
    ark = base["amt_rk"].fillna(99).to_numpy(int)
    rows += tbl.slice_buckets(base, "L2", "amt_rk_all", [("rk==1", ark == 1), ("rk==2", ark == 2), ("rk>=3/noplate", ark >= 3)])
    dq = base["d_quad1"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(base, "L2", "d_quad1_all", [("quad1==0", dq == 0), ("quad1>0", dq > 0)])
    dnl = base["d_nolead"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(base, "L2", "d_nolead_all", [("has_lead(0)", dnl == 0), ("nolead(-6)", dnl < 0)])
    l2_w1 = l2[w1 & (l2["score_pre_c2"] >= 70.0)]
    fs = l2_w1["fund_same_chg"].fillna(0.0).to_numpy(float)
    rows += tbl.slice_buckets(l2_w1, "L2", "c2_fund_same_at70", [("<0", fs < 0), ("0..3", (fs >= 0) & (fs < 3)), ("3..8", (fs >= 3) & (fs < 8)), (">=8(veto)", fs >= 8)])
    rows += tbl.slice_buckets(g70, "L2", "open_pct_at70", tbl.cut_bins(g70["open_pct"].to_numpy(float), [("<-3", -99, -3), ("-3..0", -3, 0), ("0..+3", 0, 3), (">=+3", 3, 99)]))
    rows += tbl.slice_buckets(g70, "L2", "inst_yi_at70", tbl.cut_bins(g70["inst"].to_numpy(float), [("0.8-1.2", 0.8, 1.2), ("1.2-2.0", 1.2, 2.0), (">=2.0", 2.0, 999)]))
    return rows


def main() -> None:
    t0 = time.time()
    cache = pickle.load(open(tc.T3_DIR / "_cache_track3.pkl", "rb"))
    l1 = _prep_l1_5y(cache)
    l4 = _prep_l4_5y(cache, False)
    l4_ext = _prep_l4_5y(cache, True)
    l2 = _prep_l2_5y(cache)
    rows = _run_l1_buckets(l1) + _run_l4_buckets(l4, l4_ext) + _run_l2_buckets(l2)
    df_b = pd.DataFrame(rows)
    df_b.to_csv(tc.T3_DIR / "track3_bucket_curves.csv", index=False)

    # Export all near-boundary cases [68.0, 70.5) on active S4.4 pool across L1 / L4 / L2
    nb_list = []
    for nm, df, ex_m in [
        ("L1", l1, (l1["sw2_max_stk"].fillna(0) < 4) & (~l1["is_ov_veto"])),
        ("L4", l4, (l4["sw2_max_stk"].fillna(0) < 4) & (l4["mkt_ice_3d_max"].fillna(0) < 3) & (~l4["is_ov_veto"])),
        ("L2", l2, l2["l2_c2_ok"].fillna(True)),
    ]:
        m = tbl.w1_ok_mask(df) & ex_m & df["score"].between(68.0, 70.5)
        sub = df.loc[m].copy()
        sub.insert(0, "leg", nm)
        cols = [c for c in ["leg", "buy_date", "code6", "name", "score", "net_ret", "open_pct", "sw2_max_stk", "mkt_ice_3d_max", "zt60", "rfm", "dist3", "m10", "b1_250", "b1_min_age", "d10_st", "elig_a", "elig_b", "d_quad1", "d_nolead"] if c in sub.columns]
        nb_list.append(sub[cols])
    nb_df = pd.concat(nb_list, ignore_index=True).sort_values(["leg", "buy_date"])
    nb_df.to_csv(tc.T3_DIR / "track3_near_boundary_cases.csv", index=False)
    print(f"[Step1 DONE in {time.time()-t0:.1f}s] buckets={len(df_b)}, near_boundary={len(nb_df)}")


if __name__ == "__main__":
    main()
