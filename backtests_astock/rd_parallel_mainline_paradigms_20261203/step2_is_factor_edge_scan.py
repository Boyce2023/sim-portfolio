#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_is_factor_edge_scan.py
=============================
STRICTLY IS-ONLY (`2021-03-01 .. 2024-12-31`) systematic edge discovery across P1..P4.
Combines Table 2 (Mainline Reflexivity) + Table 1 (Micro Chip/ZT-Tape/LHB/Margin/DNA).
Zero OOS peeking.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402


def precompute_fast_returns(ctx: dict[str, Any], cand: pd.DataFrame) -> pd.DataFrame:
    """Attach exact causal IS forward returns for fast screening (validated later by full MTM engine)."""
    bti = cand["buy_ti"].to_numpy(np.int32)
    jj = cand["j"].to_numpy(np.int32)
    T = ctx["T"]
    ao = ctx["ao"]
    ac_ff = ctx["ac_ff"]
    pac = ctx["pac"]
    ah = ctx["ah"]
    pre_raw = ctx["pre_raw"]
    qfq = ctx["qfq"]
    lim = ctx["lim"]
    is_zt = ctx["is_zt"]
    has_trade = ctx["has_trade"]

    buy_open = ao[bti, jj]
    # Limit-up touch price on buy_ti
    zt_raw = np.round(pre_raw[bti, jj] * (1.0 + lim[bti, jj]) + 1e-9, 2)
    zt_adj = zt_raw / qfq[bti, jj]
    cand["buy_touched_zt"] = (ah[bti, jj] >= zt_adj - 1e-4) & (buy_open < zt_adj - 1e-4)

    for k, cname in [(1, "r_d2c"), (2, "r_d3c"), (3, "r_d4c"), (4, "r_d5c")]:
        ti_k = np.minimum(bti + k, T - 1)
        cand[cname] = (ac_ff[ti_k, jj] / buy_open - 1.0 - 0.0030).astype(np.float32)

    # ZT-touch intraday buy -> D2 close return (only valid where buy_touched_zt; zha_ban included!)
    ti_1 = np.minimum(bti + 1, T - 1)
    cand["r_touchzt_d2c"] = np.where(
        cand["buy_touched_zt"],
        ac_ff[ti_1, jj] / zt_adj - 1.0 - 0.0030,
        np.nan,
    ).astype(np.float32)

    # ZT-extend return (hold D2, if D2 is ZT hold D3, up to D4) from buy_open
    r_ztext = np.empty(len(cand), dtype=np.float32)
    t1 = np.minimum(bti + 1, T - 1)
    t2 = np.minimum(bti + 2, T - 1)
    t3 = np.minimum(bti + 3, T - 1)
    z1 = is_zt[t1, jj]
    z2 = z1 & is_zt[t2, jj]
    ex_ti = np.where(z2, t3, np.where(z1, t2, t1))
    r_ztext = (ac_ff[ex_ti, jj] / buy_open - 1.0 - 0.0030).astype(np.float32)
    cand["r_ztext"] = r_ztext

    # ZT-touch -> ZT-extend return
    cand["r_touchzt_ext"] = np.where(
        cand["buy_touched_zt"],
        ac_ff[ex_ti, jj] / zt_adj - 1.0 - 0.0030,
        np.nan,
    ).astype(np.float32)
    return cand


def scan_slices(df: pd.DataFrame, ret_col: str, slices: list[tuple[str, pd.Series]], min_n: int = 40) -> None:
    sub_all = df[df[ret_col].notna()].copy()
    if len(sub_all):
        ew_all = sub_all.groupby("buy_date")[ret_col].mean()
        print(f"  [BASE {ret_col:14s}] rows={len(sub_all):5d}, days={len(ew_all):4d}, wr={(sub_all[ret_col]>0).mean()*100:4.1f}%, mean={sub_all[ret_col].mean()*100:+5.2f}%, EW={np.prod(1+ew_all):6.2f}x")
    rows = []
    for nm, m in slices:
        g = df[m & df[ret_col].notna()]
        if len(g) < min_n:
            continue
        r = g[ret_col].to_numpy(float)
        ew_d = g.groupby("buy_date")[ret_col].mean()
        w, l = r[r > 0], r[r <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else 0.0
        rows.append({
            "slice": nm, "n": len(g), "days": len(ew_d),
            "wr": round(float((r > 0).mean() * 100), 1),
            "mean": round(float(r.mean() * 100), 2),
            "plr": round(plr, 2),
            "ew_mult": round(float(np.prod(1.0 + ew_d)), 2),
        })
    if rows:
        out = pd.DataFrame(rows).sort_values("mean", ascending=False)
        print(out.head(25).to_string(index=False))


def build_feature_slices(df: pd.DataFrame, is_zt_pool: bool = True) -> list[tuple[str, pd.Series]]:
    s = []
    # Mainline (Table 2)
    s += [
        ("ML_Q1", df["any_q1"] == 1),
        ("ML_Q2", df["any_q2"] == 1),
        ("ML_Q1_or_Q2", (df["any_q1"] == 1) | (df["any_q2"] == 1)),
        ("ML_NoBrk", df["any_brk"] == 0),
        ("ML_BsNoBrk", df["best_sub_nb_brk"] == 0),
        ("ML_Sp>=1.0", df["best_sub_sp"] >= 1.0),
        ("ML_Sp>=2.0", df["best_sub_sp"] >= 2.0),
        ("ML_Sp>=2.5", df["best_sub_sp"] >= 2.5),
        ("ML_DualT4>=50", df["dual_t4_nb"] >= 50),
        ("ML_DualT4>=60", df["dual_t4_nb"] >= 60),
        ("ML_DualT4>=65", df["dual_t4_nb"] >= 65),
        ("ML_Top1Sub", df["best_sub_rk_t4_nb"] == 1),
        ("ML_Top3Sub", df["best_sub_rk_t4_nb"] <= 3),
        ("ML_Top5Sub", df["best_sub_rk_t4_nb"] <= 5),
        ("ML_Bcn08", df["any_bcn08"] == 1),
        ("ML_Bcn05", df["any_bcn05"] == 1),
        ("ML_Rot>=0.20", df["best_sub_rot"] >= 0.20),
        ("ML_Rot>=0.30", df["best_sub_rot"] >= 0.30),
        ("ML_Amt2Chg>0", df["best_sub_amt2"] > 0.002),
        ("ML_ZtBreadth>=6", df["best_sub_zt2"] >= 6),
        ("ML_BigCore>=3", df["best_sub_bc_up"] >= 3),
        ("ML_Inst2d>=1.0", df["best_sub_inst2"] >= 1.0),
        ("ML_NotQ3_NotQ4", (df["all_q3"] == 0) & (df["any_q4"] == 0)),
        ("ML_ExtYiziLow<0.02", df["best_sub_ext_yz"] < 0.02),
    ]
    # Open Ret buckets
    s += [
        ("OP_[-6%,-3%)", (df["buy_op_ret"] >= -0.06) & (df["buy_op_ret"] < -0.03)),
        ("OP_[-3%,0%)", (df["buy_op_ret"] >= -0.03) & (df["buy_op_ret"] < 0.0)),
        ("OP_[0%,+2.2%)", (df["buy_op_ret"] >= 0.0) & (df["buy_op_ret"] < 0.022)),
        ("OP_[+2.2%,+5%)", (df["buy_op_ret"] >= 0.022) & (df["buy_op_ret"] < 0.05)),
        ("OP_[+5%,+8.5%)", (df["buy_op_ret"] >= 0.05) & (df["buy_op_ret"] < 0.085)),
        ("OP_[+3%,+8%)", (df["buy_op_ret"] >= 0.03) & (df["buy_op_ret"] < 0.08)),
    ]
    # Table 1 Micro Chip & Size
    s += [
        ("CHIP_Lock>=40", df["lock_top10_pct"].fillna(0) >= 40),
        ("CHIP_Lock>=55", df["lock_top10_pct"].fillna(0) >= 55),
        ("CHIP_RealMV<=25", df["real_free_mcap_yi"].fillna(999) <= 25),
        ("CHIP_RealMV<=40", df["real_free_mcap_yi"].fillna(999) <= 40),
        ("CHIP_RealMV>=50", df["real_free_mcap_yi"].fillna(0) >= 50),
        ("CHIP_RealMV>=100", df["real_free_mcap_yi"].fillna(0) >= 100),
        ("CHIP_DD20<=-15%", df["dd_from_20d_high"] <= -0.15),
        ("CHIP_DistMA20<0.05", df["dist_ma20"] < 0.05),
        ("CHIP_DistMA60<0", df["dist_ma60"] < 0.0),
        ("CHIP_Ret20<=0.10", df["ret_20d"] <= 0.10),
        ("CHIP_Ret60<=0.15", df["ret_60d"] <= 0.15),
        ("CHIP_AmtRatio>=2", df["amt_ratio_20d"] >= 2.0),
        ("CHIP_Turn<=10", df["turn_pct"] <= 10.0),
        ("CHIP_Turn[8,25]", (df["turn_pct"] >= 8.0) & (df["turn_pct"] <= 25.0)),
    ]
    # LHB / Margin / Funds / DNA
    s += [
        ("LHB_Inst>0.2", df["lhb_inst_net_yi"].fillna(0) >= 0.2),
        ("LHB_Inst>0.5", df["lhb_inst_net_yi"].fillna(0) >= 0.5),
        ("LHB_Youzi>0.2", df["lhb_youzi_net_yi"].fillna(0) >= 0.2),
        ("LHB_NoLasa(<10%)", (~df["lhb_listed"]) | (df["lhb_lasa_buy_pct"].fillna(0) < 10)),
        ("LHB_Listed_NoLasa", df["lhb_listed"] & (df["lhb_lasa_buy_pct"].fillna(0) < 10)),
        ("LHB_HighLasa(>25%)", df["lhb_listed"] & (df["lhb_lasa_buy_pct"].fillna(0) > 25)),
        ("LHB_North>0.2", df["lhb_north_net_yi"].fillna(0) >= 0.2),
        ("LHB_Quant>0.2", df["lhb_quant_net_yi"].fillna(0) >= 0.2),
        ("RZ_NetBuy>0.3", df["rzjme_yi"].fillna(0) >= 0.3),
        ("RZ_Share>=0.12", df["rz_amt_share"].fillna(0) >= 0.12),
        ("FUND_Cnt>=5", df["fund_cnt"] >= 5),
        ("FUND_Top50>=1", df["top50_pm_cnt"] >= 1),
        ("DNA_ZT60>=2", df["zt_cnt_60d"] >= 2),
        ("DNA_ZT60>=3", df["zt_cnt_60d"] >= 3),
        ("DNA_FirstZT(zt20==1)", df["zt_cnt_20d"] == 1),
        ("MKT_ZT>=60", df["mkt_zt_cnt"] >= 60),
        ("MKT_ZT<=45", df["mkt_zt_cnt"] <= 45),
        ("MKT_20cmZT>=8", df["mkt_20cm_zt"] >= 8),
        ("MKT_C3_5d>0", df["c300_ret_5d"] > 0.0),
    ]
    if is_zt_pool:
        s += [
            ("ZT_Early<=1000", df["first_seal_hhmm"].fillna(1500) <= 1000),
            ("ZT_Early<=1030", df["first_seal_hhmm"].fillna(1500) <= 1030),
            ("ZT_Late>=1330", df["first_seal_hhmm"].fillna(0) >= 1330),
            ("ZT_NoOpen(==0)", df["reopen_cnt"].fillna(-1) == 0),
            ("ZT_Reopen>=1", df["reopen_cnt"].fillna(0) >= 1),
            ("ZT_SealRatio>=0.20", df["seal_ratio"].fillna(0) >= 0.20),
            ("ZT_SealRatio>=0.50", df["seal_ratio"].fillna(0) >= 0.50),
            ("ZT_SealRatio<0.15", df["seal_ratio"].fillna(99) < 0.15),
        ]
    return s


def main() -> None:
    t0 = time.time()
    ctx = pe.build_pit_context(cutoff="2024-12-31")
    cand = pd.read_parquet(CACHE_DIR / "is_candidates_cache.parquet")
    cand = precompute_fast_returns(ctx, cand)
    print(f"[Step 2 IS-Only Scan] Loaded {len(cand)} IS candidates in {time.time() - t0:.2f}s", flush=True)

    # P1: 10cm 1-board
    p1 = cand[cand["mkt"].isin(["SH10", "SZ10"]) & cand["is_zt"] & (cand["streak"] == 1) & (~cand["is_yizi"]) & cand["clean_risk"]].copy()
    print("\n================ [IS] P1: 10cm 1-board (OPEN -> ZT_Ext) ================")
    scan_slices(p1, "r_ztext", build_feature_slices(p1, True), min_n=100)
    print("\n================ [IS] P1: 10cm 1-board (TOUCH_ZT Sweep -> ZT_Ext, ZhaBan in denom!) ================")
    scan_slices(p1, "r_touchzt_ext", build_feature_slices(p1, True), min_n=60)

    # P2: 20cm 1-board non-deep open (> -3%) AND 20cm strong >=10%
    p2_zt = cand[(cand["mkt"] == "20cm") & cand["is_zt"] & (cand["streak"] == 1) & (~cand["is_yizi"]) & cand["clean_risk"] & (cand["buy_op_ret"] > -0.03)].copy()
    print("\n================ [IS] P2A: 20cm 1-board Non-DeepOpen (> -3%) (OPEN -> D2C / ZT_Ext) ================")
    scan_slices(p2_zt, "r_ztext", build_feature_slices(p2_zt, True), min_n=40)
    print("\n================ [IS] P2A_D4C: 20cm 1-board Non-DeepOpen (> -3%) (OPEN -> D4C) ================")
    scan_slices(p2_zt, "r_d4c", build_feature_slices(p2_zt, True), min_n=40)
    p2_surge = cand[(cand["mkt"] == "20cm") & (cand["ret"] >= 0.10) & (~cand["is_zt"]) & cand["clean_risk"]].copy()
    print("\n================ [IS] P2B: 20cm Strong Surge >=10% Non-ZT (OPEN -> D3C) ================")
    scan_slices(p2_surge, "r_d3c", build_feature_slices(p2_surge, False), min_n=60)

    # P3: Midcap Surge / ZT amt >= 10yi
    p3 = cand[(cand["amt_yi"] >= 10.0) & (cand["ret"] >= 0.05) & cand["clean_risk"]].copy()
    print("\n================ [IS] P3: Midcap Amt>=10yi & Ret>=5% (OPEN -> D3C) ================")
    scan_slices(p3, "r_d3c", build_feature_slices(p3, False), min_n=60)
    print("\n================ [IS] P3_ZT_TOUCH: Midcap Amt>=10yi (TOUCH_ZT -> D2C) ================")
    scan_slices(p3, "r_touchzt_d2c", build_feature_slices(p3, False), min_n=40)

    # P4A: 10cm 2-board
    p4a = cand[cand["mkt"].isin(["SH10", "SZ10"]) & cand["is_zt"] & (cand["streak"] == 2) & (~cand["is_yizi"]) & cand["clean_risk"]].copy()
    print("\n================ [IS] P4A: 10cm 2-board (OPEN -> ZT_Ext) ================")
    scan_slices(p4a, "r_ztext", build_feature_slices(p4a, True), min_n=40)
    print("\n================ [IS] P4A_TOUCH: 10cm 2-board (TOUCH_ZT -> ZT_Ext) ================")
    scan_slices(p4a, "r_touchzt_ext", build_feature_slices(p4a, True), min_n=30)

    # P4B: 10cm Prev 2-3 board First-Break
    p4b = cand[cand["mkt"].isin(["SH10", "SZ10"]) & (cand["prev_streak"].isin([2, 3])) & (~cand["is_zt"]) & (~cand["is_dt"]) & cand["clean_risk"]].copy()
    print("\n================ [IS] P4B: 10cm Prev 2-3B First-Break (OPEN -> D2C / ZT_Ext) ================")
    scan_slices(p4b, "r_ztext", build_feature_slices(p4b, False), min_n=40)
    print("\n================ [IS] P4B_TOUCH: 10cm Prev 2-3B First-Break (TOUCH_ZT -> ZT_Ext) ================")
    scan_slices(p4b, "r_touchzt_ext", build_feature_slices(p4b, False), min_n=30)


if __name__ == "__main__":
    main()
