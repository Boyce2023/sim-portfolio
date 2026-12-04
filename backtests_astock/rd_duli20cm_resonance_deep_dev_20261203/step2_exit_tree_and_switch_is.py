#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_exit_tree_and_switch_is.py
================================
Strictly on IS (2021-01-01 .. 2024-12-31) ONLY!
1. Refines Pillar 1-4 candidate designs (Core Filters + Low-DOF Integer Scorecard).
2. Dissects Pillar 5 (Daily OHLC Exit Tree: D1 weak-close early cut, ZT extension, D2-D5 horizon, trail lock).
3. Dissects Pillar 6 (Causal Ecological Switch: Equity-Curve vs Regime MA20/60 vs Table 2 Q1 Density vs 20cm Premium).
4. Locks candidate specifications STRICTLY on IS before touching VAL (2025) or VAULT (2026).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import engine_eval as ev  # noqa: E402


def build_is_score_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clean, interpretable integer scorecard & gate flags (zero lookahead)."""
    d = df.copy()
    # Pillar 1: Clean 1d LHB + Market-normalized institutional net buy + clean seat structure
    d["p1_has_1d"] = d["lhb_1d_inst_net_yi"].fillna(0.0) >= 0.50
    d["p1_mkt1t_ge05"] = d["inst_1d_mkt1t_norm"].fillna(0.0) >= 0.50
    d["p1_mkt1t_ge07"] = d["inst_1d_mkt1t_norm"].fillna(0.0) >= 0.70
    d["p1_no_sell"] = d["lhb_1d_n_inst_neg"].fillna(0) == 0

    # Pillar 2: Liquidity & anti-overextension (works on both CYB and KCB)
    d["p2_amt_ge5"] = d["amt_yi"] >= 5.0
    d["p2_not_ext50"] = d["ret_20d"].fillna(0.0) <= 0.50
    d["p2_first_zt"] = d["streak"] == 1

    # Pillar 3: Atomic Table 2 Mainline Resonance (Dim A + B + C + D)
    d["p3_sub_unbroken"] = d["sub_F_spiral_break_alert"].fillna(0) == 0
    d["p3_low_ext_bleed"] = d["sub_ext_zt_amt_share"].fillna(1.0) <= 0.10
    d["p3_spread_ok"] = d["sub_rk_spread_2d"].fillna(0.0) >= 0.45
    d["p3_rot_in"] = d["sub_rk_rot_vel"].fillna(0.0) >= 0.45
    d["p3_q1"] = d["sub_quadrant"] == "Q1_Resonance"
    d["p3_q1q2"] = d["sub_quadrant"].isin(["Q1_Resonance", "Q2_StealthFlow"])
    d["p3_dualt4_45"] = d["dual_t4"].fillna(0.0) >= 45.0

    # Pillar 4: Entry open physics
    d["p4_no_red_gap"] = d["t1_open_ret"] >= -0.02

    # Clean Low-DOF Integer Scorecard (0..6 points, every point is a 1st-principles physical pillar!)
    # 1. Institutional Conviction normalized by market volume (>=0.7x 1T-norm) [+1]
    # 2. Institutional Pure Buy (zero selling inst seats on 1d LHB) [+1]
    # 3. Non-overextended structure (ret_20d <= 50%) [+1]
    # 4. Dim A + B Mainline Verification (Q1_Resonance or sub_rk_spread_2d >= 0.55) [+1]
    # 5. Dim C Rotation Inflow & Low External Bleed (sub_rk_rot_vel >= 0.50 & ext_zt_amt_share <= 0.08) [+1]
    # 6. Dim D Multi-Wave Healthy Resonance (dual_t4 >= 50 & best_sub_brk == 0) [+1]
    d["sc_6pt"] = (
        (d["inst_1d_mkt1t_norm"].fillna(0.0) >= 0.70).astype(int)
        + (d["lhb_1d_n_inst_neg"].fillna(1) == 0).astype(int)
        + (d["ret_20d"].fillna(99.0) <= 0.50).astype(int)
        + (d["sub_rk_spread_2d"].fillna(0.0) >= 0.50).astype(int)
        + ((d["sub_rk_rot_vel"].fillna(0.0) >= 0.50) & (d["sub_ext_zt_amt_share"].fillna(1.0) <= 0.08)).astype(int)
        + ((d["dual_t4"].fillna(0.0) >= 50.0) & (d["sub_F_spiral_break_alert"].fillna(1) == 0)).astype(int)
    )
    # Continuous tie-breaker ranking score combining the 4 pillars
    d["rank_score"] = (
        d["sc_6pt"] * 10.0
        + d["sub_rk_spread_2d"].fillna(0.5) * 4.0
        + d["sub_rk_rot_vel"].fillna(0.5) * 3.0
        - d["sub_ext_zt_amt_share"].fillna(0.05) * 20.0
        + np.clip(d["inst_1d_mkt1t_norm"].fillna(0.5), 0.0, 3.0) * 1.5
    )
    return d


def eval_is_slice(sub: pd.DataFrame, fwd_paths, cal, c300, exit_cfg: dict[str, Any], switch_fn=None, rank_col: str = "rank_score", cooldown: int = 4) -> dict[str, Any]:
    tdf = ev.simulate_df(sub, fwd_paths, exit_cfg, fee_rt=0.003)
    res_is = ev.eval_s1_and_ew(tdf, cal, c300, "2021-01-01", "2024-12-31", rank_col=rank_col, switch_fn=switch_fn, same_stock_cooldown=cooldown)
    yrs = {}
    for y in ("2021", "2022", "2023", "2024"):
        ry = ev.eval_s1_and_ew(tdf, cal, c300, f"{y}-01-01", f"{y}-12-31", rank_col=rank_col, switch_fn=switch_fn, same_stock_cooldown=cooldown)
        yrs[y] = {"n": ry["s1"]["n"], "mult": ry["s1"]["mult"], "ew_n": ry["ew"]["n"], "ew_coh": ry["ew"]["cohort_mult"], "ew_4s": ry["ew"]["slot4_mult"]}
    res_is["years"] = yrs
    return res_is


def make_equity_switch(mode: str, param: dict[str, Any]):
    """Build strictly causal equity-curve switch function."""
    def _sw(df: pd.DataFrame, d2i: dict[str, int]) -> pd.DataFrame:
        t = df[df["is_settled"]].sort_values(["buy_date", "rank_score", "code6"], ascending=[True, False, True], kind="mergesort").copy()
        # Note: track paper trades across settled cohorts or S1-like sequence
        # To avoid S1 path dependency inside EW vs S1, track settled individual trades chronologically
        # using unique daily cohort mean (so multi-stock days don't skew rolling k!)
        by_day = t.groupby("buy_date", sort=True).agg(
            exit_date=("exit_date", "max"),
            ret_pct=("net_ret", lambda s: float(s.mean() * 100.0)),
        ).reset_index()

        off_days = set()
        hist: list[tuple[str, float]] = []
        is_off = False
        cool_until = -1

        for r in by_day.itertuples(index=False):
            bd = str(r.buy_date)
            b_idx = d2i.get(bd, 0)
            settled = [x for x in hist if x[0] < bd]

            if mode == "sym_dual":
                if not is_off:
                    if len(settled) >= 3:
                        l3 = settled[-3:]
                        if sum(1 for x in l3 if x[1] > 0) <= 1 and float(np.mean([x[1] for x in l3])) < 0:
                            is_off = True
                    if len(settled) >= 2 and settled[-1][1] < param.get("loss2", -3.0) and settled[-2][1] < param.get("loss2", -3.0):
                        is_off = True
                else:
                    if len(settled) >= 1 and settled[-1][1] > param.get("rec1", 3.0):
                        is_off = False
                    elif len(settled) >= 2 and float(np.mean([settled[-1][1], settled[-2][1]])) > param.get("rec2", 1.0):
                        is_off = False
            elif mode == "roll_mean":
                k = int(param["k"])
                if not is_off:
                    if len(settled) >= k and float(np.mean([x[1] for x in settled[-k:]])) < param.get("off_thr", 0.0):
                        is_off = True
                        cool_until = b_idx + int(param.get("cool", 10))
                else:
                    if b_idx >= cool_until and len(settled) >= 1 and settled[-1][1] > param.get("rec1", 2.0):
                        is_off = False

            if is_off:
                off_days.add(bd)
            hist.append((str(r.exit_date), float(r.ret_pct)))

        return df[~df["buy_date"].isin(off_days)].copy()
    return _sw


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    fwd_paths = pickle.load(open(CACHE_DIR / "fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(CACHE_DIR / "market_daily_pit.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = ev.load_csi300_daily(cal)

    df = build_is_score_features(df)
    # Merge causal T0 market indicators onto df
    mkt_cols = [
        "date", "sz399107_dist_ma20", "sz399107_dist_ma60", "hs300_dist_ma20", "hs300_dist_ma60",
        "ew20cm_dist_ma20", "ew20cm_dist_ma60", "mkt_20cm_zt_1d_ret_ma5", "mkt_20cm_zt_1d_open_ma5",
        "t2_q1_cnt", "t2_q1_amt_share", "t2_q1q2_amt_share", "t2_brk_cnt", "t2_max_sub_t4",
    ]
    df = df.merge(mkt_df[mkt_cols], left_on="sig_date", right_on="date", how="left", suffixes=("", "_mkt"))
    if "date_mkt" in df.columns:
        df.drop(columns=["date_mkt"], inplace=True)

    is_df = df[df["sig_date"] <= "2024-12-31"].copy()

    # =========================================================================
    # 1. TEST SCORECARD MONOTONICITY & CORE POOL ON IS
    # =========================================================================
    print("================ [IS] SCORECARD MONOTONICITY ON CLEAN BASE ================")
    clean_base = is_df[
        is_df["p1_has_1d"] & is_df["p1_mkt1t_ge05"] & is_df["p2_amt_ge5"] & is_df["p3_sub_unbroken"]
    ].copy()
    clean_d4 = ev.simulate_df(clean_base, fwd_paths, {"base_h": 4}, fee_rt=0.003)
    for sc_v in sorted(clean_d4["sc_6pt"].unique()):
        s = clean_d4[clean_d4["sc_6pt"] == sc_v]["net_ret"]
        print(f"  sc_6pt == {sc_v} | n={len(s):3d} | wr={(s>0).mean()*100:5.1f}% | mean={s.mean()*100:+6.2f}% | med={s.median()*100:+6.2f}%")

    # Compare 3 clean low-DOF candidate pools on IS (at D4_Close before Pillar 5!)
    pools_is = {
        "P_Core_A (1d>=0.5 & mkt1T>=0.5 & amt>=5 & ret20<=50 & sub_brk==0 & low_bleed<=0.10 & sp2d>=0.45)": is_df[
            is_df["p1_has_1d"] & is_df["p1_mkt1t_ge05"] & is_df["p2_amt_ge5"] & is_df["p2_not_ext50"]
            & is_df["p3_sub_unbroken"] & is_df["p3_low_ext_bleed"] & is_df["p3_spread_ok"]
        ].copy(),
        "P_Core_B (1d>=0.5 & mkt1T>=0.5 & amt>=5 & sub_brk==0 & sc_6pt>=3)": clean_base[clean_base["sc_6pt"] >= 3].copy(),
        "P_Core_C (1d>=0.5 & mkt1T>=0.5 & amt>=5 & sub_brk==0 & sc_6pt>=4)": clean_base[clean_base["sc_6pt"] >= 4].copy(),
        "P_Core_D (1d>=0.5 & mkt1T>=0.5 & amt>=5 & ret20<=50 & sub_brk==0 & Q1 & sp2d>=0.50)": is_df[
            is_df["p1_has_1d"] & is_df["p1_mkt1t_ge05"] & is_df["p2_amt_ge5"] & is_df["p2_not_ext50"]
            & is_df["p3_sub_unbroken"] & is_df["p3_q1"] & (is_df["sub_rk_spread_2d"] >= 0.50)
        ].copy(),
    }
    print("\n================ [IS] CANDIDATE CORE POOLS (D4_Close, no P5/P6 yet) ================")
    for nm, sub in pools_is.items():
        r = eval_is_slice(sub, fwd_paths, cal, c300, {"base_h": 4})
        s1, ew = r["s1"], r["ew"]
        yr_s = " | ".join(f"{y}:{v['mult']:.2f}x" for y, v in r["years"].items())
        print(f"  {nm[:72]:72s} | pool={r['n_pool']:3d} | S1 n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}% | EW coh={ew['cohort_mult']:5.2f}x 4s={ew['slot4_mult']:5.2f}x | {yr_s}")

    # =========================================================================
    # 2. PILLAR 5: DAILY OHLC EXIT TREE ENGINEERING STRICTLY ON IS
    # =========================================================================
    print("\n================ [IS] PILLAR 5 EXIT TREE DISSECTION (ON P_Core_A & P_Core_B) ================")
    exit_variants = [
        ("E0_D2_Close", {"base_h": 2}),
        ("E0_D3_Close", {"base_h": 3}),
        ("E0_D4_Close (raw proto)", {"base_h": 4}),
        ("E0_D5_Close", {"base_h": 5}),
        ("E1_D3_ZTExt8", {"base_h": 3, "zt_extend": True, "max_h": 8}),
        ("E1_D4_ZTExt8", {"base_h": 4, "zt_extend": True, "max_h": 8}),
        ("E2_D4_D1Weak(-5% intra->D2Open)", {"base_h": 4, "d1_cut_mode": "intraday", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_open"}),
        ("E2_D4_D1Weak(-4% intra->D2Open)", {"base_h": 4, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}),
        ("E2_D4_D1Weak(-3% intra->D2Open)", {"base_h": 4, "d1_cut_mode": "intraday", "d1_cut_thr": -0.03, "d1_cut_exec": "D2_open"}),
        ("E2_D4_D1Weak(-5% ret->D2Open)", {"base_h": 4, "d1_cut_mode": "red_ret", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_open"}),
        ("E2_D4_D1Weak(-3% ret->D2Open)", {"base_h": 4, "d1_cut_mode": "red_ret", "d1_cut_thr": -0.03, "d1_cut_exec": "D2_open"}),
        ("E2_D4_D1Weak(-5% intra->D2Close)", {"base_h": 4, "d1_cut_mode": "intraday", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_close"}),
        ("E3_D3_ZTExt8_D1Weak(-5% intra->D2Open)", {"base_h": 3, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_open"}),
        ("E3_D4_ZTExt8_D1Weak(-5% intra->D2Open)", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_open"}),
        ("E3_D4_ZTExt8_D1Weak(-4% intra->D2Open)", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}),
        ("E3_D4_ZTExt8_D1Weak(-5% ret->D2Open)", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "red_ret", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_open"}),
        ("E4_D4_ZTExt8_D1(-4%)+Trail(12/6)", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open", "trail_mode": "gain_lock", "trail_arm": 0.12, "trail_dd": 0.06}),
        ("E4_D5_ZTExt8_D1(-4%)+Trail(12/6)", {"base_h": 5, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open", "trail_mode": "gain_lock", "trail_arm": 0.12, "trail_dd": 0.06}),
    ]
    for p_nm in ("P_Core_A (1d>=0.5 & mkt1T>=0.5 & amt>=5 & ret20<=50 & sub_brk==0 & low_bleed<=0.10 & sp2d>=0.45)", "P_Core_B (1d>=0.5 & mkt1T>=0.5 & amt>=5 & sub_brk==0 & sc_6pt>=3)"):
        print(f"\n  --- Pool: {p_nm[:65]} ---")
        sub = pools_is[p_nm]
        for enm, ecfg in exit_variants:
            r = eval_is_slice(sub, fwd_paths, cal, c300, ecfg)
            s1, ew = r["s1"], r["ew"]
            print(f"    {enm:40s} | S1 n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}% | EW coh={ew['cohort_mult']:5.2f}x 4s={ew['slot4_mult']:5.2f}x(mdd={ew['slot4_mdd']:4.1f}%)")

    # Also test Pillar 4 open_ret filters ON TOP OF P_Core_A + E3_D4_ZTExt8_D1Weak(-4% intra->D2Open) strictly on IS
    print("\n================ [IS] PILLAR 4 OPEN PHYSICS WITH EXIT TREE ================")
    e_best_is = {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}
    sub_a = pools_is["P_Core_A (1d>=0.5 & mkt1T>=0.5 & amt>=5 & ret20<=50 & sub_brk==0 & low_bleed<=0.10 & sp2d>=0.45)"]
    for o_nm, om in [
        ("All non-yizi open", pd.Series(True, index=sub_a.index)),
        ("open >= -3%", sub_a["t1_open_ret"] >= -0.03),
        ("open >= -2%", sub_a["t1_open_ret"] >= -0.02),
        ("open >= 0%", sub_a["t1_open_ret"] >= 0.00),
        ("open <= +10%", sub_a["t1_open_ret"] <= 0.10),
        ("open <= +8%", sub_a["t1_open_ret"] <= 0.08),
        ("open [-2%, +10%]", (sub_a["t1_open_ret"] >= -0.02) & (sub_a["t1_open_ret"] <= 0.10)),
        ("open [-2%, +8%]", (sub_a["t1_open_ret"] >= -0.02) & (sub_a["t1_open_ret"] <= 0.08)),
    ]:
        r = eval_is_slice(sub_a[om], fwd_paths, cal, c300, e_best_is)
        s1, ew = r["s1"], r["ew"]
        print(f"    {o_nm:22s} | pool={r['n_pool']:3d} | S1 n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}% | EW coh={ew['cohort_mult']:5.2f}x 4s={ew['slot4_mult']:5.2f}x")

    # =========================================================================
    # 3. PILLAR 6: CAUSAL ECOLOGICAL ON/OFF SWITCH STRICTLY ON IS
    # =========================================================================
    print("\n================ [IS] PILLAR 6 CAUSAL ECOLOGICAL SWITCHES (ON P_Core_A & P_Core_B) ================")
    for p_nm in ("P_Core_A (1d>=0.5 & mkt1T>=0.5 & amt>=5 & ret20<=50 & sub_brk==0 & low_bleed<=0.10 & sp2d>=0.45)", "P_Core_B (1d>=0.5 & mkt1T>=0.5 & amt>=5 & sub_brk==0 & sc_6pt>=3)"):
        print(f"\n  --- Pool: {p_nm[:65]} (Exit=E3_D4_ZTExt8_D1Weak-4%) ---")
        sub = pools_is[p_nm]
        sw_tests = [
            ("NO_SWITCH", None, sub),
            ("EQ_SymDual (3L2/2<-3% | rec>3%/2>1%)", make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0}), sub),
            ("EQ_Roll5Mean<0_Cool10", make_equity_switch("roll_mean", {"k": 5, "off_thr": 0.0, "cool": 10, "rec1": 2.0}), sub),
            ("REG_SZ399107 > MA20", None, sub[sub["sz399107_dist_ma20"].fillna(0) > 0]),
            ("REG_SZ399107 > MA60", None, sub[sub["sz399107_dist_ma60"].fillna(0) > 0]),
            ("REG_SZ399107 > MA20 or MA60", None, sub[(sub["sz399107_dist_ma20"].fillna(-1) > 0) | (sub["sz399107_dist_ma60"].fillna(-1) > 0)]),
            ("REG_EW20cm > MA20", None, sub[sub["ew20cm_dist_ma20"].fillna(0) > 0]),
            ("REG_EW20cm > MA60", None, sub[sub["ew20cm_dist_ma60"].fillna(0) > 0]),
            ("REG_HS300 > MA20", None, sub[sub["hs300_dist_ma20"].fillna(0) > 0]),
            ("REG_20cmZT_1d_MA5 > -1%", None, sub[sub["mkt_20cm_zt_1d_ret_ma5"].fillna(0) > -0.01]),
            ("REG_20cmZT_1d_MA5 > 0%", None, sub[sub["mkt_20cm_zt_1d_ret_ma5"].fillna(0) > 0.0]),
            ("REG_T2_Q1_cnt >= 3", None, sub[sub["t2_q1_cnt"].fillna(0) >= 3]),
            ("REG_T2_Q1_cnt >= 5", None, sub[sub["t2_q1_cnt"].fillna(0) >= 5]),
            ("REG_T2_Q1Q2_amt_share >= 15%", None, sub[sub["t2_q1q2_amt_share"].fillna(0) >= 0.15]),
            ("COMBO: SymDual AND SZ>MA20", make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0}), sub[sub["sz399107_dist_ma20"].fillna(0) > 0]),
            ("COMBO: (SZ>MA20 or Q1>=5)", None, sub[(sub["sz399107_dist_ma20"].fillna(-1) > 0) | (sub["t2_q1_cnt"].fillna(0) >= 5)]),
            ("COMBO: (EW20>MA20 or ZT1dMA5>0)", None, sub[(sub["ew20cm_dist_ma20"].fillna(-1) > 0) | (sub["mkt_20cm_zt_1d_ret_ma5"].fillna(-1) > 0.0)]),
        ]
        for s_nm, sw_f, s_df in sw_tests:
            r = eval_is_slice(s_df, fwd_paths, cal, c300, e_best_is, switch_fn=sw_f)
            s1, ew = r["s1"], r["ew"]
            yr_s = " ".join(f"{y[2:]}:{v['mult']:.2f}x" for y, v in r["years"].items())
            print(f"    {s_nm:36s} | n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd']:4.1f}% sh={s1['sharpe']:4.2f} | 4s={ew['slot4_mult']:5.2f}x(mdd={ew['slot4_mdd']:4.1f}%) | {yr_s}")


if __name__ == "__main__":
    main()
