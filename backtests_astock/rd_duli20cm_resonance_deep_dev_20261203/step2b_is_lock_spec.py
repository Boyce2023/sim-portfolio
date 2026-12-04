#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_is_lock_spec.py
======================
Strictly on IS (2021-01-01..2024-12-31) ONLY!
Fine-checks clean low-DOF specifications (4-6 rules total) across 30bps & 80bps on IS
to lock the EXACT strategy rules before blind VAL (2025) and VAULT (2026) evaluation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import warnings
from pathlib import Path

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
from step2_exit_tree_and_switch_is import build_is_score_features, eval_is_slice, make_equity_switch  # noqa: E402


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    fwd_paths = pickle.load(open(CACHE_DIR / "fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(CACHE_DIR / "market_daily_pit.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = ev.load_csi300_daily(cal)

    # Also build causal EW20cm MA40/MA50/MA60/MA80 & SZ399107 MA40/50/60 strictly <= 2024-12-31
    ew20_nav = (1.0 + mkt_df["mkt_20cm_ew_ret"].fillna(0.0)).cumprod()
    for win in (20, 40, 50, 60, 80):
        mkt_df[f"ew20cm_gt_ma{win}"] = ew20_nav > ew20_nav.rolling(win, min_periods=max(10, win // 2)).mean()

    df = build_is_score_features(df)
    mkt_cols = [
        "date", "sz399107_dist_ma20", "sz399107_dist_ma60", "hs300_dist_ma20", "hs300_dist_ma60",
        "ew20cm_dist_ma20", "ew20cm_dist_ma60", "mkt_20cm_zt_1d_ret_ma5", "t2_q1_cnt",
        "ew20cm_gt_ma20", "ew20cm_gt_ma40", "ew20cm_gt_ma50", "ew20cm_gt_ma60", "ew20cm_gt_ma80",
    ]
    df = df.merge(mkt_df[mkt_cols], left_on="sig_date", right_on="date", how="left", suffixes=("", "_mkt"))
    if "date_mkt" in df.columns:
        df.drop(columns=["date_mkt"], inplace=True)

    is_df = df[df["sig_date"] <= "2024-12-31"].copy()

    # Check clean 4-rule vs 6-rule gate & scorecard on IS
    # Notice: what if we test a clean 5-factor integer score (0..5) vs clean hard gates?
    # Let's define Pool_Clean = 1d>=0.5 & mkt1T>=0.5 & amt>=5 & sub_brk==0
    base_clean = is_df[
        is_df["p1_has_1d"] & is_df["p1_mkt1t_ge05"] & is_df["p2_amt_ge5"] & is_df["p3_sub_unbroken"]
    ].copy()

    # Compare exit trees on base_clean & sc>=3 & sc>=4 at BOTH 30bps and 80bps
    ex_cands = [
        ("D4_Close", {"base_h": 4}),
        ("D4_ZTExt8", {"base_h": 4, "zt_extend": True, "max_h": 8}),
        ("D4_ZTExt8_D1Intra(-4%)_D2Open", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}),
        ("D4_ZTExt8_D1Intra(-5%)_D2Open", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_open"}),
        ("D4_ZTExt8_D1Intra(-4%)_D2Close", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_close"}),
        ("D4_ZTExt8_D1Intra(-5%)_D2Close", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.05, "d1_cut_exec": "D2_close"}),
        ("D4_ZTExt8_D1RedRet(-4%)_D2Open", {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "red_ret", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}),
    ]
    print("=== [IS] EXIT TREE VARIANTS ON sc_6pt>=3 (30bps & 80bps) ===")
    sc3 = base_clean[base_clean["sc_6pt"] >= 3].copy()
    for enm, ecfg in ex_cands:
        t30 = ev.simulate_df(sc3, fwd_paths, ecfg, fee_rt=0.003)
        t80 = ev.simulate_df(sc3, fwd_paths, ecfg, fee_rt=0.008)
        r30 = ev.eval_s1_and_ew(t30, cal, c300, "2021-01-01", "2024-12-31", rank_col="rank_score", same_stock_cooldown=4)
        r80 = ev.eval_s1_and_ew(t80, cal, c300, "2021-01-01", "2024-12-31", rank_col="rank_score", same_stock_cooldown=4)
        s30, s80 = r30["s1"], r80["s1"]
        print(f"  {enm:32s} | 30bps: S1 n={s30['n']:2d} wr={s30['wr']:4.1f}% mean={s30['mean']:+5.2f}% mult={s30['mult']:5.2f}x mdd={s30['mdd']:4.1f}% ex3={s30['ex3_mult']:4.2f}x | 80bps: mult={s80['mult']:5.2f}x | EW4s={r30['ew']['slot4_mult']:4.2f}x")

    print("\n=== [IS] SWITCH NEIGHBORHOOD SMOOTHNESS ON sc_6pt>=3 (E=D4_ZTExt8_D1Intra(-4%)_D2Open) ===")
    ecfg = {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}
    for snm, sdf, swf in [
        ("No Switch", sc3, None),
        ("ew20cm > MA20", sc3[sc3["ew20cm_gt_ma20"].fillna(False)], None),
        ("ew20cm > MA40", sc3[sc3["ew20cm_gt_ma40"].fillna(False)], None),
        ("ew20cm > MA50", sc3[sc3["ew20cm_gt_ma50"].fillna(False)], None),
        ("ew20cm > MA60", sc3[sc3["ew20cm_gt_ma60"].fillna(False)], None),
        ("ew20cm > MA80", sc3[sc3["ew20cm_gt_ma80"].fillna(False)], None),
        ("SZ399107 > MA20 or MA60", sc3[(sc3["sz399107_dist_ma20"].fillna(-1)>0) | (sc3["sz399107_dist_ma60"].fillna(-1)>0)], None),
        ("SymDual (3L2/2<-3%)", sc3, make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0})),
        ("SymDual OR ew20cm>MA60? (Union)", sc3, None),  # skip
        ("ew20cm>MA60 + SymDual", sc3[sc3["ew20cm_gt_ma60"].fillna(False)], make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0})),
    ]:
        if snm == "SymDual OR ew20cm>MA60? (Union)":
            continue
        r = eval_is_slice(sdf, fwd_paths, cal, c300, ecfg, switch_fn=swf)
        s1, ew = r["s1"], r["ew"]
        yrs = " ".join(f"{y[2:]}:{v['mult']:.2f}x" for y, v in r["years"].items())
        print(f"  {snm:28s} | n={s1['n']:2d} wr={s1['wr']:4.1f}% mean={s1['mean']:+5.2f}% mult={s1['mult']:5.2f}x ex3={s1['ex3_mult']:4.2f}x mdd={s1['mdd']:4.1f}% sh={s1['sharpe']:4.2f} cal={s1['calmar']:4.2f} | 4s={ew['slot4_mult']:4.2f}x(mdd={ew['slot4_mdd']:4.1f}%) | {yrs}")

    print("\n=== [IS] CHECK sc_6pt>=3 vs sc_6pt>=4 WITH ew20cm>MA60 & D4_ZTExt8_D1(-4%)_D2Open ===")
    for th in (2, 3, 4, 5):
        sub_t = base_clean[base_clean["sc_6pt"] >= th].copy()
        r_raw = eval_is_slice(sub_t, fwd_paths, cal, c300, ecfg)
        r_sw = eval_is_slice(sub_t[sub_t["ew20cm_gt_ma60"].fillna(False)], fwd_paths, cal, c300, ecfg)
        print(f"  sc_6pt>={th} | NoSW: n={r_raw['s1']['n']:2d} mult={r_raw['s1']['mult']:5.2f}x ex3={r_raw['s1']['ex3_mult']:4.2f}x mdd={r_raw['s1']['mdd']:4.1f}% | ew20>MA60: n={r_sw['s1']['n']:2d} wr={r_sw['s1']['wr']:4.1f}% mean={r_sw['s1']['mean']:+5.2f}% mult={r_sw['s1']['mult']:5.2f}x ex3={r_sw['s1']['ex3_mult']:4.2f}x mdd={r_sw['s1']['mdd']:4.1f}%")


if __name__ == "__main__":
    main()
