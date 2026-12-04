#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_dissect_pillars_1_to_4.py
===============================
Rigorous, ZERO-PEEKING dissection of Pillars 1 to 4 strictly on IS (2021-01-01..2024-12-31),
plus structural-invariance audits across IS / VAL (2025) / VAULT (2026) for 1d-vs-3d LHB and CYB-vs-KCB.

Includes complete atomic-level scan of ALL 65+ Table 2 columns across Dim A / B / C / D on IS!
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
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import engine_eval as ev  # noqa: E402


def period_mask(df: pd.DataFrame, p: str) -> pd.Series:
    d = df["sig_date"]
    if p == "IS":
        return d <= "2024-12-31"
    if p == "VAL":
        return (d >= "2025-01-01") & (d <= "2025-12-31")
    if p == "VAULT":
        return d >= "2026-01-01"
    if p == "2026Q4":
        return d >= "2026-10-01"
    return pd.Series(True, index=df.index)


def quick_group_stats(sub: pd.DataFrame, ret_col: str = "d4_net_030") -> dict[str, Any]:
    s = sub[sub[ret_col].notna()].copy()
    if s.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "coh_mult": 1.0}
    r = s[ret_col].to_numpy(dtype=np.float64)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    coh = s.groupby("buy_date")[ret_col].mean()
    coh_m = float(np.prod(1.0 + coh.to_numpy(dtype=np.float64)))
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2),
        "med": round(float(np.median(r) * 100.0), 2),
        "plr": round(plr, 2),
        "coh_mult": round(coh_m, 3),
    }


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    fwd_paths = pickle.load(open(CACHE_DIR / "fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(CACHE_DIR / "market_daily_pit.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = ev.load_csi300_daily(cal)

    # Simulate D4 baseline with exact engine for full parity
    df = ev.simulate_df(df, fwd_paths, {"base_h": 4}, fee_rt=0.003)
    df["d4_ret"] = df["net_ret"]

    out: dict[str, Any] = {}

    # =========================================================================
    # PILLAR 1: LHB BOARD-TYPE (1d vs 3d) & NORMALIZED CONVICTION & SEATS
    # =========================================================================
    print("\n================ [PILLAR 1] LHB BOARD-TYPE & SEAT DISSECTION ================")
    p1_board = []
    for p_nm in ("IS", "VAL", "VAULT"):
        pm = period_mask(df, p_nm)
        for lbl, m in [
            ("All >=0.5yi", pm),
            ("All >=0.8yi (raw max)", pm & (df["lhb_inst_net_yi"] >= 0.8)),
            ("1d Board Only/Pref (lhb_has_1d & inst_1d>=0.5)", pm & (df["lhb_has_1d"].fillna(False)) & (df["lhb_1d_inst_net_yi"].fillna(-99) >= 0.5)),
            ("1d Board >=0.8yi (inst_1d>=0.8)", pm & (df["lhb_1d_inst_net_yi"].fillna(-99) >= 0.8)),
            ("3d-Only Board (no 1d, inst>=0.5)", pm & (df["lhb_is_3d_only"].fillna(False))),
            ("3d-Only Board (no 1d, inst>=0.8)", pm & (df["lhb_is_3d_only"].fillna(False)) & (df["lhb_inst_net_yi"] >= 0.8)),
            ("Inflated by 3d (best_is_3d & inst_1d<0.8, max>=0.8)", pm & (df["lhb_best_is_3d"].fillna(False)) & (df["lhb_1d_inst_net_yi"].fillna(0) < 0.8) & (df["lhb_inst_net_yi"] >= 0.8)),
        ]:
            st = quick_group_stats(df[m], "d4_ret")
            p1_board.append({"period": p_nm, "slice": lbl, **st})
            print(f"  {p_nm:5s} | {lbl:52s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% med={st['med']:+6.2f}% plr={st['plr']:4.2f} coh={st['coh_mult']:6.3f}x")
    out["p1_board_1d_vs_3d"] = p1_board

    # On IS strictly: test thresholds of inst_net_yi (max vs 1d) & normalized conviction & seat structure
    is_df = df[period_mask(df, "IS")].copy()
    is_1d = is_df[is_df["lhb_has_1d"].fillna(False)].copy()
    print("\n--- [PILLAR 1 ON IS ONLY] Normalized Conviction & Seat Structure (on IS >=0.5yi, 1d preferred) ---")
    p1_is_norm = []
    for lbl, sub, col, qs in [
        ("inst_1d_yi", is_1d, "lhb_1d_inst_net_yi", [0.5, 0.6, 0.8, 1.0, 1.2]),
        ("inst_max_yi", is_df, "lhb_inst_net_yi", [0.5, 0.6, 0.8, 1.0, 1.2]),
        ("inst_1d / amt_yi", is_1d, "inst_1d_over_amt", [0.03, 0.05, 0.07, 0.10, 0.15]),
        ("inst_1d / real_free_mcap", is_1d, "inst_1d_over_rfm", [0.005, 0.01, 0.015, 0.02, 0.03]),
        ("inst_1d / mkt_1T_norm", is_1d, "inst_1d_mkt1t_norm", [0.5, 0.8, 1.0, 1.2, 1.5]),
        ("inst_max / amt_yi", is_df, "inst_max_over_amt", [0.03, 0.05, 0.07, 0.10, 0.15]),
        ("inst_max / mkt_1T_norm", is_df, "inst_max_mkt1t_norm", [0.5, 0.8, 1.0, 1.2, 1.5]),
    ]:
        for th in qs:
            m = sub[col].fillna(-999) >= th
            st = quick_group_stats(sub[m], "d4_ret")
            p1_is_norm.append({"metric": lbl, "thr": th, **st})
            print(f"  IS | {lbl:25s} >= {th:6.3f} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% plr={st['plr']:4.2f} coh={st['coh_mult']:6.3f}x")
    out["p1_is_norm"] = p1_is_norm

    print("\n--- [PILLAR 1 ON IS ONLY] Seat Structure (1d & max) ---")
    p1_is_seats = []
    for lbl, m in [
        ("IS 1d n_inst_pos == 1", (is_1d["lhb_1d_n_inst_pos"] == 1)),
        ("IS 1d n_inst_pos >= 2", (is_1d["lhb_1d_n_inst_pos"] >= 2)),
        ("IS 1d n_inst_pos >= 3", (is_1d["lhb_1d_n_inst_pos"] >= 3)),
        ("IS 1d inst_no_sell_seat (n_neg==0)", (is_1d["lhb_1d_n_inst_neg"] == 0)),
        ("IS 1d inst_has_sell_seat (n_neg>=1)", (is_1d["lhb_1d_n_inst_neg"] >= 1)),
        ("IS 1d inst_net_ratio >= 0.80", (is_1d["inst_1d_net_ratio"] >= 0.80)),
        ("IS 1d inst_net_ratio < 0.80", (is_1d["inst_1d_net_ratio"] < 0.80)),
        ("IS 1d lasa_buy_pct == 0", (is_1d["lhb_1d_lasa_buy_pct"] == 0)),
        ("IS 1d lasa_buy_pct > 10%", (is_1d["lhb_1d_lasa_buy_pct"] > 10.0)),
        ("IS 1d youzi_net > 0", (is_1d["lhb_1d_youzi_net_yi"] > 0.0)),
        ("IS 1d youzi_net < 0", (is_1d["lhb_1d_youzi_net_yi"] < 0.0)),
        ("IS 1d quant_net > 0", (is_1d["lhb_1d_quant_net_yi"] > 0.0)),
        ("IS 1d north_net > 0", (is_1d["lhb_1d_north_net_yi"] > 0.0)),
        ("IS 1d inst_1d >= 0.8 & n_pos >= 2", (is_1d["lhb_1d_inst_net_yi"] >= 0.8) & (is_1d["lhb_1d_n_inst_pos"] >= 2)),
        ("IS 1d inst_1d >= 0.8 & n_pos == 1", (is_1d["lhb_1d_inst_net_yi"] >= 0.8) & (is_1d["lhb_1d_n_inst_pos"] == 1)),
    ]:
        st = quick_group_stats(is_1d[m], "d4_ret")
        p1_is_seats.append({"slice": lbl, **st})
        print(f"  {lbl:38s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% plr={st['plr']:4.2f} coh={st['coh_mult']:6.3f}x")
    out["p1_is_seats"] = p1_is_seats

    # =========================================================================
    # PILLAR 2: BOARD SPLIT (CYB 300/301 vs KCB 688/689) & STOCK / MICRO TAPE
    # =========================================================================
    print("\n================ [PILLAR 2] CYB vs KCB ACROSS ALL 3 PERIODS ================")
    p2_board = []
    for p_nm in ("IS", "VAL", "VAULT", "2026Q4"):
        pm = period_mask(df, p_nm)
        for th_lbl, th_m in [("All>=0.5", pd.Series(True, index=df.index)), ("Inst>=0.8", df["lhb_inst_net_yi"] >= 0.8), ("1d_Inst>=0.8", df["lhb_1d_inst_net_yi"].fillna(0) >= 0.8)]:
            for b_nm in ("CYB", "KCB"):
                st = quick_group_stats(df[pm & th_m & (df["board_20cm"] == b_nm)], "d4_ret")
                p2_board.append({"period": p_nm, "pool": th_lbl, "board": b_nm, **st})
                print(f"  {p_nm:6s} | {th_lbl:11s} | {b_nm} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% med={st['med']:+6.2f}% coh={st['coh_mult']:6.3f}x")
    out["p2_cyb_vs_kcb"] = p2_board

    print("\n--- [PILLAR 2 ON IS ONLY] Streak, Prior Run-Up, Cap, Turnover, Micro-Tape ---")
    p2_is_feats = []
    for lbl, m in [
        ("IS streak == 1 (first board)", is_df["streak"] == 1),
        ("IS streak >= 2 (multi board)", is_df["streak"] >= 2),
        ("IS zt_cnt_20d == 1", is_df["zt_cnt_20d"] == 1),
        ("IS zt_cnt_20d >= 2", is_df["zt_cnt_20d"] >= 2),
        ("IS ret_20d <= 25%", is_df["ret_20d"] <= 0.25),
        ("IS ret_20d (25%..50%]", (is_df["ret_20d"] > 0.25) & (is_df["ret_20d"] <= 0.50)),
        ("IS ret_20d > 50%", is_df["ret_20d"] > 0.50),
        ("IS real_free_mcap <= 40yi", is_df["real_free_mcap_yi"] <= 40.0),
        ("IS real_free_mcap 40..100yi", (is_df["real_free_mcap_yi"] > 40.0) & (is_df["real_free_mcap_yi"] <= 100.0)),
        ("IS real_free_mcap > 100yi", is_df["real_free_mcap_yi"] > 100.0),
        ("IS amt_yi < 5yi", is_df["amt_yi"] < 5.0),
        ("IS amt_yi 5..15yi", (is_df["amt_yi"] >= 5.0) & (is_df["amt_yi"] <= 15.0)),
        ("IS amt_yi > 15yi", is_df["amt_yi"] > 15.0),
        ("IS turn_pct < 15%", is_df["turn_pct"] < 15.0),
        ("IS turn_pct 15..30%", (is_df["turn_pct"] >= 15.0) & (is_df["turn_pct"] <= 30.0)),
        ("IS turn_pct > 30%", is_df["turn_pct"] > 30.0),
        ("IS first_seal <= 1030", is_df["first_seal_hhmm"].fillna(9999) <= 1030),
        ("IS first_seal 1031..1400", (is_df["first_seal_hhmm"] > 1030) & (is_df["first_seal_hhmm"] <= 1400)),
        ("IS first_seal > 1400", is_df["first_seal_hhmm"].fillna(0) > 1400),
        ("IS reopen_cnt == 0", is_df["reopen_cnt"].fillna(0) == 0),
        ("IS reopen_cnt >= 1", is_df["reopen_cnt"].fillna(0) >= 1),
        ("IS t0_is_yizi == False", ~is_df["is_yizi"]),
        ("IS t0_is_yizi == True", is_df["is_yizi"]),
        ("IS fund_cnt >= 10", is_df["fund_cnt"] >= 10),
        ("IS top50_pm_cnt >= 1", is_df["top50_pm_cnt"] >= 1),
        ("IS days_since_prev_sig >= 4", is_df["days_since_prev_sig"] >= 4),
        ("IS days_since_prev_sig < 4 (repeat)", is_df["days_since_prev_sig"] < 4),
    ]:
        st = quick_group_stats(is_df[m], "d4_ret")
        p2_is_feats.append({"slice": lbl, **st})
        print(f"  {lbl:36s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% plr={st['plr']:4.2f}")
    out["p2_is_stock_feats"] = p2_is_feats

    # =========================================================================
    # PILLAR 3: FULL ATOMIC TABLE 2 MAINLINE RESONANCE DISSECTION ON IS
    # =========================================================================
    print("\n================ [PILLAR 3] ATOMIC TABLE 2 DISSECTION STRICTLY ON IS ================")
    # Scan ALL numeric atomic Table 2 columns (sub_* and sw2_*) on IS (>=0.5yi & 1d preferred)
    t2_num_cols = [
        c for c in is_df.columns
        if (c.startswith("sub_") or c.startswith("sw2_") or c.startswith("dual_") or c in ("any_brk", "any_q1_res", "any_q4_bleed", "all_q3_noise", "nb_sub_brk", "nb_sub_t4", "any_sub_unbroken_45"))
        and is_df[c].dtype.kind in "fiub"
        and "avail_flag" not in c
    ]
    atomic_scan = []
    y_is = is_df["d4_ret"].to_numpy(dtype=np.float64)
    for col in t2_num_cols:
        x = pd.to_numeric(is_df[col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y_is)
        if valid.sum() < 50:
            continue
        xv, yv = x[valid], y_is[valid]
        if np.std(xv) < 1e-12:
            continue
        rho, pval = stats.spearmanr(xv, yv)
        # Split top 40% vs bottom 40% (or binary 0/1)
        uniq = np.unique(xv)
        if len(uniq) <= 2:
            m_hi = xv == uniq[-1]
            m_lo = xv == uniq[0]
            split_desc = f"val=={uniq[-1]:.1f} vs {uniq[0]:.1f}"
        else:
            q60, q40 = np.nanpercentile(xv, 60), np.nanpercentile(xv, 40)
            m_hi = xv >= q60
            m_lo = xv <= q40
            split_desc = f"top40(>={q60:.2f}) vs bot40(<={q40:.2f})"
        hi_mean = float(yv[m_hi].mean() * 100.0) if m_hi.sum() >= 10 else np.nan
        lo_mean = float(yv[m_lo].mean() * 100.0) if m_lo.sum() >= 10 else np.nan
        hi_wr = float((yv[m_hi] > 0).mean() * 100.0) if m_hi.sum() >= 10 else np.nan
        lo_wr = float((yv[m_lo] > 0).mean() * 100.0) if m_lo.sum() >= 10 else np.nan
        spread = hi_mean - lo_mean if (np.isfinite(hi_mean) and np.isfinite(lo_mean)) else 0.0
        atomic_scan.append({
            "col": col,
            "spearman_r": round(float(rho), 4),
            "p_val": round(float(pval), 4),
            "n_hi": int(m_hi.sum()),
            "hi_wr": round(hi_wr, 1),
            "hi_mean": round(hi_mean, 2),
            "n_lo": int(m_lo.sum()),
            "lo_wr": round(lo_wr, 1),
            "lo_mean": round(lo_mean, 2),
            "spread_pp": round(spread, 2),
            "split": split_desc,
        })
    atomic_scan.sort(key=lambda r: abs(r["spearman_r"]), reverse=True)
    print("  Top 25 Atomic Table 2 Factors on IS (by |Spearman r| with D4 net_ret):")
    for r in atomic_scan[:25]:
        print(f"    {r['col']:32s} | rho={r['spearman_r']:+.4f} (p={r['p_val']:.3f}) | hi({r['n_hi']:3d}): {r['hi_wr']:4.1f}% {r['hi_mean']:+6.2f}% vs lo({r['n_lo']:3d}): {r['lo_wr']:4.1f}% {r['lo_mean']:+6.2f}% | diff={r['spread_pp']:+6.2f}pp")
    out["p3_is_atomic_top30"] = atomic_scan[:30]

    # Also test exact Pillar 3 categorical & threshold combinations on IS
    print("\n--- [PILLAR 3 ON IS ONLY] Resonance Quadrant, Spiral Break (best_sub vs any_brk), DualT4 ---")
    p3_gates = []
    for lbl, m in [
        ("IS Base (no gate)", pd.Series(True, index=is_df.index)),
        ("IS best_sub_brk == 0", is_df["sub_F_spiral_break_alert"].fillna(0) == 0),
        ("IS best_sub_brk == 1 (BROKEN)", is_df["sub_F_spiral_break_alert"].fillna(0) == 1),
        ("IS any_brk == 0", is_df["any_brk"] == 0),
        ("IS any_brk == 1", is_df["any_brk"] == 1),
        ("IS best_sub_brk == 0 & any_brk == 1 (side break)", (is_df["sub_F_spiral_break_alert"].fillna(0) == 0) & (is_df["any_brk"] == 1)),
        ("IS sw2_brk == 0", is_df["sw2_F_spiral_break_alert"].fillna(0) == 0),
        ("IS sub_quad == Q1_Resonance", is_df["sub_quadrant"] == "Q1_Resonance"),
        ("IS sub_quad == Q2_StealthFlow", is_df["sub_quadrant"] == "Q2_StealthFlow"),
        ("IS sub_quad in (Q1, Q2)", is_df["sub_quadrant"].isin(["Q1_Resonance", "Q2_StealthFlow"])),
        ("IS sub_quad == Q0_Neutral", is_df["sub_quadrant"] == "Q0_Neutral"),
        ("IS sub_quad == Q3_EmptyNoise", is_df["sub_quadrant"] == "Q3_EmptyNoise"),
        ("IS sub_quad == Q4_BleedSource", is_df["sub_quadrant"] == "Q4_BleedSource"),
        ("IS all_q3_noise == 0 & any_q4_bleed == 0", (is_df["all_q3_noise"] == 0) & (is_df["any_q4_bleed"] == 0)),
        ("IS dual_t4 >= 45", is_df["dual_t4"] >= 45.0),
        ("IS dual_t4 >= 50", is_df["dual_t4"] >= 50.0),
        ("IS dual_t4 >= 55", is_df["dual_t4"] >= 55.0),
        ("IS dual_t4 >= 45 & best_sub_brk == 0", (is_df["dual_t4"] >= 45.0) & (is_df["sub_F_spiral_break_alert"].fillna(0) == 0)),
        ("IS dual_t4 >= 50 & best_sub_brk == 0", (is_df["dual_t4"] >= 50.0) & (is_df["sub_F_spiral_break_alert"].fillna(0) == 0)),
        ("IS sub_t4 >= 50 & best_sub_brk == 0", (is_df["sub_score_track4_reflex"] >= 50.0) & (is_df["sub_F_spiral_break_alert"].fillna(0) == 0)),
        ("IS sub_spiral >= 0.5", is_df["sub_F_news_to_flow_spiral"] >= 0.5),
        ("IS sub_spiral >= 1.0", is_df["sub_F_news_to_flow_spiral"] >= 1.0),
        ("IS sub_rot_vel > 0", is_df["sub_F_rotation_velocity"] > 0.0),
        ("IS sub_bcn08_2d >= 1", is_df["sub_F_beacon_20cm_08_cnt_2d"] >= 1),
        ("IS same_day_20cm_inst05 >= 2", is_df["same_day_20cm_inst05_cnt"] >= 2),
        ("IS same_day_20cm_inst05 == 1 (lone wolf)", is_df["same_day_20cm_inst05_cnt"] == 1),
    ]:
        st = quick_group_stats(is_df[m], "d4_ret")
        p3_gates.append({"gate": lbl, **st})
        print(f"  {lbl:48s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% plr={st['plr']:4.2f} coh={st['coh_mult']:6.3f}x")
    out["p3_is_gates"] = p3_gates

    # =========================================================================
    # PILLAR 4: ENTRY OPEN-PRICE PHYSICS & SAME-DAY MULTI-STOCK RANKING (ON IS)
    # =========================================================================
    print("\n================ [PILLAR 4] ENTRY OPEN-PRICE PHYSICS STRICTLY ON IS ================")
    p4_bins = []
    bins = [(-0.25, -0.03, "<-3%"), (-0.03, 0.0, "-3..0%"), (0.0, 0.03, "0..+3%"), (0.03, 0.06, "+3..+6%"), (0.06, 0.10, "+6..+10%"), (0.10, 0.25, ">+10%")]
    for lo_o, hi_o, b_lbl in bins:
        m = (is_df["t1_open_ret"] >= lo_o) & (is_df["t1_open_ret"] < hi_o)
        st = quick_group_stats(is_df[m], "d4_ret")
        p4_bins.append({"pool": "IS_all_05", "bin": b_lbl, **st})
        print(f"  IS >=0.5 | open_ret {b_lbl:8s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% med={st['med']:+6.2f}% plr={st['plr']:4.2f}")

    print("  -- Same open_ret bins on IS 1d >= 0.8yi (clean institutional core) --")
    is_c = is_df[(is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.8)]
    for lo_o, hi_o, b_lbl in bins:
        m = (is_c["t1_open_ret"] >= lo_o) & (is_c["t1_open_ret"] < hi_o)
        st = quick_group_stats(is_c[m], "d4_ret")
        p4_bins.append({"pool": "IS_1d_08", "bin": b_lbl, **st})
        print(f"  IS 1d>=0.8 | open_ret {b_lbl:8s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% med={st['med']:+6.2f}% plr={st['plr']:4.2f}")

    # Test open-ret caps & floors smoothly on IS
    for cap_nm, m in [
        ("IS >=0.5 no cap", pd.Series(True, index=is_df.index)),
        ("IS >=0.5 open <= +10%", is_df["t1_open_ret"] <= 0.10),
        ("IS >=0.5 open <= +8%", is_df["t1_open_ret"] <= 0.08),
        ("IS >=0.5 open <= +6%", is_df["t1_open_ret"] <= 0.06),
        ("IS >=0.5 open >= -3%", is_df["t1_open_ret"] >= -0.03),
        ("IS >=0.5 open [-3%, +8%]", (is_df["t1_open_ret"] >= -0.03) & (is_df["t1_open_ret"] <= 0.08)),
        ("IS >=0.5 open [-3%, +10%]", (is_df["t1_open_ret"] >= -0.03) & (is_df["t1_open_ret"] <= 0.10)),
    ]:
        st = quick_group_stats(is_df[m], "d4_ret")
        p4_bins.append({"pool": "IS_cap_sweep", "bin": cap_nm, **st})
        print(f"  {cap_nm:28s} | n={st['n']:3d} wr={st['wr']:5.1f}% mean={st['mean']:+6.2f}% coh={st['coh_mult']:6.3f}x")
    out["p4_is_open_bins"] = p4_bins

    # Multi-stock day S1 ranking test on IS
    print("\n--- [PILLAR 4 ON IS ONLY] Single-Slot Ranking Rules (on IS >=0.5yi & IS 1d>=0.8yi) ---")
    p4_rank = []
    for sub_nm, sub in [("IS_all_05", is_df), ("IS_1d_08", is_c)]:
        for rcol, asc in [
            ("lhb_inst_net_yi", False),
            ("lhb_1d_inst_net_yi", False),
            ("inst_1d_over_amt", False),
            ("inst_1d_over_rfm", False),
            ("dual_t4", False),
            ("amt_yi", False),
            ("t1_open_ret", True),
            ("t1_open_ret", False),
        ]:
            if sub[rcol].notna().sum() == 0:
                continue
            tmp = sub.copy()
            tmp["_rk"] = tmp[rcol].fillna(-999.0 if not asc else 999.0)
            res = ev.eval_s1_and_ew(tmp, cal, c300, "2021-01-01", "2024-12-31", rank_col="_rk", ascending=asc)
            s1 = res["s1"]
            p4_rank.append({"pool": sub_nm, "rank_col": rcol, "asc": asc, "n": s1["n"], "wr": s1["wr"], "mean": s1["mean"], "mult": s1["mult"], "mdd": s1["mdd"]})
            print(f"  {sub_nm:10s} | rank={rcol:20s} asc={str(asc):5s} | S1 n={s1['n']:3d} wr={s1['wr']:4.1f}% mean={s1['mean']:+6.2f}% mult={s1['mult']:6.3f}x mdd={s1['mdd']:4.1f}%")
    out["p4_is_ranking"] = p4_rank

    (CACHE_DIR / "step1_dissection.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[Step 1 COMPLETE] Saved _cache/step1_dissection.json")


if __name__ == "__main__":
    main()
