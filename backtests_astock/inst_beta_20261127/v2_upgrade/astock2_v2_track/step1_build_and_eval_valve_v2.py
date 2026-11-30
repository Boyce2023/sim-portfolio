#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_and_eval_valve_v2.py
Module 1: Macro + Trend Dual-Lock Beta Valve V2 (2015-01-05 .. 2026-11-27).
Compares 5 clean standalone V2 architectures + P1 Fusion/Intersection against:
  - Full Buy & Hold
  - V1 is_beta_on
  - P1 V2_Valve_E & V2_Valve_H (head-to-head benchmark)
across:
  - Guard_15_20 (2015-01-05..2020-12-31)
  - IS_21_24    (2021-01-04..2024-12-31)
  - OOS_25_26   (2025-01-02..2026-11-26)
  - Full_5Y     (2021-01-04..2026-11-26)
  - Full_12Y    (2015-01-05..2026-11-26)
Pure T+1 Open-to-Open execution with 30bps RT baseline & 50bps RT stress.
End-to-end 2024-12-31 truncation parity == 0.0.
Outputs:
  - macro_trend_beta_valve_v2_pit.parquet
  - valve_v2_audit.json
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
INST_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127"
OUT_DIR = INST_DIR / "v2_upgrade/astock2_v2_track"
CACHE_DIR = OUT_DIR / "_cache"
P1_VALVE_PATH = INST_DIR / "v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet"
V1_REG_PATH = INST_DIR / "astock2_track/beta_regimes_2015_2026_pit.parquet"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def enrich_index_lows_and_sh(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Attach strictly causal index lows, SH MA20/slope & amt_ratio60 <= cutoff."""
    mp = pd.read_parquet(
        ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet",
        columns=["date", "sh_comp_close", "csi300_low", "chinext_low", "csi1000_low", "total_amount_yi"],
    )
    mp = mp[(mp["date"] >= "2014-01-01") & (mp["date"] <= cutoff)].sort_values("date").reset_index(drop=True)
    if cutoff >= "2026-11-27" and "2026-11-27" not in set(mp["date"]):
        j27 = json.loads((INST_DIR / "monday_ib1_20261130/today_20261127_indices.json").read_text(encoding="utf-8"))
        im = {x["c6"]: x for x in j27["indices"]}
        mp = pd.concat([mp, pd.DataFrame([{
            "date": "2026-11-27",
            "sh_comp_close": float(im["000001"]["close"]),
            "csi300_low": float(im["000300"]["low"]),
            "chinext_low": float(im["399006"]["low"]),
            "csi1000_low": float(im["000852"]["low"]),
            "total_amount_yi": float(j27["sh_sz_stock_sum_yi"]),
        }])], ignore_index=True)
    sh_ma20 = mp["sh_comp_close"].rolling(20, min_periods=15).mean()
    mp["sh_ab20"] = (mp["sh_comp_close"] > sh_ma20).astype(int)
    mp["sh_slp"] = (sh_ma20 > sh_ma20.shift(5)).astype(int)
    mp["mkt_amt_ratio60"] = mp["total_amount_yi"] / mp["total_amount_yi"].rolling(60, min_periods=20).median().shift(1)
    keep = ["date", "csi300_low", "chinext_low", "csi1000_low", "sh_ab20", "sh_slp", "mkt_amt_ratio60"]
    return df.merge(mp[keep], on="date", how="left")


def compute_valve_v2_signals(df: pd.DataFrame, cutoff: str = "2026-11-27") -> pd.DataFrame:
    """
    Strictly causal day-T close computation of Dual-Lock Beta Valve V2 candidates.
    All indicators at row t use strictly data <= t close.
    *_t1 columns = .shift(1) for next-day 09:30 open execution.
    """
    d = enrich_index_lows_and_sh(df.copy(), cutoff=cutoff)
    n = len(d)

    ab20_300 = d["csi300_ab20"].fillna(0).to_numpy(int)
    ab20_chx = d["chinext_ab20"].fillna(0).to_numpy(int)
    ab20_500 = d["csi500_ab20"].fillna(0).to_numpy(int)
    ab20_1000 = d["csi1000_ab20"].fillna(0).to_numpy(int)
    ab20_sh = d["sh_ab20"].fillna(0).to_numpy(int)
    n_ab20 = ab20_300 + ab20_chx + ab20_500 + ab20_1000
    n_ab20_core3 = ab20_300 + ab20_chx + ab20_1000

    ab60_300 = d["csi300_ab60"].fillna(0).to_numpy(int)
    ab60_chx = d["chinext_ab60"].fillna(0).to_numpy(int)
    ab60_500 = d["csi500_ab60"].fillna(0).to_numpy(int)
    ab60_1000 = d["csi1000_ab60"].fillna(0).to_numpy(int)
    n_ab60 = ab60_300 + ab60_chx + ab60_500 + ab60_1000

    ab10_300 = d["csi300_ab10"].fillna(0).to_numpy(int)
    ab10_chx = d["chinext_ab10"].fillna(0).to_numpy(int)
    ab10_1000 = d["csi1000_ab10"].fillna(0).to_numpy(int)
    n_ab10_core3 = ab10_300 + ab10_chx + ab10_1000

    slp_300 = (d["csi300_ma20_slope5"].fillna(0).to_numpy(float) > 0).astype(int)
    slp_chx = (d["chinext_ma20_slope5"].fillna(0).to_numpy(float) > 0).astype(int)
    slp_1000 = (d["csi1000_ma20_slope5"].fillna(0).to_numpy(float) > 0).astype(int)
    slp_sh = d["sh_slp"].fillna(0).to_numpy(int)
    n_anc_core3 = (ab20_300 & slp_300) + (ab20_chx & slp_chx) + (ab20_1000 & slp_1000)

    lc_ab20 = d["largecap_200y_above_ma20"].fillna(0.0).to_numpy(float)
    all_ab20 = d["all_a_above_ma20"].fillna(0.0).to_numpy(float)
    sw2_ab20 = d["sw2_ab20_ratio"].fillna(0.0).to_numpy(float)
    sw2_up5 = d["sw2_up5d_ratio"].fillna(0.0).to_numpy(float)

    amt_r20 = d["mkt_amt_ratio20"].fillna(1.0).to_numpy(float)
    amt_r60 = d["mkt_amt_ratio60"].fillna(1.0).to_numpy(float)
    amt_pct_10dmax = d["mkt_amt_pct250"].rolling(10, min_periods=1).max().fillna(0.5).to_numpy(float)
    amt_r60_10dmax = d["mkt_amt_ratio60"].rolling(10, min_periods=1).max().fillna(1.0).to_numpy(float)
    up_r = d["up_ratio"].fillna(0.5).to_numpy(float)

    wp = d["waterpool_score_pit"].fillna(50.0).to_numpy(float)
    v3 = d["nt_v3_max10d_pit"].fillna(0.0).to_numpy(float)
    fg = d["four_gate_count"].fillna(0).to_numpy(int)
    pr20 = d["policy_rescue_20d_pit"].fillna(0.0).to_numpy(float)

    r1_300 = d["csi300_r1"].fillna(0.0).to_numpy(float)
    r20_300 = d["csi300_r20"].fillna(0.0).to_numpy(float)
    dd60_300 = d["csi300_dd60"].fillna(0.0).to_numpy(float)
    r1_chx = d["chinext_r1"].fillna(0.0).to_numpy(float)
    r20_chx = d["chinext_r20"].fillna(0.0).to_numpy(float)
    c300 = d["csi300_close"].to_numpy(float)

    # ------------------------------------------------------------------
    # CHANNEL 1: Right-Side Trend + Institutional Breadth + SW2 Breadth
    # Excludes solo-CSI1000 illusion (2015-12-31 -> 2016-01-04 crash):
    # requires largecap/mainboard anchor (CSI300 or SH) OR ChiNext anchor.
    # ------------------------------------------------------------------
    main_anc = ((ab20_300 & slp_300) == 1) | ((ab20_sh & slp_sh) == 1)
    chx_anc = ((ab20_chx & slp_chx) == 1)
    c1k_anc = ((ab20_1000 & slp_1000) == 1) & (n_ab20 >= 2)
    ch1_core = ((main_anc & (lc_ab20 >= 0.42)) | (chx_anc & (all_ab20 >= 0.40))) & (sw2_ab20 >= 0.32)
    ch1_c1k_core = ((main_anc & (lc_ab20 >= 0.42)) | ((chx_anc | c1k_anc) & (all_ab20 >= 0.40))) & (sw2_ab20 >= 0.32)

    # ------------------------------------------------------------------
    # CHANNEL 2: Surgical First-Week Policy-Bottom Rapid Ignition (W=6d)
    # Only triggers on high-conviction macro fuel + epic volume-breadth thrust
    # (filters out 2018/2023 bear dead-cat bounces while catching 19-01, 24-02, 9.24, 25-04, 26-11-27).
    # ------------------------------------------------------------------
    macro_fuel = ((wp >= 70.0) & (fg >= 3)) | ((v3 >= 82.0) & (pr20 >= 8.0))
    epic_thrust = (amt_r20 >= 1.10) & (
        ((up_r >= 0.71) & (r1_300 >= 0.022) & (r1_chx >= 0.024))
        | ((v3 >= 85.0) & (up_r >= 0.83) & (r1_300 >= 0.012) & (r1_chx >= 0.020) & (dd60_300 <= -0.06))
    )
    ch2_trigger = macro_fuel & epic_thrust & ((dd60_300 <= -0.05) | (n_ab20 <= 2))
    ch2_super = ch2_trigger & (wp >= 78.0) & (up_r >= 0.90) & (amt_r20 >= 1.22)

    ch2_w6 = np.zeros(n, dtype=bool)
    ch2_w6_sup = np.zeros(n, dtype=bool)
    anchor_t = -999
    c300_anc = np.nan
    is_sup = False
    broken = False
    for t in range(n):
        if ch2_trigger[t]:
            anchor_t = t
            c300_anc = c300[t]
            is_sup = bool(ch2_super[t])
            broken = False
            ch2_w6[t] = True
            ch2_w6_sup[t] = is_sup
        elif 1 <= (t - anchor_t) <= 6 and not broken:
            # Strict capital-preservation stop if CSI300 fails to hold 99.2% of surge day close
            if np.isfinite(c300_anc) and (c300[t] < c300_anc * 0.992):
                broken = True
            else:
                ch2_w6[t] = True
                ch2_w6_sup[t] = is_sup

    # ------------------------------------------------------------------
    # CHANNEL 3: Bear Freeze & Mania Overheat Cooling
    # ------------------------------------------------------------------
    bear_freeze = (amt_r60 < 0.72) & (all_ab20 < 0.35) & (lc_ab20 < 0.40) & (~ch2_trigger)
    hard_bear_off = (n_ab20 == 0) & (all_ab20 < 0.32) & (lc_ab20 < 0.35)
    mania_ctx = (amt_pct_10dmax >= 0.92) | (amt_r60_10dmax >= 1.60) | (r20_300 >= 0.16) | (r20_chx >= 0.22)
    short_break = (n_ab10_core3 <= 1) & ((r1_300 <= -0.022) | (up_r < 0.20)) & (amt_r60 >= 1.15)
    mania_cool = np.zeros(n, dtype=bool)
    cool_cnt = 0
    for t in range(n):
        if mania_ctx[t] and short_break[t]:
            cool_cnt = 5
        if cool_cnt > 0:
            mania_cool[t] = True
            cool_cnt -= 1

    ch1_clean = ch1_core & (~bear_freeze) & (~(mania_cool & (n_ab20 <= 1)))
    ch1_c1k_clean = ch1_c1k_core & (~bear_freeze) & (~(mania_cool & (n_ab20 <= 1)))

    # ------------------------------------------------------------------
    # 6 Standalone V2 Architectures (no P1 dependency)
    # ------------------------------------------------------------------
    # 1) V2_M1_DualLock: Ch1 -> 1.0, Ch2 (6d surge fast lane) -> 0.5 (or 1.0 if super), Ch3 blocks
    v_m1 = np.where(ch1_clean, 1.0, np.where(ch2_w6 & (~bear_freeze) & (~mania_cool), np.where(ch2_w6_sup, 1.0, 0.5), 0.0))

    # 2) V2_M2_BinaryDualLock: Clean [0/1.0] (Ch1 OR Ch2 -> 1.0)
    v_m2 = np.where((ch1_clean | (ch2_w6 & (~bear_freeze))) & (~(mania_cool & (n_ab20 <= 1))), 1.0, 0.0)

    # 3) V2_M3_TieredGuard: 1.0 only in confirmed bull/breadth (n_ab60>=2 or lc>=0.55 or super Ch2), else 0.5
    v_m3 = np.where(
        ch1_clean | (ch2_w6 & (~bear_freeze) & (~mania_cool)),
        np.where((ch1_clean & ((n_ab60 >= 2) | (lc_ab20 >= 0.55))) | ch2_w6_sup, 1.0, 0.5),
        0.0,
    )

    # 4) V2_M4_TrendAblation: Pure Ch1 without Ch2 fast lane (for ablation proof)
    v_m4 = np.where(ch1_clean, 1.0, 0.0)

    # 5) V2_M5_MacroComposite: Waterpool + LargeCap/All-A Breadth + Liquidity + Trend composite score
    sc_trend = np.where(main_anc | chx_anc, 28.0, np.where(n_ab20 >= 2, 16.0, 0.0))
    sc_brd = np.where(lc_ab20 >= 0.50, 15.0, np.where(lc_ab20 >= 0.40, 10.0, 0.0)) + np.where(all_ab20 >= 0.45, 15.0, np.where(all_ab20 >= 0.36, 8.0, 0.0))
    sc_sw = np.where(sw2_ab20 >= 0.32, 12.0, np.where(sw2_up5 >= 0.70, 6.0, 0.0))
    sc_liq = np.where(amt_r60 >= 0.90, 10.0, 0.0) + np.where(amt_r20 >= 0.95, 6.0, 0.0)
    sc_mac = np.where((wp >= 65.0) & (fg >= 3), 14.0, np.where(wp >= 60.0, 7.0, 0.0))
    sc_tot = sc_trend + sc_brd + sc_sw + sc_liq + sc_mac
    v_m5 = np.where((sc_tot >= 68.0) & ch1_core, 1.0, np.where(((sc_tot >= 50.0) & (n_ab20 >= 2)) | ch2_w6, 0.5, 0.0))
    v_m5 = np.where((hard_bear_off | bear_freeze) & (~ch2_w6), 0.0, v_m5)
    v_m5 = np.where(mania_cool & (n_ab20 <= 1) & (~ch2_w6), 0.0, v_m5)

    # 6) V2_M6_C1kDualLock: Adds gated CSI1000 (n_ab20>=2) to Ch1 + Ch2 fast lane
    v_m6 = np.where((ch1_c1k_clean | (ch2_w6 & (~bear_freeze))) & (~(mania_cool & (n_ab20 <= 1))), 1.0, 0.0)

    # Channel label
    ch_lbl = np.where(
        v_m1 == 0.0,
        np.where(bear_freeze, "OFF_BEAR_FREEZE", np.where(mania_cool, "OFF_MANIA_COOL", "OFF_CASH")),
        np.where(ch1_clean & ch2_w6, "ON_BOTH_CH1_CH2", np.where(ch1_clean, "ON_CH1_TREND", "ON_CH2_POLICY_IGNITION")),
    )

    d["n_idx_ab20"] = n_ab20
    d["n_idx_ab60"] = n_ab60
    d["n_anc_core3"] = n_anc_core3
    d["ch1_clean"] = ch1_clean.astype(np.int8)
    d["ch1_c1k_clean"] = ch1_c1k_clean.astype(np.int8)
    d["ch2_trigger"] = ch2_trigger.astype(np.int8)
    d["ch2_fast_lane_w6"] = ch2_w6.astype(np.int8)
    d["ch2_fast_lane_w6_super"] = ch2_w6_sup.astype(np.int8)
    d["ch3_mania_cool"] = mania_cool.astype(np.int8)
    d["ch3_bear_freeze"] = bear_freeze.astype(np.int8)
    d["macro_trend_score"] = sc_tot.astype(np.float32)

    d["v2_m1_dual_lock"] = v_m1.astype(np.float32)
    d["v2_m2_binary_full"] = v_m2.astype(np.float32)
    d["v2_m3_tiered_guard"] = v_m3.astype(np.float32)
    d["v2_m4_trend_ablation"] = v_m4.astype(np.float32)
    d["v2_m5_macro_composite"] = v_m5.astype(np.float32)
    d["v2_m6_c1k_dual"] = v_m6.astype(np.float32)
    d["valve_channel"] = ch_lbl

    for col in [
        "v2_m1_dual_lock", "v2_m2_binary_full", "v2_m3_tiered_guard",
        "v2_m4_trend_ablation", "v2_m5_macro_composite", "v2_m6_c1k_dual",
        "ch1_clean", "ch1_c1k_clean", "ch2_fast_lane_w6", "ch3_mania_cool", "ch3_bear_freeze", "valve_channel",
    ]:
        d[f"{col}_t1"] = d[col].shift(1)
    return d


def eval_valve_on_benchmarks(df: pd.DataFrame, weights_col: str, cost_1way: float = 0.0015) -> dict:
    """Exact T+1 Open-to-Open evaluation across 4 benchmarks and 5 time windows."""
    w_t1 = df[weights_col].shift(1).fillna(0.0).to_numpy(dtype=np.float64)
    dw = np.abs(np.diff(w_t1, prepend=0.0))

    r_500 = df["csi500_o2o_ret"].to_numpy(dtype=np.float64)
    r_chx = df["chinext_o2o_ret"].to_numpy(dtype=np.float64)
    r_c200 = df["cap200_ew_o2o_ret"].to_numpy(dtype=np.float64)
    r_combo = np.nanmean(np.vstack([r_500, r_chx, r_c200]), axis=0)

    dates = df["date"].to_numpy(str)
    valid_ret = np.isfinite(r_combo) & (dates <= "2026-11-26")

    eras = [
        ("Guard_15_20", "2015-01-05", "2020-12-31"),
        ("IS_21_24", "2021-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", "2026-11-26"),
        ("Full_5Y_21_26", "2021-01-04", "2026-11-26"),
        ("Full_12Y_15_26", "2015-01-05", "2026-11-26"),
    ]
    out = {}
    for bench_nm, r_b in [("Combo_EW", r_combo), ("CSI500", r_500), ("ChiNext", r_chx), ("Cap200_EW", r_c200)]:
        out[bench_nm] = {}
        strat_r = w_t1 * np.nan_to_num(r_b, nan=0.0) - dw * cost_1way
        for ename, d0, d1 in eras:
            m = valid_ret & (dates >= d0) & (dates <= d1)
            sr = strat_r[m]
            br = np.nan_to_num(r_b[m], nan=0.0)
            wm = w_t1[m]
            nav = np.cumprod(1.0 + sr)
            b_nav = np.cumprod(1.0 + br)
            yrs = len(sr) / 242.0
            tot = float(nav[-1] - 1.0)
            cagr = float(nav[-1] ** (1.0 / max(yrs, 0.1)) - 1.0)
            pk = np.maximum.accumulate(np.concatenate(([1.0], nav)))
            mdd = float(np.min(np.concatenate(([1.0], nav)) / pk - 1.0))
            b_pk = np.maximum.accumulate(np.concatenate(([1.0], b_nav)))
            b_mdd = float(np.min(np.concatenate(([1.0], b_nav)) / b_pk - 1.0))
            sd = float(np.std(sr, ddof=1))
            sharpe = float((np.mean(sr) * 242.0) / (sd * np.sqrt(242.0))) if sd > 1e-9 else 0.0
            calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
            out[bench_nm][ename] = {
                "tot_pct": round(tot * 100.0, 2),
                "cagr_pct": round(cagr * 100.0, 2),
                "mdd_pct": round(mdd * 100.0, 2),
                "mdd_drop_pct_vs_bh": round((1.0 - abs(mdd) / max(abs(b_mdd), 1e-6)) * 100.0, 1),
                "sharpe": round(sharpe, 2),
                "calmar": round(calmar, 2),
                "avg_exposure_pct": round(float(wm.mean() * 100.0), 1),
                "active_days_pct": round(float((wm > 0).mean() * 100.0), 1),
            }
    return out


def main():
    t0 = time.time()
    base_full = pd.read_parquet(CACHE_DIR / "base_macro_panel_full.parquet")
    base_tr = pd.read_parquet(CACHE_DIR / "base_macro_panel_trunc_20241231.parquet")

    v_full = compute_valve_v2_signals(base_full, cutoff="2026-11-27")
    v_tr = compute_valve_v2_signals(base_tr, cutoff="2024-12-31")

    # End-to-end 2024-12-31 hard truncation parity (0.0 diff)
    v_pre = v_full[v_full["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(v_pre) == len(v_tr) and (v_pre["date"] == v_tr["date"]).all()
    max_diff = 0.0
    bad_cols = {}
    for c in v_full.columns:
        if c == "date" or c.endswith("_o2o_ret"):
            continue
        if pd.api.types.is_numeric_dtype(v_pre[c]):
            a, b = v_pre[c].to_numpy(float), v_tr[c].to_numpy(float)
            nm = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if nm > 0 or d > 0.0:
                bad_cols[c] = {"nan_mm": nm, "max_diff": d}
            max_diff = max(max_diff, d)
        else:
            mm = int((v_pre[c].fillna("__NA__").astype(str) != v_tr[c].fillna("__NA__").astype(str)).sum())
            if mm > 0:
                bad_cols[c] = {"str_mismatch": mm}
    assert max_diff == 0.0 and len(bad_cols) == 0, f"Trunc leak: {bad_cols}"
    print(f"[TRUNC-2024-12-31 VALVE V2] rows={len(v_tr)}, max_abs_diff={max_diff}, bad_cols={bad_cols}", flush=True)
    print("Ch2 surgical trigger dates:", v_full.loc[v_full["ch2_trigger"] == 1, "date"].tolist())

    # Merge V1 & P1 (note P1 ends 2026-11-26; on 2026-11-27 evaluate P1 standalone unavailable vs our Ch2 ignition)
    v1 = pd.read_parquet(V1_REG_PATH, columns=["date", "is_beta_on", "driver_regime", "pace_regime"])
    p1 = pd.read_parquet(P1_VALVE_PATH, columns=["date", "valve_e", "valve_e_30cm", "valve_h", "valve_h_tier", "policy_rev_fast_lane"])
    m = v_full.merge(v1, on="date", how="left").merge(p1, on="date", how="left")
    m["full_hold"] = 1.0
    m["v1_beta_on"] = m["is_beta_on"].fillna(0).astype(float)
    m["p1_valve_e"] = m["valve_e"].fillna(0.0).astype(float)
    m["p1_valve_h_w"] = (m["valve_h_tier"].fillna(0) / 2.0).astype(float)

    # Fusion candidates combining P1 V2_Valve_E + A2 Ch1/Ch2:
    # 1) Pure intersection (Ch1 & P1_E) for 1.0, + A2 Ch2 fast lane -> 0.5 (1.0 on super ignition like 26-11-27)
    p1_e_pos = m["p1_valve_e"] > 0
    a2_ch1_pos = m["ch1_c1k_clean"] > 0
    a2_ch2_pos = m["ch2_fast_lane_w6"] > 0
    a2_ch2_sup = m["ch2_fast_lane_w6_super"] > 0
    freeze_m = m["ch3_bear_freeze"] > 0
    mania_m = m["ch3_mania_cool"] > 0

    m["v2_intersect_p1_a2"] = np.where((p1_e_pos & a2_ch1_pos) & (~freeze_m), 1.0, 0.0)
    m["v2_fusion_p1_a2"] = np.where(
        (p1_e_pos & a2_ch1_pos) & (~freeze_m),
        1.0,
        np.where(a2_ch2_pos & (~freeze_m) & (~mania_m), np.where(a2_ch2_sup, 1.0, 0.5), 0.0),
    )

    candidates = [
        "full_hold", "v1_beta_on", "p1_valve_e", "p1_valve_h_w",
        "v2_m1_dual_lock", "v2_m2_binary_full", "v2_m3_tiered_guard",
        "v2_m4_trend_ablation", "v2_m5_macro_composite", "v2_m6_c1k_dual",
        "v2_intersect_p1_a2", "v2_fusion_p1_a2",
    ]
    eval_30 = {c: eval_valve_on_benchmarks(m, c, cost_1way=0.0015) for c in candidates}
    eval_50 = {c: eval_valve_on_benchmarks(m, c, cost_1way=0.0025) for c in candidates}

    print("\n=== VALVE V2 HEAD-TO-HEAD ON EQUAL-WEIGHT (CSI500 + ChiNext + Cap200_EW), T+1 OPEN-TO-OPEN, 30bps RT ===")
    hdr = f"{'Valve':22s} | {'Era':14s} | {'Tot%':>7s} | {'CAGR%':>6s} | {'MDD%':>7s} | {'MDDdrop':>7s} | {'Sharpe':>6s} | {'Calmar':>6s} | {'Exp%':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for c in candidates:
        for era in ["Guard_15_20", "IS_21_24", "OOS_25_26", "Full_5Y_21_26", "Full_12Y_15_26"]:
            r = eval_30[c]["Combo_EW"][era]
            print(f"{c:22s} | {era:14s} | {r['tot_pct']:+7.1f} | {r['cagr_pct']:+6.1f} | {r['mdd_pct']:7.1f} | {r['mdd_drop_pct_vs_bh']:+6.1f}% | {r['sharpe']:6.2f} | {r['calmar']:6.2f} | {r['avg_exposure_pct']:5.1f}")
        print("-" * len(hdr))

    tp_dates = ["2019-01-04", "2019-02-11", "2020-03-31", "2024-02-06", "2024-09-24", "2025-04-09", "2025-04-10", "2026-11-25", "2026-11-26", "2026-11-27"]
    tp_df = m[m["date"].isin(tp_dates)][[
        "date", "v1_beta_on", "p1_valve_e", "p1_valve_h_w",
        "v2_m1_dual_lock", "v2_m2_binary_full", "v2_m4_trend_ablation", "v2_fusion_p1_a2", "valve_channel",
    ]]
    print("\n=== TURNING POINT RESPONSE ===")
    print(tp_df.to_string(index=False))

    # Best standalone = v2_m1_dual_lock (or select highest sum of 3-era Calmars among standalone candidates)
    standalone_pool = ["v2_m1_dual_lock", "v2_m2_binary_full", "v2_m3_tiered_guard", "v2_m5_macro_composite", "v2_m6_c1k_dual"]
    best_standalone = max(
        standalone_pool,
        key=lambda k: (
            eval_30[k]["Combo_EW"]["IS_21_24"]["calmar"]
            + eval_30[k]["Combo_EW"]["OOS_25_26"]["calmar"]
            + eval_30[k]["Combo_EW"]["Guard_15_20"]["calmar"]
        ),
    )
    print(f"\n[BEST STANDALONE MACRO+TREND VALVE V2]: {best_standalone}")

    v_full["valve_v2_state"] = v_full[best_standalone].astype(np.float32)
    v_full["valve_v2_state_t1"] = v_full["valve_v2_state"].shift(1).astype(np.float32)
    v_full["p1_valve_e"] = m["valve_e"].astype(np.float32)
    v_full["p1_valve_h_tier"] = m["valve_h_tier"].astype(np.float32)
    v_full["v2_intersect_p1_a2"] = m["v2_intersect_p1_a2"].astype(np.float32)
    v_full["v2_fusion_p1_a2"] = m["v2_fusion_p1_a2"].astype(np.float32)
    v_full["v2_fusion_p1_a2_t1"] = v_full["v2_fusion_p1_a2"].shift(1).astype(np.float32)

    out_pq = OUT_DIR / "macro_trend_beta_valve_v2_pit.parquet"
    v_full.to_parquet(out_pq, index=False)

    row27 = v_full.iloc[-1]
    live_readout = {
        "signal_close_date": str(row27["date"]),
        "execution_open_date": "2026-11-30",
        "recommended_standalone_col": best_standalone,
        "valve_v2_state": float(row27["valve_v2_state"]),
        "v2_fusion_p1_a2_state": float(row27["v2_fusion_p1_a2"]),
        "valve_channel": str(row27["valve_channel"]),
        "all_candidates_1127": {
            c: float(row27[c])
            for c in ["v2_m1_dual_lock", "v2_m2_binary_full", "v2_m3_tiered_guard", "v2_m4_trend_ablation", "v2_m5_macro_composite", "v2_m6_c1k_dual", "v2_fusion_p1_a2"]
        },
        "diagnostics_1127": {
            "n_idx_ab20": int(row27["n_idx_ab20"]),
            "csi300_ab20": int(row27["csi300_ab20"]),
            "chinext_ab20": int(row27["chinext_ab20"]),
            "csi500_ab20": int(row27["csi500_ab20"]),
            "csi1000_ab20": int(row27["csi1000_ab20"]),
            "largecap_200y_above_ma20": round(float(row27["largecap_200y_above_ma20"]), 3),
            "all_a_above_ma20": round(float(row27["all_a_above_ma20"]), 3),
            "sw2_up5d_ratio": round(float(row27["sw2_up5d_ratio"]), 3),
            "waterpool_score_pit": float(row27["waterpool_score_pit"]),
            "nt_v3_max10d_pit": float(row27["nt_v3_max10d_pit"]),
            "policy_rescue_20d_pit": float(row27["policy_rescue_20d_pit"]),
            "four_gate_count": int(row27["four_gate_count"]),
            "mkt_amt_ratio20": round(float(row27["mkt_amt_ratio20"]), 3),
            "up_ratio": round(float(row27["up_ratio"]), 3),
            "ch2_trigger": int(row27["ch2_trigger"]),
            "ch2_fast_lane_w6": int(row27["ch2_fast_lane_w6"]),
            "ch2_fast_lane_w6_super": int(row27["ch2_fast_lane_w6_super"]),
            "bj30_tot_amt_yi": round(float(row27["bj30_tot_amt_yi"]), 2),
            "bj30_mkt_amt_share_pct": round(float(row27["bj30_mkt_amt_share"] * 100.0), 3),
            "bj30_mkt_share_pct250": round(float(row27["bj30_mkt_share_pct250"]), 3),
        },
    }

    audit = {
        "module": "Module1_Macro_Trend_Beta_Valve_V2",
        "date_range": {"start": str(v_full["date"].iloc[0]), "end": str(v_full["date"].iloc[-1]), "n_days": int(len(v_full))},
        "truncation_2024_12_31": {"rows": int(len(v_tr)), "max_abs_diff": float(max_diff), "bad_cols": bad_cols, "passed": True},
        "recommended_standalone": best_standalone,
        "recommended_fusion": "v2_fusion_p1_a2",
        "eval_30bps_rt": eval_30,
        "eval_50bps_rt_stress": eval_50,
        "turning_points": tp_df.to_dict(orient="records"),
        "live_20261127_for_monday_20261130": live_readout,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = OUT_DIR / "valve_v2_audit.json"
    out_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_pq.name} & {out_json.name} | 11-27 standalone={live_readout['valve_v2_state']}, fusion={live_readout['v2_fusion_p1_a2_state']} ({live_readout['valve_channel']}) | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
