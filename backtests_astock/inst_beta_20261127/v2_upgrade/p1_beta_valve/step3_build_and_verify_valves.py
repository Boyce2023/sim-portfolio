#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_build_and_verify_valves.py
Designs 8 objective, zero-lookahead (PIT) Beta Valve V2 switches (V2_Valve_A..H)
using daily_market_panel + beta_regimes_2015_2026_pit + causal market breadth.
Verifies strict 2024-12-31 physical truncation (max_abs_diff == 0.0) end-to-end
(from breadth base computation through valve state machines).
Outputs:
- beta_valve_v2_pit.parquet (2015-01-05 .. 2026-11-26, both close & _t1 columns)
- trunc_20241231_proof.json
Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
from __future__ import annotations
import os, sys, json, time, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
INST_ROOT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127"
OUT_DIR = f"{INST_ROOT}/v2_upgrade/p1_beta_valve"
sys.path.insert(0, OUT_DIR)
from step2_build_pit_breadth import build_pit_market_base, rss_mb


def compute_all_valves(base: pd.DataFrame) -> pd.DataFrame:
    """
    Pure causal computation of 8 Beta Valve V2 switches from a PIT market base DataFrame.
    Every signal computed at row `t` uses strictly data <= `t` close.
    Explicit `*_t1` columns = `.shift(1)` for next-day 09:30 open execution.
    """
    df = base.copy()
    n = len(df)
    dates = df["date"].to_numpy(str)

    # Core broad index trend & slope (CSI300, ChiNext, CSI1000, SH_COMP, STAR50)
    c300_gt20 = (df["csi300_gt_ma20"].fillna(0).to_numpy(int) == 1)
    chx_gt20 = (df["chinext_gt_ma20"].fillna(0).to_numpy(int) == 1)
    c1000_gt20 = (df["csi1000_gt_ma20"].fillna(0).to_numpy(int) == 1)
    sh_gt20 = (df["sh_comp_gt_ma20"].fillna(0).to_numpy(int) == 1)
    st50_gt20 = (df["star50_gt_ma20"].fillna(0).to_numpy(int) == 1)

    c300_slp = (df["csi300_ma20_gt_prev5"].fillna(0).to_numpy(int) == 1)
    chx_slp = (df["chinext_ma20_gt_prev5"].fillna(0).to_numpy(int) == 1)
    c1000_slp = (df["csi1000_ma20_gt_prev5"].fillna(0).to_numpy(int) == 1)
    sh_slp = (df["sh_comp_ma20_gt_prev5"].fillna(0).to_numpy(int) == 1)
    st50_slp = (df["star50_ma20_gt_prev5"].fillna(0).to_numpy(int) == 1)

    c300_gt60 = (df["csi300_gt_ma60"].fillna(0).to_numpy(int) == 1)
    chx_gt60 = (df["chinext_gt_ma60"].fillna(0).to_numpy(int) == 1)
    c1000_gt60 = (df["csi1000_gt_ma60"].fillna(0).to_numpy(int) == 1)

    c300_gt10 = (df["csi300_gt_ma10"].fillna(0).to_numpy(int) == 1)
    chx_gt10 = (df["chinext_gt_ma10"].fillna(0).to_numpy(int) == 1)
    c1000_gt10 = (df["csi1000_gt_ma10"].fillna(0).to_numpy(int) == 1)

    c300_anc = c300_gt20 & c300_slp
    chx_anc = chx_gt20 & chx_slp
    c1000_anc = c1000_gt20 & c1000_slp
    n_core_anc = c300_anc.astype(int) + chx_anc.astype(int) + c1000_anc.astype(int)
    n_core_gt20 = c300_gt20.astype(int) + chx_gt20.astype(int) + c1000_gt20.astype(int)
    n_core_gt60 = c300_gt60.astype(int) + chx_gt60.astype(int) + c1000_gt60.astype(int)
    n_core_gt20_60 = (
        (c300_gt20 & c300_gt60).astype(int)
        + (chx_gt20 & chx_gt60).astype(int)
        + (c1000_gt20 & c1000_gt60).astype(int)
    )
    n_core_gt10 = c300_gt10.astype(int) + chx_gt10.astype(int) + c1000_gt10.astype(int)

    pct_ma20 = df["mkt_pct_above_ma20"].fillna(0.0).to_numpy(float)
    pct_ma20_prev = df["mkt_pct_above_ma20"].shift(1).fillna(0.5).to_numpy(float)
    amt_r20 = df["mkt_amt_ratio20_ma"].fillna(1.0).to_numpy(float)
    amt_r60 = df["mkt_amt_ratio60_ma"].fillna(1.0).to_numpy(float)
    amt_pct250 = df["mkt_amt_pct250_causal"].fillna(0.5).to_numpy(float)
    up_r = df["mkt_up_ratio_stk"].fillna(0.5).to_numpy(float)
    up_r_ma5 = df["mkt_up_ratio_ma5"].fillna(0.5).to_numpy(float)
    nhnl250 = df["mkt_nhnl250_rat"].fillna(1.0).to_numpy(float)
    nhnl60 = df["mkt_nhnl60_rat"].fillna(1.0).to_numpy(float)

    c300_c = df["csi300_close"].to_numpy(float)
    c300_l = df["csi300_low"].to_numpy(float)
    chx_c = df["chinext_close"].to_numpy(float)
    chx_l = df["chinext_low"].to_numpy(float)
    c1000_c = df["csi1000_close"].to_numpy(float)
    c1000_l = df["csi1000_low"].to_numpy(float)

    c300_r1 = df["csi300_ret1d"].fillna(0.0).to_numpy(float)
    chx_r1 = df["chinext_ret1d"].fillna(0.0).to_numpy(float)
    c1000_r1 = df["csi1000_ret1d"].fillna(0.0).to_numpy(float)
    ew_r1 = df["ew_cc_ret"].fillna(0.0).to_numpy(float)
    c300_dd60 = df["csi300_dd60"].fillna(0.0).to_numpy(float)

    # Policy rescue & V3 live max over 5d (strictly causal)
    rd029 = (df["rd029_rescue_trigger_pit"].fillna(0).to_numpy(int) == 1)
    pol_res20 = df["policy_rescue_20d_pit"].fillna(0.0).to_numpy(float) >= 3.0
    v3_max5 = df["v3_score_live"].fillna(0.0).rolling(5, min_periods=1).max().to_numpy(float) >= 60.0
    surge_flag = (df["surge_start_flag"].fillna(0).to_numpy(int) == 1)
    pol_base = rd029 | pol_res20 | v3_max5

    # ------------------------------------------------------------------
    # Objective Policy-Bottom Volume-Thrust Reversal Day + 15d Low-Anchor Fast Lane
    # ------------------------------------------------------------------
    oversold_bg = (c300_dd60 <= -0.04) | (~c300_gt20) | (pct_ma20_prev <= 0.45)
    vol_breadth_thrust = (
        (amt_r20 >= 1.05)
        & (up_r >= 0.65)
        & ((c300_r1 >= 0.012) | (chx_r1 >= 0.020) | (c1000_r1 >= 0.020))
    )
    strong_policy_thrust = (c300_r1 >= 0.025) & (up_r >= 0.72) & (amt_r20 >= 1.00)
    policy_rev_day = oversold_bg & pol_base & (vol_breadth_thrust | strong_policy_thrust | (surge_flag & rd029))

    fast_lane = np.zeros(n, dtype=bool)
    rev_broken_day = np.zeros(n, dtype=bool)
    days_since_rev = np.full(n, np.nan, dtype=float)
    anchor_t = -999
    low300, lowchx, low1000 = np.nan, np.nan, np.nan
    broken = False

    for t in range(n):
        if policy_rev_day[t]:
            anchor_t = t
            low300, lowchx, low1000 = c300_l[t], chx_l[t], c1000_l[t]
            broken = False
            fast_lane[t] = True
            days_since_rev[t] = 0.0
        elif 1 <= (t - anchor_t) <= 15 and not broken:
            days_since_rev[t] = float(t - anchor_t)
            # Check if index closes below reversal-day low (2+ of 3 core indices break rev low, OR CSI300 breaks by >0.5% with weak breadth)
            br_300 = np.isfinite(low300) and (c300_c[t] < low300)
            br_chx = np.isfinite(lowchx) and (chx_c[t] < lowchx)
            br_1000 = np.isfinite(low1000) and (c1000_c[t] < low1000)
            n_br = int(br_300) + int(br_chx) + int(br_1000)
            if (n_br >= 2) or (np.isfinite(low300) and c300_c[t] < low300 * 0.995 and pct_ma20[t] < 0.40):
                broken = True
                rev_broken_day[t] = True
                fast_lane[t] = False
            else:
                fast_lane[t] = True

    df["policy_rev_day"] = policy_rev_day.astype(np.int8)
    df["policy_rev_fast_lane"] = fast_lane.astype(np.int8)
    df["policy_rev_broken_day"] = rev_broken_day.astype(np.int8)
    df["days_since_policy_rev"] = days_since_rev

    # ------------------------------------------------------------------
    # 1) V2_Valve_A: Pure Broad-Index Dual Anchor
    #    >=1 core index (CSI300/ChiNext/CSI1000) > MA20 & MA20_t > MA20_{t-5} & All-A >MA20 >= 45%
    # ------------------------------------------------------------------
    valve_a = (n_core_anc >= 1) & (pct_ma20 >= 0.45)

    # ------------------------------------------------------------------
    # 2) V2_Valve_B: Trend + 15d Policy-Bottom Reversal Fast Lane (low-anchor stop)
    # ------------------------------------------------------------------
    valve_b = valve_a | fast_lane

    # ------------------------------------------------------------------
    # 3) V2_Valve_C: 3-Tier Dynamic Position Valve (2=100% Full, 1=50%/IB5, 0=0% Cash)
    # ------------------------------------------------------------------
    c_tier2 = (n_core_gt20_60 >= 2) & (pct_ma20 >= 0.48) & ((amt_r60 >= 0.95) | fast_lane)
    bear_channel = (n_core_gt20 == 0) & (n_core_gt60 == 0) & (~fast_lane)
    c_tier1 = (~c_tier2) & (((n_core_gt20 >= 1) & (pct_ma20 >= 0.35) & (~bear_channel)) | fast_lane)
    valve_c_tier = np.where(c_tier2, 2, np.where(c_tier1, 1, 0)).astype(np.int8)
    valve_c_on = (valve_c_tier >= 1)

    # ------------------------------------------------------------------
    # 4) V2_Valve_D: Valve_B + Extreme Shrink-Volume Freeze Off + High-Vol Climax Break MA10 Brake
    # ------------------------------------------------------------------
    bear_freeze = (amt_r60 < 0.72) & (pct_ma20 < 0.35) & (~policy_rev_day)
    hi_vol_10d = (pd.Series(amt_r60).rolling(10, min_periods=1).max().to_numpy(float) >= 1.60) | (
        pd.Series(amt_pct250).rolling(10, min_periods=1).max().to_numpy(float) >= 0.92
    )
    crash_break_ma10 = hi_vol_10d & ((c300_r1 <= -0.022) | (ew_r1 <= -0.028)) & (n_core_gt10 <= 1) & (amt_r60 >= 1.15)
    brake_lock = np.zeros(n, dtype=bool)
    cool_rem = 0
    for t in range(n):
        if crash_break_ma10[t]:
            cool_rem = 5
        if cool_rem > 0:
            brake_lock[t] = True
            cool_rem -= 1
    valve_d = valve_b & (~bear_freeze) & (~brake_lock)

    # ------------------------------------------------------------------
    # 5) V2_Valve_E: Board-Independent Precision Switches (10cm / 20cm / 30cm)
    # ------------------------------------------------------------------
    b10_ma20 = df["b10_pct_above_ma20"].fillna(0.0).to_numpy(float)
    b20_ma20 = df["b20_pct_above_ma20"].fillna(0.0).to_numpy(float)
    valve_e_10cm = (((c300_anc | (sh_gt20 & sh_slp)) & (b10_ma20 >= 0.42)) | fast_lane) & (~bear_freeze)
    valve_e_20cm = (((chx_anc | (st50_gt20 & st50_slp)) & (b20_ma20 >= 0.40)) | fast_lane) & (~bear_freeze)

    bj_gt10 = (df["bj_proxy_gt_ma10"].fillna(0).to_numpy(int) == 1)
    bj_amt = df["bj_amt_yi_w2b"].fillna(0.0).to_numpy(float)
    bj_share = df["bj_amt_share_stk"].fillna(0.0).to_numpy(float)
    bj_r20 = df["bj_amt_ratio20"].fillna(1.0).to_numpy(float)
    # 30cm BSE switch: >= 2021-11-15, synthetic BJ50 > MA10, BJ turnover >= 50yi, share <= 2.5% (prevent top crowding)
    valve_e_30cm = (dates >= "2021-11-15") & bj_gt10 & (bj_amt >= 50.0) & (bj_share <= 0.025) & (bj_r20 <= 3.0)
    valve_e_any = valve_e_10cm | valve_e_20cm

    # ------------------------------------------------------------------
    # 6) V2_Valve_F: Valve_B + 250d/60d New High-Low Breadth Health Gate
    # ------------------------------------------------------------------
    struct_ok = ((nhnl250 >= 0.50) | (nhnl60 >= 0.80)) & (up_r_ma5 >= 0.45)
    valve_f = valve_b & (struct_ok | fast_lane) & (~bear_freeze)

    # ------------------------------------------------------------------
    # 7) V2_Valve_G: Volume-Expansion + 2-Day Hysteresis Schmitt Trigger
    # ------------------------------------------------------------------
    g_open = ((n_core_anc >= 1) & (pct_ma20 >= 0.45) & (amt_r60 >= 0.90)) | fast_lane
    two_day_below_ma20 = (n_core_gt20 == 0) & (pd.Series(n_core_gt20).shift(1).fillna(0).to_numpy(int) == 0)
    g_close = ((two_day_below_ma20 | (pct_ma20 < 0.35)) & (~fast_lane)) | rev_broken_day | bear_freeze | brake_lock
    valve_g = np.zeros(n, dtype=bool)
    state_g = False
    for t in range(n):
        if g_close[t]:
            state_g = False
        elif g_open[t]:
            state_g = True
        valve_g[t] = state_g

    # ------------------------------------------------------------------
    # 8) V2_Valve_H: Institutional Fusion Valve (Fast Lane + 3-Tier + Overheat Brake + Board Filter)
    #    Cleanly fuses E (10cm/20cm/30cm board switches) + D (freeze/climax brake) + C (3-tier sizing)
    # ------------------------------------------------------------------
    valve_h = valve_e_any & (~bear_freeze) & (~brake_lock)
    both_boards_strong = valve_e_10cm & valve_e_20cm & (n_core_gt20_60 >= 1) & (pct_ma20 >= 0.45)
    valve_h_tier = np.where(~valve_h, 0, np.where(c_tier2 | both_boards_strong, 2, 1)).astype(np.int8)

    # Write close-of-day valve columns
    valve_cols = {
        "valve_a": valve_a.astype(np.int8),
        "valve_b": valve_b.astype(np.int8),
        "valve_c": valve_c_on.astype(np.int8),
        "valve_c_tier": valve_c_tier,
        "valve_d": valve_d.astype(np.int8),
        "valve_e": valve_e_any.astype(np.int8),
        "valve_e_10cm": valve_e_10cm.astype(np.int8),
        "valve_e_20cm": valve_e_20cm.astype(np.int8),
        "valve_e_30cm": valve_e_30cm.astype(np.int8),
        "valve_f": valve_f.astype(np.int8),
        "valve_g": valve_g.astype(np.int8),
        "valve_h": valve_h.astype(np.int8),
        "valve_h_tier": valve_h_tier,
        "brake_lock": brake_lock.astype(np.int8),
        "bear_freeze": bear_freeze.astype(np.int8),
    }
    for k, arr in valve_cols.items():
        df[k] = arr

    # Write explicit _t1 shifted columns (known BEFORE 09:30 open on day t)
    for k in list(valve_cols.keys()) + ["policy_rev_fast_lane", "is_beta_on", "mkt_pct_above_ma20", "mkt_amt_ratio60_ma"]:
        df[f"{k}_t1"] = df[k].shift(1)

    return df


def main():
    t0 = time.time()
    base_full = pd.read_parquet(f"{OUT_DIR}/_cache_pit_market_base.parquet")
    v_full = compute_all_valves(base_full)

    # Full end-to-end 2024-12-31 physical truncation check (rebuilding breadth base + valves!)
    base_trunc = build_pit_market_base(cutoff_date="2024-12-31")
    v_trunc = compute_all_valves(base_trunc)

    v_pre = v_full[v_full["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(v_pre) == len(v_trunc) and (v_pre["date"] == v_trunc["date"]).all(), "Row/date mismatch"

    max_abs_diff = 0.0
    col_diffs = {}
    str_mismatches = {}
    for col in v_full.columns:
        if col == "date":
            continue
        if pd.api.types.is_numeric_dtype(v_pre[col]):
            a, b = v_pre[col].to_numpy(float), v_trunc[col].to_numpy(float)
            nd = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            dfv = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if nd > 0 or dfv > 0.0:
                col_diffs[col] = {"nan_diff": nd, "max_abs_diff": dfv}
            max_abs_diff = max(max_abs_diff, dfv)
        else:
            sa = v_pre[col].fillna("__NA__").astype(str)
            sb = v_trunc[col].fillna("__NA__").astype(str)
            mm = int((sa != sb).sum())
            if mm > 0:
                str_mismatches[col] = mm

    passed = (max_abs_diff == 0.0) and (len(col_diffs) == 0) and (len(str_mismatches) == 0)
    proof = {
        "cutoff_date": "2024-12-31",
        "n_rows_full": int(len(v_full)),
        "n_rows_trunc": int(len(v_trunc)),
        "n_cols_checked": int(v_full.shape[1] - 1),
        "passed_zero_diff": bool(passed),
        "max_abs_diff": float(max_abs_diff),
        "numeric_diff_cols": col_diffs,
        "string_mismatch_cols": str_mismatches,
        "t1_usage_spec": "Columns without `_t1` are day T close values (used by backtest_engine which shifts by t-1); `*_t1` columns are pre-shifted for day T 09:30 open execution. Row 2026-11-26 holds close state for 2026-11-27 open.",
        "peak_rss_mb": rss_mb(),
    }
    with open(f"{OUT_DIR}/trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)

    assert passed, f"Truncation failed! {proof}"

    # Export clean PIT parquet for V2-P2 and V2-P3
    export_cols = [
        "date",
        "is_beta_on", "is_beta_on_t1",
        "driver_regime", "pace_regime", "regime_pair", "beta_intensity_0_100",
        "policy_rev_day", "policy_rev_fast_lane", "policy_rev_fast_lane_t1", "policy_rev_broken_day", "days_since_policy_rev",
        "valve_a", "valve_b", "valve_c", "valve_c_tier", "valve_d",
        "valve_e", "valve_e_10cm", "valve_e_20cm", "valve_e_30cm",
        "valve_f", "valve_g", "valve_h", "valve_h_tier",
        "valve_a_t1", "valve_b_t1", "valve_c_t1", "valve_c_tier_t1", "valve_d_t1",
        "valve_e_t1", "valve_e_10cm_t1", "valve_e_20cm_t1", "valve_e_30cm_t1",
        "valve_f_t1", "valve_g_t1", "valve_h_t1", "valve_h_tier_t1",
        "brake_lock", "brake_lock_t1", "bear_freeze", "bear_freeze_t1",
        "mkt_pct_above_ma20", "mkt_pct_above_ma20_t1", "mkt_pct_above_ma60",
        "b10_pct_above_ma20", "b20_pct_above_ma20", "b30_pct_above_ma10",
        "mkt_up_ratio_stk", "mkt_up_ratio_ma5", "mkt_amt_yi", "mkt_amt_ma60",
        "mkt_amt_ratio20_ma", "mkt_amt_ratio60_ma", "mkt_amt_ratio60_ma_t1",
        "mkt_nh250_pct", "mkt_nl250_pct", "mkt_nhnl250_rat", "mkt_nhnl60_rat",
        "csi300_gt_ma20", "csi300_gt_ma60", "chinext_gt_ma20", "chinext_gt_ma60",
        "csi1000_gt_ma20", "csi1000_gt_ma60", "sh_comp_gt_ma20", "star50_gt_ma20",
        "bj_proxy_close", "bj_proxy_gt_ma10", "bj_amt_yi_w2b", "bj30_amt_yi", "bj_amt_share_stk",
    ]
    v_exp = v_full[export_cols].copy()
    v_exp.to_parquet(f"{OUT_DIR}/beta_valve_v2_pit.parquet", index=False)

    # Compact summary: yearly open rate of V1 vs V2_Valve_A..H + tail check
    v_exp["year"] = v_exp["date"].str[:4]
    v_cols = ["is_beta_on", "valve_a", "valve_b", "valve_c", "valve_d", "valve_e", "valve_e_30cm", "valve_f", "valve_g", "valve_h"]
    yr_tbl = v_exp.groupby("year")[v_cols].mean() * 100.0
    print(f"[Valves Built & Verified] trunc_max_abs_diff={max_abs_diff}, rows={len(v_exp)}, cols={v_exp.shape[1]}, RSS={rss_mb():.1f}MB, time={time.time()-t0:.1f}s")
    print("\n=== Yearly Valve ON % (Close state -> T+1 Open) ===")
    print(yr_tbl.round(1).to_string())
    print("\n=== Overall Valve ON % & C/H Tier2(100%) / Tier1(50%) ===")
    print((v_exp[v_cols].mean() * 100).round(1).to_dict())
    print("valve_c_tier dist %:", (v_exp["valve_c_tier"].value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
    print("valve_h_tier dist %:", (v_exp["valve_h_tier"].value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
    print("\n=== Tail 8 days (including 2026-11-23..26 -> for 2026-11-27 open!) ===")
    print(v_exp.tail(8)[["date","is_beta_on","policy_rev_day","policy_rev_fast_lane","policy_rev_broken_day","valve_a","valve_b","valve_c_tier","valve_d","valve_e_10cm","valve_e_20cm","valve_f","valve_g","valve_h_tier"]].to_string(index=False))


if __name__ == "__main__":
    main()
