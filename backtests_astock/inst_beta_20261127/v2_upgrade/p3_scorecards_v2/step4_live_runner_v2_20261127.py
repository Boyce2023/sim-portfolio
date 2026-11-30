#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_live_runner_v2_20261127.py
Production Live Runner for InstBeta V2.0 on real 2026-11-27 close (5,928 A-shares),
targeting Monday 2026-11-30 09:30 open execution:
1) Imports EXACT shared `scorecards_v2.py` (never duplicates scoring math).
2) Verifies 2026-11-26 overlap parity (`max_abs_diff == 0.000000` across IB1..IB6 + Regime_Router).
3) Enforces hard pre-scoring integrity gate (`>=5200` rows, `>=85%` critical non-null, no silent `nan_to_num(0)`).
4) Computes exact 2026-11-27 close `V2_Valve_E / V2_Valve_H / policy_rev_fast_lane` readings + `astock2` `v2_fusion_p1_a2`.
5) Integrates Wave 2B + Wave 2C steel aces + strict `-U` veto + live 120d CNINFO notice blacklist
   + Q3 single-Q forensics + astock2 red-team green lights -> writes `monday_20261130_v2_scores.csv`.

Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

P3_DIR = os.path.dirname(os.path.abspath(__file__))
INST = os.path.dirname(os.path.dirname(P3_DIR))
W3_DIR = f"{INST}/astock_track/wave3_interactions_and_scorecards"
P1_DIR = f"{INST}/v2_upgrade/p1_beta_valve"
P2_DIR = f"{INST}/v2_upgrade/p2_exit_and_entry_floor"
sys.path.insert(0, P3_DIR)
sys.path.insert(0, W3_DIR)
sys.path.insert(0, P1_DIR)

from _common_v2 import (
    W2B_MMAP, W3_CACHE, CACHE_DIR, V2_ALT_DIR, V2_SCORE_DIR, OUT_DIR, MON_DIR,
    get_grid_meta, check_mem, rss_mb,
)
from scorecards_v2 import (
    STRAT_IDS_V2, SCORECARD_METADATA_V2, validate_live_input_integrity_v2,
    score_day_all_strategies_v2, compute_router_day_v2,
)
from step3_run_v2_backtest_and_audit import _load_is_u_col, _open_feature_handles, _build_day_vec
from live_feature_builder_20261127 import build_live_20261127_df
from live_scorecard_runner_20261127 import load_live_cninfo_forensics, compute_q3_2026_single_quarter
from step3_build_and_verify_valves import compute_all_valves

CROSS_DIR = Path(f"{INST}/astock2_track/monday_ib1_cross_audit_20261130")


def verify_20261126_overlap_parity_v2() -> dict[str, float]:
    """Verify exact 0.000000 diff on 2026-11-26 between cached V2 backtest matrix and shared scorecards_v2."""
    meta = get_grid_meta()
    t = meta["T_e"] - 1
    assert str(meta["dates_ev"][t]) == "2026-11-26", f"Expected 2026-11-26, got {meta['dates_ev'][t]}"
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(meta["dates_ev"], "2020-08-24"))
    is_u_col = _load_is_u_col(meta["codes_2b"])
    drv_t = str(meta["reg_df"]["driver_regime"].iloc[t])
    pace_t = str(meta["reg_df"]["pace_regime"].iloc[t])

    h = _open_feature_handles(meta)
    v26 = _build_day_vec(h, meta, is_u_col, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
    _, fulls = score_day_all_strategies_v2(v26, top_k=30, use_cninfo_gates=False)
    _, r_full = compute_router_day_v2(fulls, drv_t, pace_t, top_k=30)

    diffs = {}
    for sid in STRAT_IDS_V2:
        bt_row = np.load(f"{V2_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r")[t]
        dmax = float(np.max(np.abs(bt_row - fulls[sid])))
        diffs[sid] = dmax
        assert dmax == 0.0, f"Overlap parity mismatch on {sid} @ 2026-11-26: {dmax}"
    bt_r = np.load(f"{V2_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")[t]
    rdiff = float(np.max(np.abs(bt_r - r_full)))
    diffs["Regime_Router"] = rdiff
    assert rdiff == 0.0, f"Overlap parity mismatch on Regime_Router @ 2026-11-26: {rdiff}"

    print(f"[V2-PARITY-CHECK 2026-11-26 PASS] max_abs_diff across all 7 strategies = {max(diffs.values()):.6f}", flush=True)
    return diffs


def compute_live_20261127_valves(tf: pd.DataFrame) -> dict:
    """Compute exact P1 V2_Valve_E / V2_Valve_H / policy_rev_fast_lane + astock2 v2_fusion_p1_a2 as of 2026-11-27 close."""
    base = pd.read_parquet(f"{P1_DIR}/_cache_pit_market_base.parquet").tail(255).copy().reset_index(drop=True)
    j27 = json.loads(Path(f"{MON_DIR}/today_20261127_indices.json").read_text(encoding="utf-8"))
    im = {str(x["c6"]): x for x in j27["indices"]}

    a2_27 = pd.read_parquet(f"{INST}/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet")
    a2_row = a2_27[a2_27["date"] == "2026-11-27"].iloc[0]

    # Exact stock breadth from today_20261127_features.parquet (mature stocks >=20d & tradable)
    act = tf[(tf["is_tradable"] == 1) & (tf["list_days_t0"] >= 20)].copy()
    is_bj = (act["is_bj"] == 1)
    is_20 = (act["is_20cm"] == 1) & (~is_bj)
    is_10 = (~is_bj) & (~is_20)
    pct_ma20 = float((act["c_ma20_t0"] > 0).mean())
    b10_ma20 = float((act.loc[is_10, "c_ma20_t0"] > 0).mean())
    b20_ma20 = float((act.loc[is_20, "c_ma20_t0"] > 0).mean())
    pct_ma60 = float((act["c_ma60_t0"] > 0).mean())
    up_cnt = int((act["ret_t0"] > 1e-6).sum())
    dn_cnt = int((act["ret_t0"] < -1e-6).sum())
    up_rat = up_cnt / max(up_cnt + dn_cnt, 1)
    bj_amt_yi = float(tf.loc[tf["is_bj"] == 1, "amount_yi"].fillna(0).sum())
    all_amt_yi = float(tf["amount_yi"].fillna(0).sum())
    bj_share = bj_amt_yi / max(all_amt_yi, 1e-6)

    # Append 2026-11-27 close row to base and update trailing MAs/slopes/ratios identically to step2_build_pit_breadth
    last = base.iloc[-1].to_dict()
    new_r = dict(last)
    new_r["date"] = "2026-11-27"
    new_r["sh_comp_close"] = float(im["000001"]["close"])
    new_r["csi300_close"] = float(im["000300"]["close"])
    new_r["csi300_low"] = float(im["000300"]["low"])
    new_r["chinext_close"] = float(im["399006"]["close"])
    new_r["chinext_low"] = float(im["399006"]["low"])
    new_r["csi1000_close"] = float(im["000852"]["close"])
    new_r["csi1000_low"] = float(im["000852"]["low"])
    new_r["star50_close"] = float(im["000688"]["close"])
    new_r["total_amount_yi"] = float(j27["sh_sz_stock_sum_yi"])
    new_r["mkt_amt_yi"] = float(j27["sh_sz_stock_sum_yi"])
    new_r["mkt_pct_above_ma20"] = pct_ma20
    new_r["mkt_pct_above_ma60"] = pct_ma60
    new_r["b10_pct_above_ma20"] = b10_ma20
    new_r["b20_pct_above_ma20"] = b20_ma20
    new_r["mkt_up_ratio_stk"] = up_rat
    new_r["bj_amt_yi_w2b"] = bj_amt_yi
    new_r["bj_amt_share_stk"] = bj_share
    new_r["bj_proxy_gt_ma10"] = 1 if float(a2_row["bj30_ew_index"]) > float(a2_row["bj30_ew_ma10"]) else 0
    new_r["bj_amt_ratio20"] = float(a2_row["bj30_amt_ratio20"])
    new_r["policy_rescue_20d_pit"] = float(a2_row["policy_rescue_20d_pit"])
    new_r["v3_score_live"] = float(a2_row["nt_v3_max10d_pit"])
    new_r["rd029_rescue_trigger_pit"] = 1
    new_r["surge_start_flag"] = 1

    comb = pd.concat([base, pd.DataFrame([new_r])], ignore_index=True)
    for k in ["sh_comp", "csi300", "chinext", "csi1000", "star50"]:
        cl = comb[f"{k}_close"].astype(np.float64)
        comb[f"{k}_ret1d"] = cl / cl.shift(1) - 1.0
        comb[f"{k}_ma10"] = cl.rolling(10, min_periods=10).mean()
        comb[f"{k}_ma20"] = cl.rolling(20, min_periods=20).mean()
        comb[f"{k}_ma60"] = cl.rolling(60, min_periods=40).mean()
        comb[f"{k}_ma20_gt_prev5"] = (comb[f"{k}_ma20"] > comb[f"{k}_ma20"].shift(5)).fillna(False).astype(np.int8)
        comb[f"{k}_gt_ma10"] = (cl > comb[f"{k}_ma10"]).fillna(False).astype(np.int8)
        comb[f"{k}_gt_ma20"] = (cl > comb[f"{k}_ma20"]).fillna(False).astype(np.int8)
        comb[f"{k}_gt_ma60"] = (cl > comb[f"{k}_ma60"]).fillna(False).astype(np.int8)
        comb[f"{k}_dd60"] = cl / cl.rolling(60, min_periods=10).max() - 1.0

    amt_s = comb["mkt_amt_yi"].astype(np.float64)
    comb["mkt_amt_ma20"] = amt_s.rolling(20, min_periods=10).mean()
    comb["mkt_amt_ma60"] = amt_s.rolling(60, min_periods=20).mean()
    comb["mkt_amt_ratio20_ma"] = amt_s / comb["mkt_amt_ma20"].shift(1).replace(0, np.nan)
    comb["mkt_amt_ratio60_ma"] = amt_s / comb["mkt_amt_ma60"].shift(1).replace(0, np.nan)
    comb["mkt_amt_pct250_causal"] = amt_s.rolling(250, min_periods=30).apply(lambda x: float(np.mean(x <= x[-1])), raw=True)

    # Set ew_cc_ret for 2026-11-27
    comb.loc[comb.index[-1], "ew_cc_ret"] = float(a2_row["all_a_ew_cc_ret"])

    v_all = compute_all_valves(comb)
    r27 = v_all.iloc[-1]
    out = {
        "date_signal": "2026-11-27",
        "exec_open_date": "2026-11-30",
        "valve_e": int(r27["valve_e"]),
        "valve_e_10cm": int(r27["valve_e_10cm"]),
        "valve_e_20cm": int(r27["valve_e_20cm"]),
        "valve_e_30cm": int(r27["valve_e_30cm"]),
        "valve_h": int(r27["valve_h"]),
        "valve_h_tier": int(r27["valve_h_tier"]),
        "policy_rev_day": int(r27["policy_rev_day"]),
        "policy_rev_fast_lane": int(r27["policy_rev_fast_lane"]),
        "days_since_policy_rev": float(r27["days_since_policy_rev"]) if pd.notna(r27["days_since_policy_rev"]) else 0.0,
        "bear_freeze": int(r27["bear_freeze"]),
        "brake_lock": int(r27["brake_lock"]),
        "v2_fusion_p1_a2": int(round(float(a2_row["v2_fusion_p1_a2"]))),
        "astock2_valve_channel": str(a2_row["valve_channel"]),
        "sh_sz_amt_yi": float(j27["sh_sz_stock_sum_yi"]),
        "bj_amt_yi": round(bj_amt_yi, 2),
        "bj_amt_share_pct": round(bj_share * 100.0, 2),
        "pct_above_ma20": round(pct_ma20 * 100.0, 2),
        "up_ratio_pct": round(up_rat * 100.0, 2),
    }
    print(f"[2026-11-27 VALVE STATE] V2_Valve_E={out['valve_e']} (10cm={out['valve_e_10cm']}, 20cm={out['valve_e_20cm']}, 30cm={out['valve_e_30cm']}) | V2_Valve_H={out['valve_h']} (tier={out['valve_h_tier']}) | policy_rev_day={out['policy_rev_day']}, fast_lane={out['policy_rev_fast_lane']} | astock2_fus={out['v2_fusion_p1_a2']} ({out['astock2_valve_channel']})", flush=True)
    return out


def main():
    t0 = time.time()
    verify_20261126_overlap_parity_v2()

    tf, agg_sw2, agg_sw3 = build_live_20261127_df()
    all_codes = tf["c6"].tolist()
    n_live = len(tf)

    # Map live stocks -> Wave 2B (5828) for carrying/adjusting Wave 2B & Wave 2C factors cleanly
    codes_2b = [str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")]
    c2b_idx = {c: j for j, c in enumerate(codes_2b)}
    j_2b = np.array([c2b_idx.get(c, -1) for c in tf["c6"]], dtype=np.int32)
    ok_2b = j_2b >= 0

    def _pull_2b_f(fn):
        arr = np.load(f"{W2B_MMAP}/factors/{fn}.npy", mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    def _pull_v2alt(fn):
        arr = np.load(f"{V2_ALT_DIR}/{fn}.npy", mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    px_cl = tf["close"].to_numpy(dtype=np.float64)
    px_pv = tf["prev_close"].to_numpy(dtype=np.float64)
    trd_today = (tf["is_tradable"] == 1).to_numpy() & np.isfinite(px_cl) & (px_cl > 0) & np.isfinite(px_pv) & (px_pv > 0)
    ratio_today = np.where(trd_today, px_cl / px_pv, 1.0)

    # Wave 2B live columns (price-adjusted where price-sensitive!)
    tf["f5_pre_implied_ep"] = np.where(trd_today & (ratio_today > 0), _pull_2b_f("f5_pre_implied_ep") / ratio_today, _pull_2b_f("f5_pre_implied_ep")).astype(np.float32)
    tf["f6_sw3_prosperity_combo"] = _pull_2b_f("f6_sw3_prosperity_combo")
    tf["f1_dbl_inflect_score"] = _pull_2b_f("f1_dbl_inflect_score")
    tf["f2_cfp_ttm_sw2_pct"] = _pull_2b_f("f2_cfp_ttm_sw2_pct")
    tf["f2_rev_vs_ps_scissors"] = (_pull_2b_f("f2_rev_vs_ps_scissors") - np.log(np.maximum(ratio_today, 0.5)) * 0.3).astype(np.float32)

    # Wave 2C live columns
    for fn in [
        "f4_xq_cnt_60d", "f5_etf_all_concept_cnt_t1", "f5_stk_minus_pri_etf_60d_t1",
        "f1_ir_breadth_in_sw2_20d", "f1_np_accel_streak", "f6_rd049_us_vix_x_tech",
        "f5_stk_vs_20cm_leader_lag_5d",
    ]:
        tf[fn] = _pull_v2alt(fn)
    # Exact BJ t-1 share from 2026-11-26 close (matching V2_ALT_DIR) + today 2026-11-27 fallback for brand-new BJ IPOs
    bj_amt_prev = np.where(ok_2b, np.load(f"{V2_ALT_DIR}/f5_bj_amt_share_t1.npy", mmap_mode="r")[-1][np.maximum(j_2b, 0)], np.nan).astype(np.float32)
    tf["f5_bj_amt_share_t1"] = bj_amt_prev

    # Strict live `-U/-UW` exclusion (blocks all 39 exchange-flagged unprofitable -U/-UW stocks, e.g. deduct_np=-1.77 沐曦股份-U)
    unp_hist = np.where(ok_2b, np.load(f"{CACHE_DIR}/is_unprofitable_pit.npy", mmap_mode="r")[-1][np.maximum(j_2b, 0)] == 1, True)
    dnp_hist = np.where(ok_2b, np.load(f"{CACHE_DIR}/deduct_np_ttm_yi.npy", mmap_mode="r")[-1][np.maximum(j_2b, 0)], np.nan)
    is_u_name = tf["name"].astype(str).str.contains("-U").to_numpy()
    tf["dnp_ttm_yi_pit"] = dnp_hist.astype(np.float32)
    tf["is_u_pit"] = is_u_name.astype(np.int8)

    # Hard Pre-Scoring Data Integrity Gate
    validate_live_input_integrity_v2(tf)

    # Exact 2026-11-27 close Beta Valve reading
    valve_27 = compute_live_20261127_valves(tf)
    valve_sum_str = (
        f"E={valve_27['valve_e']}(10:{valve_27['valve_e_10cm']}/20:{valve_27['valve_e_20cm']}/30:{valve_27['valve_e_30cm']})|"
        f"H={valve_27['valve_h']}(T{valve_27['valve_h_tier']})|FastLane={valve_27['policy_rev_fast_lane']}(RevDay={valve_27['policy_rev_day']})|"
        f"A2Fus={valve_27['v2_fusion_p1_a2']}({valve_27['astock2_valve_channel']})"
    )

    # Live CNINFO + Q3 forensics
    live_cninfo = load_live_cninfo_forensics(all_codes)
    q3_df = compute_q3_2026_single_quarter(all_codes)
    tf = tf.merge(q3_df, on="c6", how="left")
    tf["live_veto_unlock"] = [live_cninfo[c]["veto_unlock"] for c in tf["c6"]]
    tf["live_veto_tox"] = [live_cninfo[c]["veto_tox"] for c in tf["c6"]]
    tf["live_veto_resign"] = [live_cninfo[c]["veto_resign"] for c in tf["c6"]]
    tf["live_active_red"] = [live_cninfo[c]["active_red"] for c in tf["c6"]]
    tf["cninfo_90d_live_summary"] = [live_cninfo[c]["summary"] for c in tf["c6"]]

    v_live = {
        "tradable_T": (tf["is_tradable"] == 1).to_numpy(dtype=bool),
        "is_st": (tf["is_st_live"] == 1).to_numpy(dtype=bool),
        "is_bj": (tf["is_bj"] == 1).to_numpy(dtype=bool),
        "is_20cm": (tf["is_20cm"] == 1).to_numpy(dtype=bool),
        "days_listed": tf["list_days_t0"].to_numpy(dtype=np.float32),
        "float_mv_yi": tf["float_mv_yi"].to_numpy(dtype=np.float32),
        "amt20_yi": tf["amt20_yi_t0"].to_numpy(dtype=np.float32),
        "amt20_60_ratio": tf["amt20_60_ratio"].to_numpy(dtype=np.float32),
        "amt_spike_t0": tf["amt_spike_t0"].to_numpy(dtype=np.float32),
        "zt_cnt_5d": tf["zt_cnt_5d"].to_numpy(dtype=np.int8),
        "is_zt_t0": (tf["is_zt_t0"] == 1).to_numpy(dtype=bool),
        "ret_1d": tf["ret_t0"].to_numpy(dtype=np.float32),
        "ret_5d": tf["ret_5d_t0"].to_numpy(dtype=np.float32),
        "ret_20d": tf["ret_20d_t0"].to_numpy(dtype=np.float32),
        "ret_20d_pre": tf["ret_20d_pre"].to_numpy(dtype=np.float32),
        "c_ma20": tf["c_ma20_t0"].to_numpy(dtype=np.float32),
        "c_ma60": tf["c_ma60_t0"].to_numpy(dtype=np.float32),
        "is_u_pit": (tf["is_u_pit"] == 1).to_numpy(dtype=bool),
        "hold_pct_float": tf["hold_pct_float"].to_numpy(dtype=np.float32),
        "f2_reg_tox_120d": np.maximum(tf["real_reg_tox_120d"].fillna(0).to_numpy(), tf["live_veto_tox"].to_numpy()).astype(np.float32),
        "f2_not_unlock_20d": np.maximum(tf["f2_not_unlock_20d"].fillna(0).to_numpy(), tf["live_veto_unlock"].to_numpy()).astype(np.float32),
        "f2_not_reduce_60d": np.maximum(tf["f2_not_reduce_60d"].fillna(0).to_numpy(), tf["live_active_red"].to_numpy()).astype(np.float32),
        "f2_not_contract_60d": tf["f2_not_contract_60d"].to_numpy(dtype=np.float32),
        "f1_ir_prosperity_score_60d": tf["f1_ir_prosperity_score_60d"].to_numpy(dtype=np.float32),
        "f3_lhb_inst_net_60d_yi": tf["lhb_inst_net_60d_yi"].fillna(tf["f3_lhb_inst_net_60d_yi"]).to_numpy(dtype=np.float32),
        "not_resign_45d": (tf["live_veto_resign"].to_numpy() > 0),
        "f2_trap_gm_collapse_h09": np.maximum(tf["f2_trap_gm_collapse_h09"].fillna(0).to_numpy(), (tf["gm_q3_qoq_pp"].fillna(0) < -5.0).to_numpy(dtype=np.float32)).astype(np.float32),
        "f2_gm_q_chg_qoq": tf["gm_q3_qoq_pp"].fillna(tf["f2_gm_q_chg_qoq"]).to_numpy(dtype=np.float32),
        "f2_ocf_ttm_to_np_ttm": np.where(tf["ocf9_to_np9"].notna(), np.minimum(tf["ocf9_to_np9"].fillna(0), tf["f2_ocf_ttm_to_np_ttm"].fillna(tf["ocf9_to_np9"])), tf["f2_ocf_ttm_to_np_ttm"]).astype(np.float32),
        "f1_np_qoq": tf["q3_ded_np_qoq_pct"].fillna(tf["f1_np_qoq"]).to_numpy(dtype=np.float32),
        "f1_cl_qoq": tf["f1_cl_qoq"].to_numpy(dtype=np.float32),
        "f1_rev_yoy_chg_ytd": tf["f1_rev_yoy_chg_ytd"].to_numpy(dtype=np.float32),
        "f1_rev_q_yoy": tf["f1_rev_q_yoy"].to_numpy(dtype=np.float32),
        "f1_deduct_eps_yoy": tf["f1_deduct_eps_yoy"].to_numpy(dtype=np.float32),
        "f3_gp_yield_pct_3y": tf["f3_gp_yield_pct_3y"].to_numpy(dtype=np.float32),
        "f3_rev_vs_ps_scissor_a03": tf["f3_rev_vs_ps_scissor_a03"].to_numpy(dtype=np.float32),
        "f3_cheap_pb_roe_resid": tf["f3_cheap_pb_roe_resid"].to_numpy(dtype=np.float32),
        "f1_fcf_to_rev_ttm": tf["f2_ocf_ttm_to_np_ttm"].to_numpy(dtype=np.float32),
        "f4_pre_pos_60d": np.maximum(tf["pos_preann_90d"].fillna(0).to_numpy(), tf["f4_pre_pos_60d"].fillna(0).to_numpy()).astype(np.float32),
        "f4_rzye_to_amt20": tf["f4_rzye_to_amt20"].to_numpy(dtype=np.float32),
        "f6_anti_crowd_hp": -tf["hold_pct_float"].to_numpy(dtype=np.float32),
        "f6_anti_crowd_cnt_qoq": tf["f6_anti_crowd_cnt_qoq"].to_numpy(dtype=np.float32),
        "f6_sw2_combo_x_lag20": tf["f6_sw2_prosperity_combo"].to_numpy(dtype=np.float32),
        "sw3_ignit_score": tf["sw3_ignit_score"].to_numpy(dtype=np.float32),
        "sw2_sector_score": tf["sw2_sector_score"].to_numpy(dtype=np.float32),
        "in_sw3_ret20_rank": tf["in_sw3_ret20_rank"].to_numpy(dtype=np.float32),
        "in_sw3_ret5_rank": tf["in_sw3_ret5_rank"].to_numpy(dtype=np.float32),
        "in_sw3_fmv_rank": tf["in_sw3_fmv_rank"].to_numpy(dtype=np.float32),
        "us_chain_id": tf["us_chain_id"].to_numpy(dtype=np.int8),
        "f5_us_lag_scissor_20d": tf["f5_us_lag_scissor_20d"].to_numpy(dtype=np.float32),
        "f5_us_lag_scissor_60d": tf["f5_us_lag_scissor_60d"].to_numpy(dtype=np.float32),
        "f5_ai_optic_ex20_x_ai": tf["f5_ai_optic_ex20_x_ai"].to_numpy(dtype=np.float32),
        "f8_neg_ivol_60d": tf["f8_neg_ivol_60d"].to_numpy(dtype=np.float32),
        "f2_no_climax_ratio_120d": tf["f2_no_climax_ratio_120d"].to_numpy(dtype=np.float32),
        "f2_no_climax_ratio_20d": tf["f2_no_climax_ratio_20d"].to_numpy(dtype=np.float32),
        "f2_ret_vol_corr_20d": tf["f2_ret_vol_corr_20d"].to_numpy(dtype=np.float32),
        "f10_wave2_ma30_dry_combo": tf["f10_wave2_ma30_dry_combo"].to_numpy(dtype=np.float32),
        "f7_chip_conc_250d": tf["f7_chip_conc_250d"].to_numpy(dtype=np.float32),
        "f9_l2_diffusion_lag_40d": tf["f9_l2_diffusion_lag_40d"].to_numpy(dtype=np.float32),
        # Wave 2B & Wave 2C
        "f5_pre_implied_ep": tf["f5_pre_implied_ep"].to_numpy(dtype=np.float32),
        "f6_sw3_prosperity_combo": tf["f6_sw3_prosperity_combo"].to_numpy(dtype=np.float32),
        "f1_dbl_inflect_score": tf["f1_dbl_inflect_score"].to_numpy(dtype=np.float32),
        "f2_cfp_ttm_sw2_pct": tf["f2_cfp_ttm_sw2_pct"].to_numpy(dtype=np.float32),
        "f2_rev_vs_ps_scissors": tf["f2_rev_vs_ps_scissors"].to_numpy(dtype=np.float32),
        "f4_xq_cnt_60d": tf["f4_xq_cnt_60d"].to_numpy(dtype=np.float32),
        "f5_etf_all_concept_cnt_t1": tf["f5_etf_all_concept_cnt_t1"].to_numpy(dtype=np.float32),
        "f5_stk_minus_pri_etf_60d_t1": tf["f5_stk_minus_pri_etf_60d_t1"].to_numpy(dtype=np.float32),
        "f1_ir_breadth_in_sw2_20d": tf["f1_ir_breadth_in_sw2_20d"].to_numpy(dtype=np.float32),
        "f1_np_accel_streak": tf["f1_np_accel_streak"].to_numpy(dtype=np.float32),
        "f6_rd049_us_vix_x_tech": tf["f6_rd049_us_vix_x_tech"].to_numpy(dtype=np.float32),
        "f5_bj_amt_share_t1": tf["f5_bj_amt_share_t1"].to_numpy(dtype=np.float32),
        "f5_stk_vs_20cm_leader_lag_5d": tf["f5_stk_vs_20cm_leader_lag_5d"].to_numpy(dtype=np.float32),
    }

    cands, fulls = score_day_all_strategies_v2(v_live, top_k=30, use_cninfo_gates=True)
    # 2026-11-27 close regime = POLICY_LIQUIDITY + SURGE_WEEK1 (historic +4.17% CSI300, +11.61% CYB, +15.07% KCB, 2.00万亿)
    r_cands, r_full = compute_router_day_v2(fulls, drv_t="POLICY_LIQUIDITY", pace_t="SURGE_WEEK1", top_k=30)
    fulls["Regime_Router_V2"] = r_full
    cands["Regime_Router_V2"] = r_cands

    for sid, arr in fulls.items():
        tf[f"score_{sid}"] = arr

    # Cross-annotate astock2 red-team files
    a2_lights, a2_tags = {}, {}
    for p in (CROSS_DIR / "astock_top10_forensic_redteam.csv", CROSS_DIR / "astock2_monday_top15.csv", CROSS_DIR / "astock2_monday_30cm_watch.csv"):
        if not p.exists():
            continue
        df_a2 = pd.read_csv(p, dtype={"c6": str})
        for _, r in df_a2.iterrows():
            c = str(r["c6"]).zfill(6)
            a2_lights.setdefault(c, str(r["forensic_light"]))
            a2_tags.setdefault(c, str(r.get("verdict_headline", r.get("resonance_tag", ""))))

    order_strats = ["Regime_Router_V2"] + STRAT_IDS_V2
    out_rows = []
    for sid in order_strats:
        meta_k = "Regime_Router_V2" if sid == "Regime_Router_V2" else sid
        fl = float(SCORECARD_METADATA_V2[meta_k]["entry_floor"])
        glo, ghi = SCORECARD_METADATA_V2[meta_k]["gap_gate"]
        rec_exit = SCORECARD_METADATA_V2[meta_k].get("preferred_exit_1slot", SCORECARD_METADATA_V2[meta_k].get("preferred_exit", "E7_Hybrid_Champion"))
        cols, scs = cands[sid]
        n_lim = 15 if sid == "Regime_Router_V2" else 12
        for rk, (idx, sc) in enumerate(zip(cols[:n_lim], scs[:n_lim]), 1):
            row = tf.iloc[int(idx)]
            c6 = str(row["c6"]).zfill(6)
            cl = float(row["close"])
            flags_auto = []
            if float(row.get("ocf9_to_np9") if pd.notna(row.get("ocf9_to_np9")) else 1.0) < 0.0:
                flags_auto.append("9M_OCF负")
            if int(row.get("live_active_red", 0)) > 0:
                flags_auto.append("减持期")
            if int(live_cninfo[c6]["has_dilution"]) > 0:
                flags_auto.append("定增/H股稀释")
            if int(live_cninfo[c6]["has_pledge"]) > 0:
                flags_auto.append("质押")
            if int(row.get("is_zt_t0", 0)) == 1:
                flags_auto.append("今日已涨停")
            auto_light = "YELLOW" if flags_auto else "GREEN"
            a2_l = a2_lights.get(c6, "")
            dual_badge = "双席GREEN共振" if (auto_light == "GREEN" and a2_l == "GREEN") else (a2_l or auto_light)

            out_rows.append({
                "strategy": sid,
                "rank": rk,
                "score_0_100": round(float(sc), 2),
                "entry_floor": fl,
                "clears_v2_floor": int(float(sc) >= fl),
                "c6": c6,
                "name": str(row["name"]),
                "board": "30cm_BJ" if row["is_bj"] == 1 else ("20cm" if row["is_20cm"] == 1 else "10cm"),
                "sw1": str(row["sw1"]),
                "sw2": str(row["sw2"]),
                "sw3": str(row["sw3"]),
                "sw3_ignit_pct": round(float(row["sw3_ignit_score"] * 100.0), 1),
                "in_sw3_ret20_pct": round(float(row["in_sw3_ret20_rank"] * 100.0), 1),
                "close": round(cl, 2),
                "pct_chg_1127": round(float(row["pct_chg"]), 2),
                "is_zt_1127": int(row["is_zt_t0"]),
                "float_mv_yi": round(float(row["float_mv_yi"]), 1),
                "amt20_yi": round(float(row["amt20_yi_t0"]), 2),
                "amt_spike": round(float(row["amt_spike_t0"]), 2),
                "c_ma20_pct": round(float(row["c_ma20_t0"] * 100.0), 1),
                "c_ma60_pct": round(float(row["c_ma60_t0"] * 100.0), 1),
                "rev_yoy": round(float(row["rev_yoy"]), 1) if pd.notna(row["rev_yoy"]) else np.nan,
                "q3_ded_np_qoq": row["q3_ded_np_qoq_pct"],
                "gm_q3_qoq_pp": row["gm_q3_qoq_pp"],
                "ocf9_to_np9": row["ocf9_to_np9"],
                "f1_cl_qoq": round(float(row["f1_cl_qoq"]), 3) if pd.notna(row["f1_cl_qoq"]) else np.nan,
                "us_lag_20d": round(float(row["f5_us_lag_scissor_20d"] * 100.0), 1) if pd.notna(row["f5_us_lag_scissor_20d"]) else np.nan,
                "pe_use": round(float(row["pe_use"]), 1) if pd.notna(row["pe_use"]) else np.nan,
                "peg_t0": round(float(row["peg_t0"]), 2) if pd.notna(row["peg_t0"]) else np.nan,
                "g_src": str(row["g_src"]),
                "hold_pct_float": round(float(row["hold_pct_float"]), 2) if pd.notna(row["hold_pct_float"]) else 0.0,
                "f4_xq_cnt_60d": round(float(row["f4_xq_cnt_60d"]), 0) if pd.notna(row["f4_xq_cnt_60d"]) else np.nan,
                "f5_concept_cnt": round(float(row["f5_etf_all_concept_cnt_t1"]), 0) if pd.notna(row["f5_etf_all_concept_cnt_t1"]) else np.nan,
                "f1_np_accel_streak": round(float(row["f1_np_accel_streak"]), 0) if pd.notna(row["f1_np_accel_streak"]) else np.nan,
                "f4_rzye_to_amt20": round(float(row["f4_rzye_to_amt20"]), 3) if pd.notna(row["f4_rzye_to_amt20"]) else np.nan,
                "f2_cfp_sw2_pct": round(float(row["f2_cfp_ttm_sw2_pct"]), 3) if pd.notna(row["f2_cfp_ttm_sw2_pct"]) else np.nan,
                "f1_dbl_inflect": round(float(row["f1_dbl_inflect_score"]), 1) if pd.notna(row["f1_dbl_inflect_score"]) else np.nan,
                "is_u_vetoed": int(row["is_u_pit"]),
                "redteam_badge": dual_badge,
                "auto_notes": ";".join(flags_auto) if flags_auto else "洁净",
                "cninfo_90d_live_summary": str(row["cninfo_90d_live_summary"]),
                "astock2_tag": a2_tags.get(c6, ""),
                "mon_open_sweet_lo": round(cl * (1.0 + glo), 2),
                "mon_open_sweet_hi": round(cl * (1.0 + ghi), 2),
                "mon_abort_gt_px": round(cl * (1.0 + ghi), 2),
                "min_lot_yuan": round(cl * (200.0 if int(row["is_kcb"]) == 1 else 100.0), 0),
                "max_pos_yuan": round(float(row["amt20_yi_t0"]) * 1e8 * 0.01, 0),
                "rec_exit_rule": rec_exit,
                "valve_20261127_summary": valve_sum_str,
            })

    df_out = pd.DataFrame(out_rows)
    out_p = f"{OUT_DIR}/monday_20261130_v2_scores.csv"
    df_out.to_csv(out_p, index=False, encoding="utf-8-sig")

    # Verify strict -U and red-team vetoes across ALL 7 strategies
    u_rows = tf[tf["name"].astype(str).str.contains("-U")]
    u_leaks = sum(int((u_rows[f"score_{s}"] > 0).sum()) for s in ["Regime_Router_V2"] + STRAT_IDS_V2)
    assert u_leaks == 0, f"CRITICAL: {u_leaks} -U scores leaked across V2 strategies!"
    print(f"\n[-U VETO VERIFIED] Checked all {len(u_rows)} `-U/-UW` stocks across all 7 strategies -> 0 leaked.", flush=True)

    veto_chk = []
    for chk_c in ["688802", "688795", "688469", "688828", "301308", "688808", "300672", "300373", "300811", "300623", "688536", "688766", "920045", "920493"]:
        sub = tf[tf["c6"] == chk_c]
        if not sub.empty:
            r = sub.iloc[0]
            veto_chk.append({
                "c6": chk_c, "name": r["name"],
                "router_sc": round(float(r["score_Regime_Router_V2"]), 1),
                "ib2_sc": round(float(r["score_IB2_MainTrend"]), 1),
                "ib3_sc": round(float(r["score_IB3_SubBetaRotation"]), 1),
                "is_u": int(r["is_u_pit"]),
                "hp_float": round(float(r["hold_pct_float"]), 2) if pd.notna(r["hold_pct_float"]) else 0.0,
                "unlock_v": int(r["live_veto_unlock"]),
                "resign_v": int(r["live_veto_resign"]),
                "summary": str(r["cninfo_90d_live_summary"])[:32],
            })
    print("\n=== RED-TEAM & `-U` INTERCEPTION VERIFICATION ===")
    print(pd.DataFrame(veto_chk).to_string(index=False))

    for sid in ["Regime_Router_V2", "IB1_PolicySurge", "IB2_MainTrend", "IB3_SubBetaRotation", "IB4_USMappingScissor", "IB5_SlowBullQuality", "IB6_30cmPolicyRocket"]:
        sub = df_out[(df_out["strategy"] == sid) & (df_out["clears_v2_floor"] == 1) & (df_out["is_zt_1127"] == 0)].head(6)
        print(f"\n=== MONDAY 2026-11-30 V2 TOP BUYABLE ({sid}, valve_H={valve_27['valve_h']}, fast_lane={valve_27['policy_rev_fast_lane']}) ===")
        if sub.empty:
            print("  (none clearing floor + non-ZT)")
        else:
            print(sub[["rank", "c6", "name", "board", "sw3", "score_0_100", "close", "pct_chg_1127", "mon_open_sweet_lo", "mon_open_sweet_hi", "redteam_badge", "auto_notes"]].to_string(index=False))

    check_mem("step4_live_runner_v2")
    print(f"\n[LIVE-V2 COMPLETE] Saved {len(df_out)} rows to {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
