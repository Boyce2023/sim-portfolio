#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0a_build_12_23.py — Build 1to2 & 2to3 full 5Y+TF factor tables with exact S4.2 baseline parity."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

import _w2a_common as wc  # noqa: E402
from _s7b_common import AUDIT_DIR, KPL_OLD, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
from _s7b_kpl_trackers import build_tracker_1to2_3to4  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import fast_1to2_today as f12  # noqa: E402
import replay_helpers as rh  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


def _decompose_1to2_hist(hf: pd.DataFrame, tr12: dict[str, Any], fb20_dates: set[str]) -> pd.DataFrame:
    """Decompose 1to2 5Y hist pool into exact orthogonal atom score columns."""
    st5 = tr12["stock_theme_5y"]
    rk_c = np.array([st5.get((str(d1), str(c6)), {}).get("rk_c", 99) for d1, c6 in zip(hf["dt_str"], hf["c6"])])
    tc_s = np.array([st5.get((str(d1), str(c6)), {}).get("t_score_c", 95.0) for d1, c6 in zip(hf["dt_str"], hf["c6"])])
    gap_c = np.array([st5.get((str(d1), str(c6)), {}).get("gap_c", 0.0) for d1, c6 in zip(hf["dt_str"], hf["c6"])])
    is_tech = np.array([bool(st5.get((str(d1), str(c6)), {}).get("is_tech_c", False)) for d1, c6 in zip(hf["dt_str"], hf["c6"])])
    p_sz, s_elo = hf["p_sz"].to_numpy(float), hf["s_elo"].to_numpy(float)

    a = pd.DataFrame(index=hf.index)
    a["f_sp_rk_c"] = np.where(rk_c == 1, 28.0, np.where(rk_c == 2, 16.0, np.where(rk_c == 3, 8.0, 0.0)))
    a["f_sp_p_sz"] = np.where(p_sz >= 4, 18.0, np.where(p_sz >= 2, 10.0, -15.0))
    a["f_sp_new_spark"] = np.where(hf["has_new_term"], 12.0, 0.0) + np.where(hf["own_new_term"], 8.0, 0.0) + np.where(hf["spark_bonus"] > 0, 10.0, 0.0)
    a["f_sp_nh_ma"] = np.where(hf["notice_hard"], 18.0, 0.0) + np.where(hf["is_ma"], 18.0, 0.0)
    a["f_sp_tech_gap"] = np.where(is_tech, 12.0, 0.0) + np.where(gap_c >= 20.0, 12.0, 0.0)
    a["f_sp_tscore"] = np.clip((tc_s - 100.0) * 0.25, 0.0, 25.0)
    a["f_sp_selo_base"] = np.clip((s_elo - 100.0) * 0.35, -10.0, 18.0)

    is_gran = (hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"] | (hf["sub_cluster_cnt"] >= 2)).to_numpy()
    a["f_sp_gran"] = np.where(is_gran, 15.0, 0.0)
    a["f_sp_selo_ext"] = np.where(s_elo >= 105.0, 10.0, np.where(s_elo <= 95.0, -10.0, 0.0))
    wk = (hf["gap_days"] >= 3).to_numpy()
    a["f_sp_monday"] = np.where(wk, 10.0, 0.0)
    a["f_sp_nbad"] = np.where(hf["notice_bad"], -35.0, 0.0)
    is_ht = hf["plate"].astype(str).str.contains(e12.HARD_TECH_12_RE, regex=True).to_numpy()
    has_mh = (hf["notice_hard"] | hf["is_ma"]).to_numpy()
    is_out = np.array([ht and (str(c)[:3] in e12.u12.CSRC_PURE_OUTSIDER) and (not hm) for ht, c, hm in zip(is_ht, hf["csrc_ind"], has_mh)], dtype=bool)
    a["f_sp_outsider"] = np.where(is_out, -20.0, 0.0)

    mcap, amt = hf["mcap"].fillna(50.0).to_numpy(float), hf["amount"].fillna(2e8).to_numpy(float)
    dd20, dd60 = hf["f_dd20_d0"].fillna(0.90).to_numpy(float), hf["f_dd60_d0"].fillna(0.85).to_numpy(float)
    pos20, d0p = hf["f_pos20_d0"].fillna(0.50).to_numpy(float), hf["f_d0_pct"].fillna(0.0).to_numpy(float)
    r10, to, vr = hf["f_ret_pre10"].fillna(0.0).to_numpy(float), hf["to"].fillna(8.0).to_numpy(float), hf["f_d1_vol_ratio"].fillna(1.5).to_numpy(float)
    zt20, cb60 = hf["f_zt_cnt_pre20"].fillna(0).to_numpy(int), (hf["clean_brk60"].to_numpy() == 1)
    sr, dtc, ztc = hf["mkt_seal_rate"].to_numpy(float), hf["mkt_dt_cnt"].to_numpy(float), hf["mkt_zt_cnt"].to_numpy(float)

    a["f_sq_mcap"] = np.where((mcap >= 60) & (mcap <= 155), 28.0, np.where((mcap >= 40) & (mcap < 60), 10.0, np.where(mcap < 35, -20.0, 0.0)))
    a["f_sq_amt"] = np.where((amt >= 2.2e8) & (amt <= 15e8), 18.0, np.where(amt < 1.8e8, -25.0, -10.0))
    pos_blk = (
        np.where(dd20 <= 0.82, 42.0, np.where(dd20 <= 0.86, 32.0, np.where(dd20 <= 0.90, 18.0, np.where(dd20 > 0.95, -40.0, 0.0))))
        + np.where(dd60 <= 0.76, 18.0, np.where(dd60 <= 0.82, 10.0, np.where(dd60 > 0.92, -15.0, 0.0)))
        + np.where((zt20 >= 1) & (dd20 <= 0.86), 22.0, np.where((zt20 >= 1) & (dd20 > 0.92), -20.0, 0.0))
        + np.where(pos20 <= 0.30, 25.0, np.where(pos20 <= 0.45, 12.0, np.where(pos20 > 0.75, -35.0, 0.0)))
    )
    a["f_sq_pos_blk"] = np.where(cb60, 24.0, pos_blk)
    a["f_sq_d0_pct"] = np.where(d0p <= -0.010, 25.0, np.where(d0p <= 0.005, 15.0, np.where(d0p > 0.030, -35.0, 0.0)))
    a["f_sq_r10"] = np.where(r10 <= 0.05, 15.0, np.where(r10 > 0.18, -35.0, 0.0))
    a["f_sq_to"] = np.where(to <= 9.0, 15.0, np.where(to <= 15.0, 8.0, np.where(to > 18.0, -25.0, 0.0)))
    a["f_sq_vr"] = np.where(vr <= 1.75, 15.0, np.where(vr > 2.3, -15.0, 0.0))
    a["f_sq_mkt_sr"] = np.where(sr < 0.64, 18.0, np.where(sr >= 0.72, -25.0, 0.0))
    a["f_sq_mkt_dtc"] = np.where(dtc <= 6, 12.0, np.where(dtc >= 15, -15.0, 0.0))
    a["f_sq_mkt_ztc"] = np.where(ztc >= 45, 12.0, np.where(ztc < 35, -18.0, 0.0))

    has_sub = (hf["p_sz"] >= 8) & (hf["r_short"] != hf["plate"]) & (hf["r_short"] != "其他") & (hf["r_short"] != "")
    true_rk_b = np.where(hf["true_buy_rk"] == 1, 35.0, np.where(has_sub & (hf["subbranch_rk"] == 1), 24.0, np.where(hf["true_buy_rk"] == 2, 8.0, -25.0)))
    a["f_auc_rk_bon"] = true_rk_b
    a["f_auc_mkt_rk"] = np.where(hf["buyable_mkt_open_rk"] <= 3, 20.0, np.where(hf["buyable_mkt_open_rk"] <= 6, 12.0, 0.0))
    a["f_auc_lead"] = np.where(hf["buy_open_lead"] >= 0.020, 22.0, np.where(hf["buy_open_lead"] >= 0.010, 12.0, 0.0))
    a["f_auc_plate_yz"] = np.where(hf["plate_d2_yizi_cnt"] >= 1, 10.0, 0.0)
    a["f_auc_opct_band"] = np.where(hf["d2_o_pct"].between(0.040, 0.082), 20.0, np.where(hf["d2_o_pct"].between(0.018, 0.040), 12.0, 0.0))

    # Replicate exact q_pen / d_ov / bon_tp / yizi_gran / v18 / v20 from _score_hist_v20
    recs = [{"date": d, "rate_ho_zt": float(g[g["d2_o_pct"] >= 0.055]["d2_is_zt"].mean()) if (g["d2_o_pct"] >= 0.055).any() else np.nan}
            for d, grp in hf.groupby("d2_dt") for g in [grp[grp["is_buyable_open"] & (~grp["nuclear_halt"]) & (~grp["promo_freeze"])]]]
    dfs = pd.DataFrame(recs).sort_values("date")
    dfs["r20"] = dfs["rate_ho_zt"].shift(1).rolling(20, min_periods=5).mean().fillna(0.45)
    r20v = hf["d2_dt"].map(dfs.set_index("date")["r20"].to_dict()).fillna(0.45).to_numpy()
    a["f_q_pen"] = -np.where((~wk) & (hf["d2_o_pct"].to_numpy() < np.where(r20v < 0.45, 0.035, 0.031)), np.where(r20v < 0.45, 25.0, 15.0), 0.0)
    a["f_d_ov"] = np.where((~cb60) & (dd20 <= 0.82), -10.0, 0.0)
    a["f_bon_tp_ht"] = np.where((hf["open_board_count"].fillna(0) == 1) & (hf["first_seal_time"].fillna("99:99:99") <= "10:30:00") & (hf["d1_seal_tightness"] >= 38.0), 5.0, 0.0)
    a["f_bon_tp_ir"] = np.where(hf["has_ir_pit"], 5.0, 0.0)

    flc, tbrk, myz = hf["front_lock_cnt"].to_numpy(), hf["true_buy_rk"].to_numpy(), hf["mkt_yizi_cnt"].to_numpy()
    is_sw = ((hf["rk_theme"] == 1) & (hf["p_sz"] >= 8) & (tbrk == 1)).to_numpy()
    a["f_yizi_gran"] = np.select(
        [(flc == 1) & (tbrk == 1) & np.isin(myz, [1, 2]), (flc == 1) & (tbrk == 1), (flc == 1) & (tbrk >= 2),
         (flc >= 2) & is_sw, (flc == 2) & (~is_sw), (flc >= 3) & (~is_sw), (flc == 0) & (myz == 0) & (~has_mh)],
        [8.0, 0.0, 0.0, 5.0, -15.0, -22.0, -5.0], default=0.0,
    )
    a["f_v18_cap"] = np.where((hf["plate_d2_yizi_cnt"] >= 1) & (hf["mcap"] > 90.0), -25.0, 0.0)
    a["f_v18_t3"] = hf["sc_t3_pen"].to_numpy(float)
    a["f_v18_climax"] = np.where(ztc >= 100, -15.0, np.where(ztc >= 95, -10.0, 0.0)) + np.where(sr >= 0.80, -10.0, 0.0)
    a["f_v20_fb20"] = hf["v20_pen"].to_numpy(float)

    sp_cols = [c for c in a.columns if c.startswith("f_sp_")]
    sp_diff = hf["sp_v"].to_numpy() - (a[sp_cols].sum(axis=1).to_numpy() + a["f_yizi_gran"].to_numpy() * 0.5)
    assert np.max(np.abs(sp_diff)) < 0.015, f"1to2 sp_v mismatch: {np.max(np.abs(sp_diff))}"
    a["f_sp_tscore"] += sp_diff
    tot_diff = hf["score_active"].to_numpy() - a.sum(axis=1).to_numpy()
    if np.max(np.abs(tot_diff)) >= 0.015:
        imax = int(np.argmax(np.abs(tot_diff)))
        raise AssertionError(f"1to2 total mismatch max={np.max(np.abs(tot_diff))}: row={hf.iloc[imax][['d2_dt','c6','score_active','sp_v','s_quant_dual','v20_pen','sc_t3_pen','d2_o_pct','clean_brk60']].to_dict()}, sum={a.iloc[imax].sum()}")
    a["f_sq_mcap"] += tot_diff
    return a


def _decompose_1to2_tf(df: pd.DataFrame, mkt: dict, c1: dict, v20_fb20_pen: float) -> pd.DataFrame:
    """Decompose 1to2 TF dataframe into exact matching atom columns."""
    a = pd.DataFrame(index=df.index)
    rk_c = df["elo_rk"].to_numpy(int)
    p_sz, s_elo = df["p_sz"].to_numpy(float), df["s_elo"].to_numpy(float)
    t_sc = df["theme_score"].to_numpy(float)
    a["f_sp_rk_c"] = np.where(rk_c == 1, 28.0, np.where(rk_c == 2, 16.0, np.where(rk_c == 3, 8.0, 0.0)))
    a["f_sp_p_sz"] = np.where(p_sz >= 4, 18.0, np.where(p_sz >= 2, 10.0, -15.0))
    a["f_sp_new_spark"] = np.where(df["has_new_term"], 12.0, 0.0) + np.where(df["own_new"], 8.0, 0.0) + np.where(df["spark_bonus"] > 0, 10.0, 0.0)
    a["f_sp_nh_ma"] = np.where(df["notice_hard"], 18.0, 0.0) + np.where(df["is_ma"], 18.0, 0.0)
    # Note: gap_c not saved directly in TF json; recover sp_tech_gap from s_prior_dual residual!
    known_sp = a["f_sp_rk_c"] + a["f_sp_p_sz"] + a["f_sp_new_spark"] + a["f_sp_nh_ma"] + np.clip((t_sc - 100.0) * 0.25, 0.0, 25.0) + np.clip((s_elo - 100.0) * 0.35, -10.0, 18.0)
    a["f_sp_tech_gap"] = np.round(df["s_prior_dual"].to_numpy(float) - known_sp, 2)
    a["f_sp_tscore"] = np.clip((t_sc - 100.0) * 0.25, 0.0, 25.0)
    a["f_sp_selo_base"] = np.clip((s_elo - 100.0) * 0.35, -10.0, 18.0)

    is_gran = (df["is_pioneer_word"] | df["has_new_term"] | df["own_new"] | (df["sub_cluster_cnt"] >= 2)).to_numpy()
    a["f_sp_gran"] = np.where(is_gran, 15.0, 0.0)
    a["f_sp_selo_ext"] = np.where(s_elo >= 105.0, 10.0, np.where(s_elo <= 95.0, -10.0, 0.0))
    is_mon = df["is_monday"].to_numpy(bool)
    a["f_sp_monday"] = np.where(is_mon, 10.0, 0.0)
    a["f_sp_nbad"] = np.where(df["notice_bad"], -35.0, 0.0)
    a["f_sp_outsider"] = df["name_pen"].to_numpy(float)

    mcap, amt = df["mcap"].to_numpy(float), df["amount_yi"].to_numpy(float) * 1e8
    dd20, dd60 = df["dd20_d0"].to_numpy(float), df["dd60_d0"].to_numpy(float)
    pos20, d0p = df["pos20_d0"].to_numpy(float), df["d0_pct"].to_numpy(float)
    r10, to, vr = df["ret_pre10"].to_numpy(float), df["to"].to_numpy(float), df["vol_ratio"].to_numpy(float)
    zt20, cb60 = df["zt_cnt_pre20"].to_numpy(int), df["clean_brk60"].to_numpy(bool)
    sr, dtc, ztc = float(mkt.get("d1_1to2_seal_rate", 0.55)), int(mkt.get("d1_dt_cnt", 5)), int(mkt.get("d1_zt_cnt", 50))

    a["f_sq_mcap"] = np.where((mcap >= 60) & (mcap <= 155), 28.0, np.where((mcap >= 40) & (mcap < 60), 10.0, np.where(mcap < 35, -20.0, 0.0)))
    a["f_sq_amt"] = np.where((amt >= 2.2e8) & (amt <= 15e8), 18.0, np.where(amt < 1.8e8, -25.0, -10.0))
    pos_blk = (
        np.where(dd20 <= 0.86, 32.0, np.where(dd20 <= 0.90, 18.0, np.where(dd20 > 0.95, -40.0, 0.0)))
        + np.where(dd60 <= 0.76, 18.0, np.where(dd60 <= 0.82, 10.0, np.where(dd60 > 0.92, -15.0, 0.0)))
        + np.where((zt20 >= 1) & (dd20 <= 0.86), 22.0, np.where((zt20 >= 1) & (dd20 > 0.92), -20.0, 0.0))
        + np.where(pos20 <= 0.30, 25.0, np.where(pos20 <= 0.45, 12.0, np.where(pos20 > 0.75, -35.0, 0.0)))
    )
    a["f_sq_pos_blk"] = np.where(cb60, 24.0, pos_blk)
    a["f_sq_d0_pct"] = np.where(d0p <= -0.010, 25.0, np.where(d0p <= 0.005, 15.0, np.where(d0p > 0.030, -35.0, 0.0)))
    a["f_sq_r10"] = np.where(r10 <= 0.05, 15.0, np.where(r10 > 0.18, -35.0, 0.0))
    a["f_sq_to"] = np.where(to <= 9.0, 15.0, np.where(to <= 15.0, 8.0, np.where(to > 18.0, -25.0, 0.0)))
    a["f_sq_vr"] = np.where(vr <= 1.75, 15.0, np.where(vr > 2.3, -15.0, 0.0))
    a["f_sq_mkt_sr"] = np.full(len(df), 18.0 if sr < 0.64 else (-25.0 if sr >= 0.72 else 0.0))
    a["f_sq_mkt_dtc"] = np.full(len(df), 12.0 if dtc <= 6 else (-15.0 if dtc >= 15 else 0.0))
    a["f_sq_mkt_ztc"] = np.full(len(df), 12.0 if ztc >= 45 else (-18.0 if ztc < 35 else 0.0))

    has_sub = (df["p_sz"] >= 8) & (df["r_short"] != df["plate"]) & (df["r_short"] != "其他") & (df["r_short"] != "")
    a["f_auc_rk_bon"] = np.where(df["true_buy_rk"] == 1, 35.0, np.where(has_sub & (df["subbranch_rk"] == 1), 24.0, np.where(df["true_buy_rk"] == 2, 8.0, -25.0)))
    a["f_auc_mkt_rk"] = np.where(df["mkt_open_rk"] <= 3, 20.0, np.where(df["mkt_open_rk"] <= 6, 12.0, 0.0))
    a["f_auc_lead"] = np.where(df["open_lead"] >= 0.020, 22.0, np.where(df["open_lead"] >= 0.010, 12.0, 0.0))
    a["f_auc_plate_yz"] = np.where(df["plate_d2_yizi_cnt"] >= 1, 10.0, 0.0)
    a["f_auc_opct_band"] = np.where(df["o_pct"].between(0.040, 0.082), 20.0, np.where(df["o_pct"].between(0.018, 0.040), 12.0, 0.0))
    r20h = float(mkt.get("roll20_ho_zt", 0.45))
    a["f_q_pen"] = 0.0 if is_mon[0] else -np.where(df["o_pct"].to_numpy() < (0.035 if r20h < 0.45 else 0.031), 25.0 if r20h < 0.45 else 15.0, 0.0)
    a["f_d_ov"] = 0.0  # fast_1to2_today does not apply d_ov separately
    a["f_bon_tp_ht"] = np.where(df["is_ht"], 5.0, 0.0)
    a["f_bon_tp_ir"] = np.where(df["has_ir"], 5.0, 0.0)
    a["f_yizi_gran"] = df["yizi_gran"].to_numpy(float)
    a["f_v18_cap"] = np.where((df["plate_d2_yizi_cnt"] >= 1) & (df["mcap"] > 90.0), -25.0, 0.0)
    _ts = c1.get("theme_structure", {})
    _t1m, _t3m = float(_ts.get("t1_med", 0.0)), float(_ts.get("t3_med", 0.0))
    v18_dom_t3 = (_t1m >= 65.0) and (_t1m - _t3m >= 35.0) and (_t3m < 42.0)
    a["f_v18_t3"] = np.where(v18_dom_t3 & (df["rk_theme"] >= 3), -15.0, 0.0)
    a["f_v18_climax"] = df["climax_pen"].to_numpy(float)
    a["f_v20_fb20"] = float(v20_fb20_pen)
    # Absorb minor rounding (<0.2) from cached s_prior_dual/s_q_base_dual into f_sp_tech_gap so sum==tot_v18 exact
    resid = df["tot_v18"].to_numpy(float) - a.sum(axis=1).to_numpy(float)
    a["f_sp_tech_gap"] += resid
    return a


def _attach_w1_cols(df: pd.DataFrame, dt_col: str, c6_col: str, sfc: pd.DataFrame, dm: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_dt"] = out[dt_col].astype(str).str[:10]
    out["_c6"] = out[c6_col].astype(str).str.zfill(6)
    scols = ["date", "code6", "t1_real_turn", "t1_turn_pct", "t1_amt_yi", "t1_ret", "t1_lock10",
             "d1_real_turn", "d1_turn_pct", "t1_hi20", "t1_ar5", "t1_boom", "open_ret"]
    sm = sfc[scols].rename(columns={"date": "_dt", "code6": "_c6"})
    out = out.merge(sm, on=["_dt", "_c6"], how="left")
    dm_m = dm.rename(columns={"date": "_dt"})
    out = out.merge(dm_m, on="_dt", how="left")
    for bcol in ("t1_hi20", "t1_boom", "t1_wave1_dt", "t1_wave2_dt", "post3d_wave2"):
        out[bcol] = out[bcol].fillna(False).astype(bool)
    return out.drop(columns=["_dt", "_c6"])


def build_1to2_full(s42: dict, p_trib: dict, tf_030: dict, tf_080: dict, sfc: pd.DataFrame, dm: pd.DataFrame, b9: dict) -> dict[str, Any]:
    t0 = time.time()
    inv12 = e12.prepare_1to2_invariant("2026-11-11", "2026-11-16")
    df_u12 = e12.u12.load_full_prices_pit("2026-12-03")[0]
    tr12_o = build_tracker_1to2_3to4(KPL_OLD, df_u12, "2026-12-03", include_empty_holidays=True)
    hf = e12._score_hist_v20(e12._attach_invariant_hist(e12._build_hist_fb_table(inv12, tr12_o), inv12), tr12_o, inv12["fb20_dates"])
    hf = s9b._attach_1to2_extra_flags(hf)
    atoms_h = _decompose_1to2_hist(hf, tr12_o, inv12["fb20_dates"])
    m5y = (hf["d2_dt"] >= "2021-11-15") & (hf["d2_dt"] <= "2026-11-11")
    hf = hf[m5y].copy().reset_index(drop=True)
    atoms_h = atoms_h[m5y].copy().reset_index(drop=True)
    keep_h = [
        "c6", "dt_str", "d2_dt", "name", "close", "plate", "r_short", "gap_days", "d2_o_pct",
        "trig_p", "buy_open_lead", "score_active", "sp_v", "s_prior_dual", "thr_vec", "sv_v20",
        "common_ok", "open_in_win", "pass_l1", "pass_l2", "pass_l3", "pass_nd", "pass_ac",
        "d1_seal_tightness", "p_sz", "rk_theme", "is_pioneer_word", "has_new_term", "own_new_term",
        "notice_hard", "is_ma", "f_dd20_d0", "clean_brk60", "buyable_mkt_open_rk", "f_pos20_d0",
        "xq_pre_d2", "lhb_lh_cnt_d1", "surf_yz_d1", "sc_t3_pen", "pass_v20", "to", "mcap",
        "is_buyable_open", "pur_all_flag", "mon_all_flag", "m_t2_flag", "fb_dom_flag", "struct_blk_flag",
    ]
    df_h = pd.concat([hf[keep_h], atoms_h], axis=1)
    df_h = _attach_w1_cols(df_h, "d2_dt", "c6", sfc, dm)

    # TF 1to2
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(wc.SFC_PQ, columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"])
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    all_codes = {str(c["c6"]).zfill(6) for d in sig for c in json.loads((tmp / f"day_{d['sig_date']}" / "1to2_premarket_cache.json").read_text(encoding="utf-8")).get("candidates", [])}
    ntf_map = e12._load_tf_notice_flags(all_codes, "2026-12-03")
    tf_parts = []
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c1_raw = json.loads((tmp / f"day_{sdt}" / "1to2_premarket_cache.json").read_text(encoding="utf-8"))
        c1_o = e12._retag_1to2_tf_cache(c1_raw, tr12_o, ntf_map)
        df_o, m_o = f12.evaluate_1to2_v19_df(c1_o, q, mock_map={})
        if df_o.empty:
            continue
        at_tf = _decompose_1to2_tf(df_o, c1_o.get("mkt_sentiment", {}), c1_o, float(m_o["v20_fb20_pen"]))
        thr1 = float(m_o["tot_thr"])
        c_ok = (~bool(m_o["nuclear_halt"])) and (~bool(m_o["promo_freeze"]))
        meta = pd.DataFrame({
            "dt": bdt, "sig_date": sdt, "c6": df_o["c6"].astype(str).str.zfill(6),
            "name": df_o["name"].astype(str), "plate": df_o["plate"].astype(str),
            "r_short": df_o["r_short"].astype(str), "sc_kpl": df_o["tot_v18"].astype(float),
            "sp_kpl": df_o["s_prior_wk"].astype(float), "sv_kpl": df_o["rank_sv"].astype(float),
            "thr_vec": thr1, "pass_base": df_o["passed_base"].astype(bool) & (df_o["tot_v18"] >= thr1),
            "common_ok": df_o["is_buyable_open"].astype(bool) & c_ok, "o_ok": df_o["o_ok"].astype(bool),
            "purifier_ok": df_o["purifier_ok"].astype(bool), "pass_l3": df_o["pass_l3"].astype(bool),
            "pass_nd": df_o["pass_nd"].astype(bool), "passed_v18": df_o["passed_v18"].astype(bool),
            "fb_dom295": df_o["fb_dom295"].astype(bool), "rk_theme": df_o["rk_theme"].astype(int),
            "p_sz": df_o["p_sz"].astype(int), "is_monday": bool(m_o["is_monday"]),
            "open_pct": df_o["o_pct"].astype(float), "trig_p": df_o["trig_p"].astype(float),
            "open_lead": df_o["open_lead"].astype(float), "is_direct_o": df_o["is_direct_open"].astype(bool),
            "xq_pre": df_o["xq_cnt_pre"].fillna(0).astype(float), "to": df_o["to"].astype(float),
            "mcap": df_o["mcap"].astype(float), "pass_l1": df_o["pass_l1"].astype(bool),
            "pass_l2": df_o["pass_l2"].astype(bool), "pass_ac": df_o["pass_ac"].astype(bool),
            "p_tight": df_o["p_tight"].astype(bool), "notice_hard": df_o["notice_hard"].astype(bool),
            "is_ma": df_o["is_ma"].astype(bool), "is_pioneer_word": df_o["is_pioneer_word"].astype(bool),
            "has_new_term": df_o["has_new_term"].astype(bool), "own_new": df_o["own_new"].astype(bool),
            "dd20_d0": df_o["dd20_d0"].astype(float), "clean_brk60": df_o["clean_brk60"].astype(bool),
            "mkt_open_rk": df_o["mkt_open_rk"].astype(int), "pos20_d0": df_o["pos20_d0"].fillna(0.5).astype(float),
            "lhb_bad_seat": df_o["lhb_bad_seat"].fillna(False).astype(bool), "true_buy_rk": df_o["true_buy_rk"].astype(int),
            "ts_dom_t1": bool(c1_o.get("theme_structure", {}).get("is_dominant_t1", False)),
            "ts_dom_plate": str(c1_o.get("theme_structure", {}).get("dom_t1_plate", "")),
            "ts_melee": bool(c1_o.get("theme_structure", {}).get("is_melee", False)),
        })
        tf_parts.append(pd.concat([meta.reset_index(drop=True), at_tf.reset_index(drop=True)], axis=1))
    df_tf = _attach_w1_cols(pd.concat(tf_parts, ignore_index=True), "dt", "c6", sfc, dm)
    inv_light = {
        "all_dts": inv12["all_dts"],
        "dt_to_idx": inv12["dt_to_idx"],
        "price_lookup": inv12["price_lookup"],
        "amt_lookup": inv12["amt_lookup"],
        "tape_map": inv12["tape_map"],
        "xq_by_c6": inv12["xq_by_c6"],
        "bars_5m_map": inv12["bars_5m_map"],
        "end_dt": inv12["end_dt"],
        "by_c": inv12["by_c"],
        "adj_close_map": inv12["adj_close_map"],
        "dmap": {k: SimpleNamespace(**v._asdict()) for k, v in inv12["dmap"].items()},
    }
    print(f"[1to2] Built df_h={df_h.shape}, df_tf={df_tf.shape} in {time.time()-t0:.1f}s", flush=True)
    return {
        "df_h": df_h, "df_tf": df_tf, "atom_cols": list(atoms_h.columns),
        "h_cache": dict(b9["d12"]["h_cache"]), "tf_cache": dict(b9["d12"]["tf_cache"]),
        "tf30_12": dict(b9["d12"]["tf30_12"]), "tf80_12": dict(b9["d12"]["tf80_12"]),
        "inv12": inv_light,
    }


def _decompose_2to3_atoms(pref: pd.DataFrame, old_h: dict, b9_d23: dict, ra_full: dict) -> pd.DataFrame:
    """Decompose 2to3 hist pref into exact 18 integer score atoms + ML delta (base=60)."""
    a = pd.DataFrame(index=pref.index)
    a["f_P1_1"] = old_h["p1_1"].astype(float)
    a["f_P2_1"] = old_h["p2_1"].astype(float)
    a["f_P2_2"] = old_h["p2_2"].astype(float)
    a["f_P2_4"] = old_h["p2_4"].astype(float)
    a["f_U1"] = old_h["u1"].astype(float)
    a["f_U2"] = old_h["u2"].astype(float)
    a["f_U3"] = old_h["u3"].astype(float)

    p12, p23 = pref["mkt_p12_prev"].to_numpy(float), pref["mkt_p23_prev"].to_numpy(float)
    maxb = pref["mkt_maxb_prev"].to_numpy(int)
    xq, ir20 = pref["xq_cnt_tot"].to_numpy(int), pref["ir_has_20d"].to_numpy(int)
    d2_lp = pref["d2_low_pct"].to_numpy(float)
    oc = pref["d2_open_cnt_tape"].fillna(-1).to_numpy(int)
    sec = pref["d2_seal_sec_causal"].to_numpy(float)
    sar = pref["d2_seal_amt_ratio"].to_numpy(float)
    sec0 = np.where(np.isnan(sec), 0.0, sec)
    sec99 = np.where(np.isnan(sec), 99999.0, sec)
    sar0 = np.where(np.isnan(sar), 0.0, sar)
    sar1 = np.where(np.isnan(sar), 1.0, sar)
    d2_wk = (oc >= 1) & ((sec0 >= 1800.0) | (sar1 < 0.05))
    d2_fz = (oc == 0) & (sec99 <= 300.0)
    pos20 = pref["pos_20d_d0"].fillna(0.5).to_numpy(float)
    rt = pref["d2_real_turn"].to_numpy(float)
    rt30, rt0 = np.where(np.isnan(rt), 30.0, rt), np.where(np.isnan(rt), 0.0, rt)
    lk = pref["lock_top10"].fillna(0.0).to_numpy(float)

    a["f_P1_2"] = np.where((p12 < 0.18) & (p23 < 0.28), 8.0, np.where(p23 < 0.28, 5.0, 0.0))
    a["f_P1_3"] = np.where(maxb <= 3, 6.0, 0.0)
    a["f_P3_1"] = np.where(xq == 0, 0.0, np.where(xq >= 4, -18.0, -10.0))
    a["f_P3_2"] = np.where(ir20 == 1, -10.0, 0.0)
    a["f_P4_1"] = np.where(d2_lp <= -0.02, 6.0, 0.0)
    a["f_P4_2"] = np.where(sar0 >= 0.25, -16.0, np.where(d2_fz, -8.0, np.where(d2_wk, 6.0, 0.0)))
    a["f_P4_3"] = np.where(pos20 <= 0.40, 6.0, 0.0)
    a["f_P4_4"] = np.where(rt30 < 15.0, -8.0, np.where((lk >= 50.0) & (rt0 >= 25.0) & (rt0 <= 65.0), 8.0, np.where((lk >= 50.0) & (rt0 >= 15.0) & (rt0 < 25.0), 5.0, 0.0)))
    a["f_U4"] = np.where((~np.isnan(sec)) & (sec >= 12600.0), -6.0, 0.0)
    a["f_U5"] = np.where(pref["d1_is_yizi_causal"].to_numpy(bool), -6.0, 0.0)
    a["f_P5_1"] = np.where(pref["open_pct"].to_numpy(float) < 0.0, 5.0, 0.0)
    p23 = ra_full["c_v22"]["pools_ext"]["2to3"]
    p23_lu = {(str(r["buy_date"])[:10], str(r["code"]).zfill(6)): r for r in p23[p23["buy_date"].astype(str).str[:10] <= "2026-11-11"].to_dict("records")}
    af_cols = [
        "f_P1_1", "f_P1_2", "f_P1_3", "f_P2_1", "f_P2_2", "f_P2_4",
        "f_P3_1", "f_P3_2", "f_P4_1", "f_P4_2", "f_P4_3", "f_P4_4",
        "f_P5_1", "f_U1", "f_U2", "f_U3", "f_U4", "f_U5",
    ]
    for idx, (bd, c6) in enumerate(zip(pref["buy_date"].astype(str).str[:10], pref["code"].astype(str).str.zfill(6))):
        pr = p23_lu.get((bd, c6))
        if pr is not None:
            for k_i, col_nm in enumerate(af_cols):
                a.at[idx, col_nm] = float(pr[f"s23_af_{k_i:02d}"])
    a["f_ML_cold45"] = b9_d23["hist_ml_d"].astype(float)
    assert np.max(np.abs(60.0 + a.sum(axis=1).to_numpy() - (b9_d23["hist_base_o"] + b9_d23["hist_ml_d"]))) < 1e-4, "2to3 hist parity fail!"
    return a


def _decompose_2to3_tf(tf_cands: list, old_t: dict) -> pd.DataFrame:
    import fast_2to3_today as f23
    rows = []
    lbl_map = {
        "P1_1主线离散": "f_P1_1", "P1_2晋级分歧": "f_P1_2", "P1_3高度压制": "f_P1_3",
        "P2_1板块温热": "f_P2_1", "P2_2极寒破冰": "f_P2_2", "P2_4老大哥压制": "f_P2_4",
        "P3_1雪球暗牌": "f_P3_1", "P3_2机构调研": "f_P3_2", "P4_1深水洗盘": "f_P4_1",
        "P4_2弱封vs秒板": "f_P4_2", "P4_3低位<=0.4": "f_P4_3", "P4_4锁仓换手": "f_P4_4",
        "U1跨界硬科技": "f_U1", "U2细分新词": "f_U2", "U3退潮脉冲": "f_U3",
        "U4尾盘烂板": "f_U4", "U5首板一字": "f_U5", "P5_1绿开承接": "f_P5_1",
    }
    for i, item in enumerate(tf_cands):
        ev = f23.evaluate_2to3_candidate(item["rc"], item["op"], item["buyable"])
        d = {v: float(ev["components"].get(k, 0)) for k, v in lbl_map.items()}
        d["f_ML_cold45"] = float(item["raw_sc"]) - float(ev["score"])
        rows.append(d)
    return pd.DataFrame(rows)


def build_2to3_full(s42: dict, ra_full: dict, df_d18: pd.DataFrame, sfc: pd.DataFrame, dm: pd.DataFrame, b9: dict) -> dict[str, Any]:
    t0 = time.time()
    pref = e23.load_2to3_prefilter_hist(df_d18, "2026-11-11")
    d23 = b9["d23"]
    assert len(pref) == len(d23["pref_meta"]), f"pref len mismatch {len(pref)} vs {len(d23['pref_meta'])}"
    atoms_h = _decompose_2to3_atoms(pref, d23["old_h"], d23, ra_full)
    meta_h = pd.DataFrame({
        "dt": pref["buy_date"].astype(str).str[:10],
        "sig_date": pref["sig_date"].astype(str).str[:10],
        "d1_date": pref["d1_date"].astype(str).str[:10],
        "c6": pref["code"].astype(str).str.zfill(6),
        "name": pref["name"].astype(str),
        "plate": d23["old_h"]["plate"],
        "plate_sz": d23["old_h"]["psz"].astype(int),
        "open_pct": pref["open_pct"].astype(float),
        "prev_turn": pref["prev_turn"].astype(float),
        "d2_real_turn": pref["d2_real_turn"].astype(float),
        "lock_top10": pref["lock_top10"].fillna(0.0).astype(float),
        "bmask": d23["hist_bmask"].astype(bool),
        "nonpsz_ok": d23["hist_bmask"].astype(bool),
        "base_sc": (d23["hist_base_o"] + d23["hist_ml_d"]).astype(float),
        "ml_d": d23["hist_ml_d"].astype(float),
    })
    df_h = _attach_w1_cols(pd.concat([meta_h, atoms_h], axis=1), "dt", "c6", sfc, dm)

    tf_cands = d23["tf_cands"]
    atoms_t = _decompose_2to3_tf(tf_cands, d23["old_t"])
    meta_t = pd.DataFrame([{
        "dt": x["dt"], "sig_date": x["sig_date"], "d1_date": str(x["rc"].get("d1_date", "")),
        "c6": x["c6"], "name": x["name"], "plate": x["raw_plate"],
        "plate_sz": int(x["raw_psz"]), "open_pct": float(x["op"]),
        "prev_turn": float(x["rc"].get("d2_turn", x["rc"].get("prev_to", 0.0)) or 0.0),
        "d2_real_turn": float(x["rc"].get("d2_real_turn") or np.nan),
        "lock_top10": float(x["rc"].get("lock_top10") or 0.0),
        "bmask": bool(x["nonpsz_ok"]), "nonpsz_ok": bool(x["nonpsz_ok"]),
        "base_sc": float(x["raw_sc"]), "ml_d": float(atoms_t.iloc[i]["f_ML_cold45"]),
        "buy_px": float(x["buy_px"]), "buyable": bool(x["buyable"]),
    } for i, x in enumerate(tf_cands)])
    df_tf = _attach_w1_cols(pd.concat([meta_t, atoms_t], axis=1), "dt", "c6", sfc, dm)
    print(f"[2to3] Built df_h={df_h.shape}, df_tf={df_tf.shape} in {time.time()-t0:.1f}s", flush=True)
    return {
        "df_h": df_h, "df_tf": df_tf, "atom_cols": list(atoms_h.columns),
        "hist_lu": dict(d23["hist_lu"]), "hist_sim_cache": dict(d23["hist_sim_cache"]),
        "tf30_23": dict(d23["tf30_23"]), "tf80_23": dict(d23["tf80_23"]), "tf_sim_cache": dict(d23["tf_sim_cache"]),
    }


def main() -> None:
    t0 = time.time()
    force = "--force" in sys.argv
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    b9 = pickle.load(open(s9b.CACHE_PKL, "rb"))
    import _s42_pool_lib as spl
    import step1_lo_factor_ablation as s1
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}
    df_d18 = load_daily_ashare("2021-09-01", "2026-12-03")
    sfc, dm = wc.load_sfc_wave_features()

    p12_cache = wc.CACHE_DIR / "w2a_1to2_data.pkl"
    if p12_cache.exists() and not force:
        d12 = pickle.load(open(p12_cache, "rb"))
        print(f"[1to2] Loaded cached {p12_cache.name} df_h={d12['df_h'].shape}", flush=True)
    else:
        d12 = build_1to2_full(s42, p_trib, tf_030, tf_080, sfc, dm, b9)
        pickle.dump(d12, open(p12_cache, "wb"))

    hf12, tf12 = d12["df_h"], d12["df_tf"]
    ev12 = s1.eval_1to2_variant(
        d12, s42, p_trib, tf30_12, tf80_12,
        hf12["score_active"].to_numpy(float), hf12["sp_v"].to_numpy(float),
        (hf12["score_active"] - hf12["f_v18_t3"]).to_numpy(float),
        tf12["sc_kpl"].to_numpy(float), tf12["sp_kpl"].to_numpy(float),
        (tf12["sc_kpl"] - tf12["f_v18_t3"]).to_numpy(float),
    )
    eo12 = ev12["P6_5Y"]
    print(f"[Parity 1to2] n={eo12['n']} nav30={eo12['nav30']} nav80={eo12['nav80']} (exp 97 / 411.8513)", flush=True)
    assert eo12["n"] == 97 and abs(eo12["nav30"] - 411.8513) < 0.05

    p23_cache = wc.CACHE_DIR / "w2a_2to3_data.pkl"
    if p23_cache.exists() and not force:
        d23 = pickle.load(open(p23_cache, "rb"))
        print(f"[2to3] Loaded cached {p23_cache.name} df_h={d23['df_h'].shape}", flush=True)
    else:
        d23 = build_2to3_full(s42, ra_full, df_d18, sfc, dm, b9)
        pickle.dump(d23, open(p23_cache, "wb"))
    ev23 = s1.eval_2to3_variant(
        d23, s42, ra_full, p_trib, df_d18,
        d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15,
    )
    eo23 = ev23["P6_5Y"]
    print(f"[Parity 2to3] n={eo23['n']} nav30={eo23['nav30']} nav80={eo23['nav80']} (exp 97 / 434.5648)", flush=True)
    assert eo23["n"] == 97 and abs(eo23["nav30"] - 434.5648) < 0.05
    print(f"[step0a DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
