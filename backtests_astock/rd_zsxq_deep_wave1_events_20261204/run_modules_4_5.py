#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_modules_4_5.py — Modules 4 (Attention Decay Half-Life) & 5 (Negative / Distribution Taxonomy)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204")
sys.path.insert(0, str(OUT_DIR))
from _study_lib import EVENTS_PQ, build_forward_panel, explode_events_to_stock_days, summarize_bucket

CACHE_DIR = OUT_DIR / "_cache"
THEME_COLS = [
    "th_ai_hw", "th_ai_app", "th_robot", "th_semi", "th_solid_bat",
    "th_space", "th_low_alt", "th_fusion", "th_pharma", "th_ma", "th_price_chem",
]


def _bucket_day_idx(arr: np.ndarray) -> np.ndarray:
    return np.where(
        arr == 1, "Day1",
        np.where(
            arr == 2, "Day2",
            np.where(
                arr == 3, "Day3",
                np.where(
                    arr <= 5, "Day4-5",
                    np.where(arr <= 10, "Day6-10", "Day11+")
                )
            )
        )
    )


def run_mod4(ev_all: pd.DataFrame, ev_ov: pd.DataFrame, panel: pd.DataFrame, raw_m: dict, univ_m: dict) -> dict[str, Any]:
    print("=== Module 4: Attention Decay Half-Life Curve ===")
    # 4a Per-stock burst episode day index & 60d trailing frequency
    foc_ov = ev_ov[ev_ov["n_tk"] <= 5].copy()
    stk_day = foc_ov.groupby(["dt", "c6"], as_index=False).agg(
        n_foc=("topic_hash", "count"),
        n_bull=("sentiment", lambda s: int((s == "bullish").sum())),
    )

    # Map onto full panel (c6, dt sorted) for strictly causal trading-day timeline
    p_idx = panel[["dt", "c6"]].merge(stk_day, on=["dt", "c6"], how="left")
    p_idx["n_foc"] = p_idx["n_foc"].fillna(0).to_numpy(np.int32)

    c6_arr = p_idx["c6"].to_numpy()
    nf_arr = p_idx["n_foc"].to_numpy()
    n = len(p_idx)
    ep_day = np.zeros(n, dtype=np.int32)
    cnt_60d_incl = np.zeros(n, dtype=np.int32)

    # Track per-stock rolling 60d active mention days & episode streak (reset after >10 trading days silence)
    cur_c = None
    last_mention_pos = -999
    cur_ep = 0
    hist_ring: list[int] = []
    pos_in_stk = 0
    for i in range(n):
        if c6_arr[i] != cur_c:
            cur_c = c6_arr[i]
            last_mention_pos = -999
            cur_ep = 0
            hist_ring = []
            pos_in_stk = 0
        # prune >60 trading days ago
        while hist_ring and (pos_in_stk - hist_ring[0]) > 60:
            hist_ring.pop(0)
        if nf_arr[i] > 0:
            gap = pos_in_stk - last_mention_pos if last_mention_pos >= 0 else 999
            if gap > 10:
                cur_ep = 1
            else:
                cur_ep += 1
            ep_day[i] = cur_ep
            last_mention_pos = pos_in_stk
            hist_ring.append(pos_in_stk)
            cnt_60d_incl[i] = len(hist_ring)
        pos_in_stk += 1

    p_idx["ep_day"] = ep_day
    p_idx["cnt_60d"] = cnt_60d_incl
    mentioned = p_idx[p_idx["n_foc"] > 0].merge(panel, on=["dt", "c6"], how="inner")
    hyg = (~mentioned["is_st"]) & (mentioned["listed_days"] > 5) & (mentioned["open"] > 0)
    mentioned = mentioned[hyg].copy()

    # Post-burn-in (>= 2025-03-17, after 20 trading days of ZSXQ history) for unbiased Day1 vs Day2..11+
    post_burn = mentioned[mentioned["dt"] >= "2025-03-17"].copy()
    post_burn["ep_bucket"] = _bucket_day_idx(post_burn["ep_day"].to_numpy())
    post_burn["c60_bucket"] = _bucket_day_idx(post_burn["cnt_60d"].to_numpy())

    day_order = ["Day1", "Day2", "Day3", "Day4-5", "Day6-10", "Day11+"]
    res: dict[str, Any] = {
        "stock_episode_decay_postburn": {b: summarize_bucket(post_burn[post_burn["ep_bucket"] == b], raw_m, univ_m) for b in day_order},
        "stock_60d_freq_decay_postburn": {b: summarize_bucket(post_burn[post_burn["c60_bucket"] == b], raw_m, univ_m) for b in day_order},
    }

    # Flow cross-check on Day1-2 vs Day6+
    flow_ok = (post_burn["prev_amt_ratio_20d"].fillna(0) >= 1.2) & (post_burn["open_ret"] >= 0.0) & (post_burn["open_ret"] <= 0.05)
    res["stock_decay_x_flow"] = {
        "Day1_2__flow_ok": summarize_bucket(post_burn[(post_burn["ep_day"] <= 2) & flow_ok], raw_m, univ_m),
        "Day1_2__no_flow": summarize_bucket(post_burn[(post_burn["ep_day"] <= 2) & (~flow_ok)], raw_m, univ_m),
        "Day6_plus__flow_ok": summarize_bucket(post_burn[(post_burn["ep_day"] >= 6) & flow_ok], raw_m, univ_m),
        "Day6_plus__no_flow": summarize_bucket(post_burn[(post_burn["ep_day"] >= 6) & (~flow_ok)], raw_m, univ_m),
    }

    # 4b Theme-level burst decay
    ov_msgs = ev_all[ev_all["pit_ok"] & ev_all["session_bucket"].isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])].copy()
    ov_msgs["dt"] = ov_msgs["next_open_trade_date"]
    cal_dts = sorted(panel["dt"].unique().tolist())
    cal_dts = [d for d in cal_dts if d >= "2025-02-13"]
    tot_by_dt = ov_msgs.groupby("dt")["topic_hash"].count().reindex(cal_dts, fill_value=0).to_numpy(np.float64)

    theme_rows = []
    for tc in THEME_COLS:
        tc_cnt = ov_msgs[ov_msgs[tc]].groupby("dt")["topic_hash"].count().reindex(cal_dts, fill_value=0).to_numpy(np.float64)
        share_bps = np.where(tot_by_dt > 0, tc_cnt / tot_by_dt * 10000.0, 0.0)
        # Causal trailing 60d mean
        s_ser = pd.Series(share_bps)
        b60 = s_ser.shift(1).rolling(60, min_periods=5).mean().fillna(share_bps.mean() * 0.5).to_numpy(np.float64)
        burst = share_bps / np.maximum(b60, 50.0)
        active = burst >= 1.35
        quiet_streak = 0
        t_ep = 0
        for idx_d, d_str in enumerate(cal_dts):
            if active[idx_d]:
                t_ep = 1 if quiet_streak >= 5 or t_ep == 0 else t_ep + 1
                quiet_streak = 0
                if d_str >= "2025-03-17":
                    theme_rows.append((d_str, tc, t_ep))
            else:
                quiet_streak += 1
                if quiet_streak >= 5:
                    t_ep = 0

    th_df = pd.DataFrame(theme_rows, columns=["dt", "theme", "th_ep_day"])
    # Attach focused stocks mentioning each theme on active burst days
    th_events = []
    for tc in THEME_COLS:
        sub_ev = foc_ov[foc_ov[tc]][["dt", "c6"]].drop_duplicates()
        sub_ev["theme"] = tc
        th_events.append(sub_ev)
    th_all = pd.concat(th_events, ignore_index=True).merge(th_df, on=["dt", "theme"], how="inner")
    th_all = th_all.merge(panel, on=["dt", "c6"], how="inner")
    th_all = th_all[(~th_all["is_st"]) & (th_all["listed_days"] > 5) & (th_all["open"] > 0)].copy()
    th_all["th_bucket"] = _bucket_day_idx(th_all["th_ep_day"].to_numpy())
    # Deduplicate per (dt, c6, th_bucket)
    th_all.drop_duplicates(subset=["dt", "c6", "th_bucket"], inplace=True)
    res["theme_burst_decay_postburn"] = {b: summarize_bucket(th_all[th_all["th_bucket"] == b], raw_m, univ_m) for b in day_order}
    return res


def run_mod5(ev_all: pd.DataFrame, ev_ov: pd.DataFrame, panel: pd.DataFrame, raw_m: dict, univ_m: dict) -> dict[str, Any]:
    print("=== Module 5: Negative / Distribution Signal Taxonomy ===")
    foc = ev_ov[ev_ov["n_tk"] <= 5].copy()
    agg = {
        "neg_debunk": "max", "neg_cut": "max", "neg_reg": "max",
        "category": lambda s: "避雷风险" if (s == "避雷风险").any() else s.iloc[0],
        "sentiment": lambda s: "risk_alert" if (s == "risk_alert").any() else ("bearish" if (s == "bearish").any() else ("bullish" if (s == "bullish").any() else s.iloc[0])),
        "has_price_kw": "max",
    }
    df = foc.groupby(["dt", "c6"], as_index=False).agg(agg).merge(panel, on=["dt", "c6"], how="inner")
    df = df[(~df["is_st"]) & (df["listed_days"] > 5) & (df["open"] > 0)].copy()

    # Also test <=3 tickers for ultra-pure debunk/cut
    foc3 = ev_ov[ev_ov["n_tk"] <= 3].copy()
    df3 = foc3.groupby(["dt", "c6"], as_index=False).agg(agg).merge(panel, on=["dt", "c6"], how="inner")
    df3 = df3[(~df3["is_st"]) & (df3["listed_days"] > 5) & (df3["open"] > 0)].copy()

    is_bull_or_cat = (df["sentiment"] == "bullish") | (df["category"].isin(["订单催化", "涨价缺货"]))
    rally5 = df["prev_ret_5d"].fillna(-1) >= 0.15

    patterns = {
        "5a_debunk_ntk5": df[df["neg_debunk"]],
        "5a_debunk_ntk3": df3[df3["neg_debunk"]],
        "5a_raw_cat_risk": df[df["category"] == "避雷风险"],
        "5a_raw_sent_risk": df[df["sentiment"].isin(["risk_alert", "bearish"])],
        "5b_cut_strict": df[df["neg_cut"]],
        "5b_cut_plus_bear_sent": df[df["neg_cut"] & df["sentiment"].isin(["risk_alert", "bearish"])],
        "5c_reg_strict": df[df["neg_reg"]],
        "5d_rally15_bull_all": df[rally5 & is_bull_or_cat],
        "5d_rally15_bull_t1_vol_red": df[rally5 & is_bull_or_cat & (df["prev_amt_ratio_20d"].fillna(0) >= 1.5) & ((df["prev_intraday_ret"].fillna(0) <= -0.02) | (df["prev_ret_1d"].fillna(0) < 0))],
        "5d_rally15_bull_t0_weak_open": df[rally5 & is_bull_or_cat & (df["open_ret"] < 0.0)],
        "5d_rally15_bull_t0_high_open_ge3": df[rally5 & is_bull_or_cat & (df["open_ret"] >= 0.03)],
        "5d_rally15_bull_dump_combined": df[rally5 & is_bull_or_cat & (((df["prev_amt_ratio_20d"].fillna(0) >= 1.4) & (df["prev_intraday_ret"].fillna(0) <= -0.015)) | (df["open_ret"] < 0.0))],
    }
    res: dict[str, Any] = {"overnight_bearish_patterns": {k: summarize_bucket(v, raw_m, univ_m) for k, v in patterns.items()}}

    # 5e Intraday post lag check
    intra = ev_all[ev_all["pit_ok"] & (ev_all["session_bucket"] == "INTRADAY") & (ev_all["n_tk"] >= 1) & (ev_all["n_tk"] <= 5)].copy()
    intra["c6_list"] = intra["tickers"].str.split(",")
    exp = intra.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(?:(?:00|60)\d{4}|(?:300|301|302|688|689)\d{3})$")].copy()
    exp.drop(columns=["c6_list"], inplace=True)
    exp.drop_duplicates(subset=["date", "time_window", "c6"], keep="first", inplace=True)

    d_cols = panel[["dt", "c6", "ret_1d", "open_ret", "intraday_ret", "is_zt", "amt_ratio_20d", "is_st", "listed_days"]].rename(
        columns={"dt": "date", "ret_1d": "d_ret", "open_ret": "d_open", "intraday_ret": "d_o2c", "is_zt": "d_zt", "amt_ratio_20d": "d_vol"}
    )
    in_same = exp.merge(d_cols, on=["date", "c6"], how="inner")
    in_same = in_same[(~in_same["is_st"]) & (in_same["listed_days"] > 5)].copy()

    lag_summary = {}
    for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("BLIND_OOS_2026", "2026-01-01", "2026-12-03")]:
        s = in_same[(in_same["date"] >= lo) & (in_same["date"] <= hi)]
        r = s["d_ret"].dropna()
        lag_summary[ep] = {
            "n_stock_days": int(len(r)),
            "pct_d_ge5": round(float((r >= 0.05).mean() * 100.0), 2),
            "pct_d_zt": round(float(s["d_zt"].mean() * 100.0), 2),
            "pct_d_3_5": round(float(((r >= 0.03) & (r < 0.05)).mean() * 100.0), 2),
            "pct_d_lt3": round(float((r < 0.03).mean() * 100.0), 2),
            "pct_d_neg": round(float((r < 0.0).mean() * 100.0), 2),
            "mean_d_ret_pct": round(float(r.mean() * 100.0), 2),
        }

    # Next-day (D+1 open) tradable outcomes by same-day return bucket
    in_next = in_same[in_same["intra_next_ok"]].copy()
    in_next["dt"] = in_next["next_open_trade_date"]
    in_next = in_next.merge(panel, on=["dt", "c6"], how="inner")
    in_next = in_next[(~in_next["is_st_y"]) & (in_next["listed_days_y"] > 5) & (in_next["open"] > 0)].copy() if "is_st_y" in in_next.columns else in_next[(~in_next["is_st"]) & (in_next["listed_days"] > 5) & (in_next["open"] > 0)].copy()

    dr = in_next["d_ret"]
    next_buckets = {
        "intra_all": pd.Series(True, index=in_next.index),
        "intra_d_zt": in_next["d_zt"].eq(True),
        "intra_d_ge5": dr >= 0.05,
        "intra_d_3_5": (dr >= 0.03) & (dr < 0.05),
        "intra_d_0_3": (dr >= 0.0) & (dr < 0.03),
        "intra_d_neg": dr < 0.0,
        "intra_am_early_lt3": (in_next["time_window"] == "09:30-11:30") & (dr < 0.03),
        "intra_pm_late_ge5": (in_next["time_window"] == "13:00-15:00") & (dr >= 0.05),
    }
    res["intraday_lag_dist"] = lag_summary
    res["intraday_next_day_outcomes"] = {k: summarize_bucket(in_next[m], raw_m, univ_m) for k, m in next_buckets.items()}
    return res


def main() -> None:
    print("Building forward panel for Modules 4 & 5...")
    panel = build_forward_panel()
    ev_all = pd.read_parquet(EVENTS_PQ)
    ev_ov = explode_events_to_stock_days(ev_all, only_overnight=True, max_ntk=None)

    raw_pool = ev_ov.drop_duplicates(subset=["dt", "c6"], keep="first").merge(panel, on=["dt", "c6"], how="inner")
    raw_pool = raw_pool[(~raw_pool["is_st"]) & (raw_pool["listed_days"] > 5) & (raw_pool["open"] > 0)]
    tr_raw = raw_pool[~raw_pool["is_yizi_open"]]
    tr_univ = panel[(~panel["is_st"]) & (panel["listed_days"] > 5) & (~panel["is_yizi_open"]) & (panel["open"] > 0)]

    hor_cols = ["h0_030", "h1_030", "h1_080", "h2_030", "h3_030", "h3_080", "h5_030", "h5_080"]
    raw_m = {c: tr_raw.groupby("dt")[c].mean() for c in hor_cols}
    univ_m = {c: tr_univ.groupby("dt")[c].mean() for c in hor_cols}

    out = {
        "module4": run_mod4(ev_all, ev_ov, panel, raw_m, univ_m),
        "module5": run_mod5(ev_all, ev_ov, panel, raw_m, univ_m),
    }
    out_json = CACHE_DIR / "mod45.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
