#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_modules_1_2_3.py — Modules 1 (Magnitude), 2 (Hardness), 3 (Overseas Timing Matrix)."""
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


def _dedup_merge(ev_exp: pd.DataFrame, panel: pd.DataFrame, agg_map: dict[str, str] | None = None) -> pd.DataFrame:
    if agg_map:
        g = ev_exp.groupby(["dt", "c6"], as_index=False).agg(agg_map)
    else:
        g = ev_exp.drop_duplicates(subset=["dt", "c6"], keep="first")
    m = g.merge(panel, on=["dt", "c6"], how="inner")
    hyg = (~m["is_st"]) & (m["listed_days"] > 5) & (m["open"] > 0)
    return m[hyg].copy()


def run_mod1(ev_ov: pd.DataFrame, panel: pd.DataFrame, raw_m: dict, univ_m: dict) -> dict[str, Any]:
    print("=== Module 1: Numerical Magnitude & Earnings/Guidance Ladder ===")
    # Focused messages (n_tk <= 5) for clean magnitude attribution
    foc = ev_ov[ev_ov["n_tk"] <= 5].copy()
    agg = {
        "order_yi": "max", "capex_yi": "max", "price_pct": "max", "earn_pct": "max",
        "has_price_kw": "max", "has_price_letter": "max", "has_shortage_kw": "max",
        "has_halt_kw": "max", "has_earn_kw": "max", "has_beat_kw": "max",
        "has_turnaround": "max", "has_capex_kw": "max", "has_double_cap": "max",
    }
    df = _dedup_merge(foc, panel, agg)
    res: dict[str, Any] = {"focused_baseline": summarize_bucket(df, raw_m, univ_m)}

    # 1a Order RMB size
    oy = df["order_yi"]
    order_buckets = {
        "order_lt1": oy.notna() & (oy < 1.0),
        "order_1_5": oy.notna() & (oy >= 1.0) & (oy < 5.0),
        "order_5_20": oy.notna() & (oy >= 5.0) & (oy < 20.0),
        "order_ge20": oy.notna() & (oy >= 20.0),
    }
    res["order_size"] = {k: summarize_bucket(df[m], raw_m, univ_m) for k, m in order_buckets.items()}

    # 1b Price-hike / shortage %
    pp = df["price_pct"]
    price_buckets = {
        "price_lt5": pp.notna() & (pp < 5.0),
        "price_5_15": pp.notna() & (pp >= 5.0) & (pp < 15.0),
        "price_15_30": pp.notna() & (pp >= 15.0) & (pp < 30.0),
        "price_ge30": pp.notna() & (pp >= 30.0),
        "kw_price_letter": df["has_price_letter"],
        "kw_halt_cutoff": df["has_halt_kw"],
        "kw_shortage": df["has_shortage_kw"],
        "kw_price_any": df["has_price_kw"],
    }
    res["price_hike"] = {k: summarize_bucket(df[m], raw_m, univ_m) for k, m in price_buckets.items()}

    # 1c Earnings / guidance YoY %
    ep = df["earn_pct"]
    ek = df["has_earn_kw"]
    earn_buckets = {
        "earn_30_50": ek & ep.notna() & (ep >= 30.0) & (ep < 50.0),
        "earn_50_100": ek & ep.notna() & (ep >= 50.0) & (ep < 100.0),
        "earn_ge100": ek & ep.notna() & (ep >= 100.0),
        "earn_turnaround": df["has_turnaround"],
        "earn_beat": ek & df["has_beat_kw"],
    }
    res["earnings"] = {k: summarize_bucket(df[m], raw_m, univ_m) for k, m in earn_buckets.items()}

    # 1d CapEx / capacity expansion
    cap_buckets = {
        "cap_double": df["has_double_cap"],
        "cap_full_queue": df["has_shortage_kw"] & df["has_capex_kw"],
        "cap_invest_ge5": df["capex_yi"].notna() & (df["capex_yi"] >= 5.0),
    }
    res["capacity_capex"] = {k: summarize_bucket(df[m], raw_m, univ_m) for k, m in cap_buckets.items()}

    # Real capital flow cross-check on key strong buckets
    flow_prev = (df["prev_amt_ratio_20d"].fillna(0) >= 1.2) & (df["prev_ret_1d"].fillna(0) > 0)
    open_conf = (df["open_ret"].fillna(-1) >= 0.0) & (df["open_ret"].fillna(1) <= 0.05)
    res["flow_crosscheck"] = {
        "price_any__prev_flow_plus_open": summarize_bucket(df[df["has_price_kw"] & flow_prev & open_conf], raw_m, univ_m),
        "price_any__no_flow_weak_open": summarize_bucket(df[df["has_price_kw"] & (~flow_prev) & (df["open_ret"] < 0)], raw_m, univ_m),
        "earn_ge50__prev_flow_plus_open": summarize_bucket(df[ek & ep.notna() & (ep >= 50.0) & flow_prev & open_conf], raw_m, univ_m),
        "earn_ge50__no_flow_weak_open": summarize_bucket(df[ek & ep.notna() & (ep >= 50.0) & (~flow_prev) & (df["open_ret"] < 0)], raw_m, univ_m),
    }
    return res


def run_mod2(ev_ov: pd.DataFrame, panel: pd.DataFrame, raw_m: dict, univ_m: dict) -> dict[str, Any]:
    print("=== Module 2: Hardness Spectrum (Solid vs Flaky) ===")
    foc = ev_ov[ev_ov["n_tk"] <= 5].copy()
    # Priority per (dt, c6): SOLID > MID > FLAKY if multiple posts, OR evaluate pure tier
    rank = foc["hardness"].map({"SOLID": 3, "MID": 2, "FLAKY": 1}).fillna(2)
    foc["_rank"] = rank
    foc.sort_values(["dt", "c6", "_rank"], ascending=[True, True, False], inplace=True)
    df = _dedup_merge(foc, panel, None)

    flow_prev = (df["prev_amt_ratio_20d"].fillna(0) >= 1.2) & (df["prev_ret_1d"].fillna(0) > 0)
    open_pos = (df["open_ret"] >= 0.0) & (df["open_ret"] <= 0.05)
    open_neg = df["open_ret"] < 0.0

    buckets = {
        "SOLID_all": df["hardness"] == "SOLID",
        "MID_all": df["hardness"] == "MID",
        "FLAKY_all": df["hardness"] == "FLAKY",
        "SOLID_tier1": (df["hardness"] == "SOLID") & df["has_tier1"],
        "SOLID_ocr100": (df["hardness"] == "SOLID") & (df["ocr_chars"] > 100),
        "SOLID_price_order": (df["hardness"] == "SOLID") & (df["category"].isin(["涨价缺货", "订单催化"])),
        "FLAKY_rumor": (df["hardness"] == "FLAKY") & df["has_rumor"],
        "FLAKY_hype_nonum": (df["hardness"] == "FLAKY") & (~df["has_rumor"]),
        "SOLID_flow_conf": (df["hardness"] == "SOLID") & flow_prev & open_pos,
        "SOLID_no_flow": (df["hardness"] == "SOLID") & (~flow_prev) & open_neg,
        "FLAKY_flow_conf": (df["hardness"] == "FLAKY") & flow_prev & open_pos,
        "FLAKY_no_flow": (df["hardness"] == "FLAKY") & (~flow_prev) & open_neg,
    }
    return {k: summarize_bucket(df[m], raw_m, univ_m) for k, m in buckets.items()}


def run_mod3(ev_all: pd.DataFrame, panel: pd.DataFrame, raw_m: dict, univ_m: dict) -> dict[str, Any]:
    print("=== Module 3: Overseas Catalyst Timing Matrix ===")
    # 3a Overnight sessions & windows (strict PIT next_open_trade_date)
    ov = explode_events_to_stock_days(ev_all, only_overnight=True, max_ntk=5)
    ov_df = _dedup_merge(ov, panel, None)

    ov_cols = ["ov_nvda_aihw", "ov_openai_app", "ov_tesla_robot", "ov_tsmc_semi", "ov_apple_chain", "ov_macro_comm"]
    res: dict[str, Any] = {"overnight_by_domain": {}, "overnight_domain_x_session": {}, "overnight_domain_x_window": {}, "intraday_by_domain_window": {}}

    for oc in ov_cols:
        sub = ov_df[ov_df[oc]]
        res["overnight_by_domain"][oc] = summarize_bucket(sub, raw_m, univ_m)
        res["overnight_domain_x_session"][oc] = {
            sb: summarize_bucket(sub[sub["session_bucket"] == sb], raw_m, univ_m)
            for sb in ("POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY")
        }
        res["overnight_domain_x_window"][oc] = {
            tw: summarize_bucket(sub[sub["time_window"] == tw], raw_m, univ_m)
            for tw in ("15:00-24:00", "00:00-07:30", "07:30-09:25")
        }

    # 3b Intraday windows: evaluate BOTH same-day D state AND strict PIT D+1 (next_open_trade_date)
    intra = ev_all[ev_all["pit_ok"] & ev_all["intra_next_ok"] & (ev_all["n_tk"] >= 1) & (ev_all["n_tk"] <= 5)].copy()
    intra["c6_list"] = intra["tickers"].str.split(",")
    exp = intra.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(?:(?:00|60)\d{4}|(?:300|301|302|688|689)\d{3})$")].copy()
    exp.drop(columns=["c6_list"], inplace=True)

    # Deduplicate per (date, next_open_trade_date, time_window, c6)
    exp.drop_duplicates(subset=["date", "next_open_trade_date", "time_window", "c6"], keep="first", inplace=True)
    # Attach same-day D return (for lag check) and D+1 forward returns (under dt = next_open_trade_date)
    d_ret = panel[["dt", "c6", "ret_1d"]].rename(columns={"dt": "date", "ret_1d": "same_day_ret"})
    exp = exp.merge(d_ret, on=["date", "c6"], how="left")
    exp["dt"] = exp["next_open_trade_date"]
    in_df = exp.merge(panel, on=["dt", "c6"], how="inner")
    in_df = in_df[(~in_df["is_st"]) & (in_df["listed_days"] > 5) & (in_df["open"] > 0)].copy()

    for oc in ov_cols:
        res["intraday_by_domain_window"][oc] = {}
        for tw in ("09:30-11:30", "13:00-15:00"):
            sub = in_df[in_df[oc] & (in_df["time_window"] == tw)]
            st = summarize_bucket(sub, raw_m, univ_m)
            for ep, lo, hi in [("DEV_2025", "2025-02-13", "2025-12-31"), ("BLIND_OOS_2026", "2026-01-01", "2026-12-03")]:
                ss = sub[(sub["dt"] >= lo) & (sub["dt"] <= hi)]["same_day_ret"].dropna()
                if ep in st and len(ss):
                    st[ep]["same_day_ret_pct"] = round(float(ss.mean() * 100.0), 2)
                    st[ep]["same_day_ge5_pct"] = round(float((ss >= 0.05).mean() * 100.0), 1)
            res["intraday_by_domain_window"][oc][tw] = st
    return res


def main() -> None:
    print("Building vectorized forward-return panel...")
    panel = build_forward_panel()
    print(f"Panel built: {len(panel):,} rows.")

    ev_all = pd.read_parquet(EVENTS_PQ)
    ev_ov = explode_events_to_stock_days(ev_all, only_overnight=True, max_ntk=None)

    # Matched raw pool: all tradable overnight ZSXQ stock-days (deduped dt, c6)
    raw_pool = _dedup_merge(ev_ov, panel, None)
    tr_raw = raw_pool[~raw_pool["is_yizi_open"]]
    tr_univ = panel[(~panel["is_st"]) & (panel["listed_days"] > 5) & (~panel["is_yizi_open"]) & (panel["open"] > 0)]

    hor_cols = ["h0_030", "h1_030", "h1_080", "h2_030", "h3_030", "h3_080", "h5_030", "h5_080"]
    raw_m = {c: tr_raw.groupby("dt")[c].mean() for c in hor_cols}
    univ_m = {c: tr_univ.groupby("dt")[c].mean() for c in hor_cols}

    out = {
        "raw_pool_baseline": summarize_bucket(raw_pool, raw_m, univ_m),
        "module1": run_mod1(ev_ov, panel, raw_m, univ_m),
        "module2": run_mod2(ev_ov, panel, raw_m, univ_m),
        "module3": run_mod3(ev_all, panel, raw_m, univ_m),
    }
    out_json = CACHE_DIR / "mod123.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
