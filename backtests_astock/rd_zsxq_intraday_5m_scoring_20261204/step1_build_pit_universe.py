#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_pit_universe.py — Build strict PIT intraday ZSXQ pool & unbiased stratified fetch manifest."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR, ZSXQ_EVENTS_PQ, assert_no_forbidden, pwl  # noqa: E402
from step1_helpers import (  # noqa: E402
    attach_industry_and_rolling_acceptance,
    build_rolling_channel_acceptance,
    load_daily_truth_and_lagged,
)


def compute_pre5m_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute continuous Pre-5m PIT Info (0-35) + Theme/Rolling/PreCap (0-35) scores."""
    # Pillar 1: Information Quality & Scarcity (0 - 35)
    f_focus = 1.0 / np.sqrt(np.maximum(df["n_tk"].to_numpy(np.float64), 1.0))
    f_scarcity = np.clip(
        0.45 * df["has_shortage_kw"].to_numpy(np.float64)
        + 0.30 * df["has_price_kw"].to_numpy(np.float64)
        + 0.15 * df["has_price_letter"].to_numpy(np.float64)
        + 0.25 * df["category"].isin(["涨价缺货", "订单催化"]).to_numpy(np.float64),
        0.0, 1.0,
    )
    f_solid = np.clip(
        0.30 * df["has_tier1"].to_numpy(np.float64)
        + 0.25 * df["has_concrete_num"].to_numpy(np.float64)
        + 0.25 * df["has_official"].to_numpy(np.float64)
        + 0.20 * ((df["ocr_chars"].fillna(0) > 100) | df["is_text_report"]).to_numpy(np.float64)
        - 0.35 * df["has_rumor"].to_numpy(np.float64)
        - 0.15 * df["has_soft_hedge"].to_numpy(np.float64),
        0.0, 1.0,
    )
    f_res = np.clip(
        0.40 * (df["intra_msg_cnt_sofar"].to_numpy(np.float64) - 1.0)
        + 0.30 * np.minimum(df["ov_pos_cnt"].fillna(0).to_numpy(np.float64), 2.0) / 2.0
        + 0.30 * np.minimum(df["intra_author_sofar"].to_numpy(np.float64) - 1.0, 2.0) / 2.0,
        0.0, 1.0,
    )
    r5 = df["prev_ret_5d"].fillna(0.0).to_numpy(np.float64)
    c3 = df["cnt_pos_3d_lag"].fillna(0.0).to_numpy(np.float64)
    f_fresh = np.clip(
        pwl(r5, [-0.15, -0.02, 0.08, 0.20, 0.35], [0.4, 0.9, 1.0, 0.5, 0.1])
        - 0.25 * np.minimum(c3 / 5.0, 1.0),
        0.0, 1.0,
    )
    df["f_focus"] = f_focus
    df["f_scarcity"] = f_scarcity
    df["f_solid"] = f_solid
    df["f_resonance"] = f_res
    df["f_fresh"] = f_fresh
    df["score_info_35"] = 6.0 * f_focus + 9.0 * f_scarcity + 9.0 * f_solid + 6.0 * f_res + 5.0 * f_fresh

    # Pillar 2: KPL Theme + Weekly Rolling Acceptance + T-1 Capital (0 - 35)
    has_kpl = df["kpl_solid_ewma_7d"].notna().to_numpy(bool)
    k_sol = np.where(has_kpl, df["kpl_solid_ewma_7d"].fillna(0.0), 0.5 * df["sw2_solid_ewma_7d"].fillna(0.0))
    k_flk = np.where(has_kpl, df["kpl_flaky_ratio_5d"].fillna(0.5), df["sw2_flaky_ratio_5d"].fillna(0.5))
    k_acc5 = np.where(has_kpl, df["kpl_ind_money_confirm_5d"].fillna(0.0), 0.5 * df["sw2_ind_money_confirm_5d"].fillna(0.0))
    k_acc10 = np.where(has_kpl, df["kpl_ind_money_t1_10d"].fillna(0.0), 0.5 * df["sw2_ind_money_t1_10d"].fillna(0.0))
    k_brk = np.where(has_kpl, df["kpl_spiral_break_flag"].fillna(False), df["sw2_spiral_break_flag"].fillna(False)).astype(bool)

    f_kpl_solid = np.clip(k_sol / 100.0, 0.0, 1.0) * (1.0 - 0.5 * np.clip((k_flk - 0.35) / 0.35, 0.0, 1.0))
    f_kpl_acc = pwl(k_acc5, [-0.025, 0.0, 0.025], [0.0, 0.5, 1.0]) * np.where(k_brk, 0.5, 1.0)

    # Channel rolling 1-4w acceptance (strictly <= T-2)
    ch_roll = (
        np.where(df["has_shortage_kw"], 0.5 * df["roll_shortage_10d"] + 0.5 * df["roll_shortage_20d"], 0.0)
        + np.where(df["has_price_kw"] | (df["category"] == "涨价缺货"), 0.5 * df["roll_price_10d"] + 0.5 * df["roll_price_20d"], 0.0)
        + np.where(df["category"] == "订单催化", 0.5 * df["roll_order_10d"] + 0.5 * df["roll_order_20d"], 0.0)
        + np.where(df["has_tier1"], 0.5 * df["roll_tier1_10d"] + 0.5 * df["roll_tier1_20d"], 0.0)
    ) / np.maximum(
        df["has_shortage_kw"].astype(int)
        + (df["has_price_kw"] | (df["category"] == "涨价缺货")).astype(int)
        + (df["category"] == "订单催化").astype(int)
        + df["has_tier1"].astype(int),
        1,
    )
    f_roll_1_4w = 0.6 * pwl(ch_roll, [-0.015, 0.0, 0.015], [0.0, 0.5, 1.0]) + 0.4 * pwl(k_acc10, [-0.02, 0.0, 0.02], [0.0, 0.5, 1.0])
    f_pre_cap = (
        0.5 * pwl(df["prev_amt_ratio_20d"].fillna(1.0), [0.6, 1.2, 2.5], [0.1, 0.6, 1.0])
        + 0.5 * pwl(df["prev_ret_1d"].fillna(0.0), [-0.04, 0.01, 0.06, 0.11], [0.1, 0.7, 1.0, 0.6])
    )
    df["f_kpl_solid"] = f_kpl_solid
    df["f_kpl_acc"] = f_kpl_acc
    df["f_roll_1_4w"] = f_roll_1_4w
    df["f_pre_cap"] = f_pre_cap
    df["score_theme_35"] = 9.0 * f_kpl_solid + 9.0 * f_kpl_acc + 9.0 * f_roll_1_4w + 8.0 * f_pre_cap
    df["pre5m_score"] = df["score_info_35"] + df["score_theme_35"]
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dt", default="2026-12-03")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    max_dt = args.max_dt
    sfx = f"_{args.suffix}" if args.suffix else ""

    ev = pd.read_parquet(ZSXQ_EVENTS_PQ)
    ev = ev[(ev["date"] >= "2025-02-13") & (ev["date"] <= max_dt)].copy()
    pit, truth = load_daily_truth_and_lagged(max_dt)
    pit = attach_industry_and_rolling_acceptance(pit, max_dt)
    roll_ch = build_rolling_channel_acceptance(truth, ev, max_dt)
    pit = pit.merge(roll_ch, on="dt", how="left")

    intra = ev[
        (ev["session_bucket"] == "INTRADAY")
        & (ev["date"] >= "2025-02-18")
        & (ev["date"] <= max_dt)
        & (ev["n_tk"] >= 1) & (ev["n_tk"] <= 5)
        & (~ev["neg_debunk"]) & (~ev["neg_cut"]) & (~ev["neg_reg"])
        & (ev["category"] != "避雷风险")
        & (~ev["sentiment"].isin(["bearish", "risk_alert"]))
    ].copy()
    intra["hhmm_int"] = intra["parsed_time"].str.slice(11, 16).str.replace(":", "").astype(int)
    intra = intra[(intra["hhmm_int"] >= 930) & (intra["hhmm_int"] < 1445)].copy()
    intra["c6_list"] = intra["tickers"].str.split(",")
    exp = intra.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(00|60|300|301|302|688|689)\d+$")].copy()
    exp.rename(columns={"date": "dt"}, inplace=True)

    # Sort chronologically and compute strictly causal within-day cumulative post counts <= parsed_time
    exp.sort_values(["dt", "c6", "parsed_time", "topic_hash"], kind="mergesort", inplace=True)
    exp["intra_msg_cnt_sofar"] = exp.groupby(["dt", "c6"], sort=False).cumcount() + 1
    # Count distinct authors up to parsed_time cleanly
    seen_auth: dict[tuple[str, str], set[str]] = {}
    auth_cnt = np.ones(len(exp), dtype=np.int16)
    for idx, (dt_s, c6_s, au_s) in enumerate(zip(exp["dt"], exp["c6"], exp["author"])):
        s = seen_auth.setdefault((dt_s, c6_s), set())
        s.add(au_s)
        auth_cnt[idx] = len(s)
    exp["intra_author_sofar"] = auth_cnt

    m = exp.merge(pit, on=["dt", "c6"], how="inner")
    hyg = (
        (~m["is_st"].fillna(False).astype(bool))
        & (m["listed_days"] > 20)
        & (~m["prev_is_yizi"].fillna(0).astype(bool))
        & (m["prev_amt_yi"].fillna(0.0) >= 1.5)
        & (~m["prev_zdjk_active"].fillna(0).astype(bool))
        & (~m["prev_reg_risk_10d"].fillna(0).astype(bool))
        & (~m["prev_halt_10d"].fillna(0).astype(bool))
    )
    m = m[hyg].copy()
    m = compute_pre5m_scores(m)
    assert_no_forbidden(m, "intraday_candidates_pit")

    if not sfx:
        m.to_parquet(CACHE_DIR / "intraday_candidates_pit.parquet", index=False)
        truth.to_parquet(CACHE_DIR / "daily_truth_2025_2026.parquet", index=False)

        # Build unbiased fetch manifest: 1) Stratified Q1..Q5 from FIRST post of day; 2) Top pre5m_score per week
        first_p = m.sort_values(["dt", "c6", "parsed_time"]).drop_duplicates(["dt", "c6"], keep="first").copy()
        first_p["week"] = pd.to_datetime(first_p["dt"]).dt.strftime("%G-W%V")
        rng = np.random.default_rng(42)
        strat_rows = []
        for wk, g_wk in first_p.groupby("week", sort=True):
            if len(g_wk) < 10:
                strat_rows.append(g_wk.assign(sample_type="stratified_q1_q5"))
                continue
            g_wk = g_wk.copy()
            g_wk["_q"] = pd.qcut(g_wk["pre5m_score"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            for _, g_q in g_wk.groupby("_q", observed=True):
                k = min(3, len(g_q))
                pick_idx = rng.choice(g_q.index.to_numpy(), size=k, replace=False)
                strat_rows.append(g_q.loc[pick_idx].assign(sample_type="stratified_q1_q5"))
        strat_df = pd.concat(strat_rows, ignore_index=True)

        # Top-ranked Pre-5m candidates per week (highest pre5m_score post on each dt,c6)
        best_p = m.sort_values(["dt", "c6", "pre5m_score", "parsed_time"], ascending=[True, True, False, True]).drop_duplicates(["dt", "c6"], keep="first").copy()
        best_p["week"] = pd.to_datetime(best_p["dt"]).dt.strftime("%G-W%V")
        already = set(zip(strat_df["dt"], strat_df["c6"]))
        top_rows = []
        for wk, g_wk in best_p.groupby("week", sort=True):
            g_rem = g_wk[~g_wk.apply(lambda r: (r["dt"], r["c6"]) in already, axis=1)]
            top_rows.append(g_rem.sort_values("pre5m_score", ascending=False).head(8).assign(sample_type="top_pre5m"))
        top_df = pd.concat(top_rows, ignore_index=True)

        manifest = pd.concat([strat_df[["dt", "c6", "week", "pre5m_score", "sample_type"]],
                              top_df[["dt", "c6", "week", "pre5m_score", "sample_type"]]], ignore_index=True)
        manifest.drop_duplicates(["dt", "c6"], keep="first", inplace=True)
        manifest.sort_values(["dt", "c6"], inplace=True)
        manifest.to_parquet(CACHE_DIR / "fetch_manifest.parquet", index=False)
        print(f"[step1] Candidates={len(m):,}, unique(dt,c6)={len(first_p):,}, manifest={len(manifest):,} "
              f"(strat={len(strat_df):,}, top_extra={len(manifest)-len(strat_df):,})")
    else:
        m.to_parquet(CACHE_DIR / f"intraday_candidates_pit{sfx}.parquet", index=False)
        print(f"[step1{sfx}] Candidates={len(m):,}")


if __name__ == "__main__":
    main()
