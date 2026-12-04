#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_helpers.py — Strictly PIT feature builders (<= t_post & <= T-1) for intraday ZSXQ."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _lib import (
    IND_TS_PQ, MKT_PANEL_PQ, PIT_PANEL_PQ, ZSXQ_EVENTS_PQ,
    assert_no_forbidden, pwl,
)


def load_daily_truth_and_lagged(max_dt: str = "2026-12-03") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (strict_pit_daily_predictors, daily_truth_for_eval_only)."""
    cols = [
        "dt", "c6", "is_20cm", "open", "high", "low", "close", "adjf", "adj_open", "adj_c",
        "pre_c", "ret", "open_ret", "is_zt", "is_yizi", "is_yizi_open", "is_dt_exact", "is_yizi_dt",
        "is_st", "listed_days", "prev_is_zt", "prev_is_yizi", "prev_streak",
        "prev_ret_1d", "prev_ret_3d", "prev_ret_5d", "prev_ret_10d",
        "prev_amt_yi", "prev_amt_ratio_20d", "prev_stk_amt_mkt_bps",
        "prev_real_free_mcap_yi", "prev_lhb_lasa_buy_pct",
        "prev_zdjk_active", "prev_reg_risk_10d", "prev_halt_10d",
        "cnt_pos", "cnt_risk", "cnt_pos_3d_lag", "days_since_last_pos", "waves_5d_prev", "sw2",
    ]
    pp = pd.read_parquet(PIT_PANEL_PQ, columns=cols, filters=[("dt", "<=", max_dt)])
    assert_no_forbidden(pp, "pit_panel")

    # Attach strictly <= T-1 KPL plate
    mp = pd.read_parquet(MKT_PANEL_PQ, columns=["dt", "c6", "kpl_plate"], filters=[("dt", "<=", max_dt)])
    pp = pp.merge(mp, on=["dt", "c6"], how="left")

    # Separate truth-only table (for exit evaluation & T+1 1to2 conversion, NEVER used for selection!)
    truth_cols = [
        "dt", "c6", "is_20cm", "open", "high", "low", "close", "adjf", "adj_open", "adj_c",
        "pre_c", "ret", "open_ret", "is_zt", "is_yizi", "is_yizi_open", "is_dt_exact", "is_yizi_dt",
    ]
    truth = pp[truth_cols].copy()

    # Strict PIT predictors (only <= T-1 + static T hygiene + T 09:25 overnight counts)
    pit_cols = [
        "dt", "c6", "is_20cm", "pre_c", "is_st", "listed_days",
        "prev_is_zt", "prev_is_yizi", "prev_streak", "prev_ret_1d", "prev_ret_3d",
        "prev_ret_5d", "prev_ret_10d", "prev_amt_yi", "prev_amt_ratio_20d",
        "prev_stk_amt_mkt_bps", "prev_real_free_mcap_yi", "prev_lhb_lasa_buy_pct",
        "prev_zdjk_active", "prev_reg_risk_10d", "prev_halt_10d",
        "cnt_pos", "cnt_risk", "cnt_pos_3d_lag", "days_since_last_pos",
        "waves_5d_prev", "sw2", "kpl_plate",
    ]
    pit = pp[pit_cols].copy()
    pit.rename(columns={"cnt_pos": "ov_pos_cnt", "cnt_risk": "ov_risk_cnt"}, inplace=True)
    return pit, truth


def attach_industry_and_rolling_acceptance(pit: pd.DataFrame, max_dt: str = "2026-12-03") -> pd.DataFrame:
    """Attach strictly <= T 09:25 KPL_THEME (with SW2 fallback) state."""
    ind = pd.read_parquet(IND_TS_PQ, filters=[("dt", "<=", max_dt)])
    assert_no_forbidden(ind, "zsxq_industry_ts")
    keep = [
        "dt", "industry", "solid_ewma_7d", "flaky_ratio_5d",
        "ind_money_confirm_5d", "ind_money_confirm_10d", "ind_money_t1_10d",
        "ind_waves_10d", "spiral_break_flag", "solid_burst_60d",
    ]
    kpl = ind[ind["layer"] == "KPL_THEME"][keep].copy()
    kpl.columns = ["dt", "kpl_plate"] + [f"kpl_{c}" for c in keep[2:]]
    pit = pit.merge(kpl, on=["dt", "kpl_plate"], how="left")

    sw = ind[ind["layer"] == "SW2"][keep].copy()
    sw.columns = ["dt", "sw2"] + [f"sw2_{c}" for c in keep[2:]]
    pit = pit.merge(sw, on=["dt", "sw2"], how="left")
    return pit


def build_rolling_channel_acceptance(truth: pd.DataFrame, ev: pd.DataFrame, max_dt: str = "2026-12-03") -> pd.DataFrame:
    """Compute strictly <= T-2 rolling 5d/10d/20d T+1 excess acceptance per ZSXQ channel."""
    t = truth.sort_values(["c6", "dt"], kind="mergesort").copy()
    dts = sorted(t["dt"].unique().tolist())
    nxt = {dts[i]: dts[i + 1] for i in range(len(dts) - 1)}
    g = t.groupby("c6", sort=False)
    t["nxt_dt"] = g["dt"].shift(-1)
    t["nxt_ac"] = g["adj_c"].shift(-1)
    t["t1_oc_ret"] = np.where((t["nxt_dt"] == t["dt"].map(nxt)) & (t["adj_c"] > 0), t["nxt_ac"] / t["adj_c"] - 1.0, np.nan)
    mkt_t1 = t.groupby("dt")["t1_oc_ret"].transform("mean")
    t["t1_ex"] = t["t1_oc_ret"] - mkt_t1

    # Use intraday non-risk posts on each day d to measure realized market acceptance of each channel
    sub_ev = ev[(ev["session_bucket"] == "INTRADAY") & (ev["date"] <= max_dt) & (ev["n_tk"] >= 1) & (ev["n_tk"] <= 5)].copy()
    sub_ev["c6"] = sub_ev["tickers"].str.split(",")
    exp = sub_ev.explode("c6")
    exp["c6"] = exp["c6"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(00|60|300|301|302|688|689)\d+$")].rename(columns={"date": "dt"})
    m = exp[["dt", "c6", "has_shortage_kw", "has_price_kw", "has_tier1", "category"]].merge(
        t[["dt", "c6", "t1_ex"]], on=["dt", "c6"], how="inner"
    )
    out = pd.DataFrame({"dt": dts})
    channels = {
        "shortage": m["has_shortage_kw"],
        "price": m["has_price_kw"] | (m["category"] == "涨价缺货"),
        "order": m["category"] == "订单催化",
        "tier1": m["has_tier1"],
        "report": m["category"].isin(["研报纪要", "个股调研"]),
    }
    for ch, mask in channels.items():
        dm = m[mask].groupby("dt")["t1_ex"].mean().reindex(dts)
        # Strictly closed by T-2 (since day d -> d+1 closes on T-1)
        s2 = dm.shift(2)
        for w in (5, 10, 20):
            out[f"roll_{ch}_{w}d"] = s2.rolling(w, min_periods=2).mean().fillna(0.0).to_numpy(np.float64)
    return out
