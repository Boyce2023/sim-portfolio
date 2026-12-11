#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_run_a2_d6_30.py — Subtrack A2: 2021-2026 d6..30 Shrink-Vol Deep Pullback 5m Audit."""
from __future__ import annotations

import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd
import _w2b1_data_lib as dl
import _w2b1_exec_and_eval as ev

EPOCHS_A2 = [
    ("IS_21_23", "2021-01-04", "2023-12-31"),
    ("VAL_24_25", "2024-01-01", "2025-12-31"),
    ("Y21_24", "2021-01-04", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-10"),
    ("FULL", "2021-01-04", "2026-12-10"),
]


def _a2_reclaim_vwap_red(st, t, pc):
    h = st["hhmm"][t]
    return (935 <= h <= 955) and pc > 0 and st["close"][t] > pc and st["close"][t] > st["cum_vwap"][t]


def _a2_push3_vwap(st, t, pc):
    h = st["hhmm"][t]
    return (935 <= h <= 955) and pc > 0 and st["close"][t] >= pc * 1.03 and st["close"][t] > st["cum_vwap"][t]


def _a2_break_am_1030_1115(st, t, pc):
    h = st["hhmm"][t]
    return (1030 <= h <= 1115) and st["prev4_vol"][t] > 0 and st["close"][t] > st["first55_high"] and st["close"][t] > st["cum_vwap"][t] and st["vol"][t] >= 1.5 * st["prev4_vol"][t]


def _a2_pm_break_vol_1330_1435(st, t, pc):
    h = st["hhmm"][t]
    return (1330 <= h <= 1435) and st["prev4_vol"][t] > 0 and st["close"][t] > st["am_high"] and st["close"][t] > st["cum_vwap"][t] and st["vol"][t] >= 1.5 * st["prev4_vol"][t]


def _a2_pm_break_novol_1330_1435(st, t, pc):
    h = st["hhmm"][t]
    return (1330 <= h <= 1435) and st["close"][t] > st["am_high"] and st["close"][t] > st["cum_vwap"][t]


def _a2_pm_vol_turn_1330_1435(st, t, pc):
    h = st["hhmm"][t]
    return (1330 <= h <= 1435) and pc > 0 and st["prev4_vol"][t] > 0 and st["close"][t] > pc and st["close"][t] > st["cum_vwap"][t] and st["vol"][t] >= 2.0 * st["prev4_vol"][t]


def _a2_halfway_5pct(st, t, pc):
    h = st["hhmm"][t]
    return (935 <= h <= 1435) and pc > 0 and st["close"][t] >= pc * 1.05 and st["close"][t] > st["cum_vwap"][t]


def _a2_halfway_8pct(st, t, pc):
    h = st["hhmm"][t]
    return (935 <= h <= 1435) and pc > 0 and st["close"][t] >= pc * 1.08 and st["close"][t] > st["cum_vwap"][t]


def main() -> None:
    hs300, cal = dl.load_hs300_and_calendar()
    sub_df, daily_idx, bars_map = dl.load_subnew_daily_and_5m()
    base = sub_df[
        (sub_df["listed_days"].between(6, 30))
        & (sub_df["t1_amt"] >= 5.0)
        & (sub_df["t1_dd20"] <= -0.15)
        & (sub_df["t1_amt_r20"] <= 0.85)
    ].copy()

    pools = [
        ("A2_ALL", base),
        ("A2_20cm", base[base["mkt"] == "20cm"]),
        ("A2_10cm", base[base["mkt"].isin(["SH10", "SZ10"])]),
    ]
    rules = [
        ("A2_ReclaimVWAP_Red_AM", _a2_reclaim_vwap_red),
        ("A2_Push3pct_VWAP_AM", _a2_push3_vwap),
        ("A2_BreakAMHigh_1030_1115", _a2_break_am_1030_1115),
        ("A2_PM_BreakHigh_Vol15", _a2_pm_break_vol_1330_1435),
        ("A2_PM_BreakHigh_NoVol", _a2_pm_break_novol_1330_1435),
        ("A2_PM_VolTurn_2x", _a2_pm_vol_turn_1330_1435),
        ("A2_Halfway_5pct", _a2_halfway_5pct),
        ("A2_Halfway_8pct", _a2_halfway_8pct),
    ]
    exits = ["N1C", "ZT_Ride_Else_N1Cut", "N1Cut_Else_N2C", "N1Cut_Else_T3MA5"]

    all_res = []
    all_tr = []
    for ptag, pdf in pools:
        rdf, tdf = ev.run_rule_suite(
            pdf, daily_idx, bars_map, cal, hs300, rules, exits,
            is_limited=True, epochs=EPOCHS_A2, pool_tag=ptag,
        )
        all_res.append(rdf)
        if not tdf.empty:
            all_tr.append(tdf)
    res_df = pd.concat(all_res, ignore_index=True)
    res_df.to_csv(dl.OUT_DIR / "a2_results.csv", index=False)
    if all_tr:
        pd.concat(all_tr, ignore_index=True).to_csv(dl.OUT_DIR / "a2_trades.csv", index=False)

    full = res_df[res_df["epoch"] == "FULL"]
    print("=== A2 FULL EPOCH TOP 25 BY s1_nav80x (80bps) ===")
    top = full.sort_values("s1_nav80x", ascending=False).head(25)
    cols = ["pool", "rule", "exit", "sig_n", "filled_n", "miss_rate%", "dew80_mean%", "dew_drop5_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_mdd80%", "s1_nav120x", "stripTop1_ipo_80x", "stripTop3_ipo_80x"]
    print(top[cols].to_string(index=False))

    print("\n=== A2 CANDIDATES WITH ALL 3 EPOCHS (IS_21_23, VAL_24_25, OOS_2026) nav80x > 1.0 ===")
    p3 = res_df[res_df["epoch"].isin(["IS_21_23", "VAL_24_25", "OOS_2026"])].pivot_table(
        index=["pool", "rule", "exit"], columns="epoch", values="s1_nav80x"
    ).reset_index()
    g3 = p3[(p3["IS_21_23"] > 1.0) & (p3["VAL_24_25"] > 1.0) & (p3["OOS_2026"] > 1.0)]
    print(g3.to_string(index=False) if not g3.empty else "NONE")


if __name__ == "__main__":
    main()
