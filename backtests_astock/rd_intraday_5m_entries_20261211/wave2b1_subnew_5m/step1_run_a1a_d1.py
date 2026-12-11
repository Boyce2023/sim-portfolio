#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_a1a_d1.py — Subtrack A1a: 2023-04-10+ d1 IPO Day-1 5m Intraday Audit."""
from __future__ import annotations

import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _w2b1_data_lib as dl
import _w2b1_exec_and_eval as ev

EPOCHS_A1 = [
    ("IS_23", "2023-04-10", "2023-12-31"),
    ("VAL_2425", "2024-01-01", "2025-12-31"),
    ("Y21_24", "2023-04-10", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-10"),
    ("FULL", "2023-04-10", "2026-12-10"),
]


def _c_reclaim_vwap_am(st, t, pc):
    h = st["hhmm"][t]
    if not (945 <= h <= 1125) or t < 1 or st["prev4_vol"][t] <= 0:
        return False
    return (
        st["day_low"][t] < st["day_open"] * 0.97
        and st["close"][t] > st["cum_vwap"][t]
        and st["close"][t] > st["day_open"]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _c_break_30m_high(st, t, pc):
    h = st["hhmm"][t]
    if not (1000 <= h <= 1430) or st["prev4_vol"][t] <= 0:
        return False
    return (
        st["close"][t] > st["first30_high"]
        and st["close"][t] > st["cum_vwap"][t]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _c_pm_turn(st, t, pc):
    h = st["hhmm"][t]
    if not (1305 <= h <= 1435):
        return False
    return st["close"][t] > st["am_high"] and st["close"][t] > st["cum_vwap"][t]


def _c_pm_turn_vol15(st, t, pc):
    return _c_pm_turn(st, t, pc) and st["prev4_vol"][t] > 0 and st["vol"][t] >= 1.5 * st["prev4_vol"][t]


def _mk_deep_dip(dd_thr: float):
    def _fn(st, t, pc):
        h = st["hhmm"][t]
        if not (1000 <= h <= 1435) or t < 2 or st["prev4_vol"][t] <= 0 or st["vol"][t - 1] <= 0:
            return False
        if (st["day_low"][t] / st["day_high"][t] - 1.0) > dd_thr:
            return False
        g2 = st["close"][t - 1] > st["open"][t - 1] and st["close"][t] > st["open"][t]
        recl = st["close"][t] > st["high"][t - 1]
        vs = st["vol"][t] >= 1.5 * st["prev4_vol"][t]
        return g2 and recl and vs
    return _fn


def main() -> None:
    hs300, cal = dl.load_hs300_and_calendar()
    sub_df, daily_idx, bars_map = dl.load_subnew_daily_and_5m()
    pool = sub_df[(sub_df["listed_days"] == 1) & (sub_df["date"] >= "2023-04-10")].copy()

    rules = [
        ("A1a_ReclaimVWAP_AM", _c_reclaim_vwap_am),
        ("A1a_Break30mHigh", _c_break_30m_high),
        ("A1a_PM_Turn", _c_pm_turn),
        ("A1a_PM_Turn_Vol15", _c_pm_turn_vol15),
        ("A1a_DeepDipRebound_10", _mk_deep_dip(-0.10)),
        ("A1a_DeepDipRebound_15", _mk_deep_dip(-0.15)),
    ]
    exits = ["T0C", "N1O", "N1C", "N1Cut_Else_N2C"]
    res_df, tr_df = ev.run_rule_suite(
        pool, daily_idx, bars_map, cal, hs300, rules, exits,
        is_limited=False, epochs=EPOCHS_A1, pool_tag="A1a_d1_2304+",
    )
    res_df.to_csv(dl.OUT_DIR / "a1a_results.csv", index=False)
    tr_df.to_csv(dl.OUT_DIR / "a1a_trades.csv", index=False)

    print("=== A1a FULL EPOCH SUMMARY (80bps) ===")
    full = res_df[res_df["epoch"] == "FULL"]
    cols = ["rule", "exit", "sig_n", "filled_n", "halt_fill_n", "dew_days", "dew80_mean%", "dew_drop5_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_mdd80%", "s1_nav120x", "stripTop1_ipo_80x", "stripTop3_ipo_80x"]
    print(full[cols].to_string(index=False))
    print("\n=== A1a 3-EPOCH SPLIT (IS_23 / VAL_2425 / OOS_2026) ===")
    sp = res_df[res_df["epoch"].isin(["IS_23", "VAL_2425", "OOS_2026"])]
    print(sp[["rule", "exit", "epoch", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_geo_ex300_x", "dew80_mean%"]].to_string(index=False))


if __name__ == "__main__":
    main()
