#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_a1b_d2_5.py — Subtrack A1b: 2023-04-10+ d2..5 No-Limit-Up 5m Intraday Audit."""
from __future__ import annotations

import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd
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


def _b_red_vwap_0935_0955(st, t, pc):
    h = st["hhmm"][t]
    return (935 <= h <= 955) and pc > 0 and st["close"][t] > pc and st["close"][t] > st["cum_vwap"][t]


def _b_break_am_high(st, t, pc):
    h = st["hhmm"][t]
    return (1000 <= h <= 1125) and st["close"][t] > st["first30_high"] and st["close"][t] > st["cum_vwap"][t]


def _b_pm_break_high(st, t, pc):
    h = st["hhmm"][t]
    return (1305 <= h <= 1435) and st["close"][t] > st["am_high"] and st["close"][t] > st["cum_vwap"][t]


def _b_deep_dip_rebound_pk(st, t, pc):
    h = st["hhmm"][t]
    if not (1000 <= h <= 1435) or t < 2 or st["prev4_vol"][t] <= 0 or st["vol"][t - 1] <= 0:
        return False
    if (st["day_low"][t] / st["day_high"][t] - 1.0) > -0.05:
        return False
    return (
        st["close"][t - 1] > st["open"][t - 1]
        and st["close"][t] > st["open"][t]
        and st["close"][t] > st["high"][t - 1]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def _b_deep_dip_rebound_pc(st, t, pc):
    h = st["hhmm"][t]
    if not (1000 <= h <= 1435) or t < 2 or st["prev4_vol"][t] <= 0 or st["vol"][t - 1] <= 0 or pc <= 0:
        return False
    if (st["day_low"][t] / pc - 1.0) > -0.05:
        return False
    return (
        st["close"][t - 1] > st["open"][t - 1]
        and st["close"][t] > st["open"][t]
        and st["close"][t] > st["high"][t - 1]
        and st["vol"][t] >= 1.5 * st["prev4_vol"][t]
    )


def main() -> None:
    hs300, cal = dl.load_hs300_and_calendar()
    sub_df, daily_idx, bars_map = dl.load_subnew_daily_and_5m()
    base = sub_df[(sub_df["listed_days"].between(2, 5)) & (sub_df["date"] >= "2023-04-10")].copy()

    pools = [
        ("ALL_d2_5", base),
        ("t1_amt_ge5", base[base["t1_amt"] >= 5.0]),
        ("t1_dd_pk_le15", base[base["t1_dd20"] <= -0.15]),
        ("t1_dd_intra_le15", base[base["t1_dd_intraday"] <= -0.15]),
        ("t1_shrink_prev_le07", base[base["t1_shrink_prev"] <= 0.70]),
        ("t1_shrink_pk_le07", base[base["t1_shrink_pk"] <= 0.70]),
        ("amt5_ddpk15_shr07", base[(base["t1_amt"] >= 5.0) & (base["t1_dd20"] <= -0.15) & (base["t1_shrink_pk"] <= 0.70)]),
    ]
    rules = [
        ("A1b_RedVWAP_0935_0955", _b_red_vwap_0935_0955),
        ("A1b_BreakAMHigh_VWAP", _b_break_am_high),
        ("A1b_PM_BreakHigh_VWAP", _b_pm_break_high),
        ("A1b_DeepDip_pk5", _b_deep_dip_rebound_pk),
        ("A1b_DeepDip_pc5", _b_deep_dip_rebound_pc),
    ]
    exits = ["N1O", "N1C", "N1Cut_Else_N2C", "N1Cut_Else_T3MA5"]

    all_res = []
    for ptag, pdf in pools:
        rdf, _ = ev.run_rule_suite(
            pdf, daily_idx, bars_map, cal, hs300, rules, exits,
            is_limited=False, epochs=EPOCHS_A1, pool_tag=ptag,
        )
        all_res.append(rdf)
    res_df = pd.concat(all_res, ignore_index=True)
    res_df.to_csv(dl.OUT_DIR / "a1b_results.csv", index=False)

    full = res_df[res_df["epoch"] == "FULL"]
    print("=== A1b FULL EPOCH TOP BY s1_nav80x (80bps) ===")
    top = full.sort_values("s1_nav80x", ascending=False).head(25)
    cols = ["pool", "rule", "exit", "filled_n", "dew80_mean%", "dew_drop5_mean%", "s1_n", "s1_wr%", "s1_avg80%", "s1_nav80x", "s1_mdd80%", "s1_nav120x", "stripTop1_ipo_80x", "stripTop3_ipo_80x"]
    print(top[cols].to_string(index=False))

    print("\n=== A1b ANY RULE WITH ALL 3 EPOCHS (IS_23, VAL_2425, OOS_2026) nav80x > 1.0 ===")
    piv = res_df[res_df["epoch"].isin(["IS_23", "VAL_2425", "OOS_2026"])].pivot_table(
        index=["pool", "rule", "exit"], columns="epoch", values="s1_nav80x"
    ).reset_index()
    good = piv[(piv["IS_23"] > 1.0) & (piv["VAL_2425"] > 1.0) & (piv["OOS_2026"] > 1.0)]
    print(good.to_string(index=False) if not good.empty else "NONE (0 rows pass all 3 epochs > 1.0x)")


if __name__ == "__main__":
    main()
