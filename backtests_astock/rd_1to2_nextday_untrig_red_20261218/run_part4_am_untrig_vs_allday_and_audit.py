#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 4: Check D2 AM-untrig-but-PM-hit vs D2 Allday-untrig + Q8 extreme-5 spotcheck audit."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(HERE))
from _sim_core import build_daily_panel, round_px, sim_exit_returns
from _d15_metrics import summarize_trades


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    panel = build_daily_panel(str(SIM / "data/cn_hk_price_db/a_daily.parquet"), str(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"), "2020-11-01")
    en = panel.sort_values(["c6", "dt"]).reset_index(drop=True)
    g = en.groupby("c6", sort=False)
    en["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / en["adjf"]
    en["zt_p"] = round_px(en["pre_c"] * 1.10)
    en["is_zt"] = (en["close"] >= en["zt_p"] - 0.01) & ((en["close"] / en["pre_c"] - 1.0) >= 0.095) & (en["pre_c"] > 0)
    en["prev_zt"] = g["is_zt"].shift(1).fillna(False)
    en["prev2_zt"] = g["is_zt"].shift(2).fillna(False)
    en["is_1to2_day"] = en["prev_zt"] & (~en["prev2_zt"])
    en["age"] = g.cumcount()
    en["d3_dt"] = g["dt"].shift(-1); en["d3_af"] = g["adjf"].shift(-1)
    en["d3_o"] = g["open"].shift(-1); en["d3_h"] = g["high"].shift(-1)
    en["d3_l"] = g["low"].shift(-1); en["d3_c"] = g["close"].shift(-1)
    en["d2_o_pct"] = en["open"] / en["pre_c"] - 1.0
    en["d2_c_pct"] = en["close"] / en["pre_c"] - 1.0
    en["orig_trig_d2"] = np.minimum(en["zt_p"], np.maximum(round_px(en["open"] * 1.012), round_px(en["pre_c"] * 1.065)))
    en["d2_hit_allday"] = en["high"] >= en["orig_trig_d2"] - 1e-6
    en["d2_yizi"] = en["is_zt"] & (en["low"] >= en["zt_p"] - 0.01)
    af_r = en["adjf"] / en["d3_af"]
    en["orig_trig_d3"] = round_px(en["orig_trig_d2"] * af_r)
    en["d2_c_on_d3"] = en["close"] * af_r
    en["d3_zt"] = round_px(en["d2_c_on_d3"] * 1.10)
    en["d3_yizi"] = (en["d3_l"] >= en["d3_zt"] - 0.01) & ((en["d3_c"] / en["d2_c_on_d3"] - 1.0) >= 0.095)
    en["new_trig_d3"] = np.minimum(en["d3_zt"], np.maximum(round_px(en["d3_o"] * 1.012), round_px(en["d2_c_on_d3"] * 1.065)))

    # 5m AM highs on D2
    df5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", columns=["c6", "date", "hhmm_int", "high"])
    df5["c6"] = df5["c6"].astype(str).str.zfill(6)
    df5["date"] = df5["date"].astype(str).str[:10]
    am_hi = df5[df5["hhmm_int"] <= 1130].groupby(["c6", "date"])["high"].max().to_dict()

    is_10cm = en["c6"].str.startswith(("000", "001", "002", "003", "600", "601", "603", "605"))
    sub = en[(en["dt"] >= "2021-01-01") & is_10cm & en["is_1to2_day"] & (en["age"] >= 20) & en["d2_o_pct"].between(0.022, 0.078) & (~en["d2_yizi"])].copy()
    sub["d2_am_hi"] = [am_hi.get((c, d), np.nan) for c, d in zip(sub["c6"], sub["dt"])]
    sub = sub[sub["d2_am_hi"].notna()].copy()
    sub["d2_am_untrig"] = sub["d2_am_hi"] < sub["orig_trig_d2"] - 1e-6

    buyable = (~sub["d3_yizi"]) & (sub["d3_o"] < sub["d3_zt"] - 0.01) & sub["d3_dt"].notna()
    red = (sub["d2_c_pct"] > 0.0) & (~sub["is_zt"])
    a_intra = buyable & red & (sub["d3_o"] < sub["orig_trig_d3"]) & (sub["d3_h"] >= sub["orig_trig_d3"] - 1e-6)
    b_hit = buyable & red & (sub["d3_o"] < sub["new_trig_d3"]) & (sub["d3_h"] >= sub["new_trig_d3"] - 1e-6)

    print("=== [PART 4: 5m-Verified D2 AM(<=11:30) Untrig Breakdown] ===")
    for label, mask, pxcol in [
        ("PathA1 | D2_AM_Untrig & D2_PM_Hit(not ZT)", a_intra & sub["d2_am_untrig"] & sub["d2_hit_allday"], "orig_trig_d3"),
        ("PathA1 | D2_Allday_Untrig (5m verified)", a_intra & sub["d2_am_untrig"] & (~sub["d2_hit_allday"]), "orig_trig_d3"),
        ("PathB  | D2_AM_Untrig & D2_PM_Hit(not ZT)", b_hit & sub["d2_am_untrig"] & sub["d2_hit_allday"], "new_trig_d3"),
        ("PathB  | D2_Allday_Untrig (5m verified)", b_hit & sub["d2_am_untrig"] & (~sub["d2_hit_allday"]), "new_trig_d3"),
    ]:
        sim = sim_exit_returns(panel, sub[mask].copy(), pxcol, "d3_dt")
        r80 = summarize_trades(sim, "gross_std", "d3_dt", "exit_dt_std", hs300, 80.0)
        ro80 = summarize_trades(sim, "gross_d4_open", "d3_dt", "exit_dt_std", hs300, 80.0)
        r120 = summarize_trades(sim, "gross_std", "d3_dt", "exit_dt_std", hs300, 120.0)
        print(f"  {label:44s} | n={r80.get('n',0):3d} zt={r80.get('zt%',0):4.1f}% | D4O80:{ro80.get('wr%',0):4.1f}%/{ro80.get('avg%',0):+5.2f}% | Std80: wr={r80.get('wr%',0):4.1f}% avg={r80.get('avg%',0):+5.2f}% plr={r80.get('plr',0):.2f} | Std120:{r120.get('avg%',0):+5.2f}%")

    # Q8 Top5 & Bottom5 spotcheck on PathA1 Allday-Untrig
    sim_chk = sim_exit_returns(panel, sub[a_intra & sub["d2_am_untrig"] & (~sub["d2_hit_allday"])].copy(), "orig_trig_d3", "d3_dt")
    if not sim_chk.empty:
        sim_chk["g_pct"] = (sim_chk["gross_std"] * 100.0).round(2)
        cols = ["dt", "d3_dt", "exit_dt_std", "c6", "d2_o_pct", "d2_c_pct", "d3_is_zt", "g_pct", "exit_reason_std", "dt_deferred"]
        print("\n=== Q8 Spotcheck: Top 5 Wins (5m PathA1) ===")
        print(sim_chk.nlargest(5, "gross_std")[cols].to_string(index=False))
        print("\n=== Q8 Spotcheck: Top 5 Losses (5m PathA1) ===")
        print(sim_chk.nsmallest(5, "gross_std")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
