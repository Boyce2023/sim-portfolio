#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 3: Deep mechanism slicing (5m AM vs PM, D2 fake-yin vs true-yang, D2 vol shrink, D3 open gap & trigger sweep)."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
QUAR_POOL = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl")
sys.path.insert(0, str(HERE))
from _sim_core import build_daily_panel, round_px, sim_exit_returns
from _d15_metrics import summarize_trades, split_periods


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    panel = build_daily_panel(str(SIM / "data/cn_hk_price_db/a_daily.parquet"), str(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"), "2020-11-01")
    en = panel.sort_values(["c6", "dt"]).reset_index(drop=True)
    g = en.groupby("c6", sort=False)
    en["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / en["adjf"]
    en["d1_amt"] = g["amount"].shift(1)
    en["zt_p"] = round_px(en["pre_c"] * 1.10)
    en["is_zt"] = (en["close"] >= en["zt_p"] - 0.01) & ((en["close"] / en["pre_c"] - 1.0) >= 0.095) & (en["pre_c"] > 0)
    en["prev_zt"] = g["is_zt"].shift(1).fillna(False)
    en["prev2_zt"] = g["is_zt"].shift(2).fillna(False)
    en["is_1to2_day"] = en["prev_zt"] & (~en["prev2_zt"])
    en["age"] = g.cumcount()

    en["d3_dt"] = g["dt"].shift(-1)
    en["d3_af"] = g["adjf"].shift(-1)
    en["d3_o"] = g["open"].shift(-1)
    en["d3_h"] = g["high"].shift(-1)
    en["d3_l"] = g["low"].shift(-1)
    en["d3_c"] = g["close"].shift(-1)

    en["d2_o_pct"] = en["open"] / en["pre_c"] - 1.0
    en["d2_c_pct"] = en["close"] / en["pre_c"] - 1.0
    en["orig_trig_d2"] = np.minimum(en["zt_p"], np.maximum(round_px(en["open"] * 1.012), round_px(en["pre_c"] * 1.065)))
    en["d2_hit_allday"] = en["high"] >= en["orig_trig_d2"] - 1e-6
    en["d2_yizi"] = en["is_zt"] & (en["low"] >= en["zt_p"] - 0.01)
    en["d2_vol_ratio"] = en["amount"] / np.maximum(en["d1_amt"], 1.0)

    af_r = en["adjf"] / en["d3_af"]
    en["orig_trig_d3"] = round_px(en["orig_trig_d2"] * af_r)
    en["d2_c_on_d3"] = en["close"] * af_r
    en["d3_zt"] = round_px(en["d2_c_on_d3"] * 1.10)
    en["d3_yizi"] = (en["d3_l"] >= en["d3_zt"] - 0.01) & ((en["d3_c"] / en["d2_c_on_d3"] - 1.0) >= 0.095)
    en["d3_o_pct"] = en["d3_o"] / en["d2_c_on_d3"] - 1.0
    en["new_trig_d3"] = np.minimum(en["d3_zt"], np.maximum(round_px(en["d3_o"] * 1.012), round_px(en["d2_c_on_d3"] * 1.065)))

    # Load PIT ST and filter full-market 10cm 1to2 untriggered + D2 red (pct > 0)
    st_df = pd.read_parquet(SIM / "data/a_valuation_isst_pit_2015_2026.parquet", columns=["date", "code", "isST"])
    st_df["dt"] = pd.to_datetime(st_df["date"]).dt.strftime("%Y-%m-%d")
    st_df = st_df[(st_df["dt"] >= "2021-01-01") & (st_df["isST"].fillna(0).astype(int) == 1)]
    st_pairs = set(zip(st_df["code"].astype(str).str[-6:].str.zfill(6), st_df["dt"]))

    is_10cm = en["c6"].str.startswith(("000", "001", "002", "003", "600", "601", "603", "605"))
    base = en[(en["dt"] >= "2021-01-01") & is_10cm & en["is_1to2_day"] & (en["age"] >= 20)].copy()
    base["is_st"] = [((c, d) in st_pairs) for c, d in zip(base["c6"], base["dt"])]
    base = base[(~base["is_st"]) & base["d2_o_pct"].between(0.022, 0.078) & (~base["d2_hit_allday"]) & (~base["d2_yizi"])].copy()

    # Load 5m bars for AM(<=11:30) vs PM(>11:30) verification on full matched subset
    df5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high"])
    df5["c6"] = df5["c6"].astype(str).str.zfill(6)
    df5["date"] = df5["date"].astype(str).str[:10]
    am_hi = df5[df5["hhmm_int"] <= 1130].groupby(["c6", "date"])["high"].max().to_dict()
    all_hi = df5.groupby(["c6", "date"])["high"].max().to_dict()

    buyable = (~base["d3_yizi"]) & (base["d3_o"] < base["d3_zt"] - 0.01) & base["d3_dt"].notna()
    red = base["d2_c_pct"] > 0.0
    a_intra = buyable & red & (base["d3_o"] < base["orig_trig_d3"]) & (base["d3_h"] >= base["orig_trig_d3"] - 1e-6)
    sub_a = sim_exit_returns(panel, base[a_intra].copy(), "orig_trig_d3", "d3_dt")
    sub_a["req_pct"] = sub_a["orig_trig_d3"] / sub_a["d2_c_on_d3"] - 1.0
    sub_a["d3_am_hi"] = [am_hi.get((c, d), np.nan) for c, d in zip(sub_a["c6"], sub_a["d3_dt"])]
    sub_a["has_5m"] = sub_a["d3_am_hi"].notna()
    sub_a["am_hit_5m"] = sub_a["has_5m"] & (sub_a["d3_am_hi"] >= sub_a["orig_trig_d3"] - 1e-6)

    print("=== [MECHANISM SLICING: Full-Mkt 5Y Open +2.2%~+7.8% Untrig & D2_Red -> Path A1 OrigLine Intraday] ===")
    slices = [
        ("ALL PathA1 (D2_Red)", sub_a),
        ("  D2 Close (0%, +2%]", sub_a[sub_a["d2_c_pct"].between(0.0, 0.02)]),
        ("  D2 Close (+2%, +4%]", sub_a[sub_a["d2_c_pct"].between(0.02, 0.04)]),
        ("  D2 Close > +4%", sub_a[sub_a["d2_c_pct"] > 0.04]),
        ("  D2 True Yang (close > open)", sub_a[sub_a["close"] > sub_a["open"]]),
        ("  D2 Fake Yin (0 < c_pct < o_pct)", sub_a[sub_a["close"] <= sub_a["open"]]),
        ("  D2 Vol Shrink (amt/d1 < 1.0)", sub_a[sub_a["d2_vol_ratio"] < 1.0]),
        ("  D2 Vol Expand (amt/d1 >= 1.5)", sub_a[sub_a["d2_vol_ratio"] >= 1.5]),
        ("  D3 Open < 0% (low open rebound)", sub_a[sub_a["d3_o_pct"] < 0.0]),
        ("  D3 Open [0%, +2%)", sub_a[sub_a["d3_o_pct"].between(0.0, 0.02)]),
        ("  D3 Open >= +2% (strong open)", sub_a[sub_a["d3_o_pct"] >= 0.02]),
        ("  5m Matched: AM<=11:30 Trigger", sub_a[sub_a["am_hit_5m"]]),
        ("  5m Matched: PM>11:30 Only", sub_a[sub_a["has_5m"] & (~sub_a["am_hit_5m"])]),
    ]
    for nm, s in slices:
        r80 = summarize_trades(s, "gross_std", "d3_dt", "exit_dt_std", hs300, 80.0)
        ro80 = summarize_trades(s, "gross_d4_open", "d3_dt", "exit_dt_std", hs300, 80.0)
        r120 = summarize_trades(s, "gross_std", "d3_dt", "exit_dt_std", hs300, 120.0)
        if r80["n"] == 0:
            print(f"  {nm:36s} | n=0")
        else:
            print(f"  {nm:36s} | n={r80['n']:4d} zt={r80['zt%']:4.1f}% | D4O80:{ro80['wr%']:4.1f}%/{ro80['avg%']:+5.2f}% | Std80: wr={r80['wr%']:4.1f}% avg={r80['avg%']:+5.2f}% med={r80['med%']:+5.2f}% p10={r80['p10%']:+5.2f}% plr={r80['plr']:.2f} | Std120:{r120['avg%']:+5.2f}%")

    # Parameter sensitivity sweep on D3 intraday trigger % vs D2 close (3%..9.5% + ZT board)
    print("\n=== [PARAM SWEEP: D2_Untrig & D2_Red -> D3 Intraday Trigger % vs D2 Close] ===")
    for pct in (0.03, 0.05, 0.065, 0.08, 0.095, 0.099):
        tpx = np.minimum(base["d3_zt"], round_px(base["d2_c_on_d3"] * (1.0 + pct)))
        mk = buyable & red & (base["d3_o"] < tpx) & (base["d3_h"] >= tpx - 1e-6)
        tmp = base[mk].copy()
        tmp["tpx"] = tpx[mk]
        sim = sim_exit_returns(panel, tmp, "tpx", "d3_dt")
        r80 = summarize_trades(sim, "gross_std", "d3_dt", "exit_dt_std", hs300, 80.0)
        ro80 = summarize_trades(sim, "gross_d4_open", "d3_dt", "exit_dt_std", hs300, 80.0)
        r120 = summarize_trades(sim, "gross_std", "d3_dt", "exit_dt_std", hs300, 120.0)
        lbl = f"D3 >= +{pct*100:.1f}%" + (" (ZT daban)" if pct >= 0.099 else "")
        print(f"  {lbl:24s} | n={r80['n']:4d} zt={r80['zt%']:4.1f}% | D4O80:{ro80['wr%']:4.1f}%/{ro80['avg%']:+5.2f}% | Std80: wr={r80['wr%']:4.1f}% avg={r80['avg%']:+5.2f}% plr={r80['plr']:.2f} dew={r80['dew_avg%']:+5.2f}% | Std120:{r120['avg%']:+5.2f}%")


if __name__ == "__main__":
    main()
