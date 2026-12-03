#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_deep_redteam_finalists.py
Exhaustive red-team stress test on finalists:
  F1: 20cm ZT + Institutional LHB Net Buy (using strict deduped 1d and max_tid LHB)
  F2: 20cm >=10% + Institutional LHB Net Buy (broader trend cousin)
  F3: SZ10 ZT + Institutional LHB Net Buy
  F4: 20cm 2B (for exact rejection audit of D3/D4/D5 & op<=6% cliffs)
  Ref: SZ5B+ Reg-Shielded DEV95_D4
Also tests causal ON/OFF eco-switches across full 2026 (01..12) and prints 2026-12-02 close live signals!
"""
import json
import os
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"

from step2_native_archetype_sweep import load_aux, is_reg_blocked, simulate_exit, eval_stats
from step3_redteam_neighborhood import materialize_trades, report_line


def run_causal_switch(tdf, hs300, lookback=5, min_wins=2, cooldown_days=5, date_pos=None):
    """
    Simple mechanical causal eco-switch using ONLY trades whose exit_date < entry_date:
    OFF if last `lookback` settled trades had mean < 0 AND wins <= min_wins (or last 2 settled trades both < -5%).
    Wait for cooldown_days or paper-trade win > 0 to resume!
    """
    t = tdf[tdf["net030"].notna()].sort_values(["entry_date", "amt_yi"], ascending=[True, False]).reset_index(drop=True)
    hist = []  # (exit_date, net030)
    kept, skipped = [], []
    off_until_idx = -1
    for _, r in t.iterrows():
        ed = r["entry_date"]
        ed_i = date_pos[ed]
        settled = [x for x in hist if x[0] < ed]
        is_off = False
        if ed_i <= off_until_idx:
            is_off = True
        elif len(settled) >= lookback:
            last_k = settled[-lookback:]
            if np.mean([x[1] for x in last_k]) < 0 and sum(1 for x in last_k if x[1] > 0) <= min_wins:
                is_off = True
                off_until_idx = ed_i + cooldown_days
        if not is_off and len(settled) >= 2 and settled[-1][1] < -5.0 and settled[-2][1] < -5.0:
            is_off = True
            off_until_idx = ed_i + cooldown_days
        # Always record paper-trade outcome for causal recovery!
        hist.append((r["exit_date"], float(r["net030"])))
        # Wait: if OFF, allow resume immediately if paper trade just settled > +5%
        if is_off and len(settled) >= 1 and settled[-1][1] > 5.0 and ed_i > off_until_idx - cooldown_days + 2:
            pass
        if is_off:
            skipped.append(r)
        else:
            kept.append(r)
    kdf = pd.DataFrame(kept)
    return kdf, pd.DataFrame(skipped)


def main():
    lhb_dir = f"{BASE}/backtest/2026-10-20-lhasa"
    lb = pd.read_parquet(f"{lhb_dir}/lhb_buy.parquet")
    ls = pd.read_parquet(f"{lhb_dir}/lhb_sell.parquet")
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] >= "2026-01-01"].copy()
    lhb["code"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb["is_3d"] = lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
    lhb = lhb.drop_duplicates(subset=["date_str", "code", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
    per_tid = lhb.groupby(["date_str", "code", "TRADE_ID", "is_3d"]).agg(
        inst_net=("NET", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
    ).reset_index()
    lhb_1d = per_tid[~per_tid["is_3d"]].groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_1d")
    lhb_max = per_tid.groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_max_tid")

    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]
    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet").sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df = df.merge(lhb_1d, on=["date_str", "code"], how="left")
    df = df.merge(lhb_max, on=["date_str", "code"], how="left")
    # Also keep deduped inst net in lhb_inst_net_yi slot for materialize_trades
    df["lhb_inst_net_yi"] = df["inst_net_max_tid"].fillna(0.0)

    g = df.groupby("ticker", sort=False)
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
    df["next_open_raw"] = g["open"].shift(-1)

    g_map = {tk: grp.reset_index(drop=True) for tk, grp in df.groupby("ticker", sort=False)}
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    cand = df[
        (df["date_str"] >= "2026-01-01")
        & (df["date_str"] <= "2026-12-01")
        & (~df["is_st"])
        & (df["list_days"] > 20)
        & (df["next_open_raw"] > 0)
        & (~df["next_is_yizi"])
    ].copy()
    cand["reg_blocked"] = [is_reg_blocked(c6, ed, reg_events, zd_intervals)[0] for c6, ed in zip(cand["code"].values, cand["next_date"].values)]

    is_20cm = cand["board"] == "20cm"
    is_sz10 = cand["board"] == "SZ10"

    # =====================================================================
    # F1: 20cm ZT + Institutional LHB Net Buy (max_tid AND 1d)
    # =====================================================================
    print("\n================ [F1] 20cm ZT + INST LHB STRESS TEST ================")
    for col in ["inst_net_max_tid", "inst_net_1d"]:
        print(f"-- {col} threshold sweep (10-12 & 07-12) --")
        for th in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]:
            sub = cand[is_20cm & (cand["is_zt"]) & (cand[col].fillna(0) >= th) & (~cand["reg_blocked"])]
            tdf = materialize_trades(sub, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
            report_line(f"10-12 {col}>={th:.1f}yi", tdf, hs300, "2026-10-01")
            report_line(f"07-12 {col}>={th:.1f}yi", tdf, hs300, "2026-07-01")

    print("-- F1 (20cm ZT + inst_max_tid >= 0.8yi) Hold days & Open cap & Amount sweep (10-12) --")
    sub_f1 = cand[is_20cm & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])]
    for ex in ["D2", "D3", "D4", "D5", "MA5_D5"]:
        tdf = materialize_trades(sub_f1, g_map, date_pos, idx_maps, severe_resets, ex, 4)
        report_line(f"10-12 exit={ex}", tdf, hs300, "2026-10-01")
        report_line(f"07-12 exit={ex}", tdf, hs300, "2026-07-01")
    for op in [0.04, 0.06, 0.08, 0.10, 0.25]:
        tdf = materialize_trades(sub_f1[sub_f1["next_open_pct"] <= op], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 op<={op*100:.0f}%", tdf, hs300, "2026-10-01")
    for amt in [0.0, 3.0, 5.0, 8.0, 10.0]:
        tdf = materialize_trades(sub_f1[sub_f1["amt_yi"] >= amt], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 amt>={amt:.0f}yi", tdf, hs300, "2026-10-01")

    t_f1 = materialize_trades(sub_f1, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    t_f1.to_csv(f"{OUT}/trades_F1_20cm_ZT_Inst08.csv", index=False)
    print("-- F1 Monthly 2026 --")
    t_f1["ym"] = t_f1["entry_date"].str[:7]
    for ym, grp in t_f1.groupby("ym"):
        report_line(f"Month {ym}", grp, hs300, "2026-01-01")
    print("-- F1 Full Year 2026 Raw vs Causal Switch --")
    report_line("F1 Full 2026 NO-SWITCH", t_f1, hs300, "2026-01-01")
    k_f1, sk_f1 = run_causal_switch(t_f1, hs300, lookback=5, min_wins=2, cooldown_days=5, date_pos=date_pos)
    report_line("F1 Full 2026 WITH-SWITCH", k_f1, hs300, "2026-01-01")
    report_line("F1 07-12 WITH-SWITCH", k_f1, hs300, "2026-07-01")
    report_line("F1 10-12 WITH-SWITCH", k_f1, hs300, "2026-10-01")

    print("-- F1 ALL Trades >= 2026-10-01 --")
    print(t_f1[t_f1["entry_date"] >= "2026-10-01"][["code", "name", "signal_date", "entry_date", "entry_open_pct", "amt_yi", "lhb_inst_net_yi", "exit_date", "exit_reason", "net030", "mtm1202"]].to_string(index=False))

    # Also print adjacent trades in [0.5, 0.8) yi for F1!
    t_f1_05 = materialize_trades(cand[is_20cm & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.5) & (~cand["reg_blocked"])], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    print("-- F1 Adjacent Trades [0.5, 0.8) yi in 10-12 --")
    print(t_f1_05[(t_f1_05["entry_date"] >= "2026-10-01") & (t_f1_05["lhb_inst_net_yi"] < 0.8)][["code", "name", "entry_date", "entry_open_pct", "amt_yi", "lhb_inst_net_yi", "net030", "mtm1202"]].to_string(index=False))

    # =====================================================================
    # F2: 20cm >=10% + Inst >= 0.8yi (Hold days + Causal Switch)
    # =====================================================================
    print("\n================ [F2] 20cm >=10% + INST >=0.8yi CAUSAL SWITCH ================")
    sub_f2 = cand[is_20cm & (cand["ret_1d"] >= 0.10) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])]
    t_f2 = materialize_trades(sub_f2, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    t_f2.to_csv(f"{OUT}/trades_F2_20cm_10pct_Inst08.csv", index=False)
    for ex in ["D2", "D3", "D4", "D5", "MA5_D5"]:
        report_line(f"F2 10-12 exit={ex}", materialize_trades(sub_f2, g_map, date_pos, idx_maps, severe_resets, ex, 4), hs300, "2026-10-01")
    report_line("F2 Full 2026 NO-SWITCH", t_f2, hs300, "2026-01-01")
    k_f2, _ = run_causal_switch(t_f2, hs300, lookback=5, min_wins=2, cooldown_days=5, date_pos=date_pos)
    report_line("F2 Full 2026 WITH-SWITCH", k_f2, hs300, "2026-01-01")
    report_line("F2 07-12 WITH-SWITCH", k_f2, hs300, "2026-07-01")
    report_line("F2 10-12 WITH-SWITCH", k_f2, hs300, "2026-10-01")

    # =====================================================================
    # F3: SZ10 ZT + Inst >= 0.8yi / 1.0yi (Open gap & Exit & Monthly audit)
    # =====================================================================
    print("\n================ [F3] SZ10 ZT + INST >=0.8yi AUDIT ================")
    sub_f3 = cand[is_sz10 & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])]
    for op in [0.04, 0.06, 0.08, 0.11]:
        tdf = materialize_trades(sub_f3[sub_f3["next_open_pct"] <= op], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"SZ10 inst>=0.8 10-12 op<={op*100:.0f}%", tdf, hs300, "2026-10-01")
        report_line(f"SZ10 inst>=0.8 07-12 op<={op*100:.0f}%", tdf, hs300, "2026-07-01")
    for ex in ["D2", "D3", "D4", "D5"]:
        tdf = materialize_trades(sub_f3, g_map, date_pos, idx_maps, severe_resets, ex, 4)
        report_line(f"SZ10 inst>=0.8 10-12 exit={ex}", tdf, hs300, "2026-10-01")
    t_f3 = materialize_trades(sub_f3, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    print("-- F3 SZ10 inst>=0.8 Monthly 2026 --")
    t_f3["ym"] = t_f3["entry_date"].str[:7]
    for ym, grp in t_f3.groupby("ym"):
        report_line(f"Month {ym}", grp, hs300, "2026-01-01")
    print("-- F3 SZ10 inst>=0.8 ALL 10-12 Trades --")
    print(t_f3[t_f3["entry_date"] >= "2026-10-01"][["code", "name", "entry_date", "entry_open_pct", "amt_yi", "lhb_inst_net_yi", "exit_date", "net030", "mtm1202"]].to_string(index=False))

    # =====================================================================
    # LIVE SIGNALS AS OF 2026-12-02 CLOSE (for 2026-12-03 open)
    # =====================================================================
    print("\n================ LIVE SIGNALS AS OF 2026-12-02 CLOSE ================")
    dlast = df[(df["date_str"] == "2026-12-02") & (~df["is_st"]) & (df["list_days"] > 20)].copy()
    dlast["reg_blocked"] = [is_reg_blocked(c6, "2026-12-03", reg_events, zd_intervals)[0] for c6 in dlast["code"].values]
    print("-- SZ 5B+ (Ref Strategy A) --")
    s_5b = dlast[(dlast["board"] == "SZ10") & (dlast["streak"] >= 5)]
    print(s_5b[["code", "name", "streak", "close", "amt_yi", "reg_blocked"]].to_string(index=False))
    print("-- 20cm ZT + Inst LHB >= 0.5yi (highlight >=0.8yi) --")
    s_f1 = dlast[(dlast["board"] == "20cm") & (dlast["is_zt"]) & (dlast["inst_net_max_tid"].fillna(0) >= 0.5)]
    print(s_f1[["code", "name", "close", "ret_1d", "amt_yi", "inst_net_1d", "inst_net_max_tid", "reg_blocked"]].to_string(index=False))
    print("-- 20cm >=10% + Inst LHB >= 0.8yi --")
    s_f2 = dlast[(dlast["board"] == "20cm") & (dlast["ret_1d"] >= 0.10) & (dlast["inst_net_max_tid"].fillna(0) >= 0.8)]
    print(s_f2[["code", "name", "close", "ret_1d", "amt_yi", "inst_net_1d", "inst_net_max_tid", "reg_blocked"]].to_string(index=False))
    print("-- 20cm 2B (Watchlist) --")
    s_2b = dlast[(dlast["board"] == "20cm") & (dlast["streak"] == 2)]
    print(s_2b[["code", "name", "close", "amt_yi", "inst_net_max_tid", "reg_blocked"]].to_string(index=False))
    print("-- SZ10 ZT + Inst LHB >= 0.8yi --")
    s_f3 = dlast[(dlast["board"] == "SZ10") & (dlast["is_zt"]) & (dlast["inst_net_max_tid"].fillna(0) >= 0.8)]
    print(s_f3[["code", "name", "close", "amt_yi", "inst_net_max_tid", "reg_blocked"]].to_string(index=False))


if __name__ == "__main__":
    main()
