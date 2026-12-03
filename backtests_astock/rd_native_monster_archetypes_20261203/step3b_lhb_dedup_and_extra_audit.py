#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_lhb_dedup_and_extra_audit.py
1. Audit LHB 1-day vs 3-day EXPLANATION/TRADE_ID structure so we NEVER double-count inst net buy!
2. Re-evaluate [CAND 2] (20cm + Inst LHB) & [CAND 5] (SZ10 ZT + Inst LHB) using strictly clean single-event LHB
   (1-day LHB only, AND max-by-TRADE_ID / 3-day LHB).
3. Test remaining untested native ideas (prev_is_dt -> ZT/rebound, SZ 3B1P, All-A Inst LHB).
"""
import os
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"

from step2_native_archetype_sweep import load_aux, is_reg_blocked, simulate_exit, eval_stats
from step3_redteam_neighborhood import materialize_trades, report_line


def main():
    lhb_dir = f"{BASE}/backtest/2026-10-20-lhasa"
    lb = pd.read_parquet(f"{lhb_dir}/lhb_buy.parquet")
    ls = pd.read_parquet(f"{lhb_dir}/lhb_sell.parquet")
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] >= "2026-01-01"].copy()
    lhb["code"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    print("Sample EXPLANATION values (top 12):")
    print(lhb["EXPLANATION"].value_counts().head(12))

    # Dedup exact same TRADE_ID + OPERATEDEPT_NAME + side!
    # Wait: check if a stock has multiple TRADE_IDs on same day (e.g., 1-day and 3-day)
    lhb["is_3d"] = lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
    # Within each (date_str, code, TRADE_ID, OPERATEDEPT_NAME, BUY, SELL), dedup buy/sell overlap
    lhb = lhb.drop_duplicates(subset=["date_str", "code", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
    per_tid = lhb.groupby(["date_str", "code", "TRADE_ID", "is_3d"]).agg(
        inst_net=("NET", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
        inst_buy=("BUY", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
    ).reset_index()

    # Check how often same (date_str, code) has both 1d and 3d on 2026-10..12
    sub_tid = per_tid[per_tid["date_str"] >= "2026-10-01"]
    multi_tid = sub_tid.groupby(["date_str", "code"]).size()
    print(f"2026-10..12 (date,code) with >1 TRADE_ID: {(multi_tid > 1).sum()} / {len(multi_tid)}")

    # Method A: Prefer 1-day TRADE_ID if exists, else 3-day (or max(inst_net) across TRADE_IDs? No! PIT: 1-day reflects today's action; 3-day reflects 3-day sum. Let's compute BOTH: 1d_only AND single_max_tid!)
    lhb_1d = per_tid[~per_tid["is_3d"]].groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_1d")
    # Single best TRADE_ID (if both 1d and 3d exist on same day, take 1d for today's surge or take max without summing!)
    lhb_max = per_tid.groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_max_tid")
    # Also check pure 3-day!
    lhb_3d = per_tid[per_tid["is_3d"]].groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_3d")

    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]
    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet").sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df = df.merge(lhb_1d, on=["date_str", "code"], how="left")
    df = df.merge(lhb_max, on=["date_str", "code"], how="left")
    df = df.merge(lhb_3d, on=["date_str", "code"], how="left")

    g = df.groupby("ticker", sort=False)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev_is_dt"] = g["is_dt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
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

    is_sz10 = cand["board"] == "SZ10"
    is_10cm = cand["board"].isin(["SZ10", "SH10"])
    is_20cm = cand["board"] == "20cm"

    print("\n================ DEDUPED LHB AUDIT: 20cm >=10% + INST LHB ================")
    for col in ["inst_net_1d", "inst_net_max_tid", "inst_net_3d"]:
        print(f"-- Using {col} --")
        for th in [0.5, 0.7, 0.8, 1.0, 1.2]:
            sub = cand[is_20cm & (cand["ret_1d"] >= 0.10) & (cand[col].fillna(0) >= th) & (~cand["reg_blocked"])]
            tdf = materialize_trades(sub, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
            report_line(f"10-12 {col}>={th:.1f}yi", tdf, hs300, "2026-10-01")
            report_line(f"11-12 {col}>={th:.1f}yi", tdf, hs300, "2026-11-01")
            report_line(f"07-12 {col}>={th:.1f}yi", tdf, hs300, "2026-07-01")

    print("\n================ DEDUPED LHB AUDIT: SZ10 ZT + INST LHB ================")
    for col in ["inst_net_1d", "inst_net_max_tid"]:
        for th in [0.5, 0.8, 1.0]:
            sub = cand[is_sz10 & (cand["is_zt"]) & (cand[col].fillna(0) >= th) & (~cand["reg_blocked"])]
            tdf = materialize_trades(sub, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
            report_line(f"SZ10 10-12 {col}>={th:.1f}", tdf, hs300, "2026-10-01")

    print("\n================ REMAINING UNTESTED NATIVE ARCHETYPES ================")
    extra = [
        ("DT_to_ZT_All10", is_10cm & (cand["prev_is_dt"]) & (cand["is_zt"]) & (~cand["reg_blocked"])),
        ("DT_to_Pos5_All10", is_10cm & (cand["prev_is_dt"]) & (cand["ret_1d"] >= 0.05) & (~cand["reg_blocked"])),
        ("SZ_3B1P_ZT", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 3) & (~cand["reg_blocked"])),
        ("20cm_Inst08_1d_NO_ZT_only", is_20cm & (cand["ret_1d"] >= 0.10) & (~cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])),
        ("20cm_Inst08_1d_ZT_only", is_20cm & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])),
    ]
    for nm, m in extra:
        tdf = materialize_trades(cand[m], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"{nm} (10-12)", tdf, hs300, "2026-10-01")
        report_line(f"{nm} (07-12)", tdf, hs300, "2026-07-01")


if __name__ == "__main__":
    main()
