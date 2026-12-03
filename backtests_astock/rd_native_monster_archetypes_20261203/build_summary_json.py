#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_summary_json.py
Generate verified summary.json for rd_native_monster_archetypes_20261203.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"

from step2_native_archetype_sweep import load_aux, is_reg_blocked, eval_stats
from step3_redteam_neighborhood import materialize_trades


def main():
    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]

    lhb_dir = f"{BASE}/backtest/2026-10-20-lhasa"
    lb = pd.read_parquet(f"{lhb_dir}/lhb_buy.parquet")
    ls = pd.read_parquet(f"{lhb_dir}/lhb_sell.parquet")
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] >= "2025-11-01"].copy()
    lhb["code"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb["is_3d"] = lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
    lhb = lhb.drop_duplicates(subset=["date_str", "code", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
    per_tid = lhb.groupby(["date_str", "code", "TRADE_ID", "is_3d"]).agg(
        inst_net=("NET", lambda s: s[lhb.loc[s.index, "is_inst"]].sum() / 1e8),
    ).reset_index()
    lhb_max = per_tid.groupby(["date_str", "code"])["inst_net"].max().rename("inst_net_max_tid")

    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet").sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df = df.merge(lhb_max, on=["date_str", "code"], how="left")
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

    sub_f1 = cand[(cand["board"] == "20cm") & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= 0.8) & (~cand["reg_blocked"])].copy()
    t_f1_d3 = materialize_trades(sub_f1, g_map, date_pos, idx_maps, severe_resets, "D3", 4)
    t_f1_d4 = materialize_trades(sub_f1, g_map, date_pos, idx_maps, severe_resets, "D4", 4)

    # Neighborhood stress table for F1 (D4 and D3)
    nbr_inst = []
    for th in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]:
        s_th = cand[(cand["board"] == "20cm") & (cand["is_zt"]) & (cand["inst_net_max_tid"].fillna(0) >= th) & (~cand["reg_blocked"])]
        t4 = materialize_trades(s_th, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        t3 = materialize_trades(s_th, g_map, date_pos, idx_maps, severe_resets, "D3", 4)
        nbr_inst.append({
            "threshold_yi": th,
            "d4_10_12": eval_stats(t4[t4["entry_date"] >= "2026-10-01"], hs300),
            "d4_07_12": eval_stats(t4[t4["entry_date"] >= "2026-07-01"], hs300),
            "d3_10_12": eval_stats(t3[t3["entry_date"] >= "2026-10-01"], hs300),
            "d3_07_12": eval_stats(t3[t3["entry_date"] >= "2026-07-01"], hs300),
        })

    # Monster map summary
    m_oct = pd.read_csv(f"{OUT}/monsters_oct_dec.csv")
    m_jul = pd.read_csv(f"{OUT}/monsters_jul_sep.csv")

    # Live signals 2026-12-02
    dlast = df[(df["date_str"] == "2026-12-02") & (~df["is_st"]) & (df["list_days"] > 20)].copy()
    dlast["reg_blocked"] = [is_reg_blocked(c6, "2026-12-03", reg_events, zd_intervals)[0] for c6 in dlast["code"].values]

    summary = {
        "as_of_date": "2026-12-02",
        "verdict": {
            "passed_new_strategies": 1,
            "passed_name": "20cm 涨停叠加龙虎榜机构净买入 (20cm ZT + Inst LHB >= 0.8亿)",
            "baseline_existing": "深市避函独立五板 (SZ 5B+ Reg-Shielded DEV95_D4)",
            "rejected_candidates": [
                "20cm 2连板 (持有天数单点尖峰 D3=41.7% / D4=72.7% / D5=45.5% + 低开<=6%跑输沪深300)",
                "深市 2连板断板1日反包 (开盘放宽至+11%吃进-22.55%跌停大面, 单仓跌至0.579x)",
                "深市 4连板 (去5亿或放宽开盘吃进-26.65%/-33.18%大面, 7至12月均盈-2.80%)",
                "北交所 30cm 连板与首板放量 (10至12月仅3只怪物股, 1B均盈-10.73%)",
                "10cm 跌停次日地天板/反抽 (7至12月等权0.736x, 跑输沪深300)",
                "并购重组公告+涨停 / 低价<5元突破 / 大成交250日新高 / 深市10cm+机构LHB",
            ],
        },
        "monster_map": {
            "oct_dec_total_ge_80pct": int(len(m_oct)),
            "oct_dec_by_board": m_oct["board"].value_counts().to_dict(),
            "oct_dec_by_archetype": m_oct["archetype"].value_counts().to_dict(),
            "jul_sep_total_ge_100pct": int(len(m_jul)),
            "jul_sep_by_board": m_jul["board"].value_counts().to_dict(),
        },
        "winner_F1_20cm_ZT_Inst08": {
            "D4_10_12": eval_stats(t_f1_d4[t_f1_d4["entry_date"] >= "2026-10-01"], hs300),
            "D4_11_12": eval_stats(t_f1_d4[t_f1_d4["entry_date"] >= "2026-11-01"], hs300),
            "D4_07_12": eval_stats(t_f1_d4[t_f1_d4["entry_date"] >= "2026-07-01"], hs300),
            "D4_full_2026": eval_stats(t_f1_d4, hs300),
            "D3_10_12": eval_stats(t_f1_d3[t_f1_d3["entry_date"] >= "2026-10-01"], hs300),
            "D3_11_12": eval_stats(t_f1_d3[t_f1_d3["entry_date"] >= "2026-11-01"], hs300),
            "D3_07_12": eval_stats(t_f1_d3[t_f1_d3["entry_date"] >= "2026-07-01"], hs300),
            "D3_full_2026": eval_stats(t_f1_d3, hs300),
            "neighborhood_inst_sweep": nbr_inst,
            "pending_trades_d4": t_f1_d4[t_f1_d4["exit_reason"] == "Pending"][["code", "name", "entry_date", "entry_open_pct", "lhb_inst_net_yi", "mtm1202"]].to_dict("records"),
        },
        "live_signals_20261202": {
            "F1_20cm_ZT_Inst08": dlast[(dlast["board"] == "20cm") & (dlast["is_zt"]) & (dlast["inst_net_max_tid"].fillna(0) >= 0.8)][["code", "name", "close", "amt_yi", "inst_net_max_tid", "reg_blocked"]].to_dict("records"),
            "F1_20cm_ZT_Inst_positive_watch": dlast[(dlast["board"] == "20cm") & (dlast["is_zt"]) & (dlast["inst_net_max_tid"].fillna(0) > 0)][["code", "name", "close", "amt_yi", "inst_net_max_tid", "reg_blocked"]].to_dict("records"),
            "Ref_SZ_5B_plus": dlast[(dlast["board"] == "SZ10") & (dlast["streak"] >= 5)][["code", "name", "streak", "close", "amt_yi", "reg_blocked"]].to_dict("records"),
        },
    }
    with open(f"{OUT}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved {OUT}/summary.json successfully.")


if __name__ == "__main__":
    main()
