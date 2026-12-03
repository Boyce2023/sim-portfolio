#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_deep_archetypes.py
Deep exploration of promising leads from step2 + SZ/SH split + zt_micro_tape seal features
+ 10d index-relative deviation (regulatory arbitrage) + broken-board/first-dip patterns.
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"

from step2_native_archetype_sweep import load_aux, is_reg_blocked, simulate_exit, eval_stats


def main():
    t0 = time.time()
    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]

    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet")
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df = df.merge(
        zt_df[["date_str", "code", "first_seal_time", "seal_amount", "open_board_count"]],
        on=["date_str", "code"],
        how="left",
    )

    # Index-relative 10d deviation (PIT as of signal date close)
    df["idx_sh"] = df["date_str"].map(idx_maps["sh000002"])
    df["idx_sz"] = df["date_str"].map(idx_maps["sz399107"])
    df["idx_base"] = np.where(df["board"] == "SH10", df["idx_sh"], df["idx_sz"])

    g = df.groupby("ticker", sort=False)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev2_is_zt"] = g["is_zt"].shift(2).fillna(False).infer_objects(copy=False)
    df["prev_hit_zt"] = g["hit_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev_amt_yi"] = g["amt_yi"].shift(1)
    df["max_streak_10d"] = g["streak"].transform(lambda s: s.rolling(10, min_periods=1).max())
    df["zt_cnt_15d"] = g["is_zt"].transform(lambda s: s.rolling(15, min_periods=1).sum())
    df["idx_ret10"] = df["idx_base"] / g["idx_base"].shift(10) - 1.0
    df["dev_10d"] = (df["ret_10d"] - df["idx_ret10"]) * 100.0
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
    df["seal_ratio"] = df["seal_amount"].fillna(0) / df["amount"].replace(0, np.nan)
    df["broke_250d"] = (df["adj_high"] >= df["prev_high_250d"]).fillna(False)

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

    rb_arr = []
    for c6, ed in zip(cand["code"].values, cand["next_date"].values):
        hb, _ = is_reg_blocked(c6, ed, reg_events, zd_intervals)
        rb_arr.append(hb)
    cand["reg_blocked"] = rb_arr

    is_sz10 = cand["board"] == "SZ10"
    is_sh10 = cand["board"] == "SH10"
    is_10cm = is_sz10 | is_sh10
    is_20cm = cand["board"] == "20cm"

    rules = [
        # 1. 20cm 2B variants (all vs open cap vs exit modes vs streak>=2)
        ("20cm_2B_all_D2", is_20cm & (cand["streak"] == 2), "D2", 4),
        ("20cm_2B_all_D3", is_20cm & (cand["streak"] == 2), "D3", 4),
        ("20cm_2B_all_D4", is_20cm & (cand["streak"] == 2), "D4", 4),
        ("20cm_2B_all_D5", is_20cm & (cand["streak"] == 2), "D5", 4),
        ("20cm_2B_all_MA5", is_20cm & (cand["streak"] == 2), "MA5_D5", 4),
        ("20cm_2Bplus_all_D4", is_20cm & (cand["streak"] >= 2), "D4", 4),
        ("20cm_2B_op6_D4", is_20cm & (cand["streak"] == 2) & (cand["next_open_pct"] <= 0.06), "D4", 4),
        ("20cm_2B_op8_D4", is_20cm & (cand["streak"] == 2) & (cand["next_open_pct"] <= 0.08), "D4", 4),
        ("20cm_2B_op10_D4", is_20cm & (cand["streak"] == 2) & (cand["next_open_pct"] <= 0.10), "D4", 4),
        ("20cm_2B_amt3_D4", is_20cm & (cand["streak"] == 2) & (cand["amt_yi"] >= 3.0), "D4", 4),
        ("20cm_2B_amt5_D4", is_20cm & (cand["streak"] == 2) & (cand["amt_yi"] >= 5.0), "D4", 4),
        ("20cm_2B_CYB30_all_D4", cand["code"].str.startswith("30") & (cand["streak"] == 2), "D4", 4),
        ("20cm_2B_KCB68_all_D4", cand["code"].str.startswith("68") & (cand["streak"] == 2), "D4", 4),

        # 2. 10cm 2B->Pause1d->ZT (2+1) SZ vs SH vs All & exits
        ("10cm_2B1P_All_D3", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["next_open_pct"] <= 0.055), "D3", 4),
        ("10cm_2B1P_All_D4", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["next_open_pct"] <= 0.055), "D4", 4),
        ("10cm_2B1P_SZ_D4", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["next_open_pct"] <= 0.055), "D4", 4),
        ("10cm_2B1P_SH_D4", is_sh10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["next_open_pct"] <= 0.055), "D4", 4),
        ("10cm_2B1P_All_nolim_D4", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2), "D4", 4),
        ("10cm_2B1P_All_MA5", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["next_open_pct"] <= 0.055), "MA5_D5", 4),
        ("10cm_2B1P_Dip_D4", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["prev_ret_1d"] < 0), "D4", 4),

        # 3. 10cm T-2 ZT -> T-1 Dip -> T0 ZT (SZ vs SH)
        ("10cm_1B1Dip_SZ_D4", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_is_zt"]) & (cand["prev_ret_1d"] < 0) & (cand["next_open_pct"] <= 0.055), "D4", 4),
        ("10cm_1B1Dip_SH_D4", is_sh10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_is_zt"]) & (cand["prev_ret_1d"] < 0) & (cand["next_open_pct"] <= 0.055), "D4", 4),
        ("10cm_1B1Dip_SZ_amt5", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_is_zt"]) & (cand["prev_ret_1d"] < 0) & (cand["amt_yi"] >= 5.0), "D4", 4),

        # 4. Inst LHB (SZ vs SH vs 20cm & exits & threshold)
        ("10cm_Inst05_SZ_D4", is_sz10 & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["next_open_pct"] <= 0.06), "D4", 4),
        ("10cm_Inst05_SH_D4", is_sh10 & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["next_open_pct"] <= 0.06), "D4", 4),
        ("10cm_Inst05_All_nolim_D4", is_10cm & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5), "D4", 4),
        ("10cm_Inst05_All_D3", is_10cm & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["next_open_pct"] <= 0.06), "D3", 4),
        ("10cm_Inst05_All_D5", is_10cm & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["next_open_pct"] <= 0.06), "D5", 4),
        ("20cm_Inst05_S10_nolim_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5), "D4", 4),
        ("20cm_Inst05_S10_op6_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["next_open_pct"] <= 0.06), "D4", 4),
        ("20cm_Inst05_ZT_D4", is_20cm & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5), "D4", 4),
        ("20cm_Inst03_S10_amt5_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.3) & (cand["amt_yi"] >= 5.0), "D4", 4),
        ("20cm_Inst10_S10_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 1.0), "D4", 4),

        # 5. SZ 4B exits & variants
        ("SZ_4B_all_open_D4", is_sz10 & (cand["streak"] == 4), "D4", 3),
        ("SZ_4B_op5_D2", is_sz10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "D2", 3),
        ("SZ_4B_op5_D3", is_sz10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "D3", 3),
        ("SZ_4B_op5_MA5", is_sz10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "MA5_D5", 3),
        ("SZ_4B_amt5_op5_D4", is_sz10 & (cand["streak"] == 4) & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"] <= 0.055), "D4", 3),

        # 6. Regulatory Arbitrage (near 10d severe line 50..90% without hitting 3B) & Broken-board rebound
        ("10cm_Dev50_90_No3B_ZT", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["dev_10d"].between(50, 90)) & (cand["max_streak_10d"] <= 2), "D4", 4),
        ("10cm_ZhaBan_ReZT_amt5", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev_hit_zt"]) & (cand["amt_yi"] >= 5.0), "D4", 4),
        ("10cm_ZhaBan_ReZT_SZ", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev_hit_zt"]), "D4", 4),
        ("10cm_AntiNuc_SZ_amt10", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev_ret_1d"] <= -0.05) & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 10.0), "D4", 4),
        ("10cm_AntiNuc_All_amt10_nolim", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev_ret_1d"] <= -0.05) & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 10.0), "D4", 4),

        # 7. First-board high quality (seal ratio / early seal)
        ("20cm_1B_Early1000_amt3", is_20cm & (cand["streak"] == 1) & (cand["first_seal_time"].fillna("999999") <= "100000") & (cand["amt_yi"] >= 3.0), "D4", 4),
        ("20cm_1B_Early1030_amt5_op6", is_20cm & (cand["streak"] == 1) & (cand["first_seal_time"].fillna("999999") <= "103000") & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"] <= 0.06), "D4", 4),
        ("SZ10_1B_Early0945_amt10_op5", is_sz10 & (cand["streak"] == 1) & (cand["first_seal_time"].fillna("999999") <= "094500") & (cand["amt_yi"] >= 10.0) & (cand["next_open_pct"] <= 0.05), "D4", 4),
    ]

    summary_rows = []
    for rname, mask, exit_mode, cooldown in rules:
        sub = cand[mask & (~cand["reg_blocked"])].sort_values(["next_date", "amt_yi"], ascending=[True, False])
        trades = []
        last_d = {}
        for _, r in sub.iterrows():
            tk, ed, c6, bd = r["ticker"], r["next_date"], r["code"], r["board"]
            if tk in last_d and (date_pos[ed] - date_pos[last_d[tk]]) < cooldown:
                continue
            gt = g_map[tk]
            ei = gt.index[gt["date_str"] == ed].tolist()[0]
            ret, ex_d, ex_rs = simulate_exit(gt, ei, exit_mode, idx_maps, severe_resets, c6, bd)
            last_d[tk] = ed
            trades.append({
                "code": c6, "ticker": tk, "name": r["name"], "board": bd,
                "signal_date": r["date_str"], "entry_date": ed,
                "entry_open_pct": round(float(r["next_open_pct"]) * 100.0, 2),
                "amt_yi": round(float(r["amt_yi"]), 2),
                "exit_date": ex_d, "exit_reason": ex_rs, "net030": ret,
            })
        tdf = pd.DataFrame(trades)
        if len(tdf) and rname in ("20cm_2B_all_D4", "20cm_2B_op8_D4", "10cm_2B1P_All_D4", "10cm_2B1P_SZ_D4", "10cm_Inst05_SZ_D4", "20cm_Inst05_S10_nolim_D4", "SZ_4B_op5_D3", "SZ_4B_op5_D4"):
            tdf.to_csv(f"{OUT}/trades_{rname}.csv", index=False)
        s_1_6 = eval_stats(tdf[tdf["entry_date"] < "2026-07-01"], hs300) if len(tdf) else {"n": 0}
        s_7_12 = eval_stats(tdf[tdf["entry_date"] >= "2026-07-01"], hs300) if len(tdf) else {"n": 0}
        s_10_12 = eval_stats(tdf[tdf["entry_date"] >= "2026-10-01"], hs300) if len(tdf) else {"n": 0}
        s_11_12 = eval_stats(tdf[tdf["entry_date"] >= "2026-11-01"], hs300) if len(tdf) else {"n": 0}
        summary_rows.append({
            "rule": rname,
            "n_1_6": s_1_6.get("n", 0), "w_1_6": s_1_6.get("win"), "avg_1_6": s_1_6.get("avg030"),
            "n_7_12": s_7_12.get("n", 0), "w_7_12": s_7_12.get("win"), "avg_7_12": s_7_12.get("avg030"), "ew_m_7_12": s_7_12.get("ew_m"), "ss_m_7_12": s_7_12.get("ss_m"),
            "n_10_12": s_10_12.get("n", 0), "w_10_12": s_10_12.get("win"), "avg_10_12": s_10_12.get("avg030"), "ew_m_10_12": s_10_12.get("ew_m"), "ew_x_10_12": s_10_12.get("ew_x"), "ss_m_10_12": s_10_12.get("ss_m"), "ss_x_10_12": s_10_12.get("ss_x"),
            "n_11_12": s_11_12.get("n", 0), "w_11_12": s_11_12.get("win"), "avg_11_12": s_11_12.get("avg030"), "ew_m_11_12": s_11_12.get("ew_m"), "ew_x_11_12": s_11_12.get("ew_x"), "ss_m_11_12": s_11_12.get("ss_m"), "ss_x_11_12": s_11_12.get("ss_x"),
        })

    rdf = pd.DataFrame(summary_rows)
    rdf.to_csv(f"{OUT}/step2b_deep_results.csv", index=False)
    print(f"[Step2b Done in {time.time()-t0:.1f}s]\n")
    print(rdf.sort_values(["avg_10_12", "avg_11_12"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
