#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_redteam_neighborhood.py
Hell-level Zero-Curve-Fit Red-Team Neighborhood Relaxation Stress Test.
Independently perturbs every parameter +-20..30%+, lists exact boundary-adjacent blocked trades,
checks mark-to-market of pending 2026-11-30/12-01 trades, and evaluates monthly stability + causal switches.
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


def materialize_trades(cand_sub, g_map, date_pos, idx_maps, severe_resets, exit_mode="D4", cooldown=4, once_per_streak=False):
    sub = cand_sub.sort_values(["next_date", "amt_yi"], ascending=[True, False])
    rows = []
    last_d = {}
    last_ep_date = {}
    for _, r in sub.iterrows():
        tk, ed, c6, bd = r["ticker"], r["next_date"], r["code"], r["board"]
        if once_per_streak:
            # Skip if previous trading day already triggered same streak episode and was buyable
            if tk in last_ep_date and (date_pos[r["date_str"]] - date_pos[last_ep_date[tk]]) == 1:
                last_ep_date[tk] = r["date_str"]
                continue
        if tk in last_d and (date_pos[ed] - date_pos[last_d[tk]]) < cooldown:
            continue
        gt = g_map[tk]
        ei = gt.index[gt["date_str"] == ed].tolist()[0]
        ret, ex_d, ex_rs = simulate_exit(gt, ei, exit_mode, idx_maps, severe_resets, c6, bd)
        # Also compute mark-to-market as of 2026-12-02 close if Pending
        mtm = None
        if ex_rs == "Pending":
            e_adj_open = float(gt.iloc[ei]["adj_open"])
            last_adj_c = float(gt.iloc[-1]["adj_close"])
            mtm = round((last_adj_c / e_adj_open - 1.0 - 0.003) * 100.0, 2)
        last_d[tk] = ed
        last_ep_date[tk] = r["date_str"]
        rows.append({
            "code": c6, "ticker": tk, "name": r["name"], "board": bd,
            "signal_date": r["date_str"], "entry_date": ed,
            "entry_open_pct": round(float(r["next_open_pct"]) * 100.0, 2),
            "amt_yi": round(float(r["amt_yi"]), 2),
            "ret_1d_sig": round(float(r["ret_1d"]) * 100.0, 2),
            "lhb_inst_net_yi": round(float(r["lhb_inst_net_yi"]), 2) if pd.notna(r["lhb_inst_net_yi"]) else 0.0,
            "streak": int(r["streak"]),
            "exit_date": ex_d, "exit_reason": ex_rs, "net030": ret, "mtm1202": mtm,
        })
    return pd.DataFrame(rows)


def report_line(tag, tdf, hs300, d0="2026-10-01", d1="2026-12-02"):
    sub = tdf[(tdf["entry_date"] >= d0) & (tdf["entry_date"] <= d1)] if len(tdf) else pd.DataFrame()
    s = eval_stats(sub, hs300) if len(sub) else {"n": 0}
    pend = sub[sub["exit_reason"] == "Pending"] if len(sub) else pd.DataFrame()
    pmtm = round(float(pend["mtm1202"].mean()), 2) if len(pend) else None
    print(f"  {tag:36s} | n={s.get('n',0):3d} win={str(s.get('win')):>5s}% avg030={str(s.get('avg030')):>6s} avg060={str(s.get('avg060')):>6s} pf={str(s.get('pf')):>5s} ew={str(s.get('ew_m')):>5s}(x={str(s.get('ew_x')):>6s}) ss={str(s.get('ss_m')):>5s}(x={str(s.get('ss_x')):>6s},mdd={str(s.get('ss_mdd')):>5s}) | pend={len(pend)} mtm={pmtm}")


def main():
    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]

    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet")
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    g = df.groupby("ticker", sort=False)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev2_is_zt"] = g["is_zt"].shift(2).fillna(False).infer_objects(copy=False)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0)
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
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
    is_sh10 = cand["board"] == "SH10"
    is_10cm = is_sz10 | is_sh10
    is_20cm = cand["board"] == "20cm"

    # =========================================================================
    # TEST 0: REFERENCE BASELINE (SZ 5B+ Reg-Shielded DEV95_D4)
    # =========================================================================
    print("\n================ [REF] SZ 5B+ NEIGHBORHOOD ================")
    for op in [0.04, 0.055, 0.07, 0.099]:
        tdf = materialize_trades(cand[is_sz10 & (cand["streak"] >= 5) & (cand["next_open_pct"] <= op) & (~cand["reg_blocked"])], g_map, date_pos, idx_maps, severe_resets, "DEV95_D4", cooldown=3, once_per_streak=True)
        report_line(f"SZ5B+ op<={op*100:.1f}% (10-12)", tdf, hs300, "2026-10-01")
        report_line(f"SZ5B+ op<={op*100:.1f}% (07-12)", tdf, hs300, "2026-07-01")

    # =========================================================================
    # TEST 1: CANDIDATE 1 - 20cm 2B (streak == 2 / >=2)
    # =========================================================================
    print("\n================ [CAND 1] 20cm 2B NEIGHBORHOOD ================")
    base_20_2b = cand[is_20cm & (cand["streak"] == 2) & (~cand["reg_blocked"])]
    print("-- Open gap sweep (10-12 & 07-12) --")
    for op in [0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.25]:
        tdf = materialize_trades(base_20_2b[base_20_2b["next_open_pct"] <= op], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 op<={op*100:.0f}%", tdf, hs300, "2026-10-01")
        report_line(f"07-12 op<={op*100:.0f}%", tdf, hs300, "2026-07-01")
    print("-- Amount sweep (all open, 10-12 & 07-12) --")
    for amt in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0]:
        tdf = materialize_trades(base_20_2b[base_20_2b["amt_yi"] >= amt], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 amt>={amt:.0f}yi", tdf, hs300, "2026-10-01")
        report_line(f"07-12 amt>={amt:.0f}yi", tdf, hs300, "2026-07-01")
    print("-- Exit mode sweep (all open, 10-12 & 07-12) --")
    for ex in ["D2", "D3", "D4", "D5", "MA5_D5"]:
        tdf = materialize_trades(base_20_2b, g_map, date_pos, idx_maps, severe_resets, ex, 4)
        report_line(f"10-12 exit={ex}", tdf, hs300, "2026-10-01")
    # Print ALL pending trades of 20cm_2B on 2026-11-30/12-01/12-02 with exact MTM!
    t_all_20_2b = materialize_trades(base_20_2b, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    print("-- 20cm_2B Monthly 2026 --")
    t_all_20_2b["ym"] = t_all_20_2b["entry_date"].str[:7]
    for ym, grp in t_all_20_2b.groupby("ym"):
        report_line(f"Month {ym}", grp, hs300, "2026-01-01")
    print("-- 20cm_2B Pending MTM as of 2026-12-02 --")
    print(t_all_20_2b[t_all_20_2b["exit_reason"] == "Pending"][["code", "name", "entry_date", "entry_open_pct", "amt_yi", "mtm1202"]].to_string(index=False))

    # =========================================================================
    # TEST 2: CANDIDATE 2 - 20cm >=10% + Inst LHB Net Buy
    # =========================================================================
    print("\n================ [CAND 2] 20cm >=10% + INST LHB NEIGHBORHOOD ================")
    print("-- Inst net buy threshold sweep (10-12, 11-12, 07-12, 01-06) --")
    for th in [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]:
        sub = cand[is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= th) & (~cand["reg_blocked"])]
        tdf = materialize_trades(sub, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 inst>={th:.1f}yi", tdf, hs300, "2026-10-01")
        report_line(f"11-12 inst>={th:.1f}yi", tdf, hs300, "2026-11-01")
        report_line(f"07-12 inst>={th:.1f}yi", tdf, hs300, "2026-07-01")
    print("-- Adjacent neighborhood [0.5, 1.0) yi trades in 10-12 --")
    t_05 = materialize_trades(cand[is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (~cand["reg_blocked"])], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    adj_05_10 = t_05[(t_05["entry_date"] >= "2026-10-01") & (t_05["lhb_inst_net_yi"] < 1.0)]
    print(adj_05_10[["code", "name", "entry_date", "lhb_inst_net_yi", "entry_open_pct", "amt_yi", "net030", "mtm1202"]].to_string(index=False))

    print("-- ret_1d threshold sweep at inst>=1.0yi (10-12) --")
    for rth in [0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.19]:
        sub = cand[is_20cm & (cand["ret_1d"] >= rth) & (cand["lhb_inst_net_yi"].fillna(0) >= 1.0) & (~cand["reg_blocked"])]
        tdf = materialize_trades(sub, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 ret>={rth*100:.0f}%", tdf, hs300, "2026-10-01")
    print("-- Exit mode & Open gap sweep at inst>=1.0yi, ret>=10% (10-12) --")
    sub_c2 = cand[is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 1.0) & (~cand["reg_blocked"])]
    for op in [0.04, 0.06, 0.08, 0.10, 0.25]:
        tdf = materialize_trades(sub_c2[sub_c2["next_open_pct"] <= op], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"10-12 op<={op*100:.0f}%", tdf, hs300, "2026-10-01")
    for ex in ["D2", "D3", "D4", "D5", "MA5_D5"]:
        tdf = materialize_trades(sub_c2, g_map, date_pos, idx_maps, severe_resets, ex, 4)
        report_line(f"10-12 exit={ex}", tdf, hs300, "2026-10-01")
    t_c2 = materialize_trades(sub_c2, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    print("-- 20cm Inst>=1.0yi Monthly 2026 --")
    t_c2["ym"] = t_c2["entry_date"].str[:7]
    for ym, grp in t_c2.groupby("ym"):
        report_line(f"Month {ym}", grp, hs300, "2026-01-01")
    print("-- 20cm Inst>=1.0yi All 10-12 Trades --")
    print(t_c2[t_c2["entry_date"] >= "2026-10-01"][["code", "name", "entry_date", "lhb_inst_net_yi", "entry_open_pct", "amt_yi", "exit_date", "net030", "mtm1202"]].to_string(index=False))

    # =========================================================================
    # TEST 3: CANDIDATE 3 - SZ10 2B -> Pause 1d -> ZT (10cm_2B1P_SZ)
    # =========================================================================
    print("\n================ [CAND 3] SZ10 2B1P NEIGHBORHOOD ================")
    base_2b1p_sz = cand[is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (~cand["reg_blocked"])]
    print("-- Open gap sweep (SZ10 2B1P, 10-12 & 07-12) --")
    for op in [0.03, 0.04, 0.055, 0.07, 0.11]:
        tdf = materialize_trades(base_2b1p_sz[base_2b1p_sz["next_open_pct"] <= op], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
        report_line(f"SZ 10-12 op<={op*100:.1f}%", tdf, hs300, "2026-10-01")
        report_line(f"SZ 07-12 op<={op*100:.1f}%", tdf, hs300, "2026-07-01")
    t_2b1p_allop = materialize_trades(base_2b1p_sz, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    print("-- SZ 2B1P Blocked trades when op > 5.5% (10-12) --")
    print(t_2b1p_allop[(t_2b1p_allop["entry_date"] >= "2026-10-01") & (t_2b1p_allop["entry_open_pct"] > 5.5)].to_string(index=False))
    print("-- Compare prev2_streak==1 (1B1P) vs >=2 (2B1P) & SH vs SZ (10-12, op<=5.5) --")
    for bd_lbl, bmask in [("SZ10", is_sz10), ("SH10", is_sh10), ("All10", is_10cm)]:
        for st_lbl, stmask in [("prev2==1", cand["prev2_streak"] == 1), ("prev2>=2", cand["prev2_streak"] >= 2)]:
            tdf = materialize_trades(cand[bmask & (cand["is_zt"]) & (~cand["prev_is_zt"]) & stmask & (cand["next_open_pct"] <= 0.055) & (~cand["reg_blocked"])], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
            report_line(f"{bd_lbl} {st_lbl} 10-12", tdf, hs300, "2026-10-01")
            report_line(f"{bd_lbl} {st_lbl} 11-12", tdf, hs300, "2026-11-01")
    print("-- SZ 2B1P Monthly 2026 (op<=5.5%) --")
    t_2b1p_55 = materialize_trades(base_2b1p_sz[base_2b1p_sz["next_open_pct"] <= 0.055], g_map, date_pos, idx_maps, severe_resets, "D4", 4)
    t_2b1p_55["ym"] = t_2b1p_55["entry_date"].str[:7]
    for ym, grp in t_2b1p_55.groupby("ym"):
        report_line(f"Month {ym}", grp, hs300, "2026-01-01")

    # =========================================================================
    # TEST 4: CANDIDATE 4 - SZ10 4B (streak == 4)
    # =========================================================================
    print("\n================ [CAND 4] SZ10 4B NEIGHBORHOOD ================")
    base_sz4 = cand[is_sz10 & (cand["streak"] == 4) & (~cand["reg_blocked"])]
    for amt in [0.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
        for op in [0.055, 0.11]:
            tdf = materialize_trades(base_sz4[(base_sz4["amt_yi"] >= amt) & (base_sz4["next_open_pct"] <= op)], g_map, date_pos, idx_maps, severe_resets, "D4", 3)
            report_line(f"SZ4B amt>={amt:.0f} op<={op*100:.1f}% 10-12", tdf, hs300, "2026-10-01")
    t_sz4_all = materialize_trades(base_sz4, g_map, date_pos, idx_maps, severe_resets, "D4", 3)
    print("-- SZ4B ALL trades 2026-10..12-02 --")
    print(t_sz4_all[t_sz4_all["entry_date"] >= "2026-10-01"][["code", "name", "entry_date", "entry_open_pct", "amt_yi", "exit_date", "exit_reason", "net030", "mtm1202"]].to_string(index=False))

    # =========================================================================
    # TEST 5: CANDIDATE 5 - 10cm Inst LHB (SZ vs All, threshold sweep)
    # =========================================================================
    print("\n================ [CAND 5] 10cm ZT + INST LHB NEIGHBORHOOD ================")
    for bd_lbl, bmask in [("SZ10", is_sz10), ("All10", is_10cm)]:
        for th in [0.3, 0.5, 0.8, 1.0]:
            sub = cand[bmask & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= th) & (~cand["reg_blocked"])]
            tdf = materialize_trades(sub, g_map, date_pos, idx_maps, severe_resets, "D4", 4)
            report_line(f"{bd_lbl} inst>={th:.1f} 10-12", tdf, hs300, "2026-10-01")
            report_line(f"{bd_lbl} inst>={th:.1f} 11-12", tdf, hs300, "2026-11-01")


if __name__ == "__main__":
    main()
