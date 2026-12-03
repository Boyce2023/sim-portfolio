#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2c_inspect_leads_and_gaps.py
1. Check zt_micro_tape first_seal_time format & remaining native gaps (20cm consec >=10%, 10cm 2B, KPL plate rank-1 leader).
2. Print full 2026-10..12-02 trade logs of our top 5 candidate families from step2b.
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


def main():
    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]
    print("zt_micro_tape first_seal_time sample:", zt_df["first_seal_time"].dropna().head(10).tolist())

    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet")
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    g = df.groupby("ticker", sort=False)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0)
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
    df["next_open_raw"] = g["open"].shift(-1)

    # Check KPL plate leader: highest streak & amt in main plates (size >= 3) on each day
    kpl_top = {}  # (date_str, code) -> max_plate_size
    with open(f"{BASE}/data/kpl_plates_2018_2026_merged.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt = obj.get("date", "")
            if dt < "2026-01-01":
                continue
            for p in obj.get("plates", []):
                stks = p.get("stocks", [])
                if len(stks) >= 3:
                    for s in stks:
                        c6 = str(s[0]).zfill(6)
                        kpl_top[(dt, c6)] = max(kpl_top.get((dt, c6), 0), len(stks))
    df["kpl_max_plate"] = [kpl_top.get((d, c), 0) for d, c in zip(df["date_str"].values, df["code"].values)]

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

    extra_rules = [
        ("Gap_SZ_2B_op5_D4", is_sz10 & (cand["streak"] == 2) & (cand["next_open_pct"] <= 0.055), "D4", 3),
        ("Gap_20cm_Consec10_2d_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["prev_ret_1d"] >= 0.10), "D4", 4),
        ("Gap_20cm_Consec12_2d_D4", is_20cm & (cand["ret_1d"] >= 0.12) & (cand["prev_ret_1d"] >= 0.12), "D4", 4),
        ("Gap_20cm_Consec10_2d_amt5_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["prev_ret_1d"] >= 0.10) & (cand["amt_yi"] >= 5.0), "D4", 4),
        ("Gap_20cm_Consec10_2d_op8_D4", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["prev_ret_1d"] >= 0.10) & (cand["next_open_pct"] <= 0.08), "D4", 4),
        ("Gap_20cm_3dSurge35_amt5_D4", is_20cm & (cand["ret_3d"] >= 0.35) & (cand["ret_1d"] >= 0.10) & (cand["amt_yi"] >= 5.0), "D4", 4),
        ("Gap_10cm_KPL3_SZ_3B_D4", is_sz10 & (cand["streak"] == 3) & (cand["kpl_max_plate"] >= 3) & (cand["next_open_pct"] <= 0.055), "D4", 3),
        ("Gap_10cm_KPL5_SZ_2B1P_D4", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["kpl_max_plate"] >= 5), "D4", 4),
    ]

    print("\n=== EXTRA GAP RULES ===")
    for rname, mask, exit_mode, cooldown in extra_rules:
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
            trades.append({"code": c6, "ticker": tk, "name": r["name"], "board": bd, "signal_date": r["date_str"], "entry_date": ed, "amt_yi": r["amt_yi"], "exit_date": ex_d, "exit_reason": ex_rs, "net030": ret})
        tdf = pd.DataFrame(trades)
        s7 = eval_stats(tdf[tdf["entry_date"] >= "2026-07-01"], hs300) if len(tdf) else {"n": 0}
        s10 = eval_stats(tdf[tdf["entry_date"] >= "2026-10-01"], hs300) if len(tdf) else {"n": 0}
        s11 = eval_stats(tdf[tdf["entry_date"] >= "2026-11-01"], hs300) if len(tdf) else {"n": 0}
        print(f"  {rname:30s} | 7-12: n={s7.get('n',0):3d} w={s7.get('win')} avg={s7.get('avg030')} | 10-12: n={s10.get('n',0):2d} w={s10.get('win')} avg={s10.get('avg030')} ew={s10.get('ew_m')} ss={s10.get('ss_m')} | 11-12: n={s11.get('n',0):2d} w={s11.get('win')} avg={s11.get('avg030')}")

    # Print trade lists of top leads >= 2026-10-01
    for fn in ["trades_20cm_2B_all_D4.csv", "trades_10cm_2B1P_SZ_D4.csv", "trades_20cm_Inst05_S10_nolim_D4.csv", "trades_10cm_Inst05_SZ_D4.csv", "trades_SZ_4B_op5_D4.csv"]:
        p = f"{OUT}/{fn}"
        if os.path.exists(p):
            td = pd.read_csv(p)
            sub = td[td["entry_date"] >= "2026-10-01"]
            print(f"\n=== {fn} (2026-10..12-02, n={len(sub)}) ===")
            print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
