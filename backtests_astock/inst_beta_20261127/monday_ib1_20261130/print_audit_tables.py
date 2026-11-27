#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Print compact, complete empirical tables from ib1_historical_audit.json for deep analysis.
"""
import json
from pathlib import Path

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130")


def fmt(d: dict) -> str:
    if not d or d.get("n_trades", 0) == 0:
        return "N=0"
    return f"N={d['n_trades']}(d={d['n_dates']}) | ret={d['ew_ret_pct']:+.2f}% | ex300={d['ew_ex300_pct']:+.2f}% | excyb={d['ew_excyb_pct']:+.2f}% | win={d['ew_win_pct']:.1f}% | mdd={d['mean_mdd_pct']:.1f}%"


def main():
    r = json.load(open(OUT_DIR / "ib1_historical_audit.json", encoding="utf-8"))

    print("### 0. D15 AUDIT & BASELINE")
    for s in ("GroupA_All_2015_2026", "GroupA_5Y_2021_2026", "GroupB_All_2015_2026", "GroupB_5Y_2021_2026"):
        au = r["d15_audit"][s]
        print(f"\n[{s}] dates={au['n_dates']}, raw={au['n_raw_stocks']}, excl_open_zt={au['n_excl_open_zt_t1']}, ow_zt={au['n_excl_one_word_zt_t1']}, trd={au['n_tradable_all']}, inst100y={au['n_tradable_inst_100y']}")
        for h in ("5d", "10d", "20d", "40d", "60d", "dyn_ma10_2d", "dyn_trail_12"):
            print(f"  AllTrd {h:12s}: {fmt(au['baseline_tradable_all'].get(h, {}))}")
            print(f"  Inst   {h:12s}: {fmt(au['baseline_inst_100y'].get(h, {}))}")

    print("\n### 1. PROBLEM 1: T0 RETURN BUCKET (Inst>=100y & AllTrd)")
    for s in ("GroupA_All_2015_2026", "GroupA_5Y_2021_2026", "GroupB_All_2015_2026", "GroupB_5Y_2021_2026"):
        print(f"\n[{s}]")
        for pool in ("inst_100y", "all_tradable"):
            print(f"  -- {pool} --")
            for b, hd in r["problem1_t0_ret"][s][pool].items():
                print(f"    {b:28s} | 10d: {fmt(hd['10d'])} || 20d: {fmt(hd['20d'])} || 40d: {fmt(hd['40d'])}")

    print("\n### 2. PROBLEM 2: T+1 OPEN GAP REDLINE (Inst>=100y)")
    for s in ("GroupA_All_2015_2026", "GroupA_5Y_2021_2026", "GroupB_All_2015_2026", "GroupB_5Y_2021_2026"):
        print(f"\n[{s}]")
        for b, hd in r["problem2_t1_gap"][s]["inst_100y_7band"].items():
            print(f"  {b:16s} | 10d: {fmt(hd['10d'])} || 20d: {fmt(hd['20d'])} || 40d: {fmt(hd['40d'])}")
        print("  [20cm only 20d]:")
        for b, hd in r["problem2_t1_gap"][s]["inst_20cm_only_7band"].items():
            print(f"    20cm {b:16s} | 20d: {fmt(hd['20d'])}")

    print("\n### 3. PROBLEM 3: INSTITUTIONAL FACTORS (20d & 10d on GroupB_5Y, GroupB_All, GroupA_5Y, GroupA_All)")
    for s in ("GroupB_5Y_2021_2026", "GroupA_5Y_2021_2026", "GroupB_All_2015_2026", "GroupA_All_2015_2026"):
        print(f"\n====== {s} ======")
        for fname, bmap in r["problem3_factors"][s].items():
            print(f"  [{fname}]")
            for b, hd in bmap.items():
                print(f"    {b:25s} | 10d: {fmt(hd['10d'])} || 20d: {fmt(hd['20d'])} || 40d: {fmt(hd['40d'])}")

    print("\n### 4. PROBLEM 4: EXIT RULES ON IB1 TOP1 / TOP3 / TOP5 (Gap <= +6%)")
    for s in ("GroupA_All_2015_2026", "GroupA_5Y_2021_2026", "GroupB_All_2015_2026", "GroupB_5Y_2021_2026"):
        print(f"\n[{s}]")
        for tk in ("top1", "top3", "top5"):
            print(f"  -- {tk} --")
            exd = r["problem4_exits_and_ib1"][s]["ib1_pool_gap_le6pct"].get(tk, {})
            for ename, st in exd.items():
                days_s = f" | hold={st.get('avg_hold_days')}" if 'avg_hold_days' in st else ""
                print(f"    {ename:22s}: {fmt(st)} | pf={st.get('payoff_ratio')}{days_s}")

    print("\n### 5. GROUP A PER-DATE BREAKDOWN")
    for row in r["group_a_per_date"]:
        print(row)


if __name__ == "__main__":
    main()
