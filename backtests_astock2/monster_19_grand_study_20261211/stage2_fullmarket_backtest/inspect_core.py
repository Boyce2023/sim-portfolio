import json
from pathlib import Path

OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
d = json.loads((OUT / "stage2_core_results.json").read_text())
print("L51:", d["l51_baseline"])
for tk in ("TrackA", "TrackB", "TrackC"):
    t = d["tracks"][tk]
    print(f"\n=== {tk} ===")
    for r in t["d15"]:
        if r["bps"] in (30, 80, 120) and r["Port"] in ("EW_Pool", "EW_Top1", "2Slot", "Act_1S") and r["Window"] in ("IS_21_23", "VAL_24_25_EX924", "VAL_24_25_FULL", "OOS_26_1202", "OOS_26_FULL", "FULL_21_26_EX924", "FULL_21_26_ALL"):
            if r["bps"] == 30 and r["Port"] != "EW_Top1":
                continue
            print(f"  {r['bps']:3d} {r['Window']:15s} {r['Port']:7s} m={r['mult']:6.3f} xs={r['ex300_pct']:+6.1f}% wr={r['wr_pct']:4.1f}% pf={r['pnl_ratio']:4.2f} mdd={r['mdd_pct']:6.1f}% cal={r['calmar']:5.2f} n={r['n']}")
    print("  TRUE_EX:", [x for x in t["true_ex_topn"] if x["bps"] == 80])
    print("  PAIRED_80:", [(p["Exit"], p["Win"], p["N"], p["Mean_r%"], p["Delta_Mean_pp"], p["Delta_ExTop1_pp"], p["Chg_WR%"]) for p in t["paired_exits"] if p["bps"] == 80])
    print("  RECALL:", t["roster_recall"])
    print("  TOP10_26_TOP1:", t["top10_oos26"]["top1_top10"])
    print("  TOP10_26_POOL:", t["top10_oos26"]["pool_top10"][:5])
    it = t["integration"]
    print("  INTEG_META:", {k: v for k, v in it.items() if k != "fill_rows"})
    print("  FILL_ROWS:", [x for x in it["fill_rows"] if x["bps"] in (80, 120) and x["Window"] in ("OOS26_1202", "FULL_1202")])
print("\n=== LIVE 2026 TOP 15 GAINERS ===")
for g in d["live_2026_top15_gainers"]:
    print(" ", g)
