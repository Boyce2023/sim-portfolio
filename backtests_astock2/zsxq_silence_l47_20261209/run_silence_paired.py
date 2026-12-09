#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

sub = pd.read_parquet("sim-portfolio/backtests_astock2/zsxq_silence_l47_20261209/cand_with_zsxq_silence.parquet")
p95 = sub[(sub["pass95"] == True) & (sub["gap_ok"] == True) & (sub["buy_ok"] == True)].copy()
p95["is_hot_any7"] = p95["gap_any"] <= 7
p95["is_cold_any14"] = p95["gap_any"] > 14
p95["is_cold_30d_lt3"] = p95["cnt30_any"] < 3
p95["is_cold_foc30"] = p95["gap_foc"] > 30
p95["is_cold_foc90"] = p95["gap_foc"] > 90

print(f"=== PASS95 BUYABLE (2025-05-15..2026-12-01, N={len(p95)}) ===")
for col, name in [
    ("is_hot_any7", "全量近7天被提 (gap<=7d)"),
    ("is_cold_any14", "全量超14天没提 (gap>14d, 含新锐20d)"),
    ("is_cold_30d_lt3", "全量近30天<3条 (含新锐2条)"),
    ("is_cold_foc30", "聚焦<=6票超30天没提"),
    ("is_cold_foc90", "聚焦<=6票超90天没提"),
]:
    for val in [True, False]:
        g = p95[p95[col] == val]
        if len(g) == 0:
            continue
        r10 = g["ret_t10"].mean() * 100
        r15 = g["ret_t15"].mean() * 100
        rl = g["ret_l47"].mean() * 100
        exl = g["ex300_l47"].mean() * 100
        wr = (g["ret_l47"] > 0).mean() * 100
        print(f"  {name:<32} ={str(val):<5} N={len(g):3d} | T10={r10:+6.2f}% | T15={r15:+6.2f}% | L47={rl:+6.2f}% | ex300={exl:+6.2f}% | WR={wr:5.1f}%")

days_both = []
for dt, g in p95.groupby("date"):
    hot = g[(g["gap_any"] <= 7) & (g["cnt30_any"] >= 3)]
    cold = g[(g["gap_any"] > 14) | (g["cnt30_any"] < 3)]
    if len(hot) > 0 and len(cold) > 0:
        days_both.append((
            dt, len(hot), len(cold),
            hot["ret_l47"].mean() * 100, cold["ret_l47"].mean() * 100,
            hot.sort_values("sc0", ascending=False).iloc[0]["ret_l47"] * 100,
            cold.sort_values("sc0", ascending=False).iloc[0]["ret_l47"] * 100,
        ))
db = pd.DataFrame(days_both, columns=["date", "nh", "nc", "hot_mean", "cold_mean", "hot_top1", "cold_top1"])
print(f"\n=== SAME-DAY PAIRED COMPARISON (N_DAYS={len(db)}) ===")
print(f"  ALL_MEAN: hot={db['hot_mean'].mean():+.2f}% vs cold={db['cold_mean'].mean():+.2f}% | hot wins {(db['hot_mean']>db['cold_mean']).sum()}/{len(db)}")
print(f"  TOP1    : hot={db['hot_top1'].mean():+.2f}% vs cold={db['cold_top1'].mean():+.2f}% | hot wins {(db['hot_top1']>db['cold_top1']).sum()}/{len(db)}")

top1_cold = []
for dt, g in p95.groupby("date"):
    gs = g.sort_values("sc0", ascending=False)
    t1 = gs.iloc[0]
    if t1["gap_any"] > 14 or t1["cnt30_any"] < 3:
        hot = gs[(gs["gap_any"] <= 7) & (gs["cnt30_any"] >= 3)]
        alt_s = "CASH"
        if len(hot):
            a = hot.iloc[0]
            alt_s = f"{a['code6']} {a['name']}({a['ret_l47']*100:+.2f}%)"
        top1_cold.append((dt, t1["branch"], t1["code6"], t1["name"], int(t1["gap_any"]), int(t1["cnt30_any"]), round(t1["ret_l47"]*100, 2), alt_s))
print(f"\n=== ALL DAYS WHERE PASS95 TOP1 WAS SILENT (gap>14d or cnt30<3): N={len(top1_cold)} ===")
for x in top1_cold:
    print(" ", x)
