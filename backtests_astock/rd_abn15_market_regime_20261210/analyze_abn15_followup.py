#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deep follow-up: universal co-piercing days + post-pierce vs hold-back returns + 2026 real cases."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_abn15_market_regime_20261210")
SFC_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")


def main() -> int:
    df = pd.read_parquet(OUT_DIR / "abn15_events_2021_2026.parquet")
    df["reg_idx"] = np.where((df["sh_ret20"] >= 0.05) & (df["sh_above_ma20"] == 1), "1_大盘强",
                    np.where((df["sh_ret20"] <= -0.03) & (df["sh_above_ma20"] == 0), "3_大盘弱", "2_大盘震荡"))
    df["reg_zt"] = np.where((df["zt_ma5"] >= 75) & (df["dt_ma5"] <= 10), "1_情绪强",
                   np.where((df["zt_ma5"] <= 45) | (df["dt_ma5"] >= 20), "3_情绪弱", "2_情绪常规"))

    # 1. Universal co-piercing on days with >=3 near-abn stocks
    print("=== 1. 普遍性检验(当日临近异动>=3只的交易日, 全场同步冲破异动比例) ===")
    for rcol, lbl in (("reg_idx", "按上证20日趋势"), ("reg_zt", "按短线情绪活跃度")):
        day_df = df.groupby(["buy_date", rcol]).agg(n=("code6", "size"), p1=("pierce_d1", "mean"), p3=("pierce_3d", "mean")).reset_index()
        day3 = day_df[day_df["n"] >= 3]
        print(f"-- {lbl} --")
        for k in sorted(day3[rcol].unique()):
            sub = day3[day3[rcol] == k]
            print(f"  {k}: 达标交易日={len(sub)}天(日均{sub['n'].mean():.1f}只), 日均次日破={sub['p1'].mean()*100:.1f}%, 日均3日破={sub['p3'].mean()*100:.1f}%, 普遍冲击日(>=50%在3日内破)={((sub['p3']>=0.5).mean()*100):.1f}%, 次日>=50%齐破={((sub['p1']>=0.5).mean()*100):.1f}%")

    # 2. What happens AFTER piercing on T vs holding back on T (using cc_3d minus cc_d1 => T close to T+2 close!)
    print("\n=== 2. T日真冲破异动 vs T日压在异动线下: 后续2日(T收->T+2收)表现 ===")
    df["post2_ret"] = ((1.0 + df["cc_3d"] / 100.0) / (1.0 + df["cc_d1"] / 100.0) - 1.0) * 100.0
    for rcol, lbl in (("reg_idx", "按上证20日趋势"), ("reg_zt", "按短线情绪")):
        print(f"-- {lbl} --")
        for k in sorted(df[rcol].unique()):
            g = df[df[rcol] == k]
            p = g[g["pierce_d1"] == 1]["post2_ret"].dropna()
            h = g[g["pierce_d1"] == 0]["post2_ret"].dropna()
            print(f"  {k}: 冲破后2日均={p.mean():+.2f}%(胜率{(p>0).mean()*100:.1f}%,N={len(p)}) vs 未破后2日均={h.mean():+.2f}%(胜率{(h>0).mean()*100:.1f}%,N={len(h)}) | 差={p.mean()-h.mean():+.2f}%")

    # 3. Also check baseline control: ALL >=2-board stocks NOT near abn (space > 25%) in Strong vs Weak market
    # Wait: we can compare space <= 15% vs space <= 8% vs 8%..15% directly!
    print("\n=== 3. 空间细分: 0-8%(贴脸) vs 8-15%(1板外) 大盘强 vs 大盘弱 ===")
    df["sp_bin"] = np.where(df["space"] <= 8.0, "贴脸0_8%", "缓冲8_15%")
    for sb in ("贴脸0_8%", "缓冲8_15%"):
        for k in ("1_大盘强", "2_大盘震荡", "3_大盘弱"):
            g = df[(df["sp_bin"] == sb) & (df["reg_idx"] == k)]
            b = g[g["buyable"] == 1].dropna(subset=["r_t1"])
            print(f"  {sb} | {k}: N={len(g):4d}, 次日破={g['pierce_d1'].mean()*100:4.1f}%, 3日破={g['pierce_3d'].mean()*100:4.1f}%, 次日板={g['zt_d1'].mean()*100:4.1f}%, 可买T1等权={b.groupby('buy_date')['r_t1'].mean().mean():+.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
